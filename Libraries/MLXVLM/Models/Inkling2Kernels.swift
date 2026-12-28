// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon

// MARK: - Launch geometry

/// The threads of the widest threadgroup the kernels launch.
private let maximumThreadgroupThreads = 1024

/// The threads of the threadgroups of the elementwise and per-token kernels.
private let standardThreadgroupThreads = 256

/// The values of a row each thread of ``rowThreads(_:)`` handles at least.
private let valuesPerRowThread = 8

/// The taps of the static short convolutions.
let staticConvolutionTaps = 4

/// The taps of a dynamic short convolution: the static taps and the dynamic taps of its heads.
private let dynamicConvolutionTaps = 8

/// The rows of a short convolution state: the inputs before the newest one.
private let convolutionStateRows = staticConvolutionTaps - 1

/// The divisor `sqrt(K + 1)` of the static short convolutions.
private let staticConvolutionDivisor = Float(staticConvolutionTaps + 1).squareRoot()

/// The divisor `sqrt(K + 1)` of the dynamic short convolutions.
private let dynamicConvolutionDivisor = Float(dynamicConvolutionTaps + 1).squareRoot()

/// The simdgroups of the attention prologues for each head: the queries and relative states of
/// a query head, the keys and values of a key-value head.
private let prologueSimdgroupsPerHead = 2

/// The keys up to which one threadgroup per head runs the decode attention; longer caches split.
private let singleThreadgroupDecodeKeys = 1024

/// The statistics a split of the decode attention writes per row: its running max and sum.
private let decodeSplitStatistics = 2

/// The parts of the message pair the down projection reads: the normalized input and message.
let messagePairParts = 2

/// The bits of the 4-bit quantized expert formats.
private let fourBitExpertBits = 4

/// The bits of the 8-bit quantized expert formats.
private let eightBitExpertBits = 8

/// The bits of the quantized expert formats the fused expert kernels read.
private let fusedExpertBits: Set<Int> = [fourBitExpertBits, eightBitExpertBits]

/// The fused expert kernels read groups and rows of a multiple of this many values.
private let fusedExpertWidthMultiple = 16

/// The rows of a gate-up expert projection for each channel: the gate and up rows alternate.
let gateUpRowsPerChannel = 2

/// The outputs of ``inkling2DepthMix(blocks:base:convolution:queries:normWeight:f32Copy:eps:)``
/// in the order the kernel writes them.
private enum DepthMixOutput: Int {
    case residual, normed, readout, readoutF32, state
}

// MARK: - Depth attention

// Each threadgroup handles one row and Q depth queries.
private let depthAttentionSource = """
        constexpr int N = K + 1;
        uint row = threadgroup_position_in_grid.x;
        uint rows = threadgroups_per_grid.x;
        uint group = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        const device float* group_queries = queries + size_t(group) * Q * D;

        float acc[N * Q];
        for (int i = 0; i < N * Q; i++) {
            acc[i] = 0.0f;
        }
        for (int d = tid; d < D; d += TG) {
            float x[N];
            for (int i = 0; i < K; i++) {
                x[i] = blocks[(size_t(i) * rows + row) * D + d];
            }
            x[K] = partial[size_t(row) * D + d];
            for (int j = 0; j < Q; j++) {
                float qv = group_queries[j * D + d];
                for (int i = 0; i < N; i++) {
                    acc[i * Q + j] += x[i] * qv;
                }
            }
        }

        threadgroup float buf[N * Q][TG / 32];
        for (int i = 0; i < N * Q; i++) {
            float v = simd_sum(acc[i]);
            if (lane == 0) {
                buf[i][sg] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w[N * Q];
        for (int i = 0; i < N * Q; i++) {
            float t = 0.0f;
            for (int s = 0; s < TG / 32; s++) {
                t += buf[i][s];
            }
            w[i] = t * scale;
        }
        for (int j = 0; j < Q; j++) {
            float m = -INFINITY;
            for (int i = 0; i < N; i++) {
                m = max(m, w[i * Q + j]);
            }
            float z = 0.0f;
            for (int i = 0; i < N; i++) {
                w[i * Q + j] = metal::exp(w[i * Q + j] - m);
                z += w[i * Q + j];
            }
            for (int i = 0; i < N; i++) {
                w[i * Q + j] /= z;
            }
        }

        const uint total = threadgroups_per_grid.y * Q;
        for (int d = tid; d < D; d += TG) {
            float x[N];
            for (int i = 0; i < K; i++) {
                x[i] = blocks[(size_t(i) * rows + row) * D + d];
            }
            x[K] = partial[size_t(row) * D + d];
            for (int j = 0; j < Q; j++) {
                float o = 0.0f;
                for (int i = 0; i < N; i++) {
                    o += w[i * Q + j] * x[i];
                }
                out[(size_t(row) * total + group * Q + j) * D + d] = o;
            }
        }
    """

/// One attention kernel for each way a cache stores its rows. The kernel reads `q`, the arrays of
/// the rows, then its other inputs.
private struct Inkling2RowKernels: Sendable {
    private let kernels: [Inkling2RowStorage: MLXFast.MLXFastKernel]

    /// - Parameters:
    ///   - name: the name of the kernel for full-precision rows.
    ///   - inputsAfterRows: the inputs that follow the queries and the rows.
    ///   - header: MSL of the kernel itself, after the readers of the rows.
    ///   - source: the body of the kernel over one storage.
    init(
        name: String, inputsAfterRows: [String], outputNames: [String] = ["out"],
        header: String = "", source: (Inkling2RowStorage) -> String
    ) {
        kernels = Dictionary(
            uniqueKeysWithValues: Inkling2RowStorage.allCases.map { storage in
                (
                    storage,
                    MLXFast.metalKernel(
                        name: storage.kernelName(name),
                        inputNames: ["q"] + storage.inputNames + inputsAfterRows,
                        outputNames: outputNames, source: source(storage),
                        header: header + Inkling2RowStorage.metalHeader,
                        ensureRowContiguous: false)
                )
            })
    }

    func callAsFunction(
        queries: MLXArray, rows: Inkling2CachedRows, _ inputs: [MLXArray],
        template: [(String, any KernelTemplateArg)], grid: (Int, Int, Int),
        threadGroup: (Int, Int, Int), outputShapes: [[Int]], outputDTypes: [DType]
    ) -> [MLXArray] {
        guard let kernel = kernels[rows.storage] else {
            preconditionFailure("Every storage has a kernel")
        }
        return kernel(
            [queries] + rows.arrays + inputs, template: template + rows.template, grid: grid,
            threadGroup: threadGroup, outputShapes: outputShapes, outputDTypes: outputDTypes)
    }
}

private final class Inkling2Kernels: Sendable {
    static let shared = Inkling2Kernels()

    let depthAttention: MLXFast.MLXFastKernel
    let relativeAttention: Inkling2RowKernels
    let relativeAttentionNAX: Inkling2RowKernels
    let expertRouting: MLXFast.MLXFastKernel
    let routerLogits: MLXFast.MLXFastKernel
    let rowConvolution: MLXFast.MLXFastKernel
    let messagePair: MLXFast.MLXFastKernel
    let messageBlendNorm: MLXFast.MLXFastKernel
    let prefillPrologue: MLXFast.MLXFastKernel

    private init() {
        depthAttention = MLXFast.metalKernel(
            name: "inkling2_depth_attention",
            inputNames: ["blocks", "partial", "queries", "scale"],
            outputNames: ["out"],
            source: depthAttentionSource)
        let attentionInputs = ["rel", "sinks", "key_start", "sizes", "scale"]
        relativeAttention = Inkling2RowKernels(
            name: "inkling2_relative_attention", inputsAfterRows: attentionInputs,
            source: relativeAttentionSource)
        relativeAttentionNAX = Inkling2RowKernels(
            name: "inkling2_relative_attention_nax", inputsAfterRows: attentionInputs,
            header: relativeAttentionNAXHeader, source: relativeAttentionNAXSource)
        expertRouting = MLXFast.metalKernel(
            name: "inkling2_expert_routing",
            inputNames: ["logits", "bias", "eps", "scale"],
            outputNames: ["inds", "weights"],
            source: expertRoutingSource, header: expertRoutingHeader)
        routerLogits = MLXFast.metalKernel(
            name: "inkling2_router_logits", inputNames: ["x", "w"], outputNames: ["logits"],
            source: routerLogitsSource)
        rowConvolution = MLXFast.metalKernel(
            name: "inkling2_row_convolution",
            inputNames: [
                "x", "order", "weights", "state", "base", "conv_weight", "taps", "params",
                "divisor",
            ],
            outputNames: ["out", "state_out"], source: rowConvolutionSource,
            header: rowConvolutionHeader, ensureRowContiguous: false)
        messagePair = MLXFast.metalKernel(
            name: "inkling2_message_pair", inputNames: ["input", "messages", "first"],
            outputNames: ["pair"], source: messagePairSource)
        messageBlendNorm = MLXFast.metalKernel(
            name: "inkling2_message_blend_norm",
            inputNames: ["input", "messages", "first", "f", "g", "norm_weight", "eps"],
            outputNames: ["out"], source: messageBlendNormSource)
        prefillPrologue = MLXFast.metalKernel(
            name: "inkling2_prefill_prologue",
            inputNames: [
                "q", "r", "k", "v", "q_scale", "r_scale", "tau_in", "length", "thresholds",
            ],
            outputNames: ["q_out", "r_out", "k_out", "v_out"], source: prefillPrologueSource,
            ensureRowContiguous: false)
    }
}

/// Threads for a threadgroup that handles one row of `dim` values.
private func rowThreads(_ dim: Int) -> Int {
    min(
        maximumThreadgroupThreads,
        max(metalSimdWidth, dim / valuesPerRowThread / metalSimdWidth * metalSimdWidth))
}

/// Softmax attention of `queries` over the depth sources of each row.
///
/// - Parameters:
///   - blocks: float32 `[K, ..., D]`, the completed blocks.
///   - partial: float32 `[..., D]`, the partial block.
///   - queries: float32 `[Q, D]`.
///   - queriesPerGroup: queries each threadgroup handles; it must divide `Q`.
/// - Returns: float32 `[..., Q, D]`.
func inkling2DepthAttention(
    blocks: MLXArray, partial: MLXArray, queries: MLXArray, scale: Float,
    queriesPerGroup: Int? = nil
) -> MLXArray {
    let d = partial.dim(-1)
    let q = queries.dim(0)
    let perGroup = queriesPerGroup ?? q
    preconditionOnResults(q % perGroup == 0, "queriesPerGroup must divide the query count")
    let threads = rowThreads(d)
    let rows = partial.size / d
    return Inkling2Kernels.shared.depthAttention(
        [blocks, partial, queries, MLXArray(scale)],
        template: [("K", blocks.dim(0)), ("D", d), ("Q", perGroup), ("TG", threads)],
        grid: (rows * threads, q / perGroup, 1),
        threadGroup: (threads, 1, 1),
        outputShapes: [Array(partial.shape.dropLast()) + [q, d]],
        outputDTypes: [.float32]
    )[0]
}

// MARK: - Relative attention

/// Queries per threadgroup, 8 for each of its 4 simdgroups.
private let relativeAttentionQueryBlock = 32
private let relativeAttentionThreads = 128

/// Causal flash attention with a relative position bias and a sink logit per
/// query. The online softmax of each row starts from its sink logit, so the
/// zero-value sink needs no key.
private func relativeAttentionSource(_ rows: Inkling2RowStorage) -> String {
    """
        constexpr float LOG2E = 1.4426950408889634f;
        constexpr int BK = 16;
        constexpr int LDK = BK + 8;
        constexpr int LDV = D + 8;
        const int L = sizes[0];
        const int S = sizes[1];
        const int keep = sizes[2];
        const int evicted = sizes[3];
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const int batch = threadgroup_position_in_grid.z;
        const int head = threadgroup_position_in_grid.y;
        const int kv_head = head / (HQ / HKV);
        const int q0 = threadgroup_position_in_grid.x * BQ;
        const int start = key_start[batch];
        const float qscale = scale * LOG2E;

        // The lane holds row fm and columns fn, fn + 1 of each 8x8 fragment.
        const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
        const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
        const int row = q0 + int(sg) * 8 + fm;
        const bool row_ok = row < L;
        const int diag = S - L + row;

        // q and k are clipped and v has unit RMS, so half holds them.
        threadgroup half Ks[D * LDK];
        threadgroup half Vs[BK * LDV];

        simdgroup_half8x8 q_frag[D / 8];
        for (int db = 0; db < D / 8; ++db) {
            half2 qv = half2(0.0h);
            if (row_ok) {
                const device T* qp = q + batch * q_strides[0] + head * q_strides[1]
                    + row * q_strides[2] + db * 8 + fn;
                qv = half2(float(qp[0]), float(qp[1]));
            }
            q_frag[db].thread_elements()[0] = qv.x;
            q_frag[db].thread_elements()[1] = qv.y;
        }
        simdgroup_float8x8 acc[D / 8];
        for (int db = 0; db < D / 8; ++db) {
            acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        float row_max = row_ok ? float(sinks[(batch * L + row) * HQ + head]) * LOG2E : 0.0f;
        float row_sum = 1.0f;
        const int bias_row = batch * L + (row_ok ? row : 0);
        const device T* bias = rel + (size_t(bias_row) * HQ + head) * R;

        const int first_diag = S - L + q0;
        const int last_diag = S - L + min(q0 + BQ, L) - 1;
        int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;
        first_key = max(first_key, start);
        const auto key_rows = \(rows.reader("k", batch: "batch", head: "kv_head"));
        const auto value_rows = \(rows.reader("v", batch: "batch", head: "kv_head"));

        for (int k0 = first_key / BK * BK; k0 <= last_diag; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int c = tid; c < BK * D / 8; c += TG) {
                const int r = c / (D / 8);
                const int col = (c % (D / 8)) * 8;
                const int key = k0 + r;
                half kv[8] = {0.0h};
                half vv[8] = {0.0h};
                if (key < S) {
                    key_rows.read(key, col, kv);
                    value_rows.read(key, col, vv);
                }
                for (int j = 0; j < 8; ++j) {
                    Ks[(col + j) * LDK + r] = kv[j];
                    Vs[r * LDV + col + j] = vv[j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (q0 + int(sg) * 8 >= L) {
                continue;
            }

            simdgroup_float8x8 scores[BK / 8];
            for (int kb = 0; kb < BK / 8; ++kb) {
                scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int db = 0; db < D / 8; ++db) {
                    simdgroup_half8x8 k_frag;
                    simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, LDK);
                    simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
                }
            }

            float tile_max = -INFINITY;
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    const int key = k0 + kb * 8 + fn + e;
                    const int d = diag - key + (key < keep ? evicted : 0);
                    const bool visible = row_ok && d >= 0 && key >= start
                        && (WINDOW == 0 || d < WINDOW);
                    float s = -INFINITY;
                    if (visible) {
                        s = scores[kb].thread_elements()[e] * qscale;
                        if (d < R) {
                            s += float(bias[d]) * LOG2E;
                        }
                    }
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            }
            // The 4 lanes of a row are lane ^ 1 and lane ^ 8 apart.
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
            const float new_max = max(row_max, tile_max);
            const float factor = fast::exp2(row_max - new_max);
            float tile_sum = 0.0f;
            simdgroup_half8x8 probs[BK / 8];
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    const float p = fast::exp2(scores[kb].thread_elements()[e] - new_max);
                    probs[kb].thread_elements()[e] = half(p);
                    tile_sum += p;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, 1);
            tile_sum += simd_shuffle_xor(tile_sum, 8);
            row_sum = row_sum * factor + tile_sum;
            row_max = new_max;
            for (int db = 0; db < D / 8; ++db) {
                acc[db].thread_elements()[0] *= factor;
                acc[db].thread_elements()[1] *= factor;
                for (int kb = 0; kb < BK / 8; ++kb) {
                    simdgroup_half8x8 v_frag;
                    simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                    simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
                }
            }
        }

        if (row_ok) {
            device T* op = out + (size_t(batch * L + row) * HQ + head) * D;
            for (int db = 0; db < D / 8; ++db) {
                op[db * 8 + fn] = T(acc[db].thread_elements()[0] / row_sum);
                op[db * 8 + fn + 1] = T(acc[db].thread_elements()[1] / row_sum);
            }
        }
    """
}

/// The matmuls of ``relativeAttentionNAXSource`` on the neural accelerators: one
/// `16 x 32 += 16 x 16 * 16 x 32` product per call, the 32 columns as two 16 x 16 fragments.
/// A lane holds rows `fm` and `fm + 8`, columns `fn ..< fn + 4` of each fragment.
private let relativeAttentionNAXHeader = """
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

    template <typename AT, typename BT, bool TB>
    inline void inkling2_nax_mma(
        thread float* c0, thread float* c1, thread const AT* a, thread const BT* b0,
        thread const BT* b1) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, TB, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
        auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
        auto cc = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>,
            float>();
        for (short i = 0; i < 8; i++) {
            ca[i] = a[i];
            cb[i] = b0[i];
            cb[8 + i] = b1[i];
            cc[i] = c0[i];
            cc[8 + i] = c1[i];
        }
        op.run(ca, cb, cc);
        for (short i = 0; i < 8; i++) {
            c0[i] = cc[i];
            c1[i] = cc[8 + i];
        }
    }

    """

/// ``relativeAttentionSource`` on the neural accelerators: each simdgroup holds 16 query rows
/// and walks its own keys in blocks of 32, with the scores, the probabilities and the output
/// in registers.
private func relativeAttentionNAXSource(_ rows: Inkling2RowStorage) -> String {
    """
        constexpr float LOG2E = 1.4426950408889634f;
        constexpr int BK = 32;
        constexpr int TD = D / 16;
        const int L = sizes[0];
        const int S = sizes[1];
        const int keep = sizes[2];
        const int evicted = sizes[3];
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const int batch = threadgroup_position_in_grid.z;
        const int head = threadgroup_position_in_grid.y;
        const int kv_head = head / (HQ / HKV);
        const int q0 = threadgroup_position_in_grid.x * BQ + int(sg) * 16;
        if (q0 >= L) {
            return;
        }
        const short qid = lane >> 2;
        const short fm = (qid & 4) | ((lane >> 1) & 3);
        const short fn = ((qid & 2) | (lane & 1)) * 4;
        const int start = key_start[batch];
        const float qscale = scale * LOG2E;

        int row[2];
        bool row_ok[2];
        int diag[2];
        float row_max[2];
        float row_sum[2];
        const device T* bias[2];
        for (short i = 0; i < 2; i++) {
            row[i] = q0 + fm + i * 8;
            row_ok[i] = row[i] < L;
            diag[i] = S - L + row[i];
            row_max[i] = row_ok[i] ? float(sinks[(batch * L + row[i]) * HQ + head]) * LOG2E : 0.0f;
            row_sum[i] = 1.0f;
            bias[i] = rel + (size_t(batch * L + (row_ok[i] ? row[i] : 0)) * HQ + head) * R;
        }

        const device T* q_head = q + batch * q_strides[0] + head * q_strides[1];
        // Each row's queries, read again for each block from the cache: holding all of them
        // in registers costs more in occupancy than the reads cost.
        const device T* q_rows[2];
        for (short i = 0; i < 2; i++) {
            q_rows[i] = q_head + (row_ok[i] ? row[i] : row[0]) * q_strides[2] + fn;
        }
        float acc[TD][8];
        for (short d = 0; d < TD; d++) {
            for (short e = 0; e < 8; e++) {
                acc[d][e] = 0.0f;
            }
        }

        const int first_diag = S - L + q0;
        const int last_diag = S - L + min(q0 + 16, L) - 1;
        int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;
        first_key = max(first_key, start);
        typedef \(rows.matmulType) M;
        const auto key_rows = \(rows.reader("k", batch: "batch", head: "kv_head"));
        const auto value_rows = \(rows.reader("v", batch: "batch", head: "kv_head"));

        for (int k0 = first_key / BK * BK; k0 <= last_diag; k0 += BK) {
            // A far block: every key exists, sits past the bias extent of every row, and is
            // visible to all of them, so its scores need only the scale.
            const bool far = k0 + BK <= S && k0 >= start && k0 >= keep && WINDOW == 0
                && first_diag - (k0 + BK - 1) >= R;
            float sc[2][8];
            for (short f = 0; f < 2; f++) {
                for (short e = 0; e < 8; e++) {
                    sc[f][e] = 0.0f;
                }
            }
            // Unrolled by 4, so the next key loads interleave with the running products.
    #pragma clang loop unroll_count(4)
            for (short d = 0; d < TD; d++) {
                M kf[2][8];
                for (short f = 0; f < 2; f++) {
                    for (short i = 0; i < 2; i++) {
                        const int key = k0 + f * 16 + fm + i * 8;
                        M x[4] = {M(0), M(0), M(0), M(0)};
                        if (far || key < S) {
                            key_rows.read(key, d * 16 + fn, x);
                        }
                        for (short j = 0; j < 4; j++) {
                            kf[f][i * 4 + j] = x[j];
                        }
                    }
                }
                M qf[8];
                for (short i = 0; i < 2; i++) {
                    const vec<T, 4> x = *(const device vec<T, 4>*)(q_rows[i] + d * 16);
                    for (short j = 0; j < 4; j++) {
                        qf[i * 4 + j] = inkling2_number<M>(T(x[j]));
                    }
                }
                inkling2_nax_mma<M, M, true>(sc[0], sc[1], qf, kf[0], kf[1]);
            }

            float tile_max[2] = {-INFINITY, -INFINITY};
            if (far) {
                for (short f = 0; f < 2; f++) {
                    for (short e = 0; e < 8; e++) {
                        sc[f][e] *= qscale;
                        tile_max[e >> 2] = max(tile_max[e >> 2], sc[f][e]);
                    }
                }
            } else {
                for (short f = 0; f < 2; f++) {
                    for (short e = 0; e < 8; e++) {
                        const short i = e >> 2;
                        const int key = k0 + f * 16 + fn + (e & 3);
                        const int d = diag[i] - key + (key < keep ? evicted : 0);
                        const bool visible = row_ok[i] && key < S && d >= 0 && key >= start
                            && (WINDOW == 0 || d < WINDOW);
                        float s = -INFINITY;
                        if (visible) {
                            s = sc[f][e] * qscale;
                            if (d < R) {
                                s += float(bias[i][d]) * LOG2E;
                            }
                        }
                        sc[f][e] = s;
                        tile_max[i] = max(tile_max[i], s);
                    }
                }
            }
            float p_sum[2];
            float factor[2];
            for (short i = 0; i < 2; i++) {
                // The 4 lanes of a row are lane ^ 1 and lane ^ 8 apart.
                tile_max[i] = max(tile_max[i], simd_shuffle_xor(tile_max[i], ushort(1)));
                tile_max[i] = max(tile_max[i], simd_shuffle_xor(tile_max[i], ushort(8)));
                const float new_max = max(row_max[i], tile_max[i]);
                factor[i] = fast::exp2(row_max[i] - new_max);
                row_max[i] = new_max;
                p_sum[i] = 0.0f;
            }
            for (short f = 0; f < 2; f++) {
                for (short e = 0; e < 8; e++) {
                    const float p = fast::exp2(sc[f][e] - row_max[e >> 2]);
                    sc[f][e] = p;
                    p_sum[e >> 2] += p;
                }
            }
            for (short i = 0; i < 2; i++) {
                p_sum[i] += simd_shuffle_xor(p_sum[i], ushort(1));
                p_sum[i] += simd_shuffle_xor(p_sum[i], ushort(8));
                row_sum[i] = row_sum[i] * factor[i] + p_sum[i];
            }
            for (short d = 0; d < TD; d++) {
                for (short e = 0; e < 8; e++) {
                    acc[d][e] *= factor[e >> 2];
                }
            }

            for (short d = 0; d < TD; d += 2) {
                if (TD == 8 && d == 4) {
                    threadgroup_barrier(mem_flags::mem_none);
                }
                for (short f = 0; f < 2; f++) {
                    M vf[2][8];
                    for (short h = 0; h < 2; h++) {
                        for (short i = 0; i < 2; i++) {
                            const int key = k0 + f * 16 + fm + i * 8;
                            M x[4] = {M(0), M(0), M(0), M(0)};
                            if (far || key < S) {
                                value_rows.read(key, (d + h) * 16 + fn, x);
                            }
                            for (short j = 0; j < 4; j++) {
                                vf[h][i * 4 + j] = x[j];
                            }
                        }
                    }
                    inkling2_nax_mma<float, M, false>(acc[d], acc[d + 1], sc[f], vf[0], vf[1]);
                }
            }
        }

        for (short i = 0; i < 2; i++) {
            if (!row_ok[i]) {
                continue;
            }
            device T* op = out + (size_t(batch * L + row[i]) * HQ + head) * D;
            for (short d = 0; d < TD; d++) {
                for (short j = 0; j < 4; j++) {
                    op[d * 16 + fn + j] = T(acc[d][i * 4 + j] / row_sum[i]);
                }
            }
        }
    """
}

/// The query rows of a threadgroup of ``relativeAttentionNAXSource``: four simdgroups of 16.
private let relativeAttentionNAXQueryBlock = 64

/// Whether the GPU has neural accelerators that the tensor ops of
/// ``relativeAttentionNAXSource`` run on, as MLX decides for its own attention: macOS 26.2 or
/// later and an Apple GPU of generation 17 or later (18 for the `p` variants).
let inkling2HasNeuralAccelerators = GPUArchitecture.current?.hasNeuralAccelerators ?? false

/// Causal attention with a relative position bias and a sink per query.
///
/// - Parameters:
///   - q: bfloat16 `[B, Hq, L, D]`, the queries of the last `L` keys.
///   - rows: the keys and values, `[B, Hkv, S, D]`, bfloat16 before any quantization.
///   - rel: `[B, L, Hq, R]`, the bias at distances below `R`.
///   - sinks: `[B, L, Hq]`.
///   - window: the sliding window, or 0 for full attention.
///   - keyStart: int32 `[B]`, the first visible key of each row.
///   - keep: the pinned keys at the front, `evicted` positions older than their slots.
///   - neuralAccelerators: whether to run the matmuls on the GPU's neural accelerators, which
///     needs a head dimension that is a multiple of 32.
/// - Returns: `[B, L, Hq, D]`.
func inkling2RelativeAttention(
    q: MLXArray, rows: Inkling2CachedRows, rel: MLXArray, sinks: MLXArray,
    scale: Float, window: Int, keyStart: MLXArray, keep: Int, evicted: Int,
    neuralAccelerators: Bool = inkling2HasNeuralAccelerators
) -> MLXArray {
    let (b, hq, l, d) = q.shape4
    let (hkv, s) = (rows.heads, rows.count)
    let nax = neuralAccelerators && d.isMultiple(of: 32)
    let block = nax ? relativeAttentionNAXQueryBlock : relativeAttentionQueryBlock
    let threads =
        nax ? relativeAttentionNAXQueryBlock / 16 * metalSimdWidth : relativeAttentionThreads
    let kernel =
        nax ? Inkling2Kernels.shared.relativeAttentionNAX : Inkling2Kernels.shared.relativeAttention
    return kernel(
        queries: q, rows: rows,
        [
            contiguous(rel), contiguous(sinks.asType(.float32)),
            contiguous(keyStart.asType(.int32)),
            MLXArray([Int32(l), Int32(s), Int32(keep), Int32(evicted)]),
            MLXArray(scale),
        ],
        template: [
            ("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv), ("R", rel.dim(-1)),
            ("WINDOW", window), ("BQ", block), ("TG", threads),
        ],
        grid: ((l + block - 1) / block * threads, hq, b),
        threadGroup: (threads, 1, 1),
        outputShapes: [[b, l, hq, d]],
        outputDTypes: [q.dtype]
    )[0]
}

// MARK: - Prefill attention inputs

/// One simdgroup per head and row: the L2 clip of the queries, relative states and keys, the
/// log-length scaling of full layers and the RMS norm of the values.
private let prefillPrologueSource = """
        constexpr int E = DH / 32;
        const int unit = threadgroup_position_in_grid.x;
        const int row = threadgroup_position_in_grid.y;
        const int L = length[0];
        const int b = row / L;
        const int t = row % L;
        const uint lane = thread_position_in_threadgroup.x;
        const float tau = FULL ? tau_in[t] : 1.0f;

        if (unit < HQ) {
            const int h = unit;
            const auto src = q + b * q_strides[0] + t * q_strides[1];
            float xv[E];
            float ss = 0.0f;
            for (int e = 0; e < E; e++) {
                const int c = h * DH + lane * E + e;
                xv[e] = float(src[c * q_strides[2]]) * float(q_scale[c]);
                ss += xv[e] * xv[e];
            }
            const float f = min(thresholds[0] / (sqrt(simd_sum(ss)) + 1e-6f), 1.0f);
            for (int e = 0; e < E; e++) {
                T y = T(xv[e] * f);
                if (FULL) {
                    y = T(float(y) * tau);
                }
                q_out[(size_t(row) * HQ + h) * DH + lane * E + e] = y;
            }
            return;
        }
        if (unit < 2 * HQ) {
            const int h = unit - HQ;
            const auto src = r + b * r_strides[0] + t * r_strides[1];
            float xv = 0.0f;
            if (lane < DR) {
                const int c = h * DR + lane;
                xv = float(src[c * r_strides[2]]) * float(r_scale[c]);
            }
            const float f = min(thresholds[1] / (sqrt(simd_sum(xv * xv)) + 1e-6f), 1.0f);
            if (lane < DR) {
                T y = T(xv * f);
                if (FULL) {
                    y = T(float(y) * tau);
                }
                r_out[(size_t(row) * HQ + h) * DR + lane] = y;
            }
            return;
        }
        const bool is_key = unit < 2 * HQ + HKV;
        const int h = unit - 2 * HQ - (is_key ? 0 : HKV);
        const auto src = is_key ? k + b * k_strides[0] + t * k_strides[1]
                                : v + b * v_strides[0] + t * v_strides[1];
        const int stride = is_key ? k_strides[2] : v_strides[2];
        float xv[E];
        float ss = 0.0f;
        for (int e = 0; e < E; e++) {
            xv[e] = float(src[(h * DH + lane * E + e) * stride]);
            ss += xv[e] * xv[e];
        }
        const float total = simd_sum(ss);
        const float f = is_key
            ? min(thresholds[0] / (sqrt(total) + 1e-6f), 1.0f)
            : metal::precise::rsqrt(total / DH + 1e-6f);
        device T* out = is_key ? k_out : v_out;
        for (int e = 0; e < E; e++) {
            out[(size_t(row) * HKV + h) * DH + lane * E + e] = T(xv[e] * f);
        }
    """

/// The attention inputs of a prefill chunk from its projections and convolutions.
///
/// - Parameters:
///   - q: `[B, L, Hq * DH]`; `r`: `[B, L, Hq * DR]`; `k`, `v`: `[B, L, Hkv * DH]`.
///   - tau: float32 `[L]`, the log-length scaling of full layers.
/// - Returns: queries `[B, L, Hq, DH]`, relative states `[B, L, Hq, DR]`, keys and values
///   `[B, L, Hkv, DH]`.
func inkling2PrefillPrologue(
    q: MLXArray, r: MLXArray, k: MLXArray, v: MLXArray, qScale: MLXArray, rScale: MLXArray,
    tau: MLXArray?, heads: Int, kvHeads: Int, headDim: Int, relativeDim: Int,
    qkThreshold: Float, relativeThreshold: Float
) -> [MLXArray] {
    let (b, l) = (q.dim(0), q.dim(1))
    let outputShapes = [
        [b, l, heads, headDim], [b, l, heads, relativeDim], [b, l, kvHeads, headDim],
        [b, l, kvHeads, headDim],
    ]
    return Inkling2Kernels.shared.prefillPrologue(
        [
            q, r, k, v, qScale, rScale, tau ?? MLXArray([Float(1)]), MLXArray([Int32(l)]),
            MLXArray([qkThreshold, relativeThreshold]),
        ],
        template: [
            ("T", q.dtype), ("DH", headDim), ("HQ", heads), ("HKV", kvHeads),
            ("DR", relativeDim), ("FULL", tau != nil),
        ],
        grid: (prologueSimdgroupsPerHead * (heads + kvHeads) * metalSimdWidth, b * l, 1),
        threadGroup: (metalSimdWidth, 1, 1), outputShapes: outputShapes,
        outputDTypes: Array(repeating: q.dtype, count: outputShapes.count))
}

// MARK: - Prefill message gates

/// The RMS-normalized input and message of one stream and row, side by side.
private let messagePairSource = """
        constexpr int NR = TG / 32;
        const uint unit = threadgroup_position_in_grid.x;
        const uint rows = threadgroups_per_grid.x / S;
        const uint s = unit / rows;
        const uint row = unit % rows;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const device float* in = input + (size_t(row) * Q + (Q == 1 ? 0 : s)) * D;
        const device float* msg = messages + (size_t(row) * MSTRIDE + first + s) * D;
        float a = 0.0f;
        float b = 0.0f;
        for (int d = tid; d < D; d += TG) {
            a += in[d] * in[d];
            b += msg[d] * msg[d];
        }
        threadgroup float red[2][NR];
        a = simd_sum(a);
        b = simd_sum(b);
        if (lane == 0) {
            red[0][sg] = a;
            red[1][sg] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a = 0.0f;
        b = 0.0f;
        for (int i = 0; i < NR; i++) {
            a += red[0][i];
            b += red[1][i];
        }
        const float ia = metal::precise::rsqrt(a / D + 1e-6f);
        const float ib = metal::precise::rsqrt(b / D + 1e-6f);
        device T* out = pair + size_t(unit) * 2 * D;
        for (int d = tid; d < D; d += TG) {
            out[d] = T(in[d] * ia);
            out[D + d] = T(msg[d] * ib);
        }
    """

/// `(1 - tanh(f)) * input + tanh(g) * message` of one stream and row, then its RMS norm with
/// the stream's weight.
private let messageBlendNormSource = """
        constexpr int NR = TG / 32;
        constexpr int PER = (D + TG - 1) / TG;
        const uint unit = threadgroup_position_in_grid.x;
        const uint rows = threadgroups_per_grid.x / S;
        const uint s = unit / rows;
        const uint row = unit % rows;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const device float* in = input + (size_t(row) * Q + (Q == 1 ? 0 : s)) * D;
        const device float* msg = messages + (size_t(row) * MSTRIDE + first + s) * D;
        float o[PER];
        float ss = 0.0f;
        for (int i = 0; i < PER; i++) {
            const int d = tid + i * TG;
            o[i] = 0.0f;
            if (d < D) {
                const size_t j = size_t(unit) * D + d;
                o[i] = (1.0f - metal::precise::tanh(f[j])) * in[d]
                    + metal::precise::tanh(g[j]) * msg[d];
                ss += o[i] * o[i];
            }
        }
        threadgroup float red[NR];
        ss = simd_sum(ss);
        if (lane == 0) {
            red[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = 0.0f;
        for (int i = 0; i < NR; i++) {
            ss += red[i];
        }
        const float inv = metal::precise::rsqrt(ss / D + eps[0]);
        for (int i = 0; i < PER; i++) {
            const int d = tid + i * TG;
            if (d < D) {
                const float w = float(norm_weight[(NW == 1 ? 0 : s) * D + d]);
                out[size_t(unit) * D + d] = T(w * (o[i] * inv));
            }
        }
    """

/// The message gates of a prefill chunk as normalized sublayer inputs:
/// `norm((1 - tanh(h forget)) * input + tanh(h gain) * message)`, with `h` the down projection
/// of the RMS-normalized input and message.
///
/// - Parameters:
///   - inputs: float32 `[N, Q, D]`; stream `s` reads input `s`, or input 0 when `Q` is 1.
///   - messages: float32 `[N, M, D]`, the messages of all loop layers.
///   - first: the message of stream 0.
///   - down: bfloat16 `[S, R, 2D]`.
///   - forget: bfloat16 `[S, R, D]`.
///   - gain: bfloat16 `[S, R, D]`.
///   - normWeight: `[S or 1, D]`.
/// - Returns: `[S, N, D]` of `down`'s dtype.
func inkling2MessageGates(
    inputs: MLXArray, messages: MLXArray, first: Int, down: MLXArray, forget: MLXArray,
    gain: MLXArray, normWeight: MLXArray, eps: Float
) -> MLXArray {
    let streams = down.dim(0)
    let (rows, _, d) = messages.shape3
    let threads = standardThreadgroupThreads
    let template: [(String, any KernelTemplateArg)] = [
        ("T", down.dtype), ("D", d), ("S", streams), ("Q", inputs.dim(1)), ("TG", threads),
        ("MSTRIDE", messages.dim(1)), ("NW", normWeight.dim(0)),
    ]
    let kernels = Inkling2Kernels.shared
    let firstArray = Inkling2KernelConstants.int(Int32(first))
    let pair = kernels.messagePair(
        [inputs, messages, firstArray], template: template,
        grid: (streams * rows * threads, 1, 1), threadGroup: (threads, 1, 1),
        outputShapes: [[streams, rows, messagePairParts * d]], outputDTypes: [down.dtype])[0]
    let h = matmul(pair, down.swappedAxes(1, -1)).asType(.float32)
    let f = matmul(h, forget.asType(.float32))
    let g = matmul(h, gain.asType(.float32))
    return kernels.messageBlendNorm(
        [inputs, messages, firstArray, f, g, normWeight, Inkling2KernelConstants.floats([eps])],
        template: template,
        grid: (streams * rows * threads, 1, 1), threadGroup: (threads, 1, 1),
        outputShapes: [[streams, rows, d]], outputDTypes: [down.dtype])[0]
}

// MARK: - Prefill convolution

/// The input of a short convolution at row `t` of batch row `b`. Rows before the chunk come from
/// the state; with `K` experts, a row is the weighted sum of its expert outputs.
private let rowConvolutionHeader = """
    template <typename T, int K, bool SORTED, bool HAS_STATE, typename X, typename O, typename W,
        typename S, typename XS>
    inline float inkling2_conv_input(
        X x, XS x_strides, O order, W weights, S state, int b, int t, int L, int C, int d) {
        if (t < 0) {
            return HAS_STATE ? float(state[(size_t(b) * 3 + 3 + t) * C + d]) : 0.0f;
        }
        if (K == 0) {
            return float(x[b * x_strides[0] + t * x_strides[1] + d * x_strides[2]]);
        }
        const size_t row = size_t(b) * L + t;
        float m = 0.0f;
        for (int k = 0; k < K; k++) {
            const size_t i = row * K + k;
            m += float(x[size_t(SORTED ? order[i] : i) * C + d]) * float(weights[i]);
        }
        return float(T(m));
    }
    """

/// One thread per channel and block of `RB` rows: `(conv(x) + x) / divisor`, plus `base` when
/// set, and the last three inputs as the next state. Dynamic taps add a projection of the layer
/// input, per row and head, to the static taps, and skip the rounding of the convolution.
private let rowConvolutionSource = """
        const int d = thread_position_in_grid.x;
        const int t0 = thread_position_in_grid.y * RB;
        const int b = thread_position_in_grid.z;
        const int L = params[0];
        if (d >= C || t0 >= L) {
            return;
        }
        #define INPUT(t) inkling2_conv_input<T, K, SORTED, HAS_STATE>( \\
            x, x_strides, order, weights, state, b, t, L, C, d)
        if (t0 == 0) {
            for (int j = 0; j < 3; j++) {
                state_out[(size_t(b) * 3 + j) * C + d] = T(INPUT(L - 3 + j));
            }
        }
        float w[4];
        for (int k = 0; k < 4; k++) {
            w[k] = DYN ? float(conv_weight[k * C + d]) : float(conv_weight[d * 4 + k]);
        }
        float p0 = INPUT(t0 - 3);
        float p1 = INPUT(t0 - 2);
        float p2 = INPUT(t0 - 1);
        for (int t = t0; t < min(L, t0 + RB); t++) {
            const float xt = INPUT(t);
            float y;
            if (DYN) {
                const auto tp = taps + b * taps_strides[0] + t * taps_strides[1]
                    + (d / (C / HEADS)) * 4 * taps_strides[2];
                float a = xt * (w[0] + float(tp[0]));
                a += p2 * (w[1] + float(tp[taps_strides[2]]));
                a += p1 * (w[2] + float(tp[2 * taps_strides[2]]));
                a += p0 * (w[3] + float(tp[3 * taps_strides[2]]));
                y = float(T((a + xt) / divisor[0]));
            } else {
                const float a = p0 * w[0] + p1 * w[1] + p2 * w[2] + xt * w[3];
                y = float(T((float(T(a)) + xt) / divisor[0]));
            }
            if (HAS_BASE) {
                y += float(base[b * base_strides[0] + t * base_strides[1] + d * base_strides[2]]);
            }
            out[(size_t(b) * L + t) * C + d] = OT(y);
            p0 = p1;
            p1 = p2;
            p2 = xt;
        }
        #undef INPUT
    """

/// The short convolution `(conv(x) + x) / sqrt(5)` of a prefill chunk, plus `base` when set.
///
/// - Parameters:
///   - x: `[B, L, C]`, or with `experts` the expert outputs `[B * L * K, C]`, whose weighted sum
///     per row is the input.
///   - state: the previous three inputs `[B, 3, C]`, or `nil` for zeros.
///   - weight: `[C, 4, 1]`, or with `dynamicTaps` the static taps `[4, C]`.
///   - experts: the routing weights `[B, L, K]` and, when the outputs are sorted, the row of
///     each output.
///   - dynamicTaps: `[B, L, heads * 4]`, added to the static taps of each head. The output is
///     then `(conv(x) + x) / 3`.
/// - Returns: `[B, L, C]` of `outputType`, and the next state `[B, 3, C]`.
func inkling2RowConvolution(
    _ x: MLXArray, state: MLXArray?, weight: MLXArray, base: MLXArray? = nil,
    outputType: DType, experts: (weights: MLXArray, order: MLXArray?)? = nil,
    dynamicTaps: MLXArray? = nil
) -> (output: MLXArray, state: MLXArray) {
    let (b, l, k) =
        experts.map { $0.weights.shape3 }
        ?? (x.dim(0), x.dim(1), 0)
    let c = x.dim(-1)
    let dtype = x.dtype
    let rowsPerThread = 16
    let placeholder = Inkling2KernelConstants.floats([0])
    let out = Inkling2Kernels.shared.rowConvolution(
        [
            experts == nil ? x : contiguous(x),
            experts?.order.map { contiguous($0) } ?? placeholder,
            experts.map { contiguous($0.weights) } ?? placeholder,
            state.map { contiguous($0) } ?? placeholder, base ?? placeholder, contiguous(weight),
            dynamicTaps ?? placeholder, MLXArray([Int32(l)]),
            Inkling2KernelConstants.floats([
                dynamicTaps == nil ? staticConvolutionDivisor : dynamicConvolutionDivisor
            ]),
        ],
        template: [
            ("T", dtype), ("OT", outputType), ("C", c), ("K", k),
            ("SORTED", experts?.order != nil), ("HAS_STATE", state != nil),
            ("HAS_BASE", base != nil), ("DYN", dynamicTaps != nil),
            ("HEADS", (dynamicTaps?.dim(-1) ?? staticConvolutionTaps) / staticConvolutionTaps),
            ("RB", rowsPerThread),
        ],
        grid: (c, (l + rowsPerThread - 1) / rowsPerThread, b),
        threadGroup: (standardThreadgroupThreads, 1, 1),
        outputShapes: [[b, l, c], [b, convolutionStateRows, c]], outputDTypes: [outputType, dtype])
    return (out[0], out[1])
}

// MARK: - Decode attention

/// The distance of slot `j` from the newest key. The first `keep` slots are pinned and
/// `evicted` positions older than their slots. A wrapped ring over the other slots holds the
/// newest key at `ring - 1`; `ring` is negative when the keys are oldest first.
private let keyDistanceHeader = """
    inline int key_distance(int j, int S, int ring, int keep, int evicted) {
        if (j < keep) {
            return S - 1 - j + evicted;
        }
        return ring >= 0 ? (ring - 1 - j + S - keep) % (S - keep) : S - 1 - j;
    }
    """

/// One query per head over all keys. The bias of each distance comes from the head's relative
/// state and the projection table; the output is gated by `sigmoid(gate)`.
private func relativeDecodeSource(_ rows: Inkling2RowStorage) -> String {
    """
        constexpr int E = D / 32;
        const int bh = threadgroup_position_in_grid.x;
        const int b = bh / HQ;
        const int h = bh % HQ;
        const int kv_head = h / (HQ / HKV);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        // PS is 0 when every row shares one set of parameters, 4 when each row has its own.
        const int S = params[b * PS];
        const int ring = params[b * PS + 1];
        const int keep = params[b * PS + 2];
        const int evicted = params[b * PS + 3];

        threadgroup float bias[R];
        const device T* rq = rel + size_t(bh) * DR;
        for (int d = tid; d < R; d += NSG * 32) {
            float s = 0.0f;
            for (int r = 0; r < DR; r++) {
                s += float(rq[r]) * float(table[r * R + d]);
            }
            bias[d] = float(T(s));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float qv[E];
        for (int i = 0; i < E; i++) {
            qv[i] = float(q[size_t(bh) * D + lane * E + i]) * scale;
        }
        const auto key_rows = \(rows.reader("k", batch: "b", head: "kv_head"));
        const auto value_rows = \(rows.reader("v", batch: "b", head: "kv_head"));

        float m = -INFINITY;
        float l = 0.0f;
        float acc[E];
        for (int i = 0; i < E; i++) {
            acc[i] = 0.0f;
        }
        for (int j = int(sg); j < S; j += NSG) {
            const int d = key_distance(j, S, ring, keep, evicted);
            if (WINDOW > 0 && d >= WINDOW) {
                continue;
            }
            float kf[E];
            key_rows.read(j, lane * E, kf);
            float s = 0.0f;
            for (int i = 0; i < E; i++) {
                s += qv[i] * kf[i];
            }
            s = simd_sum(s);
            if (d < R) {
                s += bias[d];
            }
            const float mn = max(m, s);
            const float f = fast::exp(m - mn);
            const float p = fast::exp(s - mn);
            l = l * f + p;
            float vf[E];
            value_rows.read(j, lane * E, vf);
            for (int i = 0; i < E; i++) {
                acc[i] = acc[i] * f + p * vf[i];
            }
            m = mn;
        }

        threadgroup float tm[NSG];
        threadgroup float tl[NSG];
        threadgroup float tacc[NSG * D];
        if (lane == 0) {
            tm[sg] = m;
            tl[sg] = l;
        }
        for (int i = 0; i < E; i++) {
            tacc[sg * D + lane * E + i] = acc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint t = tid;
        if (t >= D) {
            return;
        }
        const float sink = float(sinks[b * sinks_strides[0] + h]);
        float big = sink;
        for (int g = 0; g < NSG; g++) {
            big = max(big, tm[g]);
        }
        float total = fast::exp(sink - big);
        float o = 0.0f;
        for (int g = 0; g < NSG; g++) {
            const float w = fast::exp(tm[g] - big);
            total += tl[g] * w;
            o += tacc[g * D + t] * w;
        }
        const float x = float(gate[b * gate_strides[0] + h * D + t]);
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
        out[size_t(bh) * D + t] = T(float(T(o / total)) * (x < 0 ? y : 1.0f - y));
    """
}

/// All query heads of one key head over one split of `PER` keys, so each key is read once.
/// The relative bias is computed only for the split's keys.
private func groupedDecodeSplitSource(_ rows: Inkling2RowStorage) -> String {
    """
        constexpr int E = D / 32;
        constexpr int G = HQ / HKV;
        const int bk = threadgroup_position_in_grid.x;
        const int split = threadgroup_position_in_grid.y;
        const int b = bk / HKV;
        const int kv_head = bk % HKV;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        // PS is 0 when every row shares one set of parameters, 4 when each row has its own.
        const int S = params[b * PS];
        const int ring = params[b * PS + 1];
        const int keep = params[b * PS + 2];
        const int evicted = params[b * PS + 3];
        const int k0 = split * PER;
        const int k1 = min(S, k0 + PER);

        threadgroup float bias[G * PER];
        for (int t = tid; t < G * PER; t += NSG * 32) {
            const int j = k0 + t % PER;
            const int d = key_distance(j, S, ring, keep, evicted);
            if (j < k1 && d < R) {
                const device T* rq = rel + (size_t(b) * HQ + kv_head * G + t / PER) * DR;
                float s = 0.0f;
                for (int r = 0; r < DR; r++) {
                    s += float(rq[r]) * float(table[r * R + d]);
                }
                bias[t] = float(T(s));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float qv[G][E];
        float m[G];
        float l[G];
        float acc[G][E];
        for (int g = 0; g < G; g++) {
            m[g] = -INFINITY;
            l[g] = 0.0f;
            for (int i = 0; i < E; i++) {
                qv[g][i] = float(q[(size_t(b) * HQ + kv_head * G + g) * D + lane * E + i]) * scale;
                acc[g][i] = 0.0f;
            }
        }
        const auto key_rows = \(rows.reader("k", batch: "b", head: "kv_head"));
        const auto value_rows = \(rows.reader("v", batch: "b", head: "kv_head"));
        for (int j = k0 + int(sg); j < k1; j += NSG) {
            const int d = key_distance(j, S, ring, keep, evicted);
            if (WINDOW > 0 && d >= WINDOW) {
                continue;
            }
            float kf[E];
            float vf[E];
            key_rows.read(j, lane * E, kf);
            value_rows.read(j, lane * E, vf);
            for (int g = 0; g < G; g++) {
                float s = 0.0f;
                for (int i = 0; i < E; i++) {
                    s += qv[g][i] * kf[i];
                }
                s = simd_sum(s);
                if (d < R) {
                    s += bias[g * PER + j - k0];
                }
                const float mn = max(m[g], s);
                const float f = fast::exp(m[g] - mn);
                const float p = fast::exp(s - mn);
                l[g] = l[g] * f + p;
                for (int i = 0; i < E; i++) {
                    acc[g][i] = acc[g][i] * f + p * vf[i];
                }
                m[g] = mn;
            }
        }

        threadgroup float tm[NSG];
        threadgroup float tl[NSG];
        threadgroup float tacc[NSG * D];
        for (int g = 0; g < G; g++) {
            if (g > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lane == 0) {
                tm[sg] = m[g];
                tl[sg] = l[g];
            }
            for (int i = 0; i < E; i++) {
                tacc[sg * D + lane * E + i] = acc[g][i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < D) {
                float big = -INFINITY;
                for (int n = 0; n < NSG; n++) {
                    big = max(big, tm[n]);
                }
                float total = 0.0f;
                float o = 0.0f;
                for (int n = 0; n < NSG; n++) {
                    const float w = big == -INFINITY ? 0.0f : fast::exp(tm[n] - big);
                    total += tl[n] * w;
                    o += tacc[n * D + tid] * w;
                }
                const size_t row = (size_t(b) * HQ + kv_head * G + g) * SPLITS + split;
                partial[row * D + tid] = o;
                if (tid == 0) {
                    stats[row * 2] = big;
                    stats[row * 2 + 1] = total;
                }
            }
        }
    """
}

private let relativeDecodeReduceSource = """
        const int bh = threadgroup_position_in_grid.x;
        const int b = bh / HQ;
        const int h = bh % HQ;
        const uint t = thread_position_in_threadgroup.x;
        const float sink = float(sinks[b * sinks_strides[0] + h]);
        float big = sink;
        for (int s = 0; s < SPLITS; s++) {
            big = max(big, stats[(size_t(bh) * SPLITS + s) * 2]);
        }
        float total = fast::exp(sink - big);
        float o = 0.0f;
        for (int s = 0; s < SPLITS; s++) {
            const size_t row = size_t(bh) * SPLITS + s;
            const float w = fast::exp(stats[row * 2] - big);
            total += stats[row * 2 + 1] * w;
            o += partial[row * D + t] * w;
        }
        const float x = float(gate[b * gate_strides[0] + h * D + t]);
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
        out[size_t(bh) * D + t] = T(float(T(o / total)) * (x < 0 ? y : 1.0f - y));
    """

/// Gated attention of one query per head with a relative position bias and a sink.
///
/// - Parameters:
///   - q: `[B, Hq, D]`, the clipped queries.
///   - rows: the keys and values, `[B, Hkv, S, D]` with contiguous rows.
///   - relative: `[B, Hq, DR]`, the clipped relative states.
///   - table: `[DR, R]`, the bias of each distance below `R` is `relative @ table`.
///   - sinks: `[B, 1, Hq]` with a contiguous last axis.
///   - gate: `[B, 1, Hq * D]` with a contiguous last axis.
///   - ringIndex: the slot after the newest key when the keys are a wrapped ring.
///   - window: the sliding window, or 0 for full attention.
///   - keep: the pinned keys at the front, `evicted` positions older than their slots.
///   - causalRows: 0 when each row of `q` has its own keys, else the rows of one sequence,
///     whose cached rows (`[1, Hkv, S, D]`, temporal, `ringIndex` `nil`) end with the keys
///     of the queries: row `i` attends the keys up to its own, as a decode step at its position does.
/// - Returns: `[B, Hq * D]`.
func inkling2DecodeAttention(
    q: MLXArray, rows: Inkling2CachedRows, relative: MLXArray, table: MLXArray,
    sinks: MLXArray, gate: MLXArray, scale: Float, ringIndex: Int?, window: Int, keep: Int,
    evicted: Int, causalRows: Int = 0
) -> MLXArray {
    let (b, hq, d) = q.shape3
    let (hkv, s) = (rows.heads, rows.count)
    let kernels = Inkling2DecodeKernels.shared
    let rowParameters = 4
    // Each query of one sequence reads the shared keys up to its own.
    let rows = causalRows > 0 ? rows.broadcast(rows: causalRows) : rows
    let params: MLXArray
    if causalRows > 0 {
        params = MLXArray(
            (0 ..< causalRows).flatMap { row in
                [Int32(s - (causalRows - 1 - row)), -1, Int32(keep), Int32(evicted)]
            })
    } else {
        params = MLXArray([Int32(s), Int32(ringIndex ?? -1), Int32(keep), Int32(evicted)])
    }
    let inputs: [MLXArray] = [
        relative, table, sinks, gate, params, MLXArray(scale),
    ]
    var template: [(String, any KernelTemplateArg)] = [
        ("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv), ("R", table.dim(1)),
        ("DR", table.dim(0)), ("WINDOW", window), ("PS", causalRows > 0 ? rowParameters : 0),
    ]
    // Up to a sliding window, one threadgroup per head is fastest; longer caches are split.
    if s <= singleThreadgroupDecodeKeys {
        let simdgroups = 32
        return kernels.single(
            queries: q, rows: rows, inputs, template: template + [("NSG", simdgroups)],
            grid: (b * hq * simdgroups * metalSimdWidth, 1, 1),
            threadGroup: (simdgroups * metalSimdWidth, 1, 1),
            outputShapes: [[b, hq * d]], outputDTypes: [q.dtype]
        )[0]
    }
    let (simdgroups, keysPerSplit) = (8, 256)
    let splits = (s + keysPerSplit - 1) / keysPerSplit
    template += [("NSG", simdgroups), ("PER", keysPerSplit), ("SPLITS", splits)]
    let partial = kernels.split(
        queries: q, rows: rows, inputs, template: template,
        grid: (b * hkv * simdgroups * metalSimdWidth, splits, 1),
        threadGroup: (simdgroups * metalSimdWidth, 1, 1),
        outputShapes: [[b * hq * splits, d], [b * hq * splits, decodeSplitStatistics]],
        outputDTypes: [.float32, .float32])
    return kernels.reduce(
        [partial[0], partial[1], sinks, gate],
        template: [("T", q.dtype), ("D", d), ("HQ", hq), ("SPLITS", splits)],
        grid: (b * hq * d, 1, 1), threadGroup: (d, 1, 1), outputShapes: [[b, hq * d]],
        outputDTypes: [q.dtype]
    )[0]
}

// MARK: - Depth mix

/// One row per threadgroup: the residual `base + conv(x)`, its RMS norm, the attention of
/// `Q` queries over the blocks and the normalized residual, then the RMS norm of each
/// readout. Each thread reads back only the values it wrote.
private let depthMixSource = """
        constexpr int N = K + 1;
        constexpr int NR = TG / 32;
        const uint row = threadgroup_position_in_grid.x;
        const uint rows = threadgroups_per_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const float scale = params[0];
        const float eps = params[1];
        const float divisor = params[2];
        const size_t base_row = size_t(row) * D;

        float acc[N * Q];
        for (int i = 0; i < N * Q; i++) {
            acc[i] = 0.0f;
        }
        float ss = 0.0f;
        for (int d = tid; d < D; d += TG) {
            float r = 0.0f;
            if (HAS_BASE) {
                r = float(base[base_row + d]);
            }
            if (HAS_CONV) {
                const size_t sb = size_t(row) * 3 * D + d;
                const float s0 = float(state[sb]);
                const float s1 = float(state[sb + D]);
                const float s2 = float(state[sb + 2 * D]);
                const float xv = float(x[base_row + d]);
                auto w = conv_weight + size_t(d) * 4;
                const float a = s0 * float(w[0]) + s1 * float(w[1]) + s2 * float(w[2])
                    + xv * float(w[3]);
                r += float(T((float(T(a)) + xv) / divisor));
                state_out[sb] = state[sb + D];
                state_out[sb + D] = state[sb + 2 * D];
                state_out[sb + 2 * D] = x[base_row + d];
            }
            residual_out[base_row + d] = r;
            ss += r * r;
            for (int j = 0; j < Q; j++) {
                const float qv = queries[j * D + d];
                for (int i = 0; i < K; i++) {
                    acc[i * Q + j] += blocks[(size_t(i) * rows + row) * D + d] * qv;
                }
                acc[K * Q + j] += r * qv;
            }
        }

        threadgroup float red[N * Q + 1][NR];
        for (int i = 0; i < N * Q; i++) {
            const float v = simd_sum(acc[i]);
            if (lane == 0) {
                red[i][sg] = v;
            }
        }
        const float ssv = simd_sum(ss);
        if (lane == 0) {
            red[N * Q][sg] = ssv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // One thread per sum, so no thread reads every partial.
        threadgroup float totals[N * Q + 1];
        if (tid <= N * Q) {
            float t = 0.0f;
            for (int s = 0; s < NR; s++) {
                t += red[tid][s];
            }
            totals[tid] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv = metal::precise::rsqrt(totals[N * Q] / D + eps);
        float w[N * Q];
        for (int i = 0; i < N * Q; i++) {
            w[i] = totals[i] * scale * (i >= K * Q ? inv : 1.0f);
        }
        for (int j = 0; j < Q; j++) {
            float m = -INFINITY;
            for (int i = 0; i < N; i++) {
                m = max(m, w[i * Q + j]);
            }
            float z = 0.0f;
            for (int i = 0; i < N; i++) {
                w[i * Q + j] = metal::exp(w[i * Q + j] - m);
                z += w[i * Q + j];
            }
            for (int i = 0; i < N; i++) {
                w[i * Q + j] /= z;
            }
        }

        threadgroup float outs[NORM_OUT ? Q * D : 1];
        float sq[Q];
        for (int j = 0; j < Q; j++) {
            sq[j] = 0.0f;
        }
        for (int d = tid; d < D; d += TG) {
            const float p = residual_out[base_row + d] * inv;
            normed_out[base_row + d] = p;
            for (int j = 0; j < Q; j++) {
                float o = w[K * Q + j] * p;
                for (int i = 0; i < K; i++) {
                    o += w[i * Q + j] * blocks[(size_t(i) * rows + row) * D + d];
                }
                if (NORM_OUT) {
                    outs[j * D + d] = o;
                    sq[j] += o * o;
                } else {
                    readout[(size_t(row) * Q + j) * D + d] = TO(o);
                }
            }
        }
        if (!NORM_OUT) {
            return;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < Q; j++) {
            const float v = simd_sum(sq[j]);
            if (lane == 0) {
                red[j][sg] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < Q) {
            float t = 0.0f;
            for (int s = 0; s < NR; s++) {
                t += red[tid][s];
            }
            totals[tid] = metal::precise::rsqrt(t / D + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float invs[Q];
        for (int j = 0; j < Q; j++) {
            invs[j] = totals[j];
        }
        for (int d = tid; d < D; d += TG) {
            for (int j = 0; j < Q; j++) {
                const float g = float(norm_weight[(NW == 1 ? 0 : j) * D + d]);
                const T y = T(g * (outs[j * D + d] * invs[j]));
                readout[(size_t(row) * Q + j) * D + d] = TO(y);
                if (F32_COPY) {
                    readout_f32[(size_t(row) * Q + j) * D + d] = float(y);
                }
            }
        }
    """

struct Inkling2DepthMix {
    /// float32 `[B, D]`, `base + conv(x)`.
    var residual: MLXArray
    /// float32 `[B, D]`, the residual over its RMS.
    var normed: MLXArray
    /// `[B, Q, D]`: bfloat16 and normalized with `normWeight`, otherwise the float32 readout.
    var readout: MLXArray
    /// float32 `[B, Q, D]`, the normalized readout read back, when requested.
    var readoutF32: MLXArray?
    /// The next convolution state.
    var state: MLXArray?
}

/// The attention of `queries` over the blocks and the normalized residual, for one token per
/// row.
///
/// - Parameters:
///   - blocks: float32 `[K, B, D]`.
///   - base: `[B, D]` added to the residual.
///   - convolution: bfloat16 input `[B, D]`, state `[B, 3, D]` and weight `[D, 4, 1]` of a
///     short convolution added to the residual.
///   - queries: float32 `[Q, D]`.
///   - normWeight: bfloat16 `[1 or Q, D]`, or `nil` for the float32 readout.
func inkling2DepthMix(
    blocks: MLXArray, base: MLXArray?,
    convolution: (x: MLXArray, state: MLXArray, weight: MLXArray)?,
    queries: MLXArray, normWeight: MLXArray?, f32Copy: Bool = false, eps: Float
) -> Inkling2DepthMix {
    let d = queries.dim(-1)
    let q = queries.dim(0)
    let rows = blocks.dim(1)
    let threads = maximumThreadgroupThreads
    let dummy = Inkling2KernelConstants.zeros(.bfloat16)
    let norm = normWeight != nil
    let out = Inkling2DecodeKernels.shared.depthMix(
        [
            blocks, base ?? dummy, convolution?.x ?? dummy, convolution?.state ?? dummy,
            convolution?.weight ?? dummy, queries, normWeight ?? dummy,
            Inkling2KernelConstants.floats([
                1 / Float(d).squareRoot(), eps, staticConvolutionDivisor,
            ]),
        ],
        template: [
            ("T", DType.bfloat16), ("TO", norm ? DType.bfloat16 : DType.float32),
            ("K", blocks.dim(0)), ("D", d), ("Q", q), ("TG", threads),
            ("NW", normWeight?.dim(0) ?? 1), ("HAS_BASE", base != nil),
            ("HAS_CONV", convolution != nil), ("NORM_OUT", norm), ("F32_COPY", f32Copy),
        ],
        grid: (rows * threads, 1, 1), threadGroup: (threads, 1, 1),
        outputShapes: [
            [rows, d], [rows, d], [rows, q, d], f32Copy ? [rows, q, d] : [1],
            convolution != nil ? [rows, convolutionStateRows, d] : [1],
        ],
        outputDTypes: [.float32, .float32, norm ? .bfloat16 : .float32, .float32, .bfloat16])
    func output(_ part: DepthMixOutput) -> MLXArray { out[part.rawValue] }
    return Inkling2DepthMix(
        residual: output(.residual), normed: output(.normed), readout: output(.readout),
        readoutF32: f32Copy ? output(.readoutF32) : nil,
        state: convolution != nil ? output(.state) : nil)
}

// MARK: - Attention prologue

/// One simdgroup per head of the queries, the relative states, the keys and the values.
/// Keys and values first go through their short convolution, static or with dynamic taps.
private let attentionPrologueSource = """
        constexpr int E = DH / 32;
        constexpr int KV = HKV * DH;
        const int unit = threadgroup_position_in_grid.x;
        const int row = threadgroup_position_in_grid.y;
        const uint lane = thread_position_in_threadgroup.x;
        const float tau = FULL ? tau_in[TAU_ROWS ? row : 0] : 1.0f;
        const float qk_threshold = params[0];
        const float rel_threshold = params[1];
        const float divisor = params[2];

        if (unit < HQ) {
            const int h = unit;
            float xv[E];
            float ss = 0.0f;
            for (int e = 0; e < E; e++) {
                const int c = h * DH + lane * E + e;
                xv[e] = float(q[row * q_strides[0] + c]) * float(q_scale[c]);
                ss += xv[e] * xv[e];
            }
            const float f = min(qk_threshold / (sqrt(simd_sum(ss)) + 1e-6f), 1.0f);
            for (int e = 0; e < E; e++) {
                T y = T(xv[e] * f);
                if (FULL) {
                    y = T(float(y) * tau);
                }
                q_out[(size_t(row) * HQ + h) * DH + lane * E + e] = y;
            }
            return;
        }
        if (unit < 2 * HQ) {
            const int h = unit - HQ;
            float xv = 0.0f;
            if (lane < DR) {
                const int c = h * DR + lane;
                xv = float(r[row * r_strides[0] + c]) * float(r_scale[c]);
            }
            const float f = min(rel_threshold / (sqrt(simd_sum(xv * xv)) + 1e-6f), 1.0f);
            if (lane < DR) {
                T y = T(xv * f);
                if (FULL) {
                    y = T(float(y) * tau);
                }
                r_out[(size_t(row) * HQ + h) * DR + lane] = y;
            }
            return;
        }

        const bool is_key = unit < 2 * HQ + HKV;
        const int h = unit - 2 * HQ - (is_key ? 0 : HKV);
        const device T* src = is_key ? k : v;
        const size_t src_row = row * (is_key ? k_strides[0] : v_strides[0]);
        const device T* state = is_key ? k_state : v_state;
        device T* state_next = is_key ? k_state_out : v_state_out;
        float yv[E];
        float ss = 0.0f;
        for (int e = 0; e < E; e++) {
            const int c = h * DH + lane * E + e;
            const size_t sb = size_t(row) * 3 * KV + c;
            const float s0 = float(state[sb]);
            const float s1 = float(state[sb + KV]);
            const float s2 = float(state[sb + 2 * KV]);
            const float xv = float(src[src_row + c]);
            float y;
            if (FULL) {
                auto sw = is_key ? k_weight : v_weight;
                auto taps = is_key ? k_taps : v_taps;
                const size_t tap_row = row * (is_key ? k_taps_strides[0] : v_taps_strides[0])
                    + h * 4;
                float a = xv * (float(sw[c]) + float(taps[tap_row]));
                a += s2 * (float(sw[KV + c]) + float(taps[tap_row + 1]));
                a += s1 * (float(sw[2 * KV + c]) + float(taps[tap_row + 2]));
                a += s0 * (float(sw[3 * KV + c]) + float(taps[tap_row + 3]));
                y = float(T((a + xv) / divisor));
            } else {
                auto w = (is_key ? k_weight : v_weight) + size_t(c) * 4;
                const float a = s0 * float(w[0]) + s1 * float(w[1]) + s2 * float(w[2])
                    + xv * float(w[3]);
                y = float(T((float(T(a)) + xv) / divisor));
            }
            state_next[sb] = state[sb + KV];
            state_next[sb + KV] = state[sb + 2 * KV];
            state_next[sb + 2 * KV] = src[src_row + c];
            yv[e] = y;
            ss += y * y;
        }
        const float total = simd_sum(ss);
        device T* out = is_key ? k_out : v_out;
        const float f = is_key
            ? min(qk_threshold / (sqrt(total) + 1e-6f), 1.0f)
            : metal::precise::rsqrt(total / DH + 1e-6f);
        for (int e = 0; e < E; e++) {
            out[(size_t(row) * HKV + h) * DH + lane * E + e] = T(yv[e] * f);
        }
    """

/// The index of each output of ``inkling2AttentionPrologue``; ``inkling2PrefillPrologue``
/// returns the first four in the same order.
enum Inkling2PrologueOutput {
    /// The queries.
    static let queries = 0
    /// The relative states.
    static let relative = 1
    /// The keys.
    static let keys = 2
    /// The values.
    static let values = 3
    /// The next key convolution state.
    static let nextKeyState = 4
    /// The next value convolution state.
    static let nextValueState = 5
}

/// The decode inputs of the attention from its projections.
///
/// - Parameters:
///   - projections: `q`, `r`, `k` and `v` as `[B, 1, n]` with a contiguous last axis.
///   - taps: the dynamic convolution taps `[B, 1, Hkv * 4]` of full layers.
///   - weights: the key and value convolution weights, `[C, 4, 1]` or, with taps, `[4, C]`.
///   - tau: float32 `[1]`, the log-length scaling of full layers.
/// - Returns: queries `[B, Hq, DH]`, relative states `[B, Hq, DR]`, keys and values
///   `[B, Hkv, 1, DH]` and the next key and value convolution states.
func inkling2AttentionPrologue(
    q: MLXArray, r: MLXArray, k: MLXArray, v: MLXArray,
    taps: (k: MLXArray, v: MLXArray)?, weights: (k: MLXArray, v: MLXArray),
    states: (k: MLXArray, v: MLXArray), qScale: MLXArray, rScale: MLXArray,
    tau: MLXArray?, heads: Int, kvHeads: Int, headDim: Int, relativeDim: Int,
    qkThreshold: Float, relativeThreshold: Float
) -> [MLXArray] {
    let rows = q.dim(0)
    let kv = kvHeads * headDim
    let full = taps != nil
    let dummy = Inkling2KernelConstants.zeros(q.dtype)
    let divisor = full ? dynamicConvolutionDivisor : staticConvolutionDivisor
    let outputShapes = [
        [rows, heads, headDim], [rows, heads, relativeDim], [rows, kvHeads, 1, headDim],
        [rows, kvHeads, 1, headDim], [rows, convolutionStateRows, kv],
        [rows, convolutionStateRows, kv],
    ]
    return Inkling2DecodeKernels.shared.attentionPrologue(
        [
            q, r, k, v, taps?.k ?? dummy, taps?.v ?? dummy, weights.k, weights.v, states.k,
            states.v, qScale, rScale, tau ?? Inkling2KernelConstants.floats([1]),
            Inkling2KernelConstants.floats([qkThreshold, relativeThreshold, divisor]),
        ],
        template: [
            ("T", q.dtype), ("DH", headDim), ("HQ", heads), ("HKV", kvHeads),
            ("DR", relativeDim), ("FULL", full), ("TAU_ROWS", (tau?.size ?? 1) > 1),
        ],
        grid: (prologueSimdgroupsPerHead * (heads + kvHeads) * metalSimdWidth, rows, 1),
        threadGroup: (metalSimdWidth, 1, 1), outputShapes: outputShapes,
        outputDTypes: Array(repeating: q.dtype, count: outputShapes.count))
}

// MARK: - Message controllers

/// The rank-`R` projection `h` of the RMS-normalized `[input, message]` pair of each stream.
/// Each threadgroup normalizes one pair and computes `TG / 32` of its outputs.
private let messageDownSource = """
        constexpr int NR = TG / 32;
        const uint unit = threadgroup_position_in_grid.x;
        const uint chunk = threadgroup_position_in_grid.y;
        const uint rows = threadgroups_per_grid.x / S;
        const uint s = unit / rows;
        const uint row = unit % rows;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const device float* in = input + (size_t(SHARED ? 0 : s) * rows + row) * D;
        const device float* msg = messages + (size_t(row) * MSTRIDE + first + s) * D;

        float a = 0.0f;
        float b = 0.0f;
        for (int d = tid; d < D; d += TG) {
            a += in[d] * in[d];
            b += msg[d] * msg[d];
        }
        threadgroup float red[2][NR];
        a = simd_sum(a);
        b = simd_sum(b);
        if (lane == 0) {
            red[0][sg] = a;
            red[1][sg] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a = 0.0f;
        b = 0.0f;
        for (int i = 0; i < NR; i++) {
            a += red[0][i];
            b += red[1][i];
        }
        const float ia = metal::precise::rsqrt(a / D + 1e-6f);
        const float ib = metal::precise::rsqrt(b / D + 1e-6f);
        threadgroup T pair[2 * D];
        for (int d = tid; d < D; d += TG) {
            pair[d] = T(in[d] * ia);
            pair[D + d] = T(msg[d] * ib);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int o = chunk * NR + sg;
        if (o >= R) {
            return;
        }
        const device T* w = down + (size_t(s) * R + o) * 2 * D;
        float acc = 0.0f;
        for (int k = lane * 4; k < 2 * D; k += 128) {
            for (int e = 0; e < 4; e++) {
                acc += float(pair[k + e]) * float(w[k + e]);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            h[(size_t(s) * rows + row) * R + o] = float(T(acc));
        }
    """

/// `(1 - tanh(forget(h))) * input + tanh(gain(h)) * message` for `TG` channels of one stream,
/// and the sum of their squares.
private let messageBlendSource = """
        const uint unit = threadgroup_position_in_grid.x;
        const uint chunk = threadgroup_position_in_grid.y;
        const uint chunks = threadgroups_per_grid.y;
        const uint rows = threadgroups_per_grid.x / S;
        const uint s = unit / rows;
        const uint row = unit % rows;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const size_t unit_row = size_t(s) * rows + row;
        const device float* in = input + (size_t(SHARED ? 0 : s) * rows + row) * D;
        const device float* msg = messages + (size_t(row) * MSTRIDE + first + s) * D;

        threadgroup float hv[R];
        for (int r = tid; r < R; r += TG) {
            hv[r] = h[unit_row * R + r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int d = chunk * TG + tid;
        float o = 0.0f;
        if (d < D) {
            const device T* wf = forget + size_t(s) * R * D + d;
            const device T* wg = gain + size_t(s) * R * D + d;
            float f = 0.0f;
            float g = 0.0f;
            for (int r = 0; r < R; r++) {
                f += hv[r] * float(wf[r * D]);
                g += hv[r] * float(wg[r * D]);
            }
            o = (1.0f - metal::precise::tanh(f)) * in[d] + metal::precise::tanh(g) * msg[d];
            blend[unit_row * D + d] = o;
        }
        threadgroup float red[TG / 32];
        const float ss = simd_sum(o * o);
        if (lane == 0) {
            red[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float t = 0.0f;
            for (int i = 0; i < TG / 32; i++) {
                t += red[i];
            }
            sums[unit_row * chunks + chunk] = t;
        }
    """

/// The RMS norm of each blended stream with the weight of the stream.
private let messageNormSource = """
        const uint unit = threadgroup_position_in_grid.x;
        const uint rows = threadgroups_per_grid.x / S;
        const uint s = unit / rows;
        const uint tid = thread_position_in_threadgroup.x;
        float t = 0.0f;
        for (int c = 0; c < C; c++) {
            t += sums[size_t(unit) * C + c];
        }
        const float inv = metal::precise::rsqrt(t / D + eps[0]);
        for (int d = tid; d < D; d += TG) {
            const size_t i = size_t(unit) * D + d;
            const T y = T(float(norm_weight[(NW == 1 ? 0 : s) * D + d]) * (blend[i] * inv));
            out[i] = y;
            if (F32_COPY) {
                out_f32[i] = float(y);
            }
        }
    """

/// The message controllers of one sublayer side, as normalized sublayer inputs.
///
/// - Parameters:
///   - inputs: float32 `[S or 1, B, D]`; one input is shared by every stream.
///   - messages: float32 `[B, M, D]`, the messages of all loop layers.
///   - first: the message of stream 0.
///   - down: bfloat16 `[S, R, 2D]`.
///   - forget: bfloat16 `[S, R, D]`.
///   - gain: bfloat16 `[S, R, D]`.
///   - normWeight: bfloat16 `[S or 1, D]`.
/// - Returns: bfloat16 `[S, B, D]` and its float32 copy when requested.
func inkling2MessageControllers(
    inputs: MLXArray, messages: MLXArray, first: Int, down: MLXArray, forget: MLXArray,
    gain: MLXArray, normWeight: MLXArray, eps: Float, f32Copy: Bool
) -> (MLXArray, MLXArray?) {
    let (streams, rank) = (down.dim(0), down.dim(1))
    let (rows, _, d) = messages.shape3
    // Small threadgroups spread the weight reads over every GPU core.
    let threads = standardThreadgroupThreads
    let chunks = (d + threads - 1) / threads
    let template: [(String, any KernelTemplateArg)] = [
        ("T", down.dtype), ("D", d), ("S", streams), ("R", rank), ("TG", threads),
        ("SHARED", inputs.dim(0) == 1 && streams > 1), ("MSTRIDE", messages.dim(1)),
    ]
    let kernels = Inkling2DecodeKernels.shared
    let firstArray = Inkling2KernelConstants.int(Int32(first))
    let h = kernels.messageDown(
        [inputs, messages, firstArray, down], template: template,
        grid: (
            streams * rows * threads,
            (rank + threads / metalSimdWidth - 1) / (threads / metalSimdWidth), 1
        ),
        threadGroup: (threads, 1, 1),
        outputShapes: [[streams, rows, rank]], outputDTypes: [.float32])[0]
    let blend = kernels.messageBlend(
        [inputs, messages, firstArray, h, forget, gain], template: template,
        grid: (streams * rows * threads, chunks, 1), threadGroup: (threads, 1, 1),
        outputShapes: [[streams, rows, d], [streams, rows, chunks]],
        outputDTypes: [.float32, .float32])
    let out = kernels.messageNorm(
        [blend[0], blend[1], normWeight, Inkling2KernelConstants.floats([eps])],
        template: [
            ("T", down.dtype), ("D", d), ("S", streams), ("C", chunks), ("TG", threads),
            ("NW", normWeight.dim(0)), ("F32_COPY", f32Copy),
        ],
        grid: (streams * rows * threads, 1, 1), threadGroup: (threads, 1, 1),
        outputShapes: [[streams, rows, d], f32Copy ? [streams, rows, d] : [1]],
        outputDTypes: [down.dtype, .float32])
    return (out[0], f32Copy ? out[1] : nil)
}

// MARK: - Expert epilogue

/// The divisor `sqrt(K + 1)` of the 4-tap static convolution after the experts.
private let expertConvolutionDivisor = staticConvolutionDivisor

/// The short convolution of the expert sum `m` of `row` at channel `d`, and the residual add.
private let expertEpilogueTail = """
        const T mb = T(m);
        const size_t sb = size_t(row) * 3 * D + d;
        const float s0 = float(state[sb]);
        const float s1 = float(state[sb + D]);
        const float s2 = float(state[sb + 2 * D]);
        const device T* cw = conv_weight + size_t(d) * 4;
        const float a = s0 * float(cw[0]) + s1 * float(cw[1]) + s2 * float(cw[2])
            + float(mb) * float(cw[3]);
        const float y = float(T((float(T(a)) + float(mb)) / divisor[0]));
        const size_t i = size_t(row) * D + d;
        hidden[i] = T(residual[i] + y);
        state_out[sb] = state[sb + D];
        state_out[sb + D] = state[sb + 2 * D];
        state_out[sb + 2 * D] = mb;
    """

/// The short convolution and the residual add of expert sums already computed, one per row.
private let expertConvolutionSource =
    """
        const uint row = thread_position_in_grid.x / D;
        const uint d = thread_position_in_grid.x % D;
        const float m = float(sums[size_t(row) * D + d]);
    """ + expertEpilogueTail

/// The weighted sum of the experts, its short convolution and the residual add.
private let expertEpilogueSource =
    """
        const uint row = thread_position_in_grid.x / D;
        const uint d = thread_position_in_grid.x % D;
        float m = 0.0f;
        for (int j = 0; j < KE; j++) {
            m += float(outputs[(size_t(row) * KE + j) * D + d]) * weights[row * KE + j];
        }
    """ + expertEpilogueTail

/// The layer output `residual + conv(sum(weights * outputs))` and the next convolution state.
///
/// - Parameters:
///   - outputs: bfloat16 `[B, K, D]`, the outputs of the routed experts.
///   - weights: float32 `[B, K]`.
///   - residual: float32 `[B, D]`.
func inkling2ExpertEpilogue(
    outputs: MLXArray, weights: MLXArray, residual: MLXArray, state: MLXArray,
    convolutionWeight: MLXArray
) -> (hidden: MLXArray, state: MLXArray) {
    let (rows, k, d) = outputs.shape3
    let out = Inkling2DecodeKernels.shared.expertEpilogue(
        [
            outputs, weights, residual, state, convolutionWeight,
            Inkling2KernelConstants.floats([expertConvolutionDivisor]),
        ],
        template: [("T", outputs.dtype), ("D", d), ("KE", k)],
        grid: (rows * d, 1, 1), threadGroup: (standardThreadgroupThreads, 1, 1),
        outputShapes: [[rows, d], [rows, convolutionStateRows, d]],
        outputDTypes: [outputs.dtype, outputs.dtype])
    return (out[0], out[1])
}

/// The layer output `residual + conv(sums)` of expert sums already computed, and the next
/// convolution state, with the arithmetic of ``inkling2ExpertEpilogue(outputs:weights:residual:state:convolutionWeight:)``.
///
/// A verify pass of several tokens of one sequence computes the expert sums of every token
/// first, then convolves each with the state the tokens before it leave.
///
/// - Parameters:
///   - sums: `[B, D]`, the weighted expert sums, rounded to the activation dtype.
///   - residual: float32 `[B, D]`.
///   - state: `[B, 3, D]`, the convolution state before each row.
///   - convolutionWeight: `[D, 4]`.
/// - Returns: the hidden states `[B, D]` and the next state of each row `[B, 3, D]`.
func inkling2ExpertConvolution(
    sums: MLXArray, residual: MLXArray, state: MLXArray, convolutionWeight: MLXArray
) -> (hidden: MLXArray, state: MLXArray) {
    let (rows, d) = (sums.dim(0), sums.dim(1))
    let out = Inkling2DecodeKernels.shared.expertConvolution(
        [
            sums, residual, state, convolutionWeight,
            Inkling2KernelConstants.floats([expertConvolutionDivisor]),
        ],
        template: [("T", sums.dtype), ("D", d)],
        grid: (rows * d, 1, 1), threadGroup: (standardThreadgroupThreads, 1, 1),
        outputShapes: [[rows, d], [rows, convolutionStateRows, d]],
        outputDTypes: [sums.dtype, sums.dtype])
    return (out[0], out[1])
}

// MARK: - Routed experts

/// The softcapped SwiGLU of one expert channel, for every kernel that computes an expert.
let inkling2SwiGLUHeader = """
    inline float inkling2_softcapped_swiglu(float gate, float up, float gate_cap, float up_cap) {
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate)));
        const float sig = gate < 0 ? y : 1.0f - y;
        const float gc = metal::precise::tanh(gate / gate_cap) * gate_cap;
        const float uc = metal::precise::tanh(up / up_cap) * up_cap;
        return gc * sig * uc;
    }

    """

/// Dot products of quantized rows with a vector, 16 weights per lane and step. The fp modes
/// decode e2m1 and e4m3 through `half`, as MLX does.
private let expertHeader = """
    template <int GS, bool AFFINE, typename S>
    inline float inkling2_group_scale(S s) {
        if (AFFINE) {
            return float(s);
        }
        const uint8_t b = uint8_t(s);
        if (GS == 16) {
            const ushort v = b & 127;
            const ushort u = (v << 7) | (((v + 1) >> 7) << 14) | (ushort(b & 128) << 8);
            return float(as_type<half>(u)) * 256.0f;
        }
        return as_type<float>(b == 0 ? 0x400000u : (uint(b) << 23));
    }

    // The dot product of 16 weights with x, before the group scale.
    template <int BITS, bool AFFINE>
    inline float inkling2_unit_dot(const device uint8_t* w, thread const float* x) {
        float s = 0.0f;
        if (BITS == 4) {
            const uint2 q = *(const device uint2*)w;
            for (int i = 0; i < 8; i++) {
                const uint n = (i < 4 ? q.x : q.y) >> ((i % 4) * 8);
                if (AFFINE) {
                    s += x[2 * i] * float(n & 15) + x[2 * i + 1] * float((n >> 4) & 15);
                } else {
                    const half lo = as_type<half>(ushort(((n & 8) << 12) | ((n & 7) << 9)));
                    const half hi = as_type<half>(ushort(((n & 128) << 8) | ((n & 112) << 5)));
                    s += x[2 * i] * float(lo) + x[2 * i + 1] * float(hi);
                }
            }
            return AFFINE ? s : s * 16384.0f;
        }
        const uint4 q = *(const device uint4*)w;
        for (int i = 0; i < 16; i++) {
            const uint b = (q[i / 4] >> ((i % 4) * 8)) & 255;
            if (AFFINE) {
                s += x[i] * float(b);
            } else {
                const ushort v = b & 127;
                const ushort u = (v << 7) | (((v + 1) >> 7) << 14) | (ushort(b & 128) << 8);
                s += x[i] * float(as_type<half>(u));
            }
        }
        return AFFINE ? s : s * 256.0f;
    }

    // Each lane's share of the dot products of R consecutive rows with x.
    template <int BITS, int GS, bool AFFINE, int K, int R, typename T, typename S, typename B>
    inline void inkling2_rows_dot(
        const device uint8_t* w, const device S* scales, B biases, const device T* x, uint lane,
        thread float* acc) {
        for (int u = lane; u < K / 16; u += 32) {
            float xv[16];
            float xs = 0.0f;
            for (int i = 0; i < 16; i++) {
                xv[i] = float(x[u * 16 + i]);
                xs += xv[i];
            }
            const int g = u * 16 / GS;
            for (int r = 0; r < R; r++) {
                const float dot = inkling2_unit_dot<BITS, AFFINE>(w + (r * K + u * 16) * BITS / 8, xv);
                acc[r] += inkling2_group_scale<GS, AFFINE>(scales[r * (K / GS) + g]) * dot;
                if (AFFINE) {
                    acc[r] += float(biases[r * (K / GS) + g]) * xs;
                }
            }
        }
    }
    """

/// One simdgroup per channel of one routed expert: its gate and up rows, then the softcapped
/// SwiGLU. Each expert output rounds to `T` before the activation.
private let expertGateUpSource = """
        const uint lane = thread_index_in_simdgroup;
        const int bj = threadgroup_position_in_grid.y;
        const int c = threadgroup_position_in_grid.x * NSG + simdgroup_index_in_threadgroup;
        const uint e = indices[bj];
        const size_t row = size_t(e) * 2 * I + 2 * c;
        float acc[2] = {0.0f, 0.0f};
        inkling2_rows_dot<BITS, GS, AFFINE, DIN, 2>(
            (const device uint8_t*)w + row * (DIN * BITS / 8), scales + row * (DIN / GS),
            biases + (AFFINE ? row * (DIN / GS) : 0), x + size_t(bj / KE) * DIN, lane, acc);
        const float g = simd_sum(acc[0]);
        const float u = simd_sum(acc[1]);
        if (lane == 0) {
            const float s = HAS_GS ? global_scale[e] / (448.0f * 6.0f) : 1.0f;
            const float gate = float(T(g * s));
            const float up = float(T(u * s));
            act[size_t(bj) * I + c] = T(inkling2_softcapped_swiglu(gate, up, caps[0], caps[1]));
        }
    """

/// ``expertGateUpSource`` that routes its own row first: the first simdgroup of each
/// threadgroup runs the routing of ``expertRoutingHeader`` on the row's router logits, and the
/// first threadgroup of each expert slot writes the slot's expert and weight for the down
/// projection. One dispatch fewer per layer visit, with the bits of the two kernels.
private let expertRoutedGateUpSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const int bj = threadgroup_position_in_grid.y;
        const int token = bj / KE;
        const int slot = bj % KE;
        threadgroup uint chosen;
        if (sg == 0) {
            float wk[KE];
            uint winners[KE];
            const float total =
                inkling2_route<E, KE>(logits + size_t(token) * E, bias, lane, wk, winners);
            if (lane == 0) {
                chosen = winners[slot];
                if (threadgroup_position_in_grid.x == 0) {
                    inds[bj] = winners[slot];
                    weights[bj] = wk[slot] / (total + eps) * scale;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int c = threadgroup_position_in_grid.x * NSG + sg;
        const uint e = chosen;
        const size_t row = size_t(e) * 2 * I + 2 * c;
        float acc[2] = {0.0f, 0.0f};
        inkling2_rows_dot<BITS, GS, AFFINE, DIN, 2>(
            (const device uint8_t*)w + row * (DIN * BITS / 8), scales + row * (DIN / GS),
            biases + (AFFINE ? row * (DIN / GS) : 0), x + size_t(token) * DIN, lane, acc);
        const float g = simd_sum(acc[0]);
        const float u = simd_sum(acc[1]);
        if (lane == 0) {
            const float s = HAS_GS ? global_scale[e] / (448.0f * 6.0f) : 1.0f;
            const float gate = float(T(g * s));
            const float up = float(T(u * s));
            act[size_t(bj) * I + c] = T(inkling2_softcapped_swiglu(gate, up, caps[0], caps[1]));
        }
    """

/// One simdgroup per routed expert over `ROWS` output channels, then the weighted sum of the
/// experts, its short convolution and the residual add.
private let expertDownSource =
    """
        const uint lane = thread_index_in_simdgroup;
        const uint j = simdgroup_index_in_threadgroup;
        const int row = threadgroup_position_in_grid.y;
        const int d0 = threadgroup_position_in_grid.x * ROWS;
        const uint e = indices[row * KE + j];
        const float s = HAS_GS ? global_scale[e] / (448.0f * 6.0f) : 1.0f;
        threadgroup float outputs[KE * ROWS];
        for (int r = 0; r < ROWS; r++) {
            const size_t n = size_t(e) * D + d0 + r;
            float acc[1] = {0.0f};
            inkling2_rows_dot<BITS, GS, AFFINE, K, 1>(
                (const device uint8_t*)w + n * (K * BITS / 8), scales + n * (K / GS),
                biases + (AFFINE ? n * (K / GS) : 0), act + size_t(row * KE + j) * K, lane, acc);
            const float o = simd_sum(acc[0]);
            if (lane == 0) {
                outputs[j * ROWS + r] = float(T(o * s));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint t = thread_position_in_threadgroup.x;
        if (t >= ROWS) {
            return;
        }
        const int d = d0 + t;
        float m = 0.0f;
        for (int k = 0; k < KE; k++) {
            m += outputs[k * ROWS + t] * weights[row * KE + k];
        }
    """ + expertEpilogueTail

/// A quantized projection of all experts, `[E, N, K * bits / 32]`.
struct Inkling2ExpertTensors {
    let weight: MLXArray
    let scales: MLXArray
    let biases: MLXArray?
    let globalScale: MLXArray?
    let format: Inkling2ExpertFormat

    /// Whether the fused expert kernels read this format with `inputDims` per row.
    func supportsFusedDecode(inputDims: Int) -> Bool {
        let modes: [QuantizationMode] = [.affine, .nvfp4, .mxfp4, .mxfp8]
        return modes.contains(format.mode) && fusedExpertBits.contains(format.bits)
            && format.groupSize.isMultiple(of: fusedExpertWidthMultiple)
            && inputDims.isMultiple(of: fusedExpertWidthMultiple)
            && (format.mode == .affine) == (biases != nil)
    }

    fileprivate func inputs() -> [MLXArray] {
        [
            weight, scales, biases ?? Inkling2KernelConstants.floats([0]),
            globalScale ?? Inkling2KernelConstants.floats([1]),
        ]
    }

    fileprivate func template(_ dtype: DType) -> [(String, any KernelTemplateArg)] {
        [
            ("T", dtype), ("BITS", format.bits), ("GS", format.groupSize),
            ("AFFINE", format.mode == .affine), ("HAS_GS", globalScale != nil),
        ]
    }
}

/// The softcapped SwiGLU of the gate and up rows of each routed expert, which alternate.
///
/// - Parameters:
///   - x: `[B, D]`.
///   - indices: uint32 `[B, K]`.
///   - softcaps: float32 `[2]`, the gate and up softcaps.
/// - Returns: `[B, K, I]`.
func inkling2ExpertGateUp(
    _ x: MLXArray, experts: Inkling2ExpertTensors, indices: MLXArray, softcaps: MLXArray
) -> MLXArray {
    let (rows, k) = (indices.dim(0), indices.dim(1))
    let (din, channels) = (x.dim(-1), experts.weight.dim(1) / gateUpRowsPerChannel)
    let simdgroups = 4
    return Inkling2DecodeKernels.shared.expertGateUp(
        [x] + experts.inputs() + [indices, softcaps],
        template: experts.template(x.dtype) + [
            ("DIN", din), ("I", channels), ("KE", k), ("NSG", simdgroups),
        ],
        grid: (channels * metalSimdWidth, rows * k, 1),
        threadGroup: (simdgroups * metalSimdWidth, 1, 1),
        outputShapes: [[rows, k, channels]], outputDTypes: [x.dtype])[0]
}

/// ``inkling2ExpertGateUp(_:experts:indices:softcaps:)`` that routes each row from its router
/// logits, with the arithmetic of ``inkling2ExpertRouting(logits:bias:topK:scoreEps:routeScale:)``.
///
/// - Parameters:
///   - logits: float32 `[B, E]`, the router logits.
///   - bias: float32 `[E]`, the score correction.
/// - Returns: the activations `[B, K, I]`, the uint32 experts `[B, K]` and their float32
///   weights `[B, K]`.
func inkling2RoutedExpertGateUp(
    _ x: MLXArray, experts: Inkling2ExpertTensors, logits: MLXArray, bias: MLXArray, topK: Int,
    scoreEps: Float, routeScale: Float, softcaps: MLXArray
) -> (activations: MLXArray, indices: MLXArray, weights: MLXArray) {
    let rows = logits.dim(0)
    let (din, channels) = (x.dim(-1), experts.weight.dim(1) / gateUpRowsPerChannel)
    let simdgroups = 4
    let out = Inkling2DecodeKernels.shared.routedExpertGateUp(
        [x] + experts.inputs() + [
            logits, bias, MLXArray(scoreEps), MLXArray(routeScale), softcaps,
        ],
        template: experts.template(x.dtype) + [
            ("DIN", din), ("I", channels), ("KE", topK), ("NSG", simdgroups),
            ("E", logits.dim(-1)),
        ],
        grid: (channels * metalSimdWidth, rows * topK, 1),
        threadGroup: (simdgroups * metalSimdWidth, 1, 1),
        outputShapes: [[rows, topK, channels], [rows, topK], [rows, topK]],
        outputDTypes: [x.dtype, .uint32, .float32])
    return (out[0], out[1], out[2])
}

/// ``inkling2ExpertEpilogue(outputs:weights:residual:state:convolutionWeight:)`` of the down
/// projections of `activations`, without materializing the expert outputs.
///
/// - Parameters:
///   - activations: `[B, K, I]`.
///   - weights: float32 `[B, K]`.
///   - residual: float32 `[B, D]`.
func inkling2ExpertDown(
    _ activations: MLXArray, experts: Inkling2ExpertTensors, indices: MLXArray,
    weights: MLXArray, residual: MLXArray, state: MLXArray, convolutionWeight: MLXArray
) -> (hidden: MLXArray, state: MLXArray) {
    let (rows, k, inner) = activations.shape3
    let d = experts.weight.dim(1)
    let tile = 2
    let out = Inkling2DecodeKernels.shared.expertDown(
        [activations] + experts.inputs() + [
            indices, weights, residual, state, convolutionWeight,
            Inkling2KernelConstants.floats([expertConvolutionDivisor]),
        ],
        template: experts.template(activations.dtype) + [
            ("K", inner), ("D", d), ("KE", k), ("ROWS", tile),
        ],
        grid: (d / tile * k * metalSimdWidth, rows, 1), threadGroup: (k * metalSimdWidth, 1, 1),
        outputShapes: [[rows, d], [rows, convolutionStateRows, d]],
        outputDTypes: [activations.dtype, activations.dtype])
    return (out[0], out[1])
}

private final class Inkling2DecodeKernels: Sendable {
    static let shared = Inkling2DecodeKernels()

    let single: Inkling2RowKernels
    let split: Inkling2RowKernels
    let reduce: MLXFast.MLXFastKernel
    let attentionPrologue: MLXFast.MLXFastKernel
    let expertEpilogue: MLXFast.MLXFastKernel
    let expertConvolution: MLXFast.MLXFastKernel
    let expertGateUp: MLXFast.MLXFastKernel
    let routedExpertGateUp: MLXFast.MLXFastKernel
    let expertDown: MLXFast.MLXFastKernel
    let depthMix: MLXFast.MLXFastKernel
    let messageDown: MLXFast.MLXFastKernel
    let messageBlend: MLXFast.MLXFastKernel
    let messageNorm: MLXFast.MLXFastKernel

    private init() {
        let inputs = ["rel", "table", "sinks", "gate", "params", "scale"]
        single = Inkling2RowKernels(
            name: "inkling2_decode_attention", inputsAfterRows: inputs, header: keyDistanceHeader,
            source: relativeDecodeSource)
        split = Inkling2RowKernels(
            name: "inkling2_decode_attention_split", inputsAfterRows: inputs,
            outputNames: ["partial", "stats"], header: keyDistanceHeader,
            source: groupedDecodeSplitSource)
        reduce = MLXFast.metalKernel(
            name: "inkling2_decode_attention_reduce",
            inputNames: ["partial", "stats", "sinks", "gate"], outputNames: ["out"],
            source: relativeDecodeReduceSource, ensureRowContiguous: false)
        attentionPrologue = MLXFast.metalKernel(
            name: "inkling2_attention_prologue",
            inputNames: [
                "q", "r", "k", "v", "k_taps", "v_taps", "k_weight", "v_weight", "k_state",
                "v_state", "q_scale", "r_scale", "tau_in", "params",
            ],
            outputNames: ["q_out", "r_out", "k_out", "v_out", "k_state_out", "v_state_out"],
            source: attentionPrologueSource, ensureRowContiguous: false)
        expertEpilogue = MLXFast.metalKernel(
            name: "inkling2_expert_epilogue",
            inputNames: ["outputs", "weights", "residual", "state", "conv_weight", "divisor"],
            outputNames: ["hidden", "state_out"], source: expertEpilogueSource)
        expertConvolution = MLXFast.metalKernel(
            name: "inkling2_expert_convolution",
            inputNames: ["sums", "residual", "state", "conv_weight", "divisor"],
            outputNames: ["hidden", "state_out"], source: expertConvolutionSource)
        let experts = ["w", "scales", "biases", "global_scale", "indices"]
        expertGateUp = MLXFast.metalKernel(
            name: "inkling2_expert_gate_up", inputNames: ["x"] + experts + ["caps"],
            outputNames: ["act"], source: expertGateUpSource,
            header: inkling2SwiGLUHeader + expertHeader)
        routedExpertGateUp = MLXFast.metalKernel(
            name: "inkling2_routed_expert_gate_up",
            inputNames: [
                "x", "w", "scales", "biases", "global_scale", "logits", "bias", "eps",
                "scale", "caps",
            ],
            outputNames: ["act", "inds", "weights"], source: expertRoutedGateUpSource,
            header: inkling2SwiGLUHeader + expertHeader + expertRoutingHeader)
        expertDown = MLXFast.metalKernel(
            name: "inkling2_expert_down",
            inputNames: ["act"] + experts + [
                "weights", "residual", "state", "conv_weight", "divisor",
            ],
            outputNames: ["hidden", "state_out"], source: expertDownSource, header: expertHeader)
        depthMix = MLXFast.metalKernel(
            name: "inkling2_depth_mix",
            inputNames: [
                "blocks", "base", "x", "state", "conv_weight", "queries", "norm_weight", "params",
            ],
            outputNames: ["residual_out", "normed_out", "readout", "readout_f32", "state_out"],
            source: depthMixSource)
        messageDown = MLXFast.metalKernel(
            name: "inkling2_message_down", inputNames: ["input", "messages", "first", "down"],
            outputNames: ["h"], source: messageDownSource)
        messageBlend = MLXFast.metalKernel(
            name: "inkling2_message_blend",
            inputNames: ["input", "messages", "first", "h", "forget", "gain"],
            outputNames: ["blend", "sums"], source: messageBlendSource)
        messageNorm = MLXFast.metalKernel(
            name: "inkling2_message_norm", inputNames: ["blend", "sums", "norm_weight", "eps"],
            outputNames: ["out", "out_f32"], source: messageNormSource)
    }
}

// MARK: - Expert routing

/// The Metal function `inkling2_route<E, K>(logits, bias, lane, scores, experts)`: one simdgroup
/// picks the `K` of `E` experts with the highest bias-corrected sigmoid scores, the best first
/// and the lowest index on a tie. Each lane gets the experts and their scores, and the sum of
/// the scores as the result.
private let expertRoutingHeader =
    metalRouterScoreDeclaration + """
        template <int E, int K, typename Logits, typename Bias>
        inline float inkling2_route(
            Logits logits, Bias bias, uint lane, thread float (&scores)[K],
            thread uint (&experts)[K]) {
            constexpr int R = (E + 31) / 32;
            // A NaN key is no candidate, because it compares false with each key: a place after
            // the last expert, or an expert that has a slot. An expert with a NaN score is a
            // candidate with the lowest key.
            float score[R];
            float key[R];
            for (int i = 0; i < R; i++) {
                const int e = lane + 32 * i;
                score[i] = e < E ? router_score(logits[e]) : 0.0f;
                key[i] = e < E ? router_key(score[i] + bias[e]) : NAN;
            }
            float total = 0.0f;
            for (int k = 0; k < K; k++) {
                float best = -INFINITY;
                int best_e = E;
                for (int i = 0; i < R; i++) {
                    const int e = lane + 32 * i;
                    if (key[i] > best || (key[i] == best && e < best_e)) {
                        best = key[i];
                        best_e = e;
                    }
                }
                const int winner = simd_min(best == simd_max(best) ? best_e : E);
                float s = 0.0f;
                for (int i = 0; i < R; i++) {
                    if (int(lane) + 32 * i == winner) {
                        s = score[i];
                        key[i] = NAN;
                    }
                }
                scores[k] = simd_sum(s);
                experts[k] = winner;
                total = scores[k] + total;
            }
            return total;
        }

        """

/// ``expertRoutingHeader`` for each token, one simdgroup each, with normalized weights.
private let expertRoutingSource = """
        const uint token = thread_position_in_grid.x / 32;
        const uint lane = thread_index_in_simdgroup;
        float w[K];
        uint experts[K];
        const float total =
            inkling2_route<E, K>(logits + size_t(token) * E, bias, lane, w, experts);
        if (lane == 0) {
            for (int k = 0; k < K; k++) {
                inds[size_t(token) * K + k] = experts[k];
                weights[size_t(token) * K + k] = w[k] / (total + eps) * scale;
            }
        }
    """

/// The experts and their weights from float32 router logits `[..., E]`.
///
/// - Returns: uint32 indices and float32 weights, both `[..., topK]`.
/// The router logit of one expert for one row, one simdgroup each: the lanes sum strided
/// products, then the simdgroup sums the lanes. Each row's logits are the same however many
/// rows the call holds.
private let routerLogitsSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint e = thread_position_in_grid.x / 32;
        const uint row = thread_position_in_grid.y;
        const device float4* xr = (const device float4*)(x + size_t(row) * D);
        const device float4* we = (const device float4*)(w + size_t(e) * D);
        float s = 0.0f;
        for (int i = lane; i < D / 4; i += 32) {
            const float4 a = xr[i];
            const float4 b = we[i];
            s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        s = simd_sum(s);
        if (lane == 0) {
            logits[size_t(row) * E + e] = s;
        }
    """

/// The input width of ``inkling2RouterLogits(_:weight:)`` is a multiple of this: each lane
/// reads `float4` vectors.
let inkling2RouterWidthMultiple = 4

/// The experts of ``inkling2RouterLogits(_:weight:)`` are a multiple of this: one threadgroup
/// holds this many simdgroups, one expert each.
let inkling2RouterExpertMultiple = 8

/// Whether ``inkling2RouterLogits(_:weight:)`` runs its kernel for an input width of `width` and
/// `experts` experts: the kernel reads whole `float4` vectors and fills whole threadgroups.
func inkling2RouterKernelReads(width: Int, experts: Int) -> Bool {
    width.isMultiple(of: inkling2RouterWidthMultiple)
        && experts.isMultiple(of: inkling2RouterExpertMultiple)
}

/// The float32 router logits `x @ weight.T` of a few rows, `[N, E]`, each row computed alone.
///
/// A shape the kernel does not read (see ``inkling2RouterKernelReads(width:experts:)``) takes a
/// float32 matmul instead, whose rows may round with the other rows of the call.
///
/// - Parameters:
///   - x: float32 `[N, D]`.
///   - weight: float32 `[E, D]`.
/// - Returns: float32 `[N, E]`.
func inkling2RouterLogits(_ x: MLXArray, weight: MLXArray) -> MLXArray {
    let (rows, d) = (x.dim(0), x.dim(1))
    let experts = weight.dim(0)
    guard inkling2RouterKernelReads(width: d, experts: experts) else {
        return matmul(x, weight.transposed())
    }
    let threads = inkling2RouterExpertMultiple * metalSimdWidth
    return Inkling2Kernels.shared.routerLogits(
        [x, weight], template: [("D", d), ("E", experts)],
        grid: (experts * metalSimdWidth, rows, 1), threadGroup: (threads, 1, 1),
        outputShapes: [[rows, experts]], outputDTypes: [.float32])[0]
}

func inkling2ExpertRouting(
    logits: MLXArray, bias: MLXArray, topK: Int, scoreEps: Float, routeScale: Float
) -> (indices: MLXArray, weights: MLXArray) {
    let e = logits.dim(-1)
    let tokens = logits.size / e
    let shape = Array(logits.shape.dropLast()) + [topK]
    let out = Inkling2Kernels.shared.expertRouting(
        [logits, bias, MLXArray(scoreEps), MLXArray(routeScale)],
        template: [("E", e), ("K", topK)],
        grid: (tokens * metalSimdWidth, 1, 1),
        threadGroup: (standardThreadgroupThreads, 1, 1),
        outputShapes: [shape, shape],
        outputDTypes: [.uint32, .float32])
    return (out[0], out[1])
}

// MARK: - Constants

/// The small constant arrays the kernel calls take, made once per value from host data. A
/// decode step makes hundreds of kernel calls, and each new array costs host time to build and,
/// for a filled array, a dispatch. Host data needs no evaluation, so a compiled trace may make
/// them.
enum Inkling2KernelConstants {
    private enum Key: Hashable {
        case zeros(DType)
        case floats([Float])
        case int(Int32)
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var arrays: [Key: MLXArray] = [:]

    /// A one-element zero array, the placeholder of an unused kernel input.
    static func zeros(_ dtype: DType) -> MLXArray {
        cached(.zeros(dtype)) { MLXArray(Data(count: dtype.size), [1], dtype: dtype) }
    }

    /// A float32 vector of `values`.
    static func floats(_ values: [Float]) -> MLXArray {
        cached(.floats(values)) { MLXArray(values) }
    }

    /// An int32 scalar.
    static func int(_ value: Int32) -> MLXArray {
        cached(.int(value)) { MLXArray(value) }
    }

    private static func cached(_ key: Key, make: () -> MLXArray) -> MLXArray {
        lock.withLock {
            if let array = arrays[key] { return array }
            let array = make()
            arrays[key] = array
            return array
        }
    }
}
