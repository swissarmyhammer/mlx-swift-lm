// Copyright © 2026 Apple Inc.
//
// The fused Metal kernels of the mistral_large5 decode step: the write and the reads of the
// wide residual streams, the router and the experts of the latent shortcut MoE, and the
// linear and the sparse attention.
//
// A Metal kernel has no gradient, thus a module in training mode takes the MLX operations in
// place of each kernel here.

import Foundation
@_spi(UpdateCount) import MLX
import MLXLMCommon
import MLXNN

/// One Metal kernel for a write to the wide residual streams and the RMS-normalized reads that
/// follow it.
///
/// As MLX operations, one write and two reads are approximately 13 small dispatches. A decode
/// step of NemoChonk has approximately 120 reads and writes, and the cost of each small dispatch
/// is approximately 3 µs, thus the op path takes approximately 2 ms of each decode step. The
/// kernel gives one threadgroup to each row, thus one dispatch does the write and all the reads
/// of a row.
///
/// The kernel follows the op path step by step: the write rounds the streams to their dtype, a
/// read rounds the mix to the dtype of the streams before the norm, and the norm multiplies the
/// weight by the normalized value rounded to the dtype, as `MLXFast.rmsNorm` does. The kernel
/// adds the squares of the norm in another order than `MLXFast.rmsNorm`, thus the two can
/// differ in the last float32 places of the inverse RMS.
enum MistralLarge5StreamKernel {
    /// The number of threads of the threadgroup of one row.
    static let threads = 1024

    /// The kernel source for a write of the sum of `addends` updates, or for reads only when
    /// `addends` is 0. The sum rounds to the dtype of the updates, as an MLX add does.
    private static func source(addends: Int) -> String {
        let sum = (0 ..< addends).map { "update\($0)[row * HIDDEN + i]" }.joined(separator: " + ")
        let load =
            addends > 0
            ? """
                    float u = float(U(\(sum)));  // U, any float dtype
                    for (uint j = 0; j < STREAMS; j++) {
                        float v = float(streams[(row * STREAMS + j) * HIDDEN + i]);
                        T rounded = T(v * retention[j] + u * write_weight[j]);
                        streams_out[(row * STREAMS + j) * HIDDEN + i] = rounded;
                        s[j][n] = float(rounded);
                    }
            """
            : """
                    for (uint j = 0; j < STREAMS; j++) {
                        T value = streams[(row * STREAMS + j) * HIDDEN + i];
                        streams_out[(row * STREAMS + j) * HIDDEN + i] = value;
                        s[j][n] = float(value);
                    }
            """
        return """
                #pragma clang fp contract(off)
                const uint row = threadgroup_position_in_grid.x;
                const uint tid = thread_position_in_threadgroup.x;
                const uint lane = thread_index_in_simdgroup;
                const uint group = simdgroup_index_in_threadgroup;
                threadgroup float partial[SIMD_WIDTH];
                threadgroup float inverse_rms;

                float s[STREAMS][PER_THREAD];
                for (uint n = 0; n < PER_THREAD; n++) {
                    const uint i = tid + n * THREADS;
                    if (i < HIDDEN) {
            \(load)
                    }
                }

                for (uint r = 0; r < READS; r++) {
                    float mix[PER_THREAD];
                    float squares = 0.0f;
                    for (uint n = 0; n < PER_THREAD; n++) {
                        const uint i = tid + n * THREADS;
                        mix[n] = 0.0f;
                        if (i < HIDDEN) {
                            float m = 0.0f;
                            for (uint j = 0; j < STREAMS; j++) {
                                float product = s[j][n] * read_factor[r * STREAMS + j];
                                m = m + product;
                            }
                            mix[n] = float(T(m));
                            squares += mix[n] * mix[n];
                        }
                    }
                    squares = simd_sum(squares);
                    if (lane == 0) {
                        partial[group] = squares;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (group == 0) {
                        float total = lane < THREADS / SIMD_WIDTH ? partial[lane] : 0.0f;
                        total = simd_sum(total);
                        if (lane == 0) {
                            inverse_rms = metal::precise::rsqrt(total / HIDDEN + eps[0]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const float inv = inverse_rms;
                    for (uint n = 0; n < PER_THREAD; n++) {
                        const uint i = tid + n * THREADS;
                        if (i < HIDDEN) {
                            reads[(r * threadgroups_per_grid.x + row) * HIDDEN + i] =
                                norm_weight[r * HIDDEN + i] * T(mix[n] * inv);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            """
    }

    /// The kernel for a write of one update, and the kernel for a write of the sum of two.
    private static let writeKernels = [1, 2].map { addends in
        MLXFast.metalKernel(
            name: "mistral_large5_stream_write\(addends)_read",
            inputNames: ["streams"] + (0 ..< addends).map { "update\($0)" }
                + ["retention", "write_weight", "read_factor", "norm_weight", "eps"],
            outputNames: ["streams_out", "reads"], source: source(addends: addends),
            header: metalSimdWidthDeclaration)
    }

    private static let readKernel = MLXFast.metalKernel(
        name: "mistral_large5_stream_read",
        inputNames: ["streams", "read_factor", "norm_weight", "eps"],
        outputNames: ["streams_out", "reads"], source: source(addends: 0),
        header: metalSimdWidthDeclaration)

    /// The precomputed factors of one write.
    struct Write {
        /// `1 - maxForget * sigmoid(-retentionLogit)`, float32, `[streams]`.
        let retention: MLXArray
        /// `2 sigmoid(writeLogit)`, float32, `[streams]`.
        let weight: MLXArray
    }

    /// The precomputed factors of a group of reads of the same streams.
    struct Reads {
        /// `sigmoid(readLogit)` rounded to the stream dtype, float32, `[reads, streams]`.
        let factors: MLXArray
        /// The RMSNorm weights, `[reads, hidden]`.
        let normWeights: MLXArray
        /// The RMSNorm epsilon, float32, `[1]`.
        let eps: MLXArray
        /// The number of reads.
        let count: Int
    }

    /// The read group of `readers`, each with the RMSNorm of its read, for streams of `dtype`.
    static func reads(
        _ readers: [(MistralLarge5WideResidualReadout, RMSNorm)], dtype: DType
    ) -> Reads {
        Reads(
            factors: stacked(readers.map { $0.0.readFactors(dtype) }),
            normWeights: stacked(readers.map { $0.1.weight.asType(dtype) }),
            eps: MLXArray([readers[0].1.eps]), count: readers.count)
    }

    /// Tells if the kernel can run on `streams`: a GPU stream and a hidden size that the
    /// threadgroup covers in a few values for each thread.
    static func canRun(_ streams: MLXArray) -> Bool {
        Device.defaultDevice().deviceType == .gpu && streams.dim(-1) <= threads * 8
    }

    /// Writes the sum of `updates` into `streams` (when `write` is not `nil`) and reads the
    /// result.
    ///
    /// - Parameters:
    ///   - streams: `[B, L, streams, hidden]`.
    ///   - updates: One or two row blocks `[B, L, hidden]` of one dtype, or none when `write`
    ///     is `nil`.
    ///   - write: The factors of the write, or `nil` for reads only.
    ///   - reads: The factors of the reads.
    /// - Returns: The streams after the write, and one `[B, L, hidden]` row block for each read.
    static func run(
        streams: MLXArray, updates: [MLXArray], write: Write?, reads: Reads
    ) -> (MLXArray, [MLXArray]) {
        let batch = streams.dim(0)
        let length = streams.dim(1)
        let streamCount = streams.dim(2)
        let hidden = streams.dim(3)
        let rows = batch * length
        let template: [(String, any KernelTemplateArg)] = [
            ("T", streams.dtype), ("HIDDEN", hidden), ("STREAMS", streamCount),
            ("READS", reads.count), ("THREADS", threads),
            ("PER_THREAD", (hidden + threads - 1) / threads),
        ]
        let outputShapes = [streams.shape, [reads.count, batch, length, hidden]]
        let outputDTypes = [streams.dtype, streams.dtype]
        let outputs: [MLXArray]
        if let write {
            outputs = writeKernels[updates.count - 1](
                [streams] + updates + [
                    write.retention, write.weight, reads.factors, reads.normWeights, reads.eps,
                ],
                template: template + [("U", updates[0].dtype)], grid: (rows * threads, 1, 1),
                threadGroup: (threads, 1, 1), outputShapes: outputShapes,
                outputDTypes: outputDTypes)
        } else {
            outputs = readKernel(
                [streams, reads.factors, reads.normWeights, reads.eps],
                template: template, grid: (rows * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: outputShapes, outputDTypes: outputDTypes)
        }
        // An integer index gathers, a GPU pass for each read. A slice is a view.
        return (
            outputs[0],
            (0 ..< reads.count).map { outputs[1][$0 ..< ($0 + 1)].squeezed(axis: 0) }
        )
    }
}

/// One Metal kernel for the router of the latent shortcut MoE: the sigmoid scores, the top-k
/// of the scores plus the bias, and the normalized, scaled weights of the chosen experts.
///
/// As MLX operations, the router after the gate projection is approximately six small
/// dispatches (scores and keys, the partition, a slice, a gather, the normalization). The
/// kernel is one threadgroup for each row, with one thread for each expert. Each SIMD group
/// sorts the first `K` of its 32 experts through registers, then the first SIMD group merges
/// the sorted lists, one list for each lane.
///
/// The kernel computes the sigmoid as MLX does. It gives the experts in the order of their
/// keys, highest first, and the lowest index on a tie. `argPartition` gives the same set in
/// another order, thus the weighted sum of the expert outputs adds them in another order.
enum MistralLarge5RouterKernel {
    /// The most threads of a threadgroup, thus at most 32 lists for the 32 lanes of the merge.
    private static let mostThreads = 1024

    private static let header =
        metalSimdWidthDeclaration + """
            inline float router_score(float x) {
                const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                return x < 0.0f ? y : 1.0f - y;
            }

            """

    private static let source = """
            const uint row = threadgroup_position_in_grid.x;
            const uint group = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint lists = EXPERTS / SIMD_WIDTH;
            const uint expert = group * SIMD_WIDTH + lane;
            const device T* x = logits + row * EXPERTS;
            threadgroup float keys[EXPERTS / SIMD_WIDTH * TOP_K];
            threadgroup uint experts[EXPERTS / SIMD_WIDTH * TOP_K];

            // A NaN compares false with each key. As the lowest key it has a rank of its own,
            // thus each slot of the lists is written and each chosen expert exists.
            const float sum = router_score(float(x[expert])) + bias[expert];
            const float key = isnan(sum) ? -INFINITY : sum;
            uint rank = 0;
            for (uint i = 0; i < SIMD_WIDTH; i++) {
                const float other = simd_shuffle(key, ushort(i));
                rank += uint(other > key || (other == key && i < lane));
            }
            if (rank < TOP_K) {
                keys[group * TOP_K + rank] = key;
                experts[group * TOP_K + rank] = expert;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (group == 0) {
                const bool has_list = lane < lists;
                uint taken = 0;
                uint chosen = 0;
                for (uint k = 0; k < TOP_K; k++) {
                    const uint slot = lane * TOP_K + taken;
                    const float head = has_list ? keys[slot] : -INFINITY;
                    const float best = simd_max(head);
                    const bool wins = lane == simd_min(has_list && head == best ? lane : uint(SIMD_WIDTH));
                    const uint winner = simd_max(wins ? experts[slot] : 0u);
                    chosen = lane == k ? winner : chosen;
                    taken += uint(wins);
                }
                const float score = lane < TOP_K ? router_score(float(x[chosen])) : 0.0f;
                const float total = simd_sum(score);
                if (lane < TOP_K) {
                    indices[row * TOP_K + lane] = chosen;
                    weights[row * TOP_K + lane] =
                        NORMALIZE ? score / metal::max(total, 1e-20f) * scale[0]
                                  : score * scale[0];
                }
            }
        """

    private static let kernel = MLXFast.metalKernel(
        name: "mistral_large5_router", inputNames: ["logits", "bias", "scale"],
        outputNames: ["indices", "weights"], source: source, header: header)

    /// Tells if the kernel can pick `k` of `experts`: on a GPU stream, with the experts in
    /// whole SIMD widths of one threadgroup and at most one pick for each lane.
    static func canRun(experts: Int, k: Int) -> Bool {
        Device.defaultDevice().deviceType == .gpu && experts % metalSimdWidth == 0
            && experts <= mostThreads && k <= metalSimdWidth && k >= 1
    }

    /// The experts and their weights for each row of `logits`.
    ///
    /// - Parameters:
    ///   - logits: The gate logits, `[..., experts]`.
    ///   - bias: The selection bias in score space, `[experts]`.
    ///   - k: The number of experts of each row.
    ///   - normalizes: Normalize the weights to sum to one before the scale.
    ///   - scale: The routed scaling factor, float32 `[1]`.
    /// - Returns: The expert indices (`uint32`) and their float32 weights, `[..., k]` each.
    static func run(
        logits: MLXArray, bias: MLXArray, k: Int, normalizes: Bool, scale: MLXArray
    ) -> (MLXArray, MLXArray) {
        let experts = logits.dim(-1)
        let rows = logits.size / experts
        let shape = Array(logits.shape.dropLast()) + [k]
        let outputs = kernel(
            [logits, bias.asType(.float32), scale],
            template: [
                ("T", logits.dtype), ("EXPERTS", experts), ("TOP_K", k),
                ("NORMALIZE", normalizes),
            ],
            grid: (rows * experts, 1, 1), threadGroup: (experts, 1, 1),
            outputShapes: [shape, shape], outputDTypes: [.uint32, .float32])
        return (outputs[0], outputs[1])
    }
}

/// The Metal function `clamped_relu2(x, c)`: the tanh-clamped squared ReLU `relu(c tanh(x / c))^2`.
/// It rounds the clamp and the square to the dtype of `x`, as the op path does.
private let clampedReLU2Header =
    metalSimdWidthDeclaration + """
        template <typename T>
        inline T clamped_relu2(T x, float c) {
            const T clamped = T(c * metal::precise::tanh(float(x) / c));
            const T relu = clamped > T(0) ? clamped : T(0);
            return relu * relu;
        }

        """

/// The Metal kernels for the product of one row and a projection: an affine 8-bit projection
/// with groups of 64, with the clamped squared ReLU of the product when a layer has one, or a
/// projection that is not quantized.
///
/// The kernels add the products in the lanes and in the order of the MLX matrix-vector kernels,
/// thus they give the same bits. They differ in two things:
///
/// - The activation is in the same pass, thus the next projection waits for one pass less.
/// - A SIMD group takes one output row, where MLX gives it four. The down projection of
///   NemoChonk has 768 output rows, which fill only 96 threadgroups of MLX: on an M5 Ultra it
///   takes 28.6 µs with four rows and 22.0 µs with one. The router gate has 512 output rows,
///   which fill only 32 threadgroups. A projection of 3072 or more output rows takes the same
///   time with both.
enum MistralLarge5MatvecKernel {
    /// The SIMD groups, thus the output rows, of one threadgroup.
    private static let rowsPerThreadgroup = 2
    /// The values that one lane reads side by side.
    private static let valuesPerLane = 8
    private static let groupSize = 64

    /// The kernel source; `output` is the Metal expression of the value to write for `total`.
    private static func source(output: String) -> String {
        """
            const uint lane = thread_index_in_simdgroup;
            const uint row = thread_position_in_grid.x / SIMD_WIDTH;
            const uint first = lane * \(valuesPerLane);
            const device uchar* w = (const device uchar*)weight + size_t(row) * INPUTS + first;
            const device T* scale = scales + size_t(row) * (INPUTS / \(groupSize))
                + first / \(groupSize);
            const device T* bias = biases + size_t(row) * (INPUTS / \(groupSize))
                + first / \(groupSize);
            const uint block = SIMD_WIDTH * \(valuesPerLane);

            float total = 0.0f;
            for (uint start = first; start < INPUTS; start += block) {
                float dot = 0.0f;
                float sum = 0.0f;
                for (uint i = 0; i < \(valuesPerLane); i++) {
                    const float value = float(x[start + i]);
                    dot += value * w[i];
                    sum += value;
                }
                total += float(*scale) * dot + sum * float(*bias);
                w += block;
                scale += block / \(groupSize);
                bias += block / \(groupSize);
            }
            total = simd_sum(total);
            if (lane == 0) {
                out[row] = \(output);
            }
        """
    }

    /// The product with a weight that is not quantized. A lane reads 4 values side by side, and
    /// the lanes are added as a tree, as in the MLX kernel.
    private static let denseSource = """
            const uint lane = thread_index_in_simdgroup;
            const uint row = thread_position_in_grid.x / SIMD_WIDTH;
            const device T* w = weight + size_t(row) * INPUTS;

            float total = 0.0f;
            for (uint start = lane * 4; start < INPUTS; start += SIMD_WIDTH * 4) {
                for (uint i = 0; i < 4; i++) {
                    total += w[start + i] * float(x[start + i]);
                }
            }
            for (ushort distance = SIMD_WIDTH / 2; distance >= 1; distance >>= 1) {
                total += simd_shuffle_down(total, distance);
            }
            if (lane == 0) {
                out[row] = T(total);
            }
        """

    private static let denseKernel = MLXFast.metalKernel(
        name: "mistral_large5_matvec_dense", inputNames: ["x", "weight"], outputNames: ["out"],
        source: denseSource, header: metalSimdWidthDeclaration)

    private static let inputNames = ["x", "weight", "scales", "biases"]

    private static let productKernel = MLXFast.metalKernel(
        name: "mistral_large5_matvec", inputNames: inputNames, outputNames: ["out"],
        source: source(output: "T(total)"),
        header: metalSimdWidthDeclaration)

    private static let activatedKernel = MLXFast.metalKernel(
        name: "mistral_large5_matvec_activated", inputNames: inputNames + ["clamp_scale"],
        outputNames: ["out"], source: source(output: "clamped_relu2(T(total), clamp_scale[0])"),
        header: clampedReLU2Header)

    /// The product of `x` and `layer`, or `nil` when the kernels do not take them: they take one
    /// row, and a plain `Linear` or `QuantizedLinear` (not another subclass, which can add to
    /// the product) that is not in training mode.
    ///
    /// - Parameters:
    ///   - x: One row, `[..., inputs]`.
    ///   - layer: The projection.
    /// - Returns: `[..., outputs]` in the dtype of `x`.
    static func run(_ x: MLXArray, _ layer: Linear) -> MLXArray? {
        if let layer = affine(layer, for: x) {
            return run(
                productKernel, [x, layer.weight, layer.scales, layer.biases!],
                outputs: layer.weight.dim(0))
        }
        guard type(of: layer) == Linear.self, !layer.training, layer.bias == nil,
            x.dim(-1) % (metalSimdWidth * 4) == 0,
            canRun(x, outputs: layer.weight.dim(0)), layer.weight.dtype == x.dtype
        else { return nil }
        return run(denseKernel, [x, layer.weight], outputs: layer.weight.dim(0))
    }

    /// The clamped squared ReLU of the product of `x` and `layer`, or `nil` when the kernel does
    /// not take them: it takes one row and a plain `QuantizedLinear` that is not in training mode.
    ///
    /// - Parameters:
    ///   - x: One row, `[..., inputs]`.
    ///   - layer: The projection.
    ///   - clampScale: The clamp of the activation, float32 `[1]`.
    /// - Returns: `[..., outputs]` in the dtype of `x`.
    static func activated(_ x: MLXArray, _ layer: Linear, clampScale: MLXArray) -> MLXArray? {
        guard let layer = affine(layer, for: x) else { return nil }
        return run(
            activatedKernel, [x, layer.weight, layer.scales, layer.biases!, clampScale],
            outputs: layer.weight.dim(0))
    }

    /// `layer` when it is a plain affine projection that the kernels take for `x`.
    private static func affine(_ layer: Linear, for x: MLXArray) -> QuantizedLinear? {
        guard !layer.training, let layer = layer.stockQuantized,
            layer.mode == .affine, layer.bits == 8, layer.groupSize == groupSize,
            layer.bias == nil, layer.scales.dtype == x.dtype, layer.biases?.dtype == x.dtype,
            x.dim(-1) % (metalSimdWidth * valuesPerLane) == 0,
            canRun(x, outputs: layer.weight.dim(0))
        else { return nil }
        return layer
    }

    /// Tells if `x` is one row of a 16-bit dtype, and the output rows fill whole threadgroups.
    private static func canRun(_ x: MLXArray, outputs: Int) -> Bool {
        Device.defaultDevice().deviceType == .gpu && x.size == x.dim(-1)
            && (x.dtype == .bfloat16 || x.dtype == .float16) && outputs % rowsPerThreadgroup == 0
    }

    private static func run(
        _ kernel: MLXFast.MLXFastKernel, _ inputs: [MLXArray], outputs: Int
    ) -> MLXArray {
        let x = inputs[0]
        return kernel(
            inputs, template: [("T", x.dtype), ("INPUTS", x.dim(-1))],
            grid: (outputs * metalSimdWidth, 1, 1),
            threadGroup: (rowsPerThreadgroup * metalSimdWidth, 1, 1),
            outputShapes: [Array(x.shape.dropLast()) + [outputs]], outputDTypes: [x.dtype])[0]
    }
}

/// Two Metal kernels for the routed experts of the latent shortcut MoE when their weights are
/// MXFP4 with groups of 32: the gathered `w1` with the clamped squared ReLU, then the gathered
/// `w2` with the weighted sum over the chosen experts.
///
/// The MLX MXFP4 matrix-vector kernel decodes each 4-bit value through an fp4 type conversion,
/// and each lane reads 8 contiguous bytes. On an M5 Max it reads the experts of NemoChonk at
/// approximately 310 GB/s, where the affine 4-bit kernel reads the same shapes at approximately
/// 430 GB/s. These kernels read one 32-bit word (8 values) for each lane, so that the lanes of
/// a SIMD group read 128 contiguous bytes. Each value becomes a half from its bits:
/// `sign << 15 | code << 9` is the e2m1 value times 2^-14, and the factor 2^14 joins the scale
/// of the group.
///
/// The kernels round where the op path rounds: the `w1` output to the activation dtype, each
/// step of the activation, each expert output, the weight of each expert and its product. They
/// add the products of a dot product in another order than MLX, thus their answer can differ
/// from the op path by one unit of the last place of the activation dtype.
enum MistralLarge5ExpertKernel {
    /// The output rows of one SIMD group of the `w1` kernel.
    private static let rowsPerSIMDGroup = 4
    /// The output rows of one threadgroup of the `w2` kernel. Few rows give more threadgroups
    /// for the 768 output rows of a decode step of NemoChonk.
    private static let downRows = 2
    /// The SIMD groups of one threadgroup of the `w1` kernel.
    private static let upGroups = 8
    /// The most routes (rows times chosen experts) the kernels take. Larger blocks go to the
    /// sorted MLX gather, which reads each expert once for all its rows.
    static let mostRoutes = 64

    /// The dot products of `ROWS` weight rows with one input row. `IN_WORDS` is the words of a
    /// weight row; the input row is `x_row`, the first weight row `w_row`, its scales `s_row`.
    private static let dotProducts = """
            float acc[ROWS];
            for (uint r = 0; r < ROWS; r++) {
                acc[r] = 0.0f;
            }
            for (uint i = 0; i < IN_WORDS / SIMD_WIDTH; i++) {
                const uint word = lane + SIMD_WIDTH * i;
                float xv[8];
                for (uint k = 0; k < 8; k++) {
                    xv[k] = float(x_row[8 * word + k]);
                }
                for (uint r = 0; r < ROWS; r++) {
                    const uint w = w_row[r * IN_WORDS + word];
                    const uchar s = s_row[r * (IN_WORDS / 4) + word / 4];
                    float dot = 0.0f;
                    for (uint k = 0; k < 4; k++) {
                        // Values k and k + 4 of the word, one in each half of a half2.
                        const uint n = (w >> (4 * k)) & 0x000F000Fu;
                        const half2 h = as_type<half2>(
                            ((n & 0x00080008u) << 12) | ((n & 0x00070007u) << 9));
                        dot += xv[k] * float(h.x) + xv[k + 4] * float(h.y);
                    }
                    const float scale = as_type<float>(uint(s) << 23) * 16384.0f;
                    acc[r] += dot * scale;
                }
            }
            for (uint r = 0; r < ROWS; r++) {
                acc[r] = simd_sum(acc[r]);
            }
        """

    private static let upSource = """
            const uint lane = thread_index_in_simdgroup;
            const uint group =
                threadgroup_position_in_grid.x * GROUPS + simdgroup_index_in_threadgroup;
            const uint row_blocks = OUT_ROWS / ROWS;
            const uint route = group / row_blocks;
            const uint first_row = (group % row_blocks) * ROWS;
            const uint expert = indices[route];
            const device T* x_row = x + (route / TOP_K) * (IN_WORDS * 8);
            const device uint* w_row = weight + (expert * OUT_ROWS + first_row) * IN_WORDS;
            const device uchar* s_row = scales + (expert * OUT_ROWS + first_row) * (IN_WORDS / 4);
        \(dotProducts)
            if (lane == 0) {
                for (uint r = 0; r < ROWS; r++) {
                    hidden[route * OUT_ROWS + first_row + r] =
                        clamped_relu2(T(acc[r]), clamp_scale[0]);
                }
            }
        """

    /// One threadgroup for each block of `ROWS` output rows of a token, with one SIMD group for
    /// each chosen expert. The SIMD groups read their experts at the same time, and the first
    /// SIMD group adds the weighted outputs in the order of the experts.
    private static let downSource = """
            const uint lane = thread_index_in_simdgroup;
            const uint e = simdgroup_index_in_threadgroup;
            const uint row_blocks = OUT_ROWS / ROWS;
            const uint token = threadgroup_position_in_grid.x / row_blocks;
            const uint first_row = (threadgroup_position_in_grid.x % row_blocks) * ROWS;
            threadgroup float weighted[TOP_K * ROWS];

            const uint route = token * TOP_K + e;
            const uint expert = indices[route];
            const device T* x_row = hidden + route * (IN_WORDS * 8);
            const device uint* w_row = weight + (expert * OUT_ROWS + first_row) * IN_WORDS;
            const device uchar* s_row = scales + (expert * OUT_ROWS + first_row) * (IN_WORDS / 4);
        \(dotProducts)
            if (lane == 0) {
                const T route_weight = T(weights[route]);
                for (uint r = 0; r < ROWS; r++) {
                    weighted[e * ROWS + r] = float(T(acc[r]) * route_weight);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e == 0 && lane < ROWS) {
                float total = 0.0f;
                for (uint j = 0; j < TOP_K; j++) {
                    total += weighted[j * ROWS + lane];
                }
                out[token * OUT_ROWS + first_row + lane] = T(total);
            }
        """

    private static let upKernel = MLXFast.metalKernel(
        name: "mistral_large5_experts_up",
        inputNames: ["x", "indices", "weight", "scales", "clamp_scale"],
        outputNames: ["hidden"], source: upSource, header: clampedReLU2Header)

    private static let downKernel = MLXFast.metalKernel(
        name: "mistral_large5_experts_down",
        inputNames: ["hidden", "indices", "weights", "weight", "scales"],
        outputNames: ["out"], source: downSource, header: metalSimdWidthDeclaration)

    /// The packed weights of one MXFP4 switch projection.
    struct Projection {
        /// `[experts, outputs, inputs / 8]`, uint32.
        let weight: MLXArray
        /// `[experts, outputs, inputs / 32]`, uint8.
        let scales: MLXArray
        var inputs: Int { weight.dim(2) * 8 }
        var outputs: Int { weight.dim(1) }

        /// The packed weights of `layer`, or `nil` when it is not an MXFP4 projection with
        /// groups of 32 in the shapes the kernels take, or is a subclass, which can add to the
        /// product.
        init?(_ layer: SwitchLinear) {
            guard type(of: layer) == QuantizedSwitchLinear.self,
                let layer = layer as? QuantizedSwitchLinear, layer.mode == .mxfp4,
                layer.groupSize == 32, layer.bits == 4, layer.expertBias == nil
            else { return nil }
            let weight = layer.packedWeight
            let scales = layer.packedScales
            guard weight.dtype == .uint32, scales.dtype == .uint8, weight.ndim == 3 else {
                return nil
            }
            self.weight = weight
            self.scales = scales
            // Whole words for each lane, and whole threadgroups of output rows.
            guard inputs % (metalSimdWidth * 8) == 0,
                outputs % (rowsPerSIMDGroup * upGroups) == 0
            else {
                return nil
            }
        }
    }

    /// Tells if the kernels take `routes` routes of `k` experts each, of rows of `dtype`. The
    /// `w2` kernel gives one SIMD group to each chosen expert, thus at most 32.
    static func canRun(routes: Int, k: Int, dtype: DType) -> Bool {
        Device.defaultDevice().deviceType == .gpu && routes <= mostRoutes && k <= metalSimdWidth
            && (dtype == .bfloat16 || dtype == .float16)
    }

    /// The weighted sum of the outputs of the chosen experts of each row of `x`.
    ///
    /// - Parameters:
    ///   - x: The expert inputs, `[..., inputs]`.
    ///   - indices: The chosen experts, `[..., k]`.
    ///   - weights: The weights of the chosen experts, `[..., k]`.
    ///   - up: The `w1` projection.
    ///   - down: The `w2` projection.
    ///   - clampScale: The clamp of the activation, float32 `[1]`.
    /// - Returns: `[..., inputs]` in the dtype of `x`.
    static func run(
        x: MLXArray, indices: MLXArray, weights: MLXArray, up: Projection, down: Projection,
        clampScale: MLXArray
    ) -> MLXArray {
        let hidden = activatedHidden(x: x, indices: indices, up: up, clampScale: clampScale)
        return weightedSum(
            hidden: hidden, indices: indices, weights: weights, down: down,
            shape: Array(x.shape.dropLast()) + [down.outputs])
    }

    /// The activated `w1` output of each route, `[routes, hidden]`.
    static func activatedHidden(
        x: MLXArray, indices: MLXArray, up: Projection, clampScale: MLXArray
    ) -> MLXArray {
        let k = indices.dim(-1)
        let routes = indices.size
        let rows = routes / k
        let hiddenDims = up.outputs
        return upKernel(
            [
                x.reshaped(rows, up.inputs), indices.reshaped(-1).asType(.uint32), up.weight,
                up.scales, clampScale,
            ],
            template: [
                ("T", x.dtype), ("IN_WORDS", up.inputs / 8), ("OUT_ROWS", hiddenDims),
                ("ROWS", rowsPerSIMDGroup), ("GROUPS", upGroups), ("TOP_K", k),
            ],
            grid: (routes * hiddenDims / rowsPerSIMDGroup * metalSimdWidth, 1, 1),
            threadGroup: (metalSimdWidth * upGroups, 1, 1),
            outputShapes: [[routes, hiddenDims]], outputDTypes: [x.dtype])[0]
    }

    /// The weighted sum over the chosen experts of the `w2` output of each route.
    static func weightedSum(
        hidden: MLXArray, indices: MLXArray, weights: MLXArray, down: Projection, shape: [Int]
    ) -> MLXArray {
        let k = indices.dim(-1)
        let rows = indices.size / k
        return downKernel(
            [
                hidden, indices.reshaped(-1).asType(.uint32), weights.reshaped(-1).asType(.float32),
                down.weight, down.scales,
            ],
            template: [
                ("T", hidden.dtype), ("IN_WORDS", down.inputs / 8), ("OUT_ROWS", down.outputs),
                ("ROWS", downRows), ("TOP_K", k),
            ],
            grid: (rows * down.outputs / downRows * metalSimdWidth * k, 1, 1),
            threadGroup: (metalSimdWidth * k, 1, 1),
            outputShapes: [[rows, down.outputs]], outputDTypes: [hidden.dtype]
        )[0].reshaped(shape)
    }
}

/// A value made from some arrays, kept until one of them changes.
///
/// A module update either replaces an array (a new object) or gives it new contents (the same
/// object, a higher ``MLXArray/updateCount``), thus the key is the identity and the update
/// count of each source.
struct MistralLarge5DerivedValue<Value> {
    private var key: [ObjectIdentifier: Int] = [:]
    private var dtype: DType?
    private var value: Value?

    /// The kept value when `sources` and `dtype` are those it was made from, else a new value
    /// from `make`, which this call keeps.
    mutating func value(
        sources: [MLXArray], dtype: DType? = nil, make: () -> Value
    ) -> Value {
        let current = Dictionary(
            sources.map { (ObjectIdentifier($0), $0.updateCount) }, uniquingKeysWith: { a, _ in a })
        if let value, current == key, self.dtype == dtype { return value }
        let made = make()
        (key, self.dtype, value) = (current, dtype, made)
        return made
    }
}

/// The Metal kernel before the recurrence of a gated DeltaProduct layer, for blocks without a
/// padding mask: the conv window, the depthwise conv with `silu` and the decay and update gates
/// in one dispatch. ``MistralLarge5GDPRecurrence/normalized(q:k:v:g:beta:state:qkvGate:normWeight:normEps:keepsAllStates:)``
/// follows it.
///
/// The kernel rounds where the op path rounds: the conv output and each step of `silu` to the
/// dtype of the rows. It adds the conv taps and the softplus in its own order, thus it can
/// differ from the op path in the last places.
enum MistralLarge5GDPKernel {
    private static let prepareThreads = 256

    private static let prepareSource = """
            const uint c = thread_position_in_grid.x;
            const uint batch_count = qkv_gate_shape[0];
            const uint steps = qkv_gate_shape[1];
            if (c < batch_count * CONV_DIM) {
                const uint b = c / CONV_DIM;
                const uint channel = c % CONV_DIM;
                float taps[KERNEL];
                for (uint j = 0; j < KERNEL; j++) {
                    taps[j] = float(conv_weight[channel * KERNEL + j]);
                }
                // The last KERNEL inputs of the conv; the newest is at KERNEL - 1.
                float recent[KERNEL];
                for (uint j = 0; j < KERNEL - 1; j++) {
                    const T value = conv_state[(b * (KERNEL - 1) + j) * CONV_DIM + channel];
                    recent[j] = float(value);
                    window[(b * (KERNEL - 1 + steps) + j) * CONV_DIM + channel] = value;
                }
                for (uint t = 0; t < steps; t++) {
                    const T value = qkv_gate[(b * steps + t) * ROW_WIDTH + channel];
                    window[(b * (KERNEL - 1 + steps) + KERNEL - 1 + t) * CONV_DIM + channel] =
                        value;
                    recent[KERNEL - 1] = float(value);
                    float sum = 0.0f;
                    for (uint j = 0; j < KERNEL; j++) {
                        sum += recent[j] * taps[j];
                    }
                    for (uint j = 0; j + 1 < KERNEL; j++) {
                        recent[j] = recent[j + 1];
                    }
                    const T conv = T(sum);
                    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(float(conv))));
                    const T sig = T(float(conv) < 0.0f ? y : 1.0f - y);
                    mixed[(b * steps + t) * CONV_DIM + channel] = conv * sig;
                }
            }
            const uint gate_count = batch_count * steps * HEADS * (1 + HOUSEHOLDER);
            if (c < gate_count) {
                const uint row = c / (HEADS * (1 + HOUSEHOLDER));
                const uint i = c % (HEADS * (1 + HOUSEHOLDER));
                const float logit = float(decay_beta[row * (HEADS * (1 + HOUSEHOLDER)) + i]);
                if (i < HEADS) {
                    const float x = logit + float(dt_bias[i]);
                    const float hi = metal::max(x, 0.0f);
                    const float lo = metal::min(x, 0.0f);
                    const float soft = hi + metal::precise::log(1.0f + metal::precise::exp(lo - hi));
                    float log_decay = -metal::precise::exp(float(a_log[i])) * soft;
                    if (HAS_BOUND) {
                        log_decay = metal::max(log_decay, lower_bound[0]);
                    }
                    g[row * HEADS + i] = metal::precise::exp(log_decay);
                } else {
                    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(logit)));
                    beta[row * (HEADS * HOUSEHOLDER) + (i - HEADS)] = logit < 0.0f ? y : 1.0f - y;
                }
            }
        """

    private static let prepareKernel = MLXFast.metalKernel(
        name: "mistral_large5_gdp_prepare",
        inputNames: [
            "qkv_gate", "conv_state", "conv_weight", "decay_beta", "a_log", "dt_bias",
            "lower_bound",
        ],
        outputNames: ["window", "mixed", "g", "beta"], source: prepareSource)

    /// The prepared inputs of the recurrence.
    struct Prepared {
        /// The conv state and the new rows, `[B, K - 1 + T, convDim]`.
        let window: MLXArray
        /// `silu` of the conv output, `[B, T, convDim]`.
        let mixed: MLXArray
        /// The decay of each head, float32 `[B, T, H]`.
        let g: MLXArray
        /// The update strength of each Householder step, float32 `[B, T, H, steps]`.
        let beta: MLXArray
    }

    /// Tells if the kernel takes rows of `dtype` with a conv weight of `convWeight`.
    static func canRun(dtype: DType, convWeight: MLXArray) -> Bool {
        Device.defaultDevice().deviceType == .gpu && (dtype == .bfloat16 || dtype == .float16)
            && convWeight.ndim == 3 && convWeight.dim(2) == 1
    }

    /// The conv window, the conv output with `silu`, and the gates of a block.
    ///
    /// - Parameters:
    ///   - qkvGate: The `wqkv_gate` output, `[B, T, convDim + outputDim]`.
    ///   - convState: The last `K - 1` conv inputs, `[B, K - 1, convDim]`.
    ///   - convWeight: The depthwise conv weight, `[convDim, K, 1]`.
    ///   - decayBeta: The `w_decay_beta` output, `[B, T, H * (1 + steps)]`.
    ///   - aLog: `A_log`, `[H]`.
    ///   - dtBias: `dt_bias`, `[H]`.
    ///   - lowerBound: The lower bound of the log decay, or `nil`.
    ///   - heads: The value heads.
    ///   - householderSteps: The Householder steps of each token.
    static func prepare(
        qkvGate: MLXArray, convState: MLXArray, convWeight: MLXArray, decayBeta: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, lowerBound: Float?, heads: Int, householderSteps: Int
    ) -> Prepared {
        let batch = qkvGate.dim(0)
        let steps = qkvGate.dim(1)
        let convDim = convWeight.dim(0)
        let kernelSize = convWeight.dim(1)
        let gateCount = batch * steps * heads * (1 + householderSteps)
        let threads = Swift.max(batch * convDim, gateCount)
        let dtype = qkvGate.dtype
        let outputs = prepareKernel(
            [
                qkvGate, convState.asType(dtype), convWeight, decayBeta, aLog, dtBias,
                MLXArray([lowerBound ?? 0]),
            ],
            template: [
                ("T", dtype), ("CONV_DIM", convDim),
                ("ROW_WIDTH", qkvGate.dim(2)), ("KERNEL", kernelSize), ("HEADS", heads),
                ("HOUSEHOLDER", householderSteps), ("HAS_BOUND", lowerBound != nil),
            ],
            grid: ((threads + prepareThreads - 1) / prepareThreads * prepareThreads, 1, 1),
            threadGroup: (prepareThreads, 1, 1),
            outputShapes: [
                [batch, kernelSize - 1 + steps, convDim], [batch, steps, convDim],
                [batch, steps, heads], [batch, steps, heads, householderSteps],
            ],
            outputDTypes: [dtype, dtype, .float32, .float32])
        return Prepared(window: outputs[0], mixed: outputs[1], g: outputs[2], beta: outputs[3])
    }
}

/// The Metal kernels of the sparse attention of a short step (a decode step or a verify): the
/// scores of the DSA indexer, and the attention of each query over its selected keys.
///
/// For a step of few query rows, the op path of the sparse attention runs approximately 12
/// small dispatches in each attention layer. Some of these write the gathered keys and values
/// to new arrays, and the scores pass through 4 float32 intermediates. These kernels read the
/// cache once, through the selected indices, and keep the intermediates in registers.
///
/// The count of keys grows at each step, thus it is never a template value: each new template
/// value compiles a new Metal kernel. The kernels read it from the shape of `keys`.
enum MistralLarge5SparseKernel {
    /// The most query rows of one call.
    static let mostRows = 8

    // MARK: Indexer scores

    /// The keys of one threadgroup of the scores kernel: 8 SIMD groups of 8 keys.
    private static let scoreKeysPerGroup = 64

    /// One SIMD group scores 8 keys: 4 lanes for each key, 32 dimensions for each lane. Each
    /// dot product is rounded to the dtype of the keys, as the output of the MLX matmul is,
    /// then `relu(dot) * weight` is added over the heads in float32, in the order of the op
    /// path.
    private static let scoreSource = """
            const uint lane = thread_index_in_simdgroup;
            const uint key_in_group = lane / 4;
            const uint part = lane % 4;
            const uint key = threadgroup_position_in_grid.x * 64
                + simdgroup_index_in_threadgroup * 8 + key_in_group;
            const uint b = threadgroup_position_in_grid.y;
            const uint main_count = keys_shape[2];
            const uint key_count = uint(offset[0]) + ROWS;
            const bool live = key < key_count;
            const uint dim0 = part * (D / 4);

            float k[D / 4];
            const uint read_key = live ? key : 0;
            const device T* k_row = read_key < main_count
                ? keys + (size_t(b) * main_count + read_key) * D + dim0
                : tail_keys + (size_t(b) * tail_keys_shape[2] + (read_key - main_count)) * D
                    + dim0;
            for (uint i = 0; i < D / 4; i++) {
                k[i] = float(k_row[i]);
            }
            for (uint r = 0; r < ROWS; r++) {
                float score = 0.0f;
                for (uint h = 0; h < H; h++) {
                    const device T* q_row = q + ((size_t(b) * ROWS + r) * H + h) * D + dim0;
                    float dot = 0.0f;
                    for (uint i = 0; i < D / 4; i++) {
                        dot += float(q_row[i]) * k[i];
                    }
                    dot += simd_shuffle_xor(dot, 1);
                    dot += simd_shuffle_xor(dot, 2);
                    const float rounded = float(T(dot));
                    score += max(rounded, 0.0f) * weights[(size_t(b) * ROWS + r) * H + h];
                }
                if (live && part == 0) {
                    const bool visible = key <= offset[0] + r;
                    scores[(size_t(b) * ROWS + r) * key_count + key] =
                        visible ? score : -INFINITY;
                }
            }
        """

    private static let scoreKernel = MLXFast.metalKernel(
        name: "mistral_large5_indexer_scores",
        inputNames: ["q", "weights", "keys", "tail_keys", "offset"],
        outputNames: ["scores"], source: scoreSource)

    /// Whether ``scores(q:weights:keys:tailKeys:offset:)`` takes these arrays.
    static func canScore(q: MLXArray, keys: MLXArray) -> Bool {
        q.ndim == 4 && q.dim(1) <= mostRows && q.dim(-1) % 4 == 0 && q.dim(-1) / 4 <= 64
            && keys.ndim == 4 && keys.dim(1) == 1 && keys.dim(-1) == q.dim(-1)
            && (q.dtype == .bfloat16 || q.dtype == .float16) && keys.dtype == q.dtype
            && Device.defaultDevice().deviceType == .gpu
    }

    /// The indexer score of each key for each query row:
    /// `sum_h weights[h] * relu(q[h] . key)`, and `-inf` for a key after the row.
    ///
    /// - Parameters:
    ///   - q: The indexer queries, `[B, L, H, D]`.
    ///   - weights: The scaled head weights, `[B, L, H]`, float32.
    ///   - keys: The first indexer keys of the cache, `[B, 1, M, D]`.
    ///   - tailKeys: A buffer whose first rows are the keys after `keys`, `[B, 1, C, D]`, or
    ///     `nil` when `keys` holds every key.
    ///   - offset: The position of the first query row. The key count is `offset + L`: the
    ///     last query row is the last key.
    /// - Returns: `[B, L, offset + L]`, float32.
    static func scores(
        q: MLXArray, weights: MLXArray, keys: MLXArray, tailKeys: MLXArray?, offset: Int
    ) -> MLXArray {
        let batch = q.dim(0)
        let rows = q.dim(1)
        let keyCount = offset + rows
        preconditionOnResults(
            keyCount <= keys.dim(2) + (tailKeys?.dim(2) ?? 0), "the scored keys are in the cache")
        let groups = (keyCount + scoreKeysPerGroup - 1) / scoreKeysPerGroup
        return scoreKernel(
            [q, weights.asType(.float32), keys, tailKeys ?? keys, MLXArray([Int32(offset)])],
            template: [
                ("T", q.dtype), ("H", q.dim(2)), ("D", q.dim(3)), ("ROWS", rows),
            ],
            grid: (groups * 8 * metalSimdWidth, batch, 1),
            threadGroup: (8 * metalSimdWidth, 1, 1),
            outputShapes: [[batch, rows, keyCount]], outputDTypes: [.float32])[0]
    }

    // MARK: Attention over the selected keys

    /// The selected keys of one threadgroup of the attention kernel.
    private static let keysPerBlock = 32
    /// The most heads: one SIMD group each in a threadgroup of 1024 threads.
    private static let mostHeads = 1024 / metalSimdWidth

    /// One threadgroup takes one query row and a block of 32 selected keys; its SIMD group `h`
    /// takes head `h`. Each lane holds 8 dimensions of the query and of the output. The kernel
    /// writes the maximum, the sum of the exponentials and the weighted sum of the values of
    /// the block, for the combine kernel.
    private static let attendSource = """
            const uint lane = thread_index_in_simdgroup;
            const uint h = simdgroup_index_in_threadgroup;
            const uint block = threadgroup_position_in_grid.x;
            const uint r = threadgroup_position_in_grid.y;
            const uint b = threadgroup_position_in_grid.z;
            const uint blocks = threadgroups_per_grid.x;
            const uint dim0 = lane * (D / SIMD_WIDTH);
            const uint main_count = keys_shape[2];
            const int last_visible = offset[0] + int(r);

            float qv[D / SIMD_WIDTH];
            const device T* q_row = queries + ((size_t(b) * ROWS + r) * HEADS + h) * D + dim0;
            for (uint i = 0; i < D / SIMD_WIDTH; i++) {
                qv[i] = float(q_row[i]) * scale[0];
            }

            const device int* picks = selected + (size_t(b) * ROWS + r) * TOP_K + block * BLOCK;
            float block_max = -INFINITY;
            float s[BLOCK];
            for (uint j = 0; j < BLOCK; j++) {
                const int idx = picks[j];
                float score = -INFINITY;
                if (idx >= 0 && idx <= last_visible) {
                    const device T* k_row = uint(idx) < main_count
                        ? keys + (size_t(b) * main_count + idx) * D + dim0
                        : tail_keys + (size_t(b) * tail_keys_shape[2] + (idx - main_count)) * D
                            + dim0;
                    float dot = 0.0f;
                    for (uint i = 0; i < D / SIMD_WIDTH; i++) {
                        dot += qv[i] * float(k_row[i]);
                    }
                    score = simd_sum(dot);
                }
                s[j] = score;
                block_max = max(block_max, score);
            }

            float acc[DV / SIMD_WIDTH];
            for (uint i = 0; i < DV / SIMD_WIDTH; i++) {
                acc[i] = 0.0f;
            }
            float sum = 0.0f;
            if (block_max > -INFINITY) {
                const uint vdim0 = lane * (DV / SIMD_WIDTH);
                for (uint j = 0; j < BLOCK; j++) {
                    if (s[j] == -INFINITY) {
                        continue;
                    }
                    const float p = fast::exp(s[j] - block_max);
                    sum += p;
                    const uint idx = uint(picks[j]);
                    const device T* v_row = idx < main_count
                        ? values + (size_t(b) * main_count + idx) * DV + vdim0
                        : tail_values + (size_t(b) * tail_values_shape[2] + (idx - main_count)) * DV
                            + vdim0;
                    for (uint i = 0; i < DV / SIMD_WIDTH; i++) {
                        acc[i] += p * float(v_row[i]);
                    }
                }
            }

            const size_t slot = ((size_t(b) * ROWS + r) * HEADS + h) * blocks + block;
            for (uint i = 0; i < DV / SIMD_WIDTH; i++) {
                partial_out[slot * DV + lane * (DV / SIMD_WIDTH) + i] = acc[i];
            }
            if (lane == 0) {
                partial_max[slot] = block_max;
                partial_sum[slot] = sum;
            }
        """

    /// One SIMD group adds the blocks of one query row and head.
    private static let combineSource = """
            const uint lane = thread_index_in_simdgroup;
            const uint slot = threadgroup_position_in_grid.x * GROUPS + simdgroup_index_in_threadgroup;
            if (slot >= SLOTS) {
                return;
            }
            float m = -INFINITY;
            for (uint k = 0; k < BLOCKS; k++) {
                m = max(m, partial_max[slot * BLOCKS + k]);
            }
            float total = 0.0f;
            float acc[DV / SIMD_WIDTH];
            for (uint i = 0; i < DV / SIMD_WIDTH; i++) {
                acc[i] = 0.0f;
            }
            for (uint k = 0; k < BLOCKS; k++) {
                const float bm = partial_max[slot * BLOCKS + k];
                if (bm == -INFINITY) {
                    continue;
                }
                const float f = fast::exp(bm - m);
                total += f * partial_sum[slot * BLOCKS + k];
                const device float* part = partial_out + (slot * BLOCKS + k) * DV + lane * (DV / SIMD_WIDTH);
                for (uint i = 0; i < DV / SIMD_WIDTH; i++) {
                    acc[i] += f * part[i];
                }
            }
            const float inv = 1.0f / total;
            for (uint i = 0; i < DV / SIMD_WIDTH; i++) {
                out[slot * DV + lane * (DV / SIMD_WIDTH) + i] = T(acc[i] * inv);
            }
        """

    private static let attendKernel = MLXFast.metalKernel(
        name: "mistral_large5_sparse_attend",
        inputNames: [
            "queries", "keys", "values", "tail_keys", "tail_values", "selected", "offset", "scale",
        ],
        outputNames: ["partial_out", "partial_max", "partial_sum"], source: attendSource,
        header: metalSimdWidthDeclaration)

    private static let combineKernel = MLXFast.metalKernel(
        name: "mistral_large5_sparse_combine",
        inputNames: ["partial_out", "partial_max", "partial_sum"], outputNames: ["out"],
        source: combineSource, header: metalSimdWidthDeclaration)

    /// Whether ``attend(queries:keys:values:tailKeys:tailValues:selected:offset:scale:)`` takes
    /// these arrays.
    static func canAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, selected: MLXArray
    ) -> Bool {
        queries.ndim == 4 && queries.dim(1) <= mostRows && queries.dim(2) <= mostHeads
            && queries.dim(-1) % metalSimdWidth == 0 && queries.dim(-1) / metalSimdWidth <= 16
            && keys.ndim == 4 && keys.dim(1) == 1 && keys.dim(-1) == queries.dim(-1)
            && values.ndim == 4 && values.dim(1) == 1 && values.dim(2) == keys.dim(2)
            && values.dim(-1) % metalSimdWidth == 0 && values.dim(-1) / metalSimdWidth <= 16
            && selected.dim(-1) % keysPerBlock == 0
            && (queries.dtype == .bfloat16 || queries.dtype == .float16)
            && keys.dtype == queries.dtype && values.dtype == queries.dtype
            && Device.defaultDevice().deviceType == .gpu
    }

    /// Attention of each query row over its selected keys, for one shared key and value head.
    ///
    /// A selected key after the row of the query, or a negative index, has no weight.
    ///
    /// - Parameters:
    ///   - queries: `[B, L, heads, D]`.
    ///   - keys: The first keys, `[B, 1, M, D]`.
    ///   - values: The first values, `[B, 1, M, Dv]`.
    ///   - tailKeys: A buffer whose first rows are the keys after `keys`, `[B, 1, C, D]`, or
    ///     `nil` when `keys` holds every key.
    ///   - tailValues: The buffer of the values beside `tailKeys`, `[B, 1, C, Dv]`.
    ///   - selected: The key positions of each row, `[B, L, topK]`, int32.
    ///   - offset: The position of the first query row.
    ///   - scale: The scale of the scores.
    /// - Returns: `[B, L, heads, Dv]` in the dtype of `queries`.
    static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, tailKeys: MLXArray? = nil,
        tailValues: MLXArray? = nil, selected: MLXArray, offset: Int, scale: Float
    ) -> MLXArray {
        let batch = queries.dim(0)
        let rows = queries.dim(1)
        let heads = queries.dim(2)
        let valueDim = values.dim(-1)
        let topK = selected.dim(-1)
        let blocks = topK / keysPerBlock
        let partials = attendKernel(
            [
                queries, keys, values, tailKeys ?? keys, tailValues ?? values,
                selected.asType(.int32), MLXArray([Int32(offset)]), MLXArray([scale]),
            ],
            template: [
                ("T", queries.dtype), ("D", queries.dim(-1)), ("DV", valueDim),
                ("HEADS", heads), ("ROWS", rows), ("TOP_K", topK), ("BLOCK", keysPerBlock),
            ],
            grid: (blocks * heads * metalSimdWidth, rows, batch),
            threadGroup: (heads * metalSimdWidth, 1, 1),
            outputShapes: [
                [batch, rows, heads, blocks, valueDim], [batch, rows, heads, blocks],
                [batch, rows, heads, blocks],
            ],
            outputDTypes: [.float32, .float32, .float32])
        let slots = batch * rows * heads
        let groups = 4
        return combineKernel(
            partials,
            template: [
                ("T", queries.dtype), ("DV", valueDim), ("BLOCKS", blocks), ("SLOTS", slots),
                ("GROUPS", groups),
            ],
            grid: ((slots + groups - 1) / groups * groups * metalSimdWidth, 1, 1),
            threadGroup: (groups * metalSimdWidth, 1, 1),
            outputShapes: [[batch, rows, heads, valueDim]],
            outputDTypes: [queries.dtype])[0]
    }
}
