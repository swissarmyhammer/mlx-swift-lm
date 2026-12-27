//
//  Qwen4ExpBlockTopKKernel.swift
//  mlx-swift-lm
//
//  The top key blocks of each query of the QSA indexer of qwen4_exp in one dispatch, instead of
//  a full sort of every block score.
//

import Foundation
import MLX
import MLXLMCommon

/// The top blocks of each query of the QSA indexer of qwen4_exp in one Metal dispatch.
///
/// The indexer picks, for each query, the `k` blocks of the highest score among the blocks
/// complete before it. MLX runs `argPartition` as a full merge sort, which over the tens of
/// thousands of blocks of a long context takes several dispatches of a few threadgroups each,
/// and its cost grows with the context. This kernel selects the `k` blocks of each row in one
/// threadgroup: a radix select over a 64-bit key, then a bitonic sort of the `k` picks.
///
/// It gives the blocks of
/// `argPartition(-which(visible, scores, -inf), kth: k - 1)[..., ..<k]` in the same order, bit
/// for bit. MLX runs that partition as a stable merge sort (`sort.h` takes the right element
/// only when it is strictly less), so its first `k` slots hold the blocks in descending score,
/// ties in ascending block index, a block that is not visible as `-inf`, and NaN after
/// everything. The kernel keys each block on the monotone bits of its score above the
/// complement of its index, so every key is distinct and the descending key order is that
/// order: `±0` map to one key, `-inf` to the key of `-inf`, and NaN below it.
enum Qwen4ExpBlockTopKKernel {
    /// The threads of the one threadgroup of each row.
    static let threadsPerRow = 1024

    /// The most picks of a row, which the threadgroup sorts in its memory: 16 KiB of 64-bit
    /// keys.
    static let mostPicks = 2048

    /// The most blocks of a row: a block index must fit the 32 low bits of a key.
    static let mostBlocks = Int(Int32.max)

    /// Whether the kernel can pick `k` blocks among `blocks`.
    ///
    /// - Parameters:
    ///   - k: The picks of each row.
    ///   - blocks: The blocks of each row.
    /// - Returns: Whether ``topBlocks(scores:completeBlocks:k:)`` runs the call.
    static func canRun(k: Int, blocks: Int) -> Bool {
        k > 0 && k <= mostPicks && k <= blocks && blocks <= mostBlocks
    }

    /// The `k` blocks of each row of `scores` of the highest score among the first
    /// `completeBlocks` of its row, in the order of a stable descending sort.
    ///
    /// - Parameters:
    ///   - scores: The block scores, shape `[batch, tokens, blocks]`, float32.
    ///   - completeBlocks: The visible blocks of each row, shape `[batch, tokens]`, int32. A row
    ///     that sees fewer than `k` blocks picks hidden blocks after its visible ones.
    ///   - k: The picks of each row, which ``canRun(k:blocks:)`` accepts.
    /// - Returns: The picked blocks, shape `[batch, tokens, k]`, int32.
    static func topBlocks(scores: MLXArray, completeBlocks: MLXArray, k: Int) -> MLXArray {
        preconditionOnResults(
            canRun(k: k, blocks: scores.dim(-1)), "the kernel picks at most \(mostPicks) blocks")
        preconditionOnResults(scores.dtype == .float32, "the block scores are float32")
        let rows = scores.dim(0) * scores.dim(1)
        // The picks rounded up to a power of two, the length of the bitonic sort.
        let sortedPicks = k == 1 ? 1 : 1 << (Int.bitWidth - (k - 1).leadingZeroBitCount)
        return kernel(
            [scores, completeBlocks.asType(.int32)],
            template: [
                ("K_", k), ("KP_", sortedPicks), ("THREADS_", threadsPerRow),
            ],
            grid: (threadsPerRow, rows, 1),
            threadGroup: (threadsPerRow, 1, 1),
            outputShapes: [[scores.dim(0), scores.dim(1), k]],
            outputDTypes: [.int32])[0]
    }

    /// The kernel: one threadgroup per row. The count of blocks is read from the shape of the
    /// scores, so the growing context does not compile a kernel for each count.
    private static let kernel = MLXFast.metalKernel(
        name: "qwen4exp_block_topk",
        inputNames: ["scores", "complete_blocks"],
        outputNames: ["top"],
        source: source, header: header)

    /// The Metal helpers of ``kernel``.
    private static let header = """
        // The key of block j of score v: the monotone bits of the score above the complement
        // of j, so that the descending key order is the stable descending order of the
        // scores. The caller passes -inf for a block that is not visible; NaN keys below it.
        inline ulong qwen4exp_block_key(float v, uint j) {
            uint b = (v == 0.0f) ? 0u : as_type<uint>(v);
            uint mono = isnan(v) ? 0u : (b ^ ((uint)(((int)b) >> 31) | 0x80000000u));
            return (((ulong)mono) << 32) | (ulong)(0xFFFFFFFFu - j);
        }
        """

    /// The Metal body of ``kernel``.
    private static let source = """
        const uint row = threadgroup_position_in_grid.y;
        const uint t = thread_position_in_threadgroup.x;
        const uint n = (uint)scores_shape[2];
        // MLX binds a small input as a constant buffer and a large one as a device buffer, so
        // the scores are read by index and never through a pointer of one address space.
        const size_t row_start = (size_t)row * n;
        const uint visible = (uint)max(complete_blocks[row], 0);

        threadgroup atomic_uint histogram[256];
        threadgroup uint chosen[3];
        threadgroup ulong picks[KP_];
        threadgroup atomic_uint pick_count;

        // Radix select, eight bits at a time from the top: the keys at or above the threshold
        // prefix are the picks.
        ulong prefix = 0;
        ulong mask = 0;
        uint need = K_;
        for (int shift = 56; shift >= 0; shift -= 8) {
            for (uint i = t; i < 256; i += THREADS_) {
                atomic_store_explicit(&histogram[i], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = t; j < n; j += THREADS_) {
                ulong key = qwen4exp_block_key(
                    j < visible ? scores[row_start + j] : -INFINITY, j);
                if ((key & mask) == prefix) {
                    atomic_fetch_add_explicit(
                        &histogram[(uint)(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                uint above = 0;
                int bin = 255;
                for (; bin > 0; --bin) {
                    uint count = atomic_load_explicit(&histogram[bin], memory_order_relaxed);
                    if (above + count >= need) {
                        break;
                    }
                    above += count;
                }
                uint count = atomic_load_explicit(&histogram[bin], memory_order_relaxed);
                chosen[0] = (uint)bin;
                chosen[1] = need - above;
                chosen[2] = count == need - above ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= ((ulong)chosen[0]) << shift;
            mask |= ((ulong)0xFFu) << shift;
            need = chosen[1];
            bool done = chosen[2] != 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (done) {
                break;
            }
        }

        // The picks, in any order, then the padding of the sort below every key.
        if (t == 0) {
            atomic_store_explicit(&pick_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = t; j < n; j += THREADS_) {
            ulong key = qwen4exp_block_key(
                j < visible ? scores[row_start + j] : -INFINITY, j);
            if ((key & mask) >= prefix) {
                uint slot = atomic_fetch_add_explicit(&pick_count, 1u, memory_order_relaxed);
                if (slot < K_) {
                    picks[slot] = key;
                }
            }
        }
        for (uint i = K_ + t; i < KP_; i += THREADS_) {
            picks[i] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Bitonic sort of the picks, descending.
        for (uint size = 2; size <= KP_; size <<= 1) {
            for (uint stride = size >> 1; stride > 0; stride >>= 1) {
                for (uint i = t; i < KP_ / 2; i += THREADS_) {
                    uint low = 2 * stride * (i / stride) + (i % stride);
                    uint high = low + stride;
                    bool descending = (low & size) == 0;
                    ulong a = picks[low];
                    ulong b = picks[high];
                    if ((a < b) == descending) {
                        picks[low] = b;
                        picks[high] = a;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (uint i = t; i < K_; i += THREADS_) {
            top[(size_t)row * K_ + i] = (int)(0xFFFFFFFFu - (uint)(picks[i] & 0xFFFFFFFFul));
        }
        """
}
