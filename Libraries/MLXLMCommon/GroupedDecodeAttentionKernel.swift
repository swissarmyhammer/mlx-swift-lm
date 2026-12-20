// Copyright © 2026 Apple Inc.
//
// Two Metal kernels for the attention of one query token over a long key
// cache, for grouped-query attention with many query heads for each KV head,
// as Muse Glimmer (32 query heads, 2 KV heads, head width 128).
//
// The SDPA of MLX and ``DecodeAttentionKernel`` add each key with one dot
// product and one SIMD reduction for each query head. With 16 query heads for
// each KV head, these reductions, and not the memory, set the speed: at 100k
// keys both read the cache of Muse Glimmer at about 270 GB/s. These kernels
// read the query heads of one KV head as the rows of 8x8 SIMD-group
// matrices, thus one matrix product gives the scores of 8 heads and 8 keys.
//
// The keys can be in two parts: a main buffer and the first rows of a tail
// buffer, as ``TailBufferKVCache`` keeps them. The kernels read the two parts
// directly, thus the attention does not join them.
//
//  1. The block pass. Each threadgroup reads one block of the keys of one KV
//     head, in tiles of 8 keys. Each SIMD group takes 8 query heads and reads
//     each tile from the device memory directly. For each query
//     head, it gives the largest score, the sum of the weights, and the
//     weighted sum of the values of the block, in float32.
//  2. The combine pass. One SIMD group reads the blocks of one query head and
//     gives its attention output.

import Foundation
import MLX

/// The attention of one query token over a long key cache, for grouped-query
/// attention with 8, 16, 24 or 32 query heads for each KV head, in two Metal
/// kernels.
///
/// The kernel output is not bit-exact with the SDPA of MLX: the kernel adds
/// the keys in blocks and tiles with an online softmax, in float32, in another
/// order.
package enum GroupedDecodeAttentionKernel {

    /// The fewest cached keys the kernel reads. Below this count the SDPA of
    /// MLX costs little.
    package static let fewestKeys = 1024

    /// The query heads of one SIMD-group matrix.
    private static let matrixSide = 8

    /// The most query heads of one KV head: one SIMD group for each 8.
    private static let mostGroupHeads = 32

    /// The widest head the registers of one lane hold.
    private static let widestHead = 128

    /// The keys one block holds when the block count is not at a limit.
    ///
    /// Measured in Muse Glimmer decode (2 KV heads, 16 query heads each, width 128) on an M5
    /// Max: at 10k keys, 512 keys per block gave only 32 threadgroups, and the step was 7%
    /// slower than with the MLX SDPA. 128 keys per block made it 2% faster.
    private static let targetKeysPerBlock = 128

    /// The fewest blocks of one KV head.
    private static let fewestBlocks = 8

    /// The most threadgroups of the block pass, for all the KV heads together.
    ///
    /// More blocks than this make the combine pass longer and give no gain: at 100k keys, 128
    /// blocks for each of 2 KV heads took 0.20 ms, and 1024 blocks took 0.26 ms.
    private static let mostThreadgroups = 256

    /// The SIMD groups of one threadgroup of the combine pass.
    private static let combineSimdGroups = 4

    /// The dtypes the kernels read.
    private static let floatTypes: [DType] = [.float16, .bfloat16]

    /// The block pass. The key count is the first value of `counts`, never a
    /// template value: each template value compiles a new kernel.
    private static let blockSource = """
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint block = threadgroup_position_in_grid.x;
            const uint kv_head = threadgroup_position_in_grid.y;
            const uint b = threadgroup_position_in_grid.z;
            const uint blocks = threadgroups_per_grid.x;
            const uint kv_heads = threadgroups_per_grid.y;
            const uint key_count = uint(counts[0]);
            const uint main_count = keys_shape[2];
            const uint tail_rows = tail_keys_shape[2];
            const uint per_block = ((key_count + blocks - 1) / blocks + 7) / 8 * 8;
            const uint first_key = min(key_count, block * per_block);
            const uint end_key = min(key_count, first_key + per_block);

            // The place of the two elements of this lane in an 8x8 matrix: row `fm`, columns
            // `fn` and `fn + 1`.
            const short qid = lane / 4;
            const short fm = (qid & 4) + ((lane / 2) % 4);
            const short fn = (qid & 2) * 2 + (lane % 2) * 2;

            // The transposed queries of the 8 heads of this SIMD group: row = dimension,
            // column = head.
            const device T* q_rows =
                queries + ((size_t(b) * kv_heads + kv_head) * GROUP + sg * 8) * D;
            simdgroup_float8x8 q_t[D / 8];
            simdgroup_float8x8 out[D / 8];
            UNROLL_FULL for (uint d = 0; d < D / 8; d++) {
                q_t[d].thread_elements()[0] = float(q_rows[fn * D + d * 8 + fm]) * scale[0];
                q_t[d].thread_elements()[1] = float(q_rows[(fn + 1) * D + d * 8 + fm]) * scale[0];
                out[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            float row_max = -INFINITY;
            float row_sum = 0.0f;
            threadgroup float p_all[(GROUP / 8) * 64];
            threadgroup float* p_tile = p_all + sg * 64;

            const size_t main_base = (size_t(b) * kv_heads + kv_head) * main_count;
            const size_t tail_base = (size_t(b) * kv_heads + kv_head) * tail_rows;
            for (uint tile = first_key; tile < end_key; tile += 8) {
                // The key row of this lane: row `fm` of the tile.
                const uint key = tile + fm;
                const bool live = key < end_key;
                const uint read_key = live ? key : tile;
                const device T* k_row = read_key < main_count
                    ? keys + (main_base + read_key) * D
                    : tail_keys + (tail_base + read_key - main_count) * D;
                const device T* v_row = read_key < main_count
                    ? values + (main_base + read_key) * D
                    : tail_values + (tail_base + read_key - main_count) * D;

                // The transposed scores: row = key, column = head.
                simdgroup_float8x8 s_t = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                UNROLL_FULL for (uint d = 0; d < D / 8; d++) {
                    simdgroup_float8x8 k_frag;
                    k_frag.thread_elements()[0] = float(k_row[d * 8 + fn]);
                    k_frag.thread_elements()[1] = float(k_row[d * 8 + fn + 1]);
                    simdgroup_multiply_accumulate(s_t, k_frag, q_t[d], s_t);
                }
                // A key past the block has no weight.
                if (!live) {
                    s_t.thread_elements()[0] = -INFINITY;
                    s_t.thread_elements()[1] = -INFINITY;
                }
                // Store the scores as row = head, column = key.
                simdgroup_store(s_t, p_tile, 8, ulong2(0, 0), true);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                // The online softmax of head `fm`; the four lanes of a row read all eight
                // scores and each writes its own two columns.
                float tile_max = -INFINITY;
                UNROLL_FULL for (uint j = 0; j < 8; j++) {
                    tile_max = max(tile_max, p_tile[fm * 8 + j]);
                }
                const float new_max = max(row_max, tile_max);
                const float factor = fast::exp(row_max - new_max);
                float tile_sum = 0.0f;
                UNROLL_FULL for (uint j = 0; j < 8; j++) {
                    tile_sum += fast::exp(p_tile[fm * 8 + j] - new_max);
                }
                const float p0 = fast::exp(p_tile[fm * 8 + fn] - new_max);
                const float p1 = fast::exp(p_tile[fm * 8 + fn + 1] - new_max);
                row_sum = row_sum * factor + tile_sum;
                row_max = new_max;

                // The weights: row = head, column = key.
                simdgroup_float8x8 p_frag;
                p_frag.thread_elements()[0] = p0;
                p_frag.thread_elements()[1] = p1;
                simdgroup_barrier(mem_flags::mem_threadgroup);

                // The values: row = key `fm`, columns = dimensions.
                UNROLL_FULL for (uint d = 0; d < D / 8; d++) {
                    out[d].thread_elements()[0] *= factor;
                    out[d].thread_elements()[1] *= factor;
                    simdgroup_float8x8 v_frag;
                    v_frag.thread_elements()[0] = live ? float(v_row[d * 8 + fn]) : 0.0f;
                    v_frag.thread_elements()[1] = live ? float(v_row[d * 8 + fn + 1]) : 0.0f;
                    simdgroup_multiply_accumulate(out[d], p_frag, v_frag, out[d]);
                }
            }

            const size_t slot =
                ((size_t(b) * kv_heads + kv_head) * blocks + block) * GROUP + sg * 8 + fm;
            UNROLL_FULL for (uint d = 0; d < D / 8; d++) {
                partials[slot * D + d * 8 + fn] = out[d].thread_elements()[0];
                partials[slot * D + d * 8 + fn + 1] = out[d].thread_elements()[1];
            }
            if (fn == 0) {
                largest_scores[slot] = row_max;
                weight_totals[slot] = row_sum;
            }
        """

    /// The combine pass: one SIMD group for each query head.
    private static let combineSource = """
            const uint lane = thread_index_in_simdgroup;
            const uint head_slot =
                threadgroup_position_in_grid.x * COMBINE_GROUPS + simdgroup_index_in_threadgroup;
            const uint blocks = partials_shape[2];
            const uint heads = partials_shape[0] * partials_shape[1] * GROUP;
            if (head_slot >= heads) {
                return;
            }
            // `head_slot` is (b, kv_head, g); the block results are (b, kv_head, block, g).
            const uint g = head_slot % GROUP;
            const uint kv = head_slot / GROUP;
            float m = -INFINITY;
            for (uint k = 0; k < blocks; k++) {
                m = max(m, largest_scores[(kv * blocks + k) * GROUP + g]);
            }
            float total = 0.0f;
            float acc[D / 32];
            for (uint i = 0; i < D / 32; i++) {
                acc[i] = 0.0f;
            }
            for (uint k = 0; k < blocks; k++) {
                const size_t slot = (kv * blocks + k) * GROUP + g;
                const float bm = largest_scores[slot];
                if (bm == -INFINITY) {
                    continue;
                }
                const float f = fast::exp(bm - m);
                total += f * weight_totals[slot];
                for (uint i = 0; i < D / 32; i++) {
                    acc[i] += f * partials[slot * D + lane + 32 * i];
                }
            }
            const float inv = 1.0f / total;
            for (uint i = 0; i < D / 32; i++) {
                out[size_t(head_slot) * D + lane + 32 * i] = T(acc[i] * inv);
            }
        """

    private static let blockKernel = MLXFast.metalKernel(
        name: "grouped_decode_attention_blocks",
        inputNames: [
            "queries", "keys", "values", "tail_keys", "tail_values", "counts", "scale",
        ],
        outputNames: ["partials", "largest_scores", "weight_totals"], source: blockSource,
        header: "#define UNROLL_FULL _Pragma(\"clang loop unroll(full)\")\n")

    private static let combineKernel = MLXFast.metalKernel(
        name: "grouped_decode_attention_combine",
        inputNames: ["partials", "largest_scores", "weight_totals"], outputNames: ["out"],
        source: combineSource)

    /// Tells if the kernels read this call: one query token, 8 to 32 query
    /// heads (a multiple of 8) for each KV head, a head width of 32 to 128 (a
    /// multiple of 32), float16 or bfloat16, and at least ``fewestKeys`` keys.
    ///
    /// - Parameters:
    ///   - queries: `[B, heads, 1, D]`.
    ///   - keys: The first keys, `[B, kvHeads, M, D]`.
    ///   - values: The first values, of the shape of `keys`.
    ///   - keyCount: All the keys, the main part and the tail.
    package static func canRun(queries: MLXArray, keys: MLXArray, values: MLXArray, keyCount: Int)
        -> Bool
    {
        guard Device.defaultDevice().deviceType == .gpu, queries.ndim == 4, keys.ndim == 4,
            values.shape == keys.shape, queries.dim(2) == 1, keyCount >= fewestKeys,
            queries.dim(0) == keys.dim(0), queries.dim(3) == keys.dim(3),
            keys.dim(1) > 0, queries.dim(1) % keys.dim(1) == 0,
            floatTypes.contains(queries.dtype), keys.dtype == queries.dtype,
            values.dtype == queries.dtype
        else { return false }
        let group = queries.dim(1) / keys.dim(1)
        let width = queries.dim(3)
        return group % matrixSide == 0 && group <= mostGroupHeads && width % 32 == 0
            && width <= widestHead
    }

    /// The number of blocks of one KV head: the power of two at or below
    /// `keys / targetKeysPerBlock`, at least ``fewestBlocks``. All the KV heads together get at
    /// most ``mostThreadgroups`` blocks, unless that is fewer than ``fewestBlocks`` for each.
    ///
    /// A power of two keeps the count the same for many decode steps, thus the partial outputs
    /// keep their shape.
    static func blockCount(keys: Int, kvHeads: Int) -> Int {
        func powerOfTwo(atOrBelow value: Int) -> Int {
            let value = max(value, 1)
            return 1 << (Int.bitWidth - 1 - value.leadingZeroBitCount)
        }
        let wanted = powerOfTwo(atOrBelow: keys / targetKeysPerBlock)
        let most = powerOfTwo(atOrBelow: mostThreadgroups / max(kvHeads, 1))
        return max(min(wanted, most), fewestBlocks)
    }

    /// The attention of one query token over the keys and values of a cache.
    ///
    /// - Parameters:
    ///   - queries: `[B, heads, 1, D]`, with the heads of each KV head side by side.
    ///   - keys: The first keys, `[B, kvHeads, M, D]`.
    ///   - values: The first values, `[B, kvHeads, M, D]`.
    ///   - tailKeys: A buffer whose first rows are the keys after `keys`,
    ///     `[B, kvHeads, C, D]`, or `nil` when `keys` holds every key.
    ///   - tailValues: The buffer of the values beside `tailKeys`.
    ///   - keyCount: All the keys: the rows of `keys` and the used rows of
    ///     the tail.
    ///   - scale: The factor of each score before the softmax.
    /// - Returns: `[B, heads, 1, D]` in the dtype of `queries`.
    package static func attention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, tailKeys: MLXArray? = nil,
        tailValues: MLXArray? = nil, keyCount: Int, scale: Float
    ) -> MLXArray {
        precondition(
            keyCount <= keys.dim(2) + (tailKeys?.dim(2) ?? 0), "the keys are in the two parts")
        let batch = queries.dim(0)
        let heads = queries.dim(1)
        let width = queries.dim(3)
        let kvHeads = keys.dim(1)
        let group = heads / kvHeads
        let blocks = blockCount(keys: keyCount, kvHeads: kvHeads)
        let simdGroups = group / matrixSide
        let results = blockKernel(
            [
                queries, keys, values, tailKeys ?? keys, tailValues ?? values,
                MLXArray([Int32(keyCount)]), MLXArray([scale]),
            ],
            template: [("T", queries.dtype), ("D", width), ("GROUP", group)],
            grid: (blocks * simdGroups * 32, kvHeads, batch),
            threadGroup: (simdGroups * 32, 1, 1),
            outputShapes: [
                [batch, kvHeads, blocks, group, width], [batch, kvHeads, blocks, group],
                [batch, kvHeads, blocks, group],
            ],
            outputDTypes: [.float32, .float32, .float32])
        let slots = batch * heads
        return combineKernel(
            results,
            template: [
                ("T", queries.dtype), ("D", width), ("GROUP", group),
                ("COMBINE_GROUPS", combineSimdGroups),
            ],
            grid: (
                (slots + combineSimdGroups - 1) / combineSimdGroups * combineSimdGroups * 32, 1, 1
            ),
            threadGroup: (combineSimdGroups * 32, 1, 1),
            outputShapes: [[batch, heads, 1, width]],
            outputDTypes: [queries.dtype])[0]
    }
}
