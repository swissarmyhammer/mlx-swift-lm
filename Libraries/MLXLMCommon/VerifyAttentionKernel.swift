// Copyright © 2026 Apple Inc.
//
// Two Metal kernels for the attention of the few query tokens of a
// speculative verify over a long key cache, for grouped-query attention with a
// head width of 256, as Qwen3.8 (24 query heads, 4 KV heads).
//
// The SDPA of MLX reads a verify of 2 to 5 tokens with its vector kernel,
// which gives one SIMD group to each query head and each token, and adds the
// keys one dot product and one SIMD reduction at a time. Its cost grows with
// the tokens times the keys: at a 100k context each token past the first adds
// about 6 ms over the 16 full-attention layers of Qwen3.8, one more read of the
// whole cache. These kernels read each key tile once for every token and
// every query head of one KV head, as 8x8 SIMD-group matrices. Each row of a
// matrix is one token of one query head, thus a verify takes only the matrices
// its rows fill, and a short verify costs less than a long one. At 32k and
// 100k keys a verify of 2 tokens costs about one decode step over the same
// cache, and a verify of 3 or 4 tokens about 1.4 times one.
//
// A verify of more token rows than the vector kernel of MLX reads, 6 to 8
// Qwen3.8 tokens on an M3 or later, takes the split SDPA kernel of MLX
// (#4723), which runs it faster; the route keeps the SDPA of MLX for it.
//
//  1. The block pass. ``PrefillAttentionKernel`` shares its threadgroup layout
//     and its online softmax: a threadgroup reads one block of the keys for
//     the token rows of the query heads of one KV head, and gives, for each
//     token row of each head, the largest score, the sum of the weights, and
//     the weighted sum of the values, in float32. A verify with a mask array,
//     as the QSA indexer of qwen4_exp gives one past its budget
//     (``AttentionKeyMask``), takes the block pass that reads the mask and
//     reads only the key tiles that hold a key the mask keeps.
//  2. The combine pass of ``DecodeAttentionKernel``. Each threadgroup reads the
//     blocks of one token row of one query head and gives its attention
//     output.

import Foundation
import MLX

/// The attention of the few query tokens of a speculative verify over a long
/// key cache, for grouped-query attention with a head width of 256, in two
/// Metal kernels.
///
/// The kernel output is not bit-exact with the SDPA of MLX: the kernel adds
/// the keys in blocks and tiles with an online softmax, in float32, in another
/// order. Its value product reads the softmax weights in float32, as the split
/// SDPA kernel of MLX does for a verify of 6 to 8 Qwen3.8 tokens.
package enum VerifyAttentionKernel {

    /// The fewest query tokens the kernel reads. One token keeps the route of
    /// ``DecodeAttentionKernel``.
    static let fewestQueries = 2

    /// The most query tokens the kernel reads: the token rows of one
    /// SIMD-group matrix.
    static let mostQueries = 8

    /// The number of keys one block holds when the block count is not at a
    /// limit.
    private static let targetKeysPerBlock = 2048

    /// The fewest blocks of one KV head.
    private static let fewestBlocks = 4

    /// The most blocks of one KV head. More blocks write more block results
    /// for the combine pass to read, one row of `headDim` numbers for each
    /// token row of each query head.
    private static let mostBlocks = 16

    /// The fewest keys from which the split SDPA of MLX runs a bfloat16
    /// verify faster than these kernels, where MLX runs it
    /// (``splitSDPAIsFaster(tokens:queryHeads:kvHeads:keys:dtype:gpu:)``).
    ///
    /// Over the 16 full-attention layers of Qwen3.8 on the M5
    /// (`Qwen38VerifyRouteProfileTests`, Release, two runs), these kernels
    /// took 1.41-1.44 times the time of the split SDPA at 6 to 8 tokens over
    /// 2k keys, 1.67-1.83 times at 4k and 8k, and 1.52-1.84 times at 16k,
    /// 32k and 100k. At 1k keys the two runs disagreed at 6 tokens (0.72 and
    /// 1.10 times), thus 1k keys keep these kernels. The split SDPA has the
    /// accuracy of these kernels (task ^x79eqyj).
    static let splitSDPAFewestKeys = 2048

    /// The most query tokens the split SDPA kernel of MLX reads.
    private static let splitSDPAMostTokens = 8

    /// The most token rows of one KV head (tokens times query heads per KV
    /// head) that the split SDPA kernel of MLX reads.
    private static let splitSDPAMostRows = 128

    /// The most query heads of one KV head for which the split SDPA of MLX
    /// measured faster: the 6 of Qwen3.8. A wider group keeps these kernels:
    /// at the 12 of `qwen4_exp` (24/2, and 12/1 on a tensor-parallel rank),
    /// these kernels took 1/1.05-1/1.08 the time of the SDPA of MLX for the
    /// gathered verify rows past the indexer budget (task ^1fryext).
    static let splitSDPAMostHeadGroup = 6

    /// The token rows of one KV head that the vector SDPA kernel of MLX
    /// reads on an M3 or later; MLX gives a verify of more rows to its split
    /// kernel.
    private static let vectorSDPARows = 32

    /// The token rows of one KV head that the vector SDPA kernel of MLX
    /// reads before the M3.
    private static let vectorSDPARowsBeforeM3 = 8

    /// The GPU generation of the M3.
    private static let m3Generation = 15

    /// The query heads of one KV head of Qwen3.8, which one threadgroup reads
    /// whole: at most 12 SIMD groups hold them, and their key tiles and the
    /// score exchange still fit in 32 KB of threadgroup memory.
    private static let wholeKVHeadGroup = 6

    /// The query heads one threadgroup of ``PrefillAttentionKernel`` reads.
    private static let prefillHeadGroup = 3

    /// The block results of one block: the weighted values, the largest
    /// score and the sum of the weights of each token row.
    ///
    /// The largest score of a token row with no key in the block is the
    /// lowest float, thus its block takes no weight in the combine pass. The
    /// online softmax keeps scores in base 2; the combine pass reads them in
    /// natural-log units. ``QuantizedKVAttentionKernel`` shares it.
    static let resultSource = """
        if (!loader && realRow) {
            uint block = threadgroup_position_in_grid.z;
            size_t row = ((size_t(sequence) * queryHeads + queryHead) * queryCount + token)
                * threadgroups_per_grid.z + block;
            UNROLL_FULL for (int d = 0; d < dimFrags; d++) {
                UNROLL_FULL for (int e = 0; e < elementsPerLane; e++) {
                    partials[row * DIM + dimFirst + d * matrixSide + at.x + e] =
                        out[d].thread_elements()[e];
                }
            }
            if (dimFirst == 0 && at.x == 0) {
                largestScores[row] = rowMax == maskedScore
                    ? -metal::numeric_limits<float>::max() : rowMax * M_LN2_F;
                weightTotals[row] = rowSum;
            }
        }
        """

    /// The key range of a threadgroup: block `z` of `blockKeys` keys of the
    /// keys its token rows read. ``QuantizedKVAttentionKernel`` shares it.
    static let blockRangeSource = """
        int loopFirst = int(threadgroup_position_in_grid.z) * blockKeys[0];
        int loopEnd = min(keyEnd, loopFirst + blockKeys[0]);

        """

    /// The key mask part of a block pass with a mask array: the key mask
    /// reader of the query heads and the token rows of the threadgroup.
    private static let keyMaskSource = """

        auto keyMask = key_mask(
            mask, mask_strides, sequence, kvHead * GQA + (place % headGroups) * THREADGROUP_HEADS,
            THREADGROUP_HEADS, firstToken, min(TOKENS, queryCount - firstToken));

        """

    /// The source of a block pass of one mask form, which
    /// ``QuantizedKVAttentionKernel`` shares: the layout of
    /// ``PrefillAttentionKernel``, a rows part, the key mask part of the
    /// form, the queries, the key range of the block, the loop of the form
    /// and the block results.
    ///
    /// - Parameters:
    ///   - rows: The rows part, which sets the tile readers `keyRows` and
    ///     `valueRows` and the flag `wide` of their loads.
    ///   - form: The mask form of the kernel. A kernel of the
    ///     ``AttentionMaskForm/array`` form reads its mask array from the
    ///     input `mask`.
    /// - Returns: The kernel source.
    static func blockPassSource(rows: String, form: AttentionMaskForm) -> String {
        PrefillAttentionKernel.layoutSource + rows + form.keyMaskSource(keyMaskSource)
            + PrefillAttentionKernel.querySource + blockRangeSource + form.verifyLoopSource
            + resultSource
    }

    /// The block pass kernel of a call with a causal mask or no mask.
    private static let flagBlockKernel = makeBlockKernel(.flag)

    /// The block pass kernel of a call with a mask array.
    private static let maskedBlockKernel = makeBlockKernel(.array)

    /// The block pass kernel of one mask form. It reads the strides of the
    /// queries, the keys, the values and the mask, so a cache slice and a
    /// broadcast mask reach it with no copy.
    private static func makeBlockKernel(_ form: AttentionMaskForm) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "\(form.namePrefix)verify_attention_blocks",
            inputNames: DecodeAttentionKernel.BlockPass.inputNames(
                cache: ["keys", "values"], form: form),
            outputNames: DecodeAttentionKernel.BlockPass.outputNames,
            source: blockPassSource(rows: PrefillAttentionKernel.tileRowsSource, form: form),
            header: PrefillAttentionKernel.header,
            ensureRowContiguous: false)
    }

    /// The block pass kernel of one mask form.
    private static func blockKernel(for form: AttentionMaskForm) -> MLXFast.MLXFastKernel {
        switch form {
        case .flag: flagBlockKernel
        case .array: maskedBlockKernel
        }
    }

    /// Tells if the kernels run one attention call: the threadgroup layout of
    /// ``PrefillAttentionKernel`` holds its shapes, it has
    /// ``fewestQueries`` to ``mostQueries`` query tokens over at least
    /// ``DecodeAttentionKernel/fewestKeys`` keys, and its mask is causal, no
    /// mask, or a mask array that ``AttentionKeyMask`` reads.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The keys, shape `(batch, kvHeads, keys, headDim)`.
    ///   - values: The values, of the shape of `keys`.
    ///   - mask: The mask of the call.
    /// - Returns: True when the kernels run the call.
    static func canRun(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> Bool {
        PrefillAttentionKernel.layoutHolds(queries: queries, keys: keys, values: values)
            && (fewestQueries ... mostQueries).contains(queries.dim(HeadRowsAxis.row))
            && keys.dim(HeadRowsAxis.row) >= DecodeAttentionKernel.fewestKeys
            && AttentionCallMask(mask, queries: queries, keyCount: keys.dim(HeadRowsAxis.row))
                != nil
    }

    /// Tells if the split SDPA of MLX runs a verify faster than these
    /// kernels: MLX runs its split kernel for the call, as it decides in
    /// `use_split`, and the call reads at least ``splitSDPAFewestKeys`` keys.
    ///
    /// MLX runs the split kernel for up to 8 tokens whose token rows of one
    /// KV head pass the rows of its vector kernel (32 on an M3 or later, 8
    /// before) and stay at most 128, over more than one KV head, or over one
    /// KV head on the neural accelerators. Float32 over one KV head keeps
    /// these kernels: MLX reads it there only in TF32, a setting of the
    /// process this route does not read. The head width of 256, a causal
    /// mask or no mask, and the keys of ``canRun(queries:keys:values:mask:)``
    /// hold the other conditions of `use_split`.
    ///
    /// - Parameters:
    ///   - tokens: The query tokens of the verify.
    ///   - queryHeads: The number of query heads.
    ///   - kvHeads: The number of KV heads, which divides `queryHeads`.
    ///   - keys: The number of cached keys the verify reads.
    ///   - dtype: The dtype of the queries.
    ///   - gpu: The GPU that runs the call, or `nil` for another device.
    /// - Returns: True when the split SDPA of MLX runs the verify faster.
    static func splitSDPAIsFaster(
        tokens: Int, queryHeads: Int, kvHeads: Int, keys: Int, dtype: DType,
        gpu: GPUArchitecture?
    ) -> Bool {
        guard let gpu, kvHeads > 0, queryHeads % kvHeads == 0 else { return false }
        let rows = tokens * (queryHeads / kvHeads)
        let vectorRows = gpu.generation < m3Generation ? vectorSDPARowsBeforeM3 : vectorSDPARows
        let splitReadsTheHeads = kvHeads > 1 || (gpu.hasNeuralAccelerators && dtype != .float32)
        return tokens <= splitSDPAMostTokens && rows > vectorRows && rows <= splitSDPAMostRows
            && queryHeads / kvHeads <= splitSDPAMostHeadGroup && splitReadsTheHeads
            && keys >= splitSDPAFewestKeys
    }

    /// Tells if the split SDPA of MLX runs the verify of `queries` over
    /// `keys` faster than these kernels on the GPU of the default device.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The keys, shape `(batch, kvHeads, keys, headDim)`.
    /// - Returns: True when
    ///   ``splitSDPAIsFaster(tokens:queryHeads:kvHeads:keys:dtype:gpu:)``
    ///   holds for the call.
    private static func splitSDPAIsFaster(queries: MLXArray, keys: MLXArray) -> Bool {
        splitSDPAIsFaster(
            tokens: queries.dim(HeadRowsAxis.row), queryHeads: queries.dim(HeadRowsAxis.head),
            kvHeads: keys.dim(HeadRowsAxis.head), keys: keys.dim(HeadRowsAxis.row),
            dtype: queries.dtype, gpu: GPUArchitecture.current)
    }

    /// The number of blocks the keys of one KV head make: the power of two
    /// at or below `keys / 2048`, from 4 to 16 blocks. More, shorter blocks
    /// measured slower: each writes block results for the combine pass.
    ///
    /// - Parameter keys: The number of cached keys, 1 or more.
    /// - Returns: The block count.
    static func blockCount(keys: Int) -> Int {
        DecodeAttentionKernel.blockCount(
            keys: keys, targetKeysPerBlock: targetKeysPerBlock, fewest: fewestBlocks,
            most: mostBlocks)
    }

    /// The query heads one threadgroup reads: every query head of its KV
    /// head when they make ``wholeKVHeadGroup`` heads, thus each key tile is
    /// read once, else the head group of ``PrefillAttentionKernel``.
    ///
    /// - Parameters:
    ///   - queryHeads: The number of query heads.
    ///   - kvHeads: The number of KV heads, which divides `queryHeads`.
    /// - Returns: The query heads of one threadgroup.
    static func headsPerThreadgroup(queryHeads: Int, kvHeads: Int) -> Int {
        let group = queryHeads / kvHeads
        return group % wholeKVHeadGroup == 0 ? wholeKVHeadGroup : prefillHeadGroup
    }

    /// The attention output of each query token over the keys.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The keys, shape `(batch, kvHeads, keys, headDim)`. A slice
    ///     of the first rows of a larger cache buffer reaches the kernel with
    ///     no copy.
    ///   - values: The values, of the shape of `keys`.
    ///   - scale: The factor each score takes before the softmax.
    ///   - causal: True when query `t` reads only the keys up to key
    ///     `keys - tokens + t`, the causal mask of MLX.
    ///   - blocks: The block count; ``blockCount(keys:)`` when it is not
    ///     given.
    /// - Returns: The attention output, of the shape and the dtype of
    ///   `queries`.
    static func attention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, causal: Bool,
        blocks: Int? = nil
    ) -> MLXArray {
        DecodeAttentionKernel.combine(
            blockResults(
                queries: queries, keys: keys, values: values, scale: scale, causal: causal,
                blocks: blocks),
            like: queries)
    }

    /// The block pass alone: the block results that the combine pass of
    /// ``DecodeAttentionKernel`` reads.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The keys, shape `(batch, kvHeads, keys, headDim)`.
    ///   - values: The values, of the shape of `keys`.
    ///   - scale: The factor each score takes before the softmax.
    ///   - causal: True for the causal mask of MLX.
    ///   - blocks: The block count; ``blockCount(keys:)`` when it is not
    ///     given.
    /// - Returns: The weighted values, shape `(rows, blocks, headDim)`, the
    ///   largest scores and the weight sums, shape `(rows, blocks)`, in
    ///   float32.
    static func blockResults(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, causal: Bool,
        blocks: Int? = nil
    ) -> [MLXArray] {
        preconditionOnResults(
            canRun(queries: queries, keys: keys, values: values, mask: causal ? .causal : .none),
            "the verify attention kernel cannot read queries \(queries.shape) "
                + "over keys \(keys.shape)")
        return blockResults(
            flagBlockKernel, queries: queries, keys: keys, cache: [keys, values], scale: scale,
            causal: causal, blocks: blocks)
    }

    /// The attention output of each query token over the keys that a mask
    /// keeps.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The keys, shape `(batch, kvHeads, keys, headDim)`. A slice
    ///     of the first rows of a larger cache buffer reaches the kernel with
    ///     no copy.
    ///   - values: The values, of the shape of `keys`.
    ///   - scale: The factor each score takes before the softmax.
    ///   - mask: A causal mask, no mask, or a mask array that
    ///     ``AttentionKeyMask`` reads.
    /// - Returns: The attention output, of the shape and the dtype of
    ///   `queries`.
    static func attention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        guard canRun(queries: queries, keys: keys, values: values, mask: mask),
            let callMask = AttentionCallMask(
                mask, queries: queries, keyCount: keys.dim(HeadRowsAxis.row))
        else {
            preconditionFailure(
                "the verify attention kernel cannot read queries \(queries.shape) "
                    + "over keys \(keys.shape)")
        }
        return DecodeAttentionKernel.combine(
            blockResults(
                blockKernel(for: callMask.form), queries: queries, keys: keys,
                cache: [keys, values] + callMask.arrays, scale: scale,
                causal: callMask.isCausal, blocks: nil),
            like: queries)
    }

    /// The block pass of a kernel built by ``blockPassSource(rows:form:)``,
    /// which ``QuantizedKVAttentionKernel`` shares.
    ///
    /// - Parameters:
    ///   - kernel: The block pass kernel. Its inputs are the queries, the
    ///     arrays of `cache`, the score factor and the keys of one block.
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The array whose first three axes give the sequences, the KV
    ///     heads and the keys of the cache.
    ///   - cache: The arrays the rows part and the key mask part of the
    ///     kernel read, in the order of the kernel inputs.
    ///   - scale: The factor each score takes before the softmax.
    ///   - causal: True for the causal mask of MLX.
    ///   - blocks: The block count; ``blockCount(keys:)`` when it is not
    ///     given.
    /// - Returns: The weighted values, shape `(rows, blocks, headDim)`, the
    ///   largest scores and the weight sums, shape `(rows, blocks)`, in
    ///   float32.
    static func blockResults(
        _ kernel: MLXFast.MLXFastKernel, queries: MLXArray, keys: MLXArray, cache: [MLXArray],
        scale: Float, causal: Bool, blocks: Int?
    ) -> [MLXArray] {
        let keyCount = keys.dim(HeadRowsAxis.row)
        let blocks = blocks ?? blockCount(keys: keyCount)
        let pass = DecodeAttentionKernel.BlockPass(
            queries: queries, cache: cache, scale: scale, keyCount: keyCount, blocks: blocks)
        return PrefillAttentionKernel.run(
            kernel, inputs: pass.inputs,
            queries: queries, keys: keys, causal: causal, keyBlocks: blocks,
            headsPerThreadgroup: headsPerThreadgroup(
                queryHeads: queries.dim(HeadRowsAxis.head), kvHeads: keys.dim(HeadRowsAxis.head)),
            outputShapes: pass.outputShapes,
            outputDTypes: DecodeAttentionKernel.BlockPass.outputDTypes)
    }

    /// The scaled dot-product attention of a call: these kernels when they
    /// run the call with its mask and the split SDPA of MLX does not run it
    /// faster (``splitSDPAIsFaster(tokens:queryHeads:kvHeads:keys:dtype:gpu:)``,
    /// which holds only for a causal mask or no mask, as MLX runs its split
    /// kernel only for those), else the route of ``DecodeAttentionKernel``,
    /// which reads a decode step over a long cache and keeps the SDPA of MLX
    /// for every other call.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The keys, shape `(batch, kvHeads, keys, headDim)`.
    ///   - values: The values, of the shape of `keys`.
    ///   - scale: The factor each score takes before the softmax.
    ///   - mask: The mask of the call.
    /// - Returns: The attention output, of the shape and the dtype of
    ///   `queries`.
    package static func scaledDotProductAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        guard canRun(queries: queries, keys: keys, values: values, mask: mask),
            PrefillAttentionKernel.causalFlag(of: mask) == nil
                || !splitSDPAIsFaster(queries: queries, keys: keys)
        else {
            return DecodeAttentionKernel.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        return attention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
    }
}
