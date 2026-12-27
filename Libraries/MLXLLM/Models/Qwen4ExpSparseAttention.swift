//
//  Qwen4ExpSparseAttention.swift
//  mlx-swift-lm
//
//  The blocks that the QSA indexer of qwen4_exp picks past its budget, and the attention of a
//  decode step or a speculative verify over the gathered keys of those blocks.
//

import Foundation
import MLX
import MLXLMCommon

/// The key blocks that each query of a call picks past the indexer budget, and what the mask and
/// the gather of their tokens read.
///
/// A query keeps the tokens of its picked blocks that are complete before it, then its own
/// partial block: the tokens after its last complete block, up to the query itself. Positions
/// exclude the left padding of each row.
struct Qwen4ExpBlockSelection {
    /// The top blocks of each query by score, shape `[batch, tokens, picks]`, int32. A query
    /// with fewer visible blocks than picks also holds blocks it cannot see.
    let top: MLXArray
    /// Whether each block of ``top`` is complete before its query, shape `[batch, tokens,
    /// picks]`.
    let picked: MLXArray
    /// The complete blocks before each query, shape `[batch, tokens]`, int32.
    let completeBlocks: MLXArray
    /// The left padding of each row, shape `[batch]`, int32; zeros without padding.
    let padding: MLXArray
    /// Whether the call has left padding.
    let isPadded: Bool
    /// The keys of the cache, those of the call included.
    let keyCount: Int
    /// The tokens of one block.
    let compressRatio: Int

    /// The axis of the tokens of one block in a `[batch, tokens, picks, ratio]` tensor.
    private static let blockTokenAxis = -1

    /// The queries of the call.
    var tokens: Int { top.dim(1) }

    /// The token offsets inside one block, `0 ..< compressRatio`.
    private var blockOffsets: MLXArray { MLXArray(Int32(0) ..< Int32(compressRatio)) }

    /// The cache column of each query of the call, shape `[tokens, 1]`.
    private var queryColumns: MLXArray {
        MLXArray(Int32(keyCount - tokens) ..< Int32(keyCount)).reshaped(-1, 1)
    }

    /// The first token of the own partial block of each query, shape `[batch, tokens]`.
    private var ownStart: MLXArray {
        completeBlocks * Int32(compressRatio) + padding.reshaped(-1, 1)
    }

    /// The tokens of each top block, shape `[batch, tokens, picks, ratio]`.
    private var blockTokens: MLXArray {
        padding.reshaped(-1, 1, 1, 1) + top.expandedDimensions(axis: Self.blockTokenAxis)
            * Int32(compressRatio) + blockOffsets
    }

    /// The boolean mask of the kept keys, shape `[batch, 1, tokens, keys]`, as the reference
    /// gives it: the picked blocks, then the own partial block of each query.
    var mask: MLXArray {
        (pickedTokens .|| ownPartialBlock).expandedDimensions(axis: 1)
    }

    /// The mask of the tokens of the picked blocks, shape `[batch, tokens, keys]`.
    private var pickedTokens: MLXArray {
        let batch = top.dim(0)
        // The tokens of the picked blocks; the others go to a dropped column.
        let columns = which(
            picked.expandedDimensions(axis: Self.blockTokenAxis), blockTokens,
            MLXArray(Int32(keyCount))
        ).reshaped(batch, tokens, -1)
        let empty = MLXArray.zeros([batch, tokens, keyCount + 1], dtype: .bool)
        return putAlong(empty, columns, values: MLXArray(true), axis: -1)[.ellipsis, ..<keyCount]
    }

    /// The mask of each query's own partial block, shape `[batch, tokens, keys]`. MLX builds
    /// the column numbers, as a range of every key built on the host costs about 50 ns a key.
    private var ownPartialBlock: MLXArray {
        let columns = MLXArray.arange(keyCount, dtype: .int32)
        return (columns .>= ownStart.expandedDimensions(axis: -1)) .&& (columns .<= queryColumns)
    }

    /// The cache columns of the keys each query keeps, the tokens of ``mask``.
    ///
    /// A decode step without padding keeps exactly its top blocks, which are all complete
    /// before it, and the tokens of its own partial block, so its columns need no mask. Any
    /// other call gathers one slot for each token of its top blocks and of a whole own block,
    /// and masks the slots it does not keep.
    ///
    /// - Returns: The gathered columns of each query.
    func gatheredTokens() -> Qwen4ExpGatheredTokens {
        guard tokens > 1 || isPadded else { return decodeTokens() }
        let batch = top.dim(0)
        let ownTokens = ownStart.expandedDimensions(axis: -1) + blockOffsets
        let blocks = blockTokens
        let blockSlots = broadcast(
            picked.expandedDimensions(axis: Self.blockTokenAxis), to: blocks.shape)
        let columns = concatenated([blocks.reshaped(batch, tokens, -1), ownTokens], axis: -1)
        return Qwen4ExpGatheredTokens(
            columns: minimum(columns, MLXArray(Int32(keyCount - 1))),
            kept: concatenated(
                [blockSlots.reshaped(batch, tokens, -1), ownTokens .<= queryColumns], axis: -1))
    }

    /// The columns of a decode step without padding: the tokens of its top blocks, then the
    /// last `keyCount % compressRatio` tokens, its own partial block.
    private func decodeTokens() -> Qwen4ExpGatheredTokens {
        let batch = top.dim(0)
        let blocks = blockTokens.reshaped(batch, tokens, -1)
        let ownLength = keyCount % compressRatio
        guard ownLength > 0 else { return Qwen4ExpGatheredTokens(columns: blocks, kept: nil) }
        let own = broadcast(
            MLXArray(Int32(keyCount - ownLength) ..< Int32(keyCount)).reshaped(1, 1, -1),
            to: [batch, tokens, ownLength])
        return Qwen4ExpGatheredTokens(
            columns: concatenated([blocks, own], axis: -1), kept: nil)
    }
}

/// The cache columns of the keys that each query of a call attends to.
struct Qwen4ExpGatheredTokens {
    /// The cache column of each slot, shape `[batch, tokens, slots]`, int32.
    let columns: MLXArray
    /// Whether each slot holds a kept key, shape `[batch, tokens, slots]`, or `nil` when every
    /// slot does.
    let kept: MLXArray?
}

/// The attention of a decode step or a speculative verify past the QSA budget over the keys of
/// the blocks each query picks, gathered from the attention cache, instead of a masked attention
/// over every key of the cache.
///
/// Each query becomes a row of its own over its gathered keys, about `indexer_budget` of them,
/// so the cost of the attention follows the budget and not the context. A decode step without
/// padding needs no mask and takes the decode kernels of
/// ``PrefillAttentionKernel/scaledDotProductAttention(queries:keys:values:scale:mask:)``, or of
/// ``QuantizedKVAttentionKernel`` over a quantized cache. A verify or a padded step takes the
/// same kernels: they read the mask of the kept slots of each row as a boolean mask array.
enum Qwen4ExpGatheredAttention {
    /// The most queries of a call that gathers its keys: a speculative verify takes a few
    /// tokens, and a longer call keeps the masked attention, whose kernels read a long block of
    /// queries at once.
    static let queryLimit = 16

    /// The axis of the tokens in a `[batch, heads, tokens, dim]` array.
    private static let tokenAxis = 2

    /// The axis of the heads in a `[batch, heads, tokens, dim]` array.
    private static let headAxis = 1

    /// Whether a call of `tokens` queries over `cache` gathers its keys: the cache must give
    /// its keys in token order, as a plain or a quantized cache does. A rotating window gives
    /// them in ring order, and a TurboQuant or a cache-native cache keeps its own layout.
    ///
    /// - Parameters:
    ///   - tokens: The queries of the call.
    ///   - cache: The attention cache.
    /// - Returns: Whether ``attention(queries:keys:values:cache:selection:scale:)`` runs the call.
    static func canRun(tokens: Int, cache: KVCache) -> Bool {
        tokens <= queryLimit && !(cache is RotatingKVCache) && !(cache is TurboQuantKVCache)
            && !(cache is KVCacheAttentionProtocol)
    }

    /// Appends the new keys and values to `cache` and attends over the keys `selection` keeps.
    ///
    /// - Parameters:
    ///   - queries: The rotated queries, shape `[batch, heads, tokens, headDim]`.
    ///   - keys: The rotated new keys, shape `[batch, kvHeads, tokens, headDim]`.
    ///   - values: The new values, of the shape of `keys`.
    ///   - cache: The attention cache, which ``canRun(tokens:cache:)`` accepts.
    ///   - selection: The blocks of the indexer, over the keys of `cache` after the call.
    ///   - scale: The factor of each score before the softmax.
    /// - Returns: The output of the heads, shape `[batch, heads, tokens, headDim]`.
    static func attention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, cache: KVCache,
        selection: Qwen4ExpBlockSelection, scale: Float
    ) -> MLXArray {
        let batch = queries.dim(0)
        let tokens = queries.dim(tokenAxis)
        let gathered = selection.gatheredTokens()
        let rowQueries = perQueryRows(queries)
        let mask = rowMask(gathered)
        let output: MLXArray
        if let quantizedCache = cache as? QuantizedKVCacheProtocol {
            let (quantizedKeys, quantizedValues) = quantizedCache.updateQuantized(
                keys: keys, values: values)
            preconditionOnResults(
                quantizedKeys.0.dim(tokenAxis) == selection.keyCount,
                "the attention and the indexer caches hold the same tokens")
            output = QuantizedKVAttentionKernel.scaledDotProductAttention(
                queries: rowQueries, quantizedKeys: rows(quantizedKeys, at: gathered.columns),
                quantizedValues: rows(quantizedValues, at: gathered.columns), scale: scale,
                mask: mask, groupSize: quantizedCache.groupSize, bits: quantizedCache.bits,
                mode: quantizedCache.mode)
        } else {
            let (cachedKeys, cachedValues) = cache.update(keys: keys, values: values)
            preconditionOnResults(
                cachedKeys.dim(tokenAxis) == selection.keyCount,
                "the attention and the indexer caches hold the same tokens")
            output = PrefillAttentionKernel.scaledDotProductAttention(
                queries: rowQueries, keys: rows(cachedKeys, at: gathered.columns),
                values: rows(cachedValues, at: gathered.columns), scale: scale, mask: mask)
        }
        return output.reshaped(batch, tokens, queries.dim(headAxis), -1)
            .swappedAxes(headAxis, tokenAxis)
    }

    /// `array` with each query token as a batch row of its own, the layout of the gathered call.
    ///
    /// - Parameter array: The queries or the output of a call, shape `[batch, heads, tokens,
    ///   headDim]`.
    /// - Returns: The rows, shape `[batch * tokens, heads, 1, headDim]`.
    static func perQueryRows(_ array: MLXArray) -> MLXArray {
        array.swappedAxes(headAxis, tokenAxis)
            .reshaped(array.dim(0) * array.dim(tokenAxis), array.dim(headAxis), 1, -1)
    }

    /// The mask of the gathered slots of each query row.
    ///
    /// - Parameter gathered: The gathered columns of a call.
    /// - Returns: The kept slots, shape `[batch * tokens, 1, 1, slots]`, or no mask when every
    ///   slot holds a kept key.
    static func rowMask(_ gathered: Qwen4ExpGatheredTokens)
        -> MLXFast.ScaledDotProductAttentionMaskMode
    {
        let rows = gathered.columns.dim(0) * gathered.columns.dim(1)
        return gathered.kept.map { .array($0.reshaped(rows, 1, 1, -1)) } ?? .none
    }

    /// The rows of `cached` at `columns`, one batch row per query.
    ///
    /// - Parameters:
    ///   - cached: Every row of the cache, shape `[batch, kvHeads, keys, width]`.
    ///   - columns: The columns of each query, shape `[batch, tokens, slots]`.
    /// - Returns: The gathered rows, shape `[batch * tokens, kvHeads, slots, width]`.
    static func rows(_ cached: MLXArray, at columns: MLXArray) -> MLXArray {
        let batch = columns.dim(0)
        let tokens = columns.dim(1)
        let slots = columns.dim(2)
        let picked = takeAlong(
            cached.expandedDimensions(axis: tokenAxis),
            columns.reshaped(batch, 1, tokens, slots, 1), axis: tokenAxis + 1)
        return picked.swappedAxes(headAxis, tokenAxis)
            .reshaped(batch * tokens, cached.dim(headAxis), slots, cached.dim(-1))
    }

    /// The rows of each part of a quantized cache at `columns`; see ``rows(_:at:)``.
    static func rows(
        _ cached: QuantizedKVAttentionKernel.QuantizedRows, at columns: MLXArray
    ) -> QuantizedKVAttentionKernel.QuantizedRows {
        (
            rows(cached.0, at: columns), rows(cached.1, at: columns),
            cached.2.map { rows($0, at: columns) }
        )
    }
}
