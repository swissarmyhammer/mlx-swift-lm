import Foundation
import MLX

/// Cache-native attention that can reuse an owner's KV without appending it again.
package protocol SharedAttentionKVCache: KVCache {
    func updateForAttention(keys: MLXArray, values: MLXArray)
    func attend(
        queries: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray
}

/// An owner's attention presentation, valid until its next cache update.
/// Keep this within one forward pass; serialization state is not an attention view.
package enum AttentionKVState {
    case regular(keys: MLXArray, values: MLXArray)
    case quantized(
        keys: (MLXArray, MLXArray, MLXArray?),
        values: (MLXArray, MLXArray, MLXArray?),
        groupSize: Int, bits: Int, mode: QuantizationMode
    )
    case native(cache: any SharedAttentionKVCache, sequenceLength: Int)

    package var sequenceLength: Int {
        switch self {
        case .regular(let keys, _): keys.dim(2)
        case .quantized(let keys, _, _, _, _): keys.0.dim(2)
        case .native(_, let sequenceLength): sequenceLength
        }
    }

    package static func update(keys: MLXArray, values: MLXArray, cache: KVCache?) -> Self {
        if let cache = cache as? SharedAttentionKVCache {
            cache.updateForAttention(keys: keys, values: values)
            return .native(cache: cache, sequenceLength: cache.offset)
        } else if let cache = cache as? QuantizedKVCacheProtocol {
            let (keys, values) = cache.updateQuantized(keys: keys, values: values)
            return .quantized(
                keys: keys, values: values,
                groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode)
        } else if let cache {
            let (keys, values) = cache.update(keys: keys, values: values)
            return .regular(keys: keys, values: values)
        } else {
            return .regular(keys: keys, values: values)
        }
    }

    package func attend(
        queries: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        switch self {
        case .regular(let keys, let values):
            return matrixFreeScaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        case .quantized(let keys, let values, let groupSize, let bits, let mode):
            return quantizedCacheAttention(
                queries: queries, quantizedKeys: keys, quantizedValues: values,
                scale: scale, mask: mask, groupSize: groupSize, bits: bits, mode: mode)
        case .native(let cache, let sequenceLength):
            // Native storage must still describe the owner's presentation.
            preconditionOnResults(cache.offset == sequenceLength)
            return cache.attend(queries: queries, scale: scale, mask: mask)
        }
    }
}

/// Whether attention can be split around a plain `KVCache.update` call.
///
/// Quantized and TurboQuant caches own their complete attention operation, so
/// a per-layer trace that splits the attention at the KV write must leave
/// those cache routes on the general path. The compiled decode schedule does
/// not split there; see ``fitsCompiledDecodeSchedule(_:)``.
package func usesPlainAttentionCacheRoute(_ cache: KVCache) -> Bool {
    !(cache is QuantizedKVCacheProtocol) && !(cache is TurboQuantKVCache)
}

/// Whether the compiled decode schedule (``CompiledDecodeSchedule``) can run
/// the attention of a full-attention layer over `cache` between two of its
/// segments.
///
/// The schedule never splits the attention around `KVCache.update`: the
/// attention step of each model writes the new keys and values and attends
/// through the whole route of the cache, outside the traces. A quantized
/// cache thus fits, and its step keeps the segment traces of the plain cache.
/// Without them an 8-bit cache of Qwen3.8-27B took the per-layer general path,
/// about 0.4 ms slower at each decode step. A TurboQuant cache keeps the
/// general path.
package func fitsCompiledDecodeSchedule(_ cache: KVCache) -> Bool {
    !(cache is TurboQuantKVCache)
}

/// Attention utilities that match Python mlx-lm's interface
///
/// This provides a single function that automatically routes to quantized or regular
/// attention based on cache type, matching Python's `scaled_dot_product_attention`

/// Automatic attention with cache update
///
/// This function matches Python's `scaled_dot_product_attention` in base.py:
/// - Detects if cache is `QuantizedKVCache` using `isinstance` pattern
/// - Detects cache-native attention implementations
/// - Routes to `quantizedScaledDotProductAttention` or `MLXFast.scaledDotProductAttention`
/// - Handles cache updating automatically
/// - Transparent to models - they just call this function
///
/// **Usage in models:**
/// ```swift
/// let output = attentionWithCacheUpdate(
///     queries: queries,
///     keys: keys,
///     values: values,
///     cache: cache,
///     scale: scale,
///     mask: mask
/// )
/// ```
///
/// - Parameters:
///   - queries: Query tensor [B, nHeads, L, D]
///   - keys: Raw key tensor to be cached [B, nKVHeads, L, D]
///   - values: Raw value tensor to be cached [B, nKVHeads, L, D]
///   - cache: Cache instance (any type)
///   - scale: Attention scale factor
///   - mask: Attention mask
///   - sinks: Optional learned per-head sink logit, shape [nHeads]. The sink
///     joins the softmax denominator ahead of the keys and leaves again
///     afterwards, so a head can hold weight back from every key it sees.
///     DeepSeek-V4 uses this; most models pass `nil`.
/// - Returns: Attention output [B, nHeads, L, D]
public func attentionWithCacheUpdate(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    cache: KVCache?,
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode = .none,
    sinks: MLXArray? = nil
) -> MLXArray {
    guard let cache else {
        return matrixFreeScaledDotProductAttention(
            queries: queries,
            keys: keys,
            values: values,
            scale: scale,
            mask: mask,
            sinks: sinks
        )
    }
    if let turboCache = cache as? TurboQuantKVCache {
        let L = queries.dim(2)
        if L > 1 && !turboCache.isCompressed {
            // Prefill (L>1) on a raw cache: plain update + standard SDPA, // zero overhead; compression is deferred to the first decode step.
            let (cachedKeys, cachedValues) = turboCache.update(keys: keys, values: values)
            return matrixFreeScaledDotProductAttention(
                queries: queries, keys: cachedKeys, values: cachedValues,
                scale: scale, mask: mask
            )
        }
        // Decode (L=1) or any call once the cache is compressed (speculative
        // verify chunks, multi-turn re-prefill): the compressed path. The raw
        // update() path is invalid after compression, its raw buffers are
        // gone. First decode call triggers compressRawCache().
        return turboCache.compressedAttention(
            queries: queries, keys: keys, values: values,
            scale: scale, mask: mask
        )
    } else if let rotatingCache = cache as? RotatingKVCache {
        return rotatingCache.updateAndAttend(
            queries: queries, keys: keys, values: values, scale: scale, mask: mask, sinks: sinks)
    } else if let attentionCache = cache as? KVCacheAttentionProtocol {
        return attentionCache.updateAndAttend(
            queries: queries,
            keys: keys,
            values: values,
            scale: scale,
            mask: mask)
    } else if let quantizedKVCache = cache as? QuantizedKVCacheProtocol {
        let (quantizedKeys, quantizedValues) = quantizedKVCache.updateQuantized(
            keys: keys, values: values)
        return quantizedCacheAttention(
            queries: queries,
            quantizedKeys: quantizedKeys,
            quantizedValues: quantizedValues,
            scale: scale,
            mask: mask,
            groupSize: quantizedKVCache.groupSize,
            bits: quantizedKVCache.bits,
            mode: quantizedKVCache.mode,
            sinks: sinks
        )
    } else {
        let (cachedKeys, cachedValues) = cache.update(keys: keys, values: values)
        return matrixFreeScaledDotProductAttention(
            queries: queries,
            keys: cachedKeys,
            values: cachedValues,
            scale: scale,
            mask: mask,
            sinks: sinks
        )
    }
}

/// Attention over a quantized cache's keys and values. Every quantized-cache route
/// goes through here so the fused-versus-quantized decision lives in one place.
package func quantizedCacheAttention(
    queries: MLXArray,
    quantizedKeys: (MLXArray, MLXArray, MLXArray?),
    quantizedValues: (MLXArray, MLXArray, MLXArray?),
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode,
    groupSize: Int,
    bits: Int,
    mode: QuantizationMode,
    sinks: MLXArray? = nil
) -> MLXArray {
    // Scales carry one entry per group, so they recover the value head dim for any mode.
    let valueHeadDim = quantizedValues.1.dim(-1) * groupSize
    if usesDequantizedPrefillAttention(
        queries: queries, keyCount: quantizedKeys.0.dim(2), valueHeadDim: valueHeadDim)
    {
        // Prefill over a quantized cache: dequantize once and run the fused kernel
        // instead of materializing [B, H, L, N] scores through quantized matmuls.
        let keys = dequantized(
            quantizedKeys.0, scales: quantizedKeys.1, biases: quantizedKeys.2,
            groupSize: groupSize, bits: bits, mode: mode, dtype: queries.dtype)
        let values = dequantized(
            quantizedValues.0, scales: quantizedValues.1, biases: quantizedValues.2,
            groupSize: groupSize, bits: bits, mode: mode, dtype: queries.dtype)
        return matrixFreeScaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: mask,
            sinks: sinks)
    }
    return quantizedScaledDotProductAttention(
        queries: queries, quantizedKeys: quantizedKeys, quantizedValues: quantizedValues,
        scale: scale, mask: mask, groupSize: groupSize, bits: bits, mode: mode, sinks: sinks)
}

/// Query length from which a prefill attends through one fused kernel, over dequantized keys
/// and values when the cache is quantized, rather than through quantized matmuls.
///
/// This is a measured policy, not a kernel boundary. On M4 Pro (Qwen3-14B shapes, 4-bit
/// KV, 8k context) the quantized path is 1.45-1.7x slower from 64 queries up and
/// allocates [B, H, L, N] scores; below 32 the two are even, and at one query the
/// quantized path reads a quarter of the bytes. The crossover shifts with the GQA ratio,
/// head dim, cache length, bits, and GPU generation; retune it against new measurements.
package let fusedPrefillAttentionMinimumLength = 64

/// Head dims whose fused SDPA kernel MLX compiles for every GPU generation
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp`), and picks by itself.
private let fusedAttentionHeadDims: Set<Int> = [64, 72, 80, 96, 128]

/// Head dims whose fused SDPA kernel MLX compiles for every GPU generation but passes over,
/// for a matmul that builds the score matrix, `[B, H, L, N]` numbers. A prefill asks for the
/// kernel by name.
private let requestedFusedAttentionHeadDims: Set<Int> = [192, 256]

/// Query length from which a prefill asks for the fused kernel of the
/// ``requestedFusedAttentionHeadDims``.
///
/// A measured policy too (`PrefillAttentionRouteProfileTests`, 8-bit KV, M5 Ultra and M3
/// Ultra). A step of 2048 tokens over 64k keys is 1.3-1.9x faster through the kernel and holds
/// 0.2 GiB where the matrix takes 4 GiB. At 256 tokens the two are near, and below that the
/// matmul is up to 4x faster.
package let requestedFusedAttentionMinimumLength = 256

/// The largest score matrix that a call of fewer tokens builds for that speed. A longer context
/// asks for the kernel earlier, so the memory of a short turn stays under that of a full step.
private let largestScoreMatrixBytes = 256 << 20

/// The longest call that MLX reads with its vector kernels, which hold no matrix.
private let longestVectorCall = 8

/// Whether prefill attention over a quantized cache should dequantize and use the fused
/// kernel. MLA-style caches with narrower values than queries stay on the quantized route.
package func usesDequantizedPrefillAttention(
    queries: MLXArray, keyCount: Int, valueHeadDim: Int
) -> Bool {
    let headDim = queries.dim(-1)
    return requestsFusedAttention(
        queries: queries, keyCount: keyCount, valueHeadDim: valueHeadDim)
        || queries.dim(2) >= fusedPrefillAttentionMinimumLength
            && headDim == valueHeadDim && fusedAttentionHeadDims.contains(headDim)
}

/// Whether a call is a prefill step whose fused kernel MLX has but does not pick: one of at
/// least `minimumLength` queries, or one that would build too large a matrix.
private func requestsFusedAttention(
    queries: MLXArray, keyCount: Int, valueHeadDim: Int,
    minimumLength: Int = requestedFusedAttentionMinimumLength
) -> Bool {
    let headDim = queries.dim(-1)
    let queryCount = queries.dim(2)
    let matrixBytes = queries.dim(0) * queries.dim(1) * queryCount * keyCount * queries.dtype.size
    return requestedFusedAttentionHeadDims.contains(headDim) && headDim == valueHeadDim
        && queryCount > longestVectorCall
        && (queryCount >= minimumLength
            || matrixBytes > largestScoreMatrixBytes)
        && Device.defaultDevice().deviceType == .gpu
}

/// The scaled dot-product attention of MLX, which reads a prefill step in one fused kernel and
/// never holds its score matrix.
///
/// MLX refuses a request for a kernel it does not have, and it has none for a causal call of
/// more queries than keys.
///
/// A caller whose own kernels change where the fused one becomes the faster route gives its
/// `minimumLength`, the query length from which the call asks for it.
package func matrixFreeScaledDotProductAttention(
    queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode, sinks: MLXArray? = nil,
    minimumLength: Int = requestedFusedAttentionMinimumLength
) -> MLXArray {
    let keyCount = keys.dim(2)
    let kernelReadsTheMask =
        if case .causal = mask { queries.dim(2) <= keyCount } else { true }
    return MLXFast.scaledDotProductAttention(
        queries: queries, keys: keys, values: values, scale: scale, mask: mask, sinks: sinks,
        forceFused: kernelReadsTheMask
            && requestsFusedAttention(
                queries: queries, keyCount: keyCount, valueHeadDim: values.dim(-1),
                minimumLength: minimumLength)
    )
}

/// The memory that the attention of a prefill holds beside its operands and its output, for a
/// caller that sizes a model before it loads it.
public enum PrefillAttentionMemory {
    /// The bytes of one number of a half-precision model.
    private static let numberBytes = DType.bfloat16.size

    /// The attentions whose temporary arrays are alive at once: that of the layer that runs, and
    /// a part of those that MLX has queued behind it. Measured over caches of 200,000 tokens.
    private static let attentionsAtOnce = 2.5

    /// The most bytes that the full-attention layers of a half-precision model hold at once.
    ///
    /// A head width that MLX has a fused kernel for holds no score matrix, only keys and values:
    /// those it dequantizes for the kernel from a quantized cache, or the copy that a full cache
    /// makes as it grows. The quantized matmuls of any other width hold the matrix of one layer.
    ///
    /// - Parameters:
    ///   - step: The tokens of one step of the prefill.
    ///   - context: The tokens of the context, the step included.
    ///   - queryHeads: The query heads of the layer.
    ///   - kvHeads: The key heads of the layer, and as many value heads.
    ///   - headDim: The width of one head.
    ///   - quantizesCache: Whether the KV cache is quantized.
    public static func bytes(
        step: Int, context: Int, queryHeads: Int, kvHeads: Int, headDim: Int, quantizesCache: Bool
    ) -> Int {
        let matrix = queryHeads * step * context * numberBytes
        let keysAndValues = 2 * kvHeads * context * headDim * numberBytes
        let hasKernel =
            fusedAttentionHeadDims.contains(headDim)
            || requestedFusedAttentionHeadDims.contains(headDim)
        guard hasKernel || !quantizesCache else { return matrix }
        return Int(Double(hasKernel ? keysAndValues : matrix) * attentionsAtOnce)
    }
}
