// Copyright © 2026 Apple Inc.
//
// A profile of the attention of a qwen4_exp (Qwen3.8-Flash-Next) full-attention layer over an
// 8-bit `QuantizedKVCache` past the budget of its QSA indexer, on synthetic tensors: the
// boolean sparse mask of the real indexer code, at 2.5k, 15k and 60k keys, for a decode step
// (1 row) and an MTP verify (4 rows), for the whole layer (24 query and 2 KV heads of 256) and
// for one rank of the 2-Mac split (12 and 1). It times, over several layers, each with its own
// cache:
//
//  - ``QuantizedKVAttentionKernel`` with the sparse mask, the route of these calls now,
//  - the quantized path of MLX (`quantizedScaledDotProductAttention`) with the same mask, the
//    route before the kernel read a mask array,
//  - the kernel with no mask, one read of the whole cache, for scale,
//
// The kernel and the quantized path run interleaved, one pass of each in turn, and the profile
// prints the median of the ratio of each pair beside the median time of each. A ratio of
// interleaved passes holds when other work shares the GPU.
//
// and it prints the largest absolute gap of the kernel output from the quantized path and
// from the SDPA of MLX over the dequantized keys and values in float32.
//
// It downloads nothing and holds nothing of the times: it prints them. Build for Release, or
// the numbers measure the debug build:
//
//     xcodebuild test -skipPackagePluginValidation \
//         -project IntegrationTesting/IntegrationTesting.xcodeproj \
//         -scheme IntegrationTesting -destination 'platform=macOS' \
//         -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
//         -only-testing:IntegrationTestingTests/QuantizedSparseAttentionProfileTests
//
// Each measurement line starts with `QUANTIZED SPARSE ATTENTION PROFILE:`.
//
// `swift test` is BLIND to this file. No SwiftPM target holds `IntegrationTesting/`.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct QuantizedSparseAttentionProfileTests {

    /// The attention and indexer sizes of Qwen3.8-Flash-Next, with a narrow hidden width: the
    /// indexer reads only its own projection of the hidden states.
    private static let configuration = Qwen4ExpAttentionConfiguration(
        hiddenSize: 64, attentionHeads: 24, kvHeads: 2, headDim: 256, rmsNormEps: 1e-06,
        ropeTheta: 10_000_000, partialRotaryFactor: 0.25, indexerHeads: 4, indexerKVHeads: 1,
        indexerHeadDim: 128, indexerBudget: 2048, indexerCompressRatio: 4)

    /// The keys of the profile: past the budget, at a short, a middle and a long context.
    private static let keyCounts = [2500, 15_000, 60_000]

    /// The query rows of a decode step and of the MTP verify.
    private static let rowCounts = [1, 4]

    /// The processes that share the heads: the whole layer, and one rank of the 2-Mac split.
    private static let processCounts = [1, 2]

    /// The layers of one pass, each with its own cache, thus no layer reads a cache that
    /// another layer left in the GPU caches.
    private static let layers = 8

    /// The untimed passes before the timed ones.
    private static let warmUpPasses = 3

    /// The timed passes of one measurement; the median counts. The kernel and the quantized
    /// path each take this many, interleaved.
    private static let timedPasses = 15

    /// The bit width of the cache.
    private static let bits = 8

    /// The group size of the cache.
    private static let groupSize = 64

    /// The seed of the queries.
    private static let querySeed: UInt64 = 91

    /// The seed of the past indexer keys.
    private static let indexerKeySeed: UInt64 = 92

    /// The seed of the indexer projection of the query rows.
    private static let indexerProjectionSeed: UInt64 = 93

    /// The seeds of the keys and values of each layer start here.
    private static let cacheSeedBase: UInt64 = 1000

    /// The cached tensors of one layer: its keys and its values.
    private static let tensorsPerLayer: UInt64 = 2

    /// The width of the value placeholder of the indexer cache, which nothing reads.
    private static let placeholderWidth = 1

    /// The nanoseconds of one millisecond.
    private static let nanosecondsPerMillisecond = 1e6

    /// The prefix of each measurement line.
    private static let prefix = "QUANTIZED SPARSE ATTENTION PROFILE:"

    /// The quantized keys and values of one layer, as the cache gives them.
    private struct LayerCache {
        let keys: QuantizedKVAttentionKernel.QuantizedRows
        let values: QuantizedKVAttentionKernel.QuantizedRows
    }

    /// The medians of interleaved passes of two routes over every layer.
    private struct InterleavedTimes {
        /// The median time of one pass of the first route, in milliseconds.
        let first: Double
        /// The median time of one pass of the second route, in milliseconds.
        let second: Double
        /// The median of the ratio of the second time to the first time of each pair.
        let ratio: Double
    }

    /// The time of one evaluation of the outputs of a pass, in milliseconds.
    private static func time(_ pass: () -> [MLXArray]) -> Double {
        let outputs = pass()
        let start = DispatchTime.now().uptimeNanoseconds
        eval(outputs)
        return Double(DispatchTime.now().uptimeNanoseconds - start) / nanosecondsPerMillisecond
    }

    /// The median of some numbers.
    private static func median(_ numbers: [Double]) -> Double {
        numbers.sorted()[numbers.count / 2]
    }

    /// Times two routes in turn, one pass of each for each pair, after untimed passes of each.
    ///
    /// - Parameters:
    ///   - first: Builds the outputs of every layer through the first route.
    ///   - second: Builds the outputs of every layer through the second route.
    /// - Returns: The medians of the times and of the ratios of the pairs.
    private static func interleaved(
        _ first: () -> [MLXArray], _ second: () -> [MLXArray]
    ) -> InterleavedTimes {
        for _ in 0 ..< warmUpPasses {
            eval(first())
            eval(second())
        }
        let pairs = (0 ..< timedPasses).map { _ in (time(first), time(second)) }
        return InterleavedTimes(
            first: median(pairs.map(\.0)), second: median(pairs.map(\.1)),
            ratio: median(pairs.map { $0.1 / $0.0 }))
    }

    /// The median time of one pass over every layer, in milliseconds.
    ///
    /// - Parameter pass: Builds the outputs of every layer.
    /// - Returns: The median time of the evaluation of those outputs.
    private static func milliseconds(_ pass: () -> [MLXArray]) -> Double {
        for _ in 0 ..< warmUpPasses { eval(pass()) }
        return median((0 ..< timedPasses).map { _ in time(pass) })
    }

    /// The 8-bit caches of every layer over `keys` keys of `kvHeads` heads.
    private static func caches(keys: Int, kvHeads: Int) -> [LayerCache] {
        (0 ..< UInt64(layers)).map { layer in
            let shape = [1, kvHeads, keys, configuration.headDim]
            let seed = cacheSeedBase + tensorsPerLayer * layer
            let cache = QuantizedKVCache(groupSize: groupSize, bits: bits)
            let (quantizedKeys, quantizedValues) = cache.updateQuantized(
                keys: MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16),
                values: MLXRandom.normal(shape, key: MLXRandom.key(seed + 1)).asType(.bfloat16))
            eval(quantizedKeys.0, quantizedKeys.1, quantizedValues.0, quantizedValues.1)
            return LayerCache(keys: quantizedKeys, values: quantizedValues)
        }
    }

    /// The queries of `rows` rows of `heads` heads, as the model gives them.
    private static func queries(rows: Int, heads: Int) -> MLXArray {
        let queries = MLXRandom.normal(
            [1, rows, heads, configuration.headDim], key: MLXRandom.key(querySeed)
        ).asType(.bfloat16).swappedAxes(1, 2)
        eval(queries)
        return queries
    }

    /// The boolean sparse mask that the QSA indexer gives the last `rows` queries over `keys`
    /// keys: random past indexer keys in its cache, then a random projection of the rows.
    private static func sparseMask(rows: Int, keys: Int) throws -> MLXArray {
        let indexer = Qwen4ExpIndexer(configuration)
        let cache = Qwen4ExpIndexerKeyCache()
        let past = keys - rows
        _ = cache.update(
            keys: MLXRandom.normal(
                [1, 1, past, configuration.indexerHeadDim], key: MLXRandom.key(indexerKeySeed)),
            values: MLXArray.zeros([1, 1, past, placeholderWidth]))
        let projectionWidth =
            (configuration.indexerHeads + configuration.indexerKVHeads)
            * configuration.indexerHeadDim
        let projected = MLXRandom.normal(
            [1, rows, projectionWidth], key: MLXRandom.key(indexerProjectionSeed))
        let mask = try #require(
            indexer.select(
                projected: projected, cache: cache, leftPadding: nil, cachesBlocks: false)?.mask)
        eval(mask)
        return mask
    }

    /// The SDPA of MLX over the dequantized keys and values of one layer, in float32.
    private static func dequantizedReference(
        queries: MLXArray, layer: LayerCache, scale: Float, mask: MLXArray
    ) -> MLXArray {
        func rows(_ quantized: QuantizedKVAttentionKernel.QuantizedRows) -> MLXArray {
            dequantized(
                quantized.0, scales: quantized.1, biases: quantized.2, groupSize: groupSize,
                bits: bits, mode: .affine, dtype: .float32)
        }
        return MLXFast.scaledDotProductAttention(
            queries: queries.asType(.float32), keys: rows(layer.keys), values: rows(layer.values),
            scale: scale, mask: .array(mask))
    }

    /// The largest absolute gap between two outputs.
    private static func largestGap(_ got: MLXArray, _ expected: MLXArray) -> Float {
        abs(got.asType(.float32) - expected.asType(.float32)).max().item(Float.self)
    }

    @Test func profileTheSparseMaskAttention() throws {
        let scale = 1 / Float(Self.configuration.headDim).squareRoot()
        for keyCount in Self.keyCounts {
            for processes in Self.processCounts {
                let queryHeads = Self.configuration.attentionHeads / processes
                let caches = Self.caches(
                    keys: keyCount, kvHeads: Self.configuration.kvHeads / processes)
                for rows in Self.rowCounts {
                    let queries = Self.queries(rows: rows, heads: queryHeads)
                    let mask = try Self.sparseMask(rows: rows, keys: keyCount)
                    let masked = MLXFast.ScaledDotProductAttentionMaskMode.array(mask)
                    let unmasked: MLXFast.ScaledDotProductAttentionMaskMode =
                        rows == 1 ? .none : .causal
                    try #require(
                        QuantizedKVAttentionKernel.canRun(
                            queries: queries, keys: caches[0].keys, values: caches[0].values,
                            mask: masked, groupSize: Self.groupSize, bits: Self.bits,
                            mode: .affine))
                    let kernel = { (mode: MLXFast.ScaledDotProductAttentionMaskMode) in
                        caches.map {
                            QuantizedKVAttentionKernel.attention(
                                queries: queries, keys: $0.keys, values: $0.values,
                                scale: scale, mask: mode)
                        }
                    }
                    let quantizedPath = {
                        caches.map {
                            quantizedScaledDotProductAttention(
                                queries: queries, quantizedKeys: $0.keys,
                                quantizedValues: $0.values, scale: scale, mask: masked,
                                groupSize: Self.groupSize, bits: Self.bits, mode: .affine)
                        }
                    }
                    let times = Self.interleaved({ kernel(masked) }, { quantizedPath() })
                    let wholeCacheTime = Self.milliseconds { kernel(unmasked) }

                    let output = kernel(masked)[0]
                    let pathGap = Self.largestGap(output, quantizedPath()[0])
                    let referenceGap = Self.largestGap(
                        output,
                        Self.dequantizedReference(
                            queries: queries, layer: caches[0], scale: scale, mask: mask))
                    let kept = mask.asType(.int32).sum(axis: -1).max().item(Int.self)
                    // swiftlint:disable:next no_direct_standard_out_logs — a profile; its output is the measurement.
                    print(
                        Self.prefix,
                        "keys \(keyCount) rows \(rows) heads \(queryHeads)/\(caches[0].keys.0.dim(1))",
                        "kept \(kept):",
                        "kernel \(String(format: "%.3f", times.first / Double(Self.layers))) ms,",
                        "quantized SDPA \(String(format: "%.3f", times.second / Double(Self.layers))) ms,",
                        "median pair speedup \(String(format: "%.2f", times.ratio))x,",
                        "kernel unmasked \(String(format: "%.3f", wholeCacheTime / Double(Self.layers))) ms",
                        "per layer; max abs gap vs quantized SDPA \(pathGap), vs dequantized \(referenceGap)"
                    )
                }
            }
        }
    }
}
