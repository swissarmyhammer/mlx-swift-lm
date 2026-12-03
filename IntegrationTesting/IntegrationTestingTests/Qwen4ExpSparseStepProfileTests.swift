// Copyright © 2026 Apple Inc.
//
// A profile of the part of a qwen4_exp (Qwen3.8-Flash-Next) full-attention layer that no
// compiled trace holds, past the indexer budget: the QSA indexer selection and the gathered
// attention with its KV write, for one rank of the 2-Mac split (12 query heads over 1 KV head of
// 256), over a bfloat16 and an 8-bit KV cache, at 30k, 60k and 90k cached keys, for a decode
// step and for MTP verifies of 2 and 4 tokens (task ^kzjzz19).
//
// Each line times the step of ``layers`` layers, each with its own cache, and the indexer
// selection alone, and prints the median milliseconds of one layer: the selection, then the
// rest (the gather, the attention and the KV write). Each step trims the tokens it appended, so
// every pass reads the same context.
//
// A second test times the top-block pick of the indexer alone on rows of the shape the indexer
// partitions: the merge sort that `argPartition` of MLX runs, against
// ``SmallestIndicesKernel``, interleaved round by round.
//
// Before ^kzjzz19 the selection took 0.55-1.49 ms of 0.64-1.73 ms per layer and grew with the
// context; the gathered attention after it took 0.05-0.29 ms. Nearly all of the selection was
// host time: a Swift range of every block number, built on the host at about 50 ns a block for
// each call; MLX now builds it (`arange`). The merge sort of `argPartition` took 0.05-0.08 ms
// of it, which ``SmallestIndicesKernel`` cut to 0.02 ms. Block counts and split-K of the decode
// and verify attention kernels over the 2051 gathered slots moved them by under 0.004 ms per
// layer either way (0.03-0.05 ms per call), so their routes are unchanged.
//
// It downloads nothing and holds nothing of the times: it prints them. Build for Release:
//
//     xcodebuild test -skipPackagePluginValidation \
//         -project IntegrationTesting/IntegrationTesting.xcodeproj \
//         -scheme IntegrationTesting -destination 'platform=macOS' \
//         -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
//         -only-testing:IntegrationTestingTests/Qwen4ExpSparseStepProfileTests
//
// Each measurement line starts with `QWEN4EXP SPARSE STEP PROFILE:`.
//
// `swift test` is BLIND to this file. No SwiftPM target holds `IntegrationTesting/`.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct Qwen4ExpSparseStepProfileTests {

    /// The full-attention layers of the model, each with its own cache.
    private static let layers = 12

    /// The width of one attention head.
    private static let headDim = 256

    /// The width of one indexer head.
    private static let indexerHeadDim = 128

    /// The query heads of the indexer.
    private static let indexerHeads = 4

    /// The tokens of one indexer block.
    private static let compressRatio = 4

    /// The blocks the indexer keeps for each query: its budget of 2048 keys in blocks.
    private static let keptBlocks = 512

    /// The query heads and the KV heads of one rank of the 2-Mac split.
    private static let queryHeads = 12
    private static let kvHeads = 1

    /// The bits and the group size of the 8-bit KV cache.
    private static let kvBits = 8
    private static let kvGroupSize = 64

    /// The cached keys of each measurement.
    private static let contexts = [30_000, 60_000, 90_000]

    /// The query tokens of each call: a decode step and MTP verifies.
    private static let tokenCounts = [1, 2, 4]

    /// The rounds of one line; the median counts.
    private static let rounds = 5

    /// The untimed passes before the timed ones of one measurement.
    private static let warmUpPasses = 3

    /// The timed passes of one measurement; the median counts.
    private static let timedPasses = 15

    /// The nanoseconds of one millisecond.
    private static let nanosecondsPerMillisecond = 1e6

    /// The prefix of each line.
    private static let prefix = "QWEN4EXP SPARSE STEP PROFILE:"

    /// The sizes of one rank of the attention of qwen4_exp.
    private static let configuration = Qwen4ExpAttentionConfiguration(
        hiddenSize: 2560, attentionHeads: queryHeads, kvHeads: kvHeads, headDim: headDim,
        rmsNormEps: 1e-6, ropeTheta: 10_000_000, partialRotaryFactor: 0.25,
        indexerHeads: indexerHeads, indexerKVHeads: 1, indexerHeadDim: indexerHeadDim,
        indexerBudget: keptBlocks * compressRatio, indexerCompressRatio: compressRatio)

    /// The median milliseconds of one pass.
    private static func milliseconds(_ pass: () -> [MLXArray]) -> Double {
        for _ in 0 ..< warmUpPasses { eval(pass()) }
        let times = (0 ..< timedPasses).map { _ in
            let start = DispatchTime.now().uptimeNanoseconds
            eval(pass())
            return Double(DispatchTime.now().uptimeNanoseconds - start)
                / nanosecondsPerMillisecond
        }
        return times.sorted()[times.count / 2]
    }

    /// The median of the medians of ``rounds`` rounds of `pass`, over one layer.
    private static func layerMilliseconds(_ pass: () -> [MLXArray]) -> Double {
        let times = (0 ..< rounds).map { _ in milliseconds(pass) / Double(layers) }
        return times.sorted()[rounds / 2]
    }

    /// One layer whose caches hold `context` random keys and values.
    private static func layer(context: Int, quantized: Bool) -> (Qwen4ExpAttention, CacheList) {
        let attentionCache: KVCache =
            quantized ? QuantizedKVCache(groupSize: kvGroupSize, bits: kvBits) : KVCacheSimple()
        let cache = CacheList(attentionCache, Qwen4ExpIndexerKeyCache())
        let shape = [1, kvHeads, context, headDim]
        let keys = MLXRandom.normal(shape).asType(.bfloat16)
        let values = MLXRandom.normal(shape).asType(.bfloat16)
        if let quantizedCache = attentionCache as? QuantizedKVCache {
            _ = quantizedCache.updateQuantized(keys: keys, values: values)
        } else {
            _ = attentionCache.update(keys: keys, values: values)
        }
        let indexerKeys = MLXRandom.normal([1, 1, context, indexerHeadDim]).asType(.bfloat16)
        _ = cache[Qwen4ExpAttentionCacheChild.indexer].update(
            keys: indexerKeys, values: Qwen4ExpIndexerKeyCache.placeholderValues(for: indexerKeys))
        eval(cache.innerState())
        return (Qwen4ExpAttention(configuration), cache)
    }

    /// Random rotated projections of a call of `tokens` tokens.
    private static func projections(tokens: Int) -> Qwen4ExpAttentionProjections {
        let projections = Qwen4ExpAttentionProjections(
            queries: MLXRandom.normal([1, queryHeads, tokens, headDim]).asType(.bfloat16),
            gate: MLXRandom.normal([1, tokens, queryHeads * headDim]).asType(.bfloat16),
            keys: MLXRandom.normal([1, kvHeads, tokens, headDim]).asType(.bfloat16),
            values: MLXRandom.normal([1, kvHeads, tokens, headDim]).asType(.bfloat16),
            indexer: MLXRandom.normal([1, tokens, (indexerHeads + 1) * indexerHeadDim])
                .asType(.bfloat16))
        eval(
            projections.queries, projections.gate, projections.keys, projections.values,
            projections.indexer)
        return projections
    }

    /// The step and the selection of each context, cache and call.
    @Test func sparseStep() {
        for quantized in [false, true] {
            for context in Self.contexts {
                let layers = (0 ..< Self.layers).map { _ in
                    Self.layer(context: context, quantized: quantized)
                }
                for tokens in Self.tokenCounts {
                    let projections = Self.projections(tokens: tokens)
                    let step = Self.layerMilliseconds {
                        let outputs = layers.map { attention, cache in
                            attention.attend(rotated: projections, mask: .none, cache: cache)
                        }
                        eval(outputs)
                        layers.forEach { _ = $0.1.trim(tokens) }
                        return outputs
                    }
                    let selection = Self.layerMilliseconds {
                        let tops = layers.map { attention, cache in
                            attention.indexer.select(
                                projected: projections.indexer,
                                cache: cache[Qwen4ExpAttentionCacheChild.indexer],
                                leftPadding: nil, cachesBlocks: true)?.top ?? MLXArray(0)
                        }
                        eval(tops)
                        layers.forEach {
                            _ = $0.1[Qwen4ExpAttentionCacheChild.indexer].trim(tokens)
                        }
                        return tops
                    }
                    print(
                        Self.prefix, quantized ? "kv8" : "bf16", "context \(context)",
                        "tokens \(tokens) | step", String(format: "%.4f", step),
                        "ms/layer | selection", String(format: "%.4f", selection),
                        "ms/layer | rest", String(format: "%.4f", step - selection), "ms/layer")
                    #expect(step > 0 && selection > 0)
                }
            }
        }
    }

    /// The top-block pick alone: `argPartition` of MLX against ``SmallestIndicesKernel``, on
    /// the negated scores of the blocks of each context.
    @Test func topBlockPick() {
        for context in Self.contexts {
            for tokens in Self.tokenCounts {
                let rows = (0 ..< Self.layers).map { _ in
                    -maximum(
                        MLXRandom.normal([1, tokens, context / Self.compressRatio]), 0)
                }
                eval(rows)
                var partitionTimes: [Double] = []
                var kernelTimes: [Double] = []
                for _ in 0 ..< Self.rounds {
                    partitionTimes.append(
                        Self.milliseconds {
                            rows.map {
                                argPartition($0, kth: Self.keptBlocks - 1, axis: -1)[
                                    .ellipsis, ..<Self.keptBlocks
                                ]
                                .asType(.int32)
                            }
                        } / Double(Self.layers))
                    kernelTimes.append(
                        Self.milliseconds {
                            rows.map {
                                SmallestIndicesKernel.indices(ofSmallest: Self.keptBlocks, in: $0)
                            }
                        } / Double(Self.layers))
                }
                let partition = partitionTimes.sorted()[Self.rounds / 2]
                let kernel = kernelTimes.sorted()[Self.rounds / 2]
                print(
                    Self.prefix, "top \(Self.keptBlocks) of \(context / Self.compressRatio)",
                    "blocks, tokens \(tokens) | argPartition", String(format: "%.4f", partition),
                    "ms/layer | kernel", String(format: "%.4f", kernel), "ms/layer | speedup",
                    String(format: "%.2fx", partition / kernel))
                #expect(partition > 0 && kernel > 0)
            }
        }
    }
}
