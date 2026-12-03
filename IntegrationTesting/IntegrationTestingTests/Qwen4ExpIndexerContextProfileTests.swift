// Copyright © 2026 Apple Inc.
//
// A profile of the part of a `qwen4_exp` (Qwen3.8-Flash-Next) decode step and MTP verify that
// grows with the context: the QSA indexer and the gathered attention of the twelve full
// attention layers, at the shapes of one rank of the 2-Mac split (12 query heads and 1 key-value
// head of 256, the whole indexer of 4 heads of 128, a budget of 2048 keys in blocks of 4) over an
// 8-bit KV cache, on random weights and random cached keys.
//
// It downloads nothing and holds nothing of the times: it logs them. Build for Release, or
// the numbers measure the debug build:
//
//     xcodebuild test -skipPackagePluginValidation \
//         -project IntegrationTesting/IntegrationTesting.xcodeproj \
//         -scheme IntegrationTesting -destination 'platform=macOS' \
//         -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
//         -only-testing:IntegrationTestingTests/Qwen4ExpIndexerContextProfileTests
//
// Each line starts with `QWEN4EXP INDEXER CONTEXT PROFILE:` and gives, for a context and a
// call of 1 token (a decode step) or 4 tokens (a verify of 3 drafts), the median milliseconds of
// the twelve layers of one step, evaluated once as a step of the model is: the whole attention
// after the projections (`attend(rotated:mask:cache:leftPadding:)`), and the indexer selection
// alone. Each call is trimmed away after it, so the context stays put.
//
// Every line goes to the unified log, in the subsystem `com.apple.FoundationModels-MLX` under the
// category `Qwen4ExpIndexerContextProfile`. Read the lines after a run with:
// `log show --info --last 1h --predicate 'subsystem == "com.apple.FoundationModels-MLX"'`
//
// `swift test` is BLIND to this file. No SwiftPM target holds `IntegrationTesting/`.

import Foundation
import MLX
import MLXNN
import Testing
import os

@testable import MLXLLM
@testable import MLXLMCommon

/// The log every measurement line of this suite goes to.
private let measurementLog = Logger(
    subsystem: "com.apple.FoundationModels-MLX", category: "Qwen4ExpIndexerContextProfile")

@Suite(.serialized)
struct Qwen4ExpIndexerContextProfileTests {

    /// The attention and indexer sizes of one rank of the 2-Mac split of Qwen3.8-Flash-Next:
    /// half of the query and key-value heads, and the whole indexer, which no rank splits.
    private static let rank = Qwen4ExpAttentionConfiguration(
        hiddenSize: 2560, attentionHeads: 12, kvHeads: 1, headDim: 256, rmsNormEps: 1e-06,
        ropeTheta: 10_000_000, partialRotaryFactor: 0.25, indexerHeads: 4, indexerKVHeads: 1,
        indexerHeadDim: 128, indexerBudget: 2048, indexerCompressRatio: 4)

    /// The full attention layers of the model: every fourth of 48.
    private static let layers = 12

    /// The contexts of the sweep: from just past the budget to the longest agent calls.
    private static let contexts = [8192, 30720, 61440, 92160]

    /// The tokens of a decode step and of an MTP verify of three drafts.
    private static let tokenCounts = [1, 4]

    /// The bits and the group size of the KV cache of the bench.
    private static let kvBits = 8
    private static let kvGroupSize = 64

    /// The keys that each fill of the caches appends at once.
    private static let fillChunk = 8192

    /// The untimed steps before the timed ones.
    private static let warmUpSteps = 3

    /// The timed steps of one measurement.
    private static let timedSteps = 20

    /// The measurements; the median counts.
    private static let measurements = 5

    /// The nanoseconds of one millisecond.
    private static let nanosecondsPerMillisecond = 1e6

    /// The prefix of each line.
    private static let prefix = "QWEN4EXP INDEXER CONTEXT PROFILE:"

    /// The width of the indexer projection: the query heads, then the one key head.
    private static var indexerWidth: Int {
        (rank.indexerHeads + rank.indexerKVHeads) * rank.indexerHeadDim
    }

    /// A layer cache that holds `context` random keys and values in both children.
    private static func filledCache(context: Int) -> CacheList {
        let attention = QuantizedKVCache(groupSize: kvGroupSize, bits: kvBits)
        let cache = CacheList(attention, Qwen4ExpIndexerKeyCache())
        var filled = 0
        while filled < context {
            let count = min(fillChunk, context - filled)
            let keys = MLXRandom.normal([1, rank.kvHeads, count, rank.headDim])
                .asType(.bfloat16)
            let values = MLXRandom.normal([1, rank.kvHeads, count, rank.headDim])
                .asType(.bfloat16)
            _ = attention.updateQuantized(keys: keys, values: values)
            let indexerKeys = MLXRandom.normal([1, 1, count, rank.indexerHeadDim])
                .asType(.bfloat16)
            _ = cache[Qwen4ExpAttentionCacheChild.indexer].update(
                keys: indexerKeys,
                values: Qwen4ExpIndexerKeyCache.placeholderValues(for: indexerKeys))
            eval(cache.innerState())
            filled += count
        }
        return cache
    }

    /// Random projections of a call of `tokens` tokens, after RoPE.
    private static func projections(tokens: Int) -> Qwen4ExpAttentionProjections {
        let projections = Qwen4ExpAttentionProjections(
            queries: MLXRandom.normal([1, rank.attentionHeads, tokens, rank.headDim])
                .asType(.bfloat16),
            gate: MLXRandom.normal([1, tokens, rank.attentionHeads * rank.headDim])
                .asType(.bfloat16),
            keys: MLXRandom.normal([1, rank.kvHeads, tokens, rank.headDim]).asType(.bfloat16),
            values: MLXRandom.normal([1, rank.kvHeads, tokens, rank.headDim]).asType(.bfloat16),
            indexer: MLXRandom.normal([1, tokens, indexerWidth]).asType(.bfloat16))
        eval(projections.queries, projections.keys, projections.values, projections.indexer)
        return projections
    }

    /// The milliseconds of `body`.
    private static func milliseconds(_ body: () -> Void) -> Double {
        let start = DispatchTime.now().uptimeNanoseconds
        body()
        return Double(DispatchTime.now().uptimeNanoseconds - start) / nanosecondsPerMillisecond
    }

    /// The median milliseconds of one step: the arrays `layer` gives for each layer, evaluated
    /// at once, then `reset`.
    private static func stepMilliseconds(
        _ layer: (Int) -> [MLXArray], reset: () -> Void
    ) -> Double {
        func step() {
            eval((0 ..< layers).flatMap(layer))
            reset()
        }
        for _ in 0 ..< warmUpSteps {
            step()
        }
        let times = (0 ..< measurements).map { _ in
            milliseconds {
                for _ in 0 ..< timedSteps {
                    step()
                }
            } / Double(timedSteps)
        }.sorted()
        return times[times.count / 2]
    }

    @Test func attentionAgainstContext() {
        let attentions = (0 ..< Self.layers).map { _ in
            let attention = Qwen4ExpAttention(Self.rank)
            attention.update(
                parameters: attention.parameters().mapValues { $0.asType(.bfloat16) })
            eval(attention)
            return attention
        }
        for context in Self.contexts {
            let caches = (0 ..< Self.layers).map { _ in Self.filledCache(context: context) }
            for tokens in Self.tokenCounts {
                let projections = Self.projections(tokens: tokens)
                let attentionMilliseconds = Self.stepMilliseconds(
                    { index in
                        [
                            attentions[index].attend(
                                rotated: projections, mask: .causal, cache: caches[index])
                        ]
                    },
                    reset: {
                        for cache in caches {
                            _ = cache.trim(tokens)
                        }
                    })
                var selected = true
                let indexerMilliseconds = Self.stepMilliseconds(
                    { index in
                        guard
                            let selection = attentions[index].indexer.select(
                                projected: projections.indexer,
                                cache: caches[index][Qwen4ExpAttentionCacheChild.indexer],
                                leftPadding: nil, cachesBlocks: true)
                        else {
                            selected = false
                            return []
                        }
                        return [selection.top, selection.picked]
                    },
                    reset: {
                        for cache in caches {
                            _ = cache[Qwen4ExpAttentionCacheChild.indexer].trim(tokens)
                        }
                    })
                let measurement =
                    "\(Self.prefix) context \(context) tokens \(tokens): "
                    + "attention \(String(format: "%.3f", attentionMilliseconds)) ms, "
                    + "indexer \(String(format: "%.3f", indexerMilliseconds)) ms per step of "
                    + "\(Self.layers) layers"
                measurementLog.info("\(measurement, privacy: .public)")
                #expect(selected, "a call past the budget selects blocks")
                #expect(caches.allSatisfy { $0.offset == context })
            }
        }
    }
}
