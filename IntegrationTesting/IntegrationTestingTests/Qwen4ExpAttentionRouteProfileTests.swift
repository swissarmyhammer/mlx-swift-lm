// Copyright © 2026 Apple Inc.
//
// An A/B profile of the attention calls of a qwen4_exp (Qwen3.8-Flash-Next) full-attention layer
// at its head shapes: 24 query heads over 2 KV heads of 256, and 12 over 1 for one rank of the
// 2-Mac split. Each line times two routes of one call, interleaved round by round in one
// process, over `layers` layers that each hold their own cache, so no layer reads a cache that
// another layer left in the GPU caches:
//
//  - a bfloat16 decode step below the indexer budget (1500 keys), and the gathered decode step
//    past it (2051 keys, no mask): the SDPA of MLX, the route before ``DecodeAttentionKernel``
//    took 12 query heads for each KV head, against the decode kernel;
//  - the gathered verify past the budget (one row per query over 2052 slots, with a mask): the
//    SDPA of MLX against the masked decode block pass;
//  - the masked decode and verify over the whole cache (the reference path of mlx-lm) at 8k,
//    32k and 64k keys: the SDPA of MLX against the masked decode and verify block passes.
//
// The unmasked decode measured slower on the kernel (0.88x to 0.94x for 12/1), so the route of
// ``DecodeAttentionKernel`` keeps the SDPA of MLX for it; that line calls the kernel directly.
// An 8-bit KV decode of 12 query heads for each KV head in the decode block pass of 4 head
// groups measured mixed against the verify block pass of ``QuantizedKVAttentionKernel`` (1.07x
// to 1.30x unmasked and at 8k masked, 0.89x for the gathered verify rows, 0.96x to 1.03x at 32k
// and 64k masked), so that route stays on the verify block pass.
//
// It downloads nothing and holds nothing of the times: it prints them. Build for Release:
//
//     xcodebuild test -skipPackagePluginValidation \
//         -project IntegrationTesting/IntegrationTesting.xcodeproj \
//         -scheme IntegrationTesting -destination 'platform=macOS' \
//         -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
//         -only-testing:IntegrationTestingTests/Qwen4ExpAttentionRouteProfileTests
//
// Each measurement line starts with `QWEN4EXP ATTENTION AB:`.
//
// `swift test` is BLIND to this file. No SwiftPM target holds `IntegrationTesting/`.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite(.serialized)
struct Qwen4ExpAttentionRouteProfileTests {

    /// The head shares of the profile: the whole layer, and one rank of the 2-Mac split.
    private static let headShares = [(queryHeads: 24, kvHeads: 2), (queryHeads: 12, kvHeads: 1)]

    /// The width of one attention head.
    private static let headDim = 256

    /// The layers of one pass, each with its own cache.
    private static let layers = 8

    /// The keys of a decode step below the indexer budget of 2048.
    private static let belowBudgetKeys = 1500

    /// The slots of a gathered decode step past the budget: the budget and a partial block of
    /// 3 keys.
    private static let gatheredDecodeSlots = 2051

    /// The slots of a gathered verify row past the budget: the budget and a whole own block.
    private static let gatheredVerifySlots = 2052

    /// The contexts of the masked calls over the whole cache.
    private static let contexts = [8192, 32_768, 65_536]

    /// The query tokens of an MTP verify: the bonus token and three drafts.
    private static let verifyTokens = 4

    /// The keys of one indexer block.
    private static let blockKeys = 4

    /// The blocks the indexer keeps for each query: the budget over the block size.
    private static let keptBlocks = 512

    /// The A/B rounds of one line; the median of each side counts.
    private static let rounds = 7

    /// The untimed passes before the timed ones of one measurement.
    private static let warmUpPasses = 3

    /// The timed passes of one measurement; the median counts.
    private static let timedPasses = 9

    /// The nanoseconds of one millisecond.
    private static let nanosecondsPerMillisecond = 1e6

    /// The prefix of each line.
    private static let prefix = "QWEN4EXP ATTENTION AB:"

    /// The median milliseconds of one pass over every layer.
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

    /// Times two routes of one call, A then B in each round, and prints the median
    /// milliseconds of one layer of each and the speedup of B.
    private static func compare(
        _ label: String, a: (name: String, pass: () -> [MLXArray]),
        b: (name: String, pass: () -> [MLXArray])
    ) {
        var aTimes: [Double] = []
        var bTimes: [Double] = []
        for _ in 0 ..< rounds {
            aTimes.append(milliseconds(a.pass) / Double(layers))
            bTimes.append(milliseconds(b.pass) / Double(layers))
        }
        let aMedian = aTimes.sorted()[rounds / 2]
        let bMedian = bTimes.sorted()[rounds / 2]
        print(
            prefix, label, "|", a.name, String(format: "%.4f", aMedian), "ms/layer |", b.name,
            String(format: "%.4f", bMedian), "ms/layer | B speedup",
            String(format: "%.2fx", aMedian / bMedian))
        #expect(aMedian > 0 && bMedian > 0)
    }

    /// The bfloat16 keys and values of every layer: `rows` cache rows of `kvHeads` heads.
    private static func caches(rows: Int, batch: Int = 1, kvHeads: Int) -> [(MLXArray, MLXArray)] {
        (0 ..< layers).map { _ in
            let shape = [batch, kvHeads, rows, headDim]
            let pair = (
                MLXRandom.normal(shape).asType(.bfloat16), MLXRandom.normal(shape).asType(.bfloat16)
            )
            eval(pair.0, pair.1)
            return pair
        }
    }

    /// The queries of `rows` batch rows of `tokens` tokens, as the model gives them.
    private static func queries(batch: Int = 1, tokens: Int, queryHeads: Int) -> MLXArray {
        let queries = MLXRandom.normal([batch, tokens, queryHeads, headDim]).asType(.bfloat16)
            .swappedAxes(1, 2)
        eval(queries)
        return queries
    }

    /// A sparse mask of the shape the indexer gives: about ``keptBlocks`` random blocks of
    /// each query, and the last block, shape `[1, 1, tokens, keys]`.
    private static func sparseMask(tokens: Int, keys: Int) -> MLXArray {
        let blocks = keys / blockKeys
        let keptPart = Float(keptBlocks) / Float(blocks)
        let keptBlock = MLXRandom.uniform(0 ..< 1, [tokens, blocks]) .< keptPart
        let blockMask = repeated(keptBlock, count: blockKeys, axis: -1)
        let own = MLXArray.ones([tokens, blockKeys], dtype: .bool)
        let mask = concatenated([blockMask[0..., ..<(keys - blockKeys)], own], axis: -1)
            .reshaped(1, 1, tokens, keys)
        eval(mask)
        return mask
    }

    /// The bfloat16 decode step below the budget and the gathered decode step past it, with
    /// no mask: the SDPA of MLX against the decode kernel.
    @Test func decodeWithNoMask() {
        let scale = 1 / Float(Self.headDim).squareRoot()
        for share in Self.headShares {
            for keys in [Self.belowBudgetKeys, Self.gatheredDecodeSlots] {
                let caches = Self.caches(rows: keys, kvHeads: share.kvHeads)
                let queries = Self.queries(tokens: 1, queryHeads: share.queryHeads)
                Self.compare(
                    "bf16 decode \(share.queryHeads)/\(share.kvHeads) keys \(keys)",
                    a: (
                        "MLX SDPA",
                        {
                            caches.map {
                                MLXFast.scaledDotProductAttention(
                                    queries: queries, keys: $0.0, values: $0.1, scale: scale,
                                    mask: .none)
                            }
                        }
                    ),
                    b: (
                        "decode kernel",
                        {
                            caches.map {
                                DecodeAttentionKernel.attention(
                                    queries: queries, keys: $0.0, values: $0.1, scale: scale)
                            }
                        }
                    ))
            }
        }
    }

    /// The gathered verify past the budget: one row per query token over its slots, with the
    /// mask of the kept slots.
    @Test func gatheredVerifyWithAMask() {
        let scale = 1 / Float(Self.headDim).squareRoot()
        let rows = Self.verifyTokens
        let slots = Self.gatheredVerifySlots
        for share in Self.headShares {
            let caches = Self.caches(rows: slots, batch: rows, kvHeads: share.kvHeads)
            let queries = Self.queries(batch: rows, tokens: 1, queryHeads: share.queryHeads)
            let mask = MLXFast.ScaledDotProductAttentionMaskMode.array(
                Self.sparseMask(tokens: rows, keys: slots).reshaped(rows, 1, 1, slots))
            Self.compare(
                "bf16 gathered verify \(share.queryHeads)/\(share.kvHeads) rows \(rows) slots \(slots)",
                a: (
                    "MLX SDPA",
                    {
                        caches.map {
                            MLXFast.scaledDotProductAttention(
                                queries: queries, keys: $0.0, values: $0.1, scale: scale,
                                mask: mask)
                        }
                    }
                ),
                b: (
                    "masked decode",
                    {
                        caches.map {
                            PrefillAttentionKernel.scaledDotProductAttention(
                                queries: queries, keys: $0.0, values: $0.1, scale: scale,
                                mask: mask)
                        }
                    }
                ))
        }
    }

    /// The masked decode and verify over the whole cache at each context.
    @Test func maskedCallsOverTheWholeCache() {
        let scale = 1 / Float(Self.headDim).squareRoot()
        for share in Self.headShares {
            for keys in Self.contexts {
                let caches = Self.caches(rows: keys, kvHeads: share.kvHeads)
                for tokens in [1, Self.verifyTokens] {
                    let queries = Self.queries(tokens: tokens, queryHeads: share.queryHeads)
                    let mask = MLXFast.ScaledDotProductAttentionMaskMode.array(
                        Self.sparseMask(tokens: tokens, keys: keys))
                    Self.compare(
                        "bf16 masked \(tokens == 1 ? "decode" : "verify") "
                            + "\(share.queryHeads)/\(share.kvHeads) keys \(keys)",
                        a: (
                            "MLX SDPA",
                            {
                                caches.map {
                                    MLXFast.scaledDotProductAttention(
                                        queries: queries, keys: $0.0, values: $0.1, scale: scale,
                                        mask: mask)
                                }
                            }
                        ),
                        b: (
                            "masked kernel",
                            {
                                caches.map {
                                    PrefillAttentionKernel.scaledDotProductAttention(
                                        queries: queries, keys: $0.0, values: $0.1, scale: scale,
                                        mask: mask)
                                }
                            }
                        ))
                }
            }
        }
    }
}
