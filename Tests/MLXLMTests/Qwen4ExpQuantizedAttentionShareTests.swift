// Copyright © 2026 Apple Inc.
//
// The QSA attention head split of qwen4_exp under an 8-bit KV cache, run as two processes in
// one process: each process quantizes the attention cache of its own heads, and the shares
// still sum to the whole attention over its quantized cache. The two-process run of the whole
// model is `SHARD_CHECK_KV_BITS=8 SHARD_CHECK_KV_GROUP_SIZE=32 scripts/shard-check.sh --tiny
// qwen4_exp`.

import Foundation
import IntegrationTestHelpers
import MLX
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("qwen4_exp attention shares quantize their own heads", .serialized)
struct Qwen4ExpQuantizedAttentionShareTests {

    /// The processes the shares stand for.
    private static let groupSize = Qwen4ExpShardFixture.groupSize

    /// The seed of the weights of the whole attention.
    private static let weightSeed: UInt64 = 61

    /// The seed of the hidden states.
    private static let inputSeed: UInt64 = 62

    /// The tokens of the prefill: past the indexer budget of 8, so the sparse mask decides the
    /// keys.
    private static let prefillTokens = 12

    /// The decode steps after the prefill.
    private static let decodeSteps = 3

    /// The largest difference float32 sums in another order leave.
    private static let tolerance: Float = 1e-4

    /// The 8-bit KV quantization, in groups of the head width of 32 of the tiny shard
    /// checkpoint, from the first position.
    private static let parameters = GenerateParameters(
        kvBits: 8, kvGroupSize: Qwen4ExpClusterFixture.kvGroupSize, quantizedKVStart: 0)

    /// The axis of the heads of a cached key array, `[batch, heads, tokens, width]`.
    private static let headAxis = 1

    /// The attention sizes of the tiny shard checkpoint: 4 query heads, 2 key-value heads of
    /// 32.
    private static func configuration() throws -> Qwen4ExpAttentionConfiguration {
        try Qwen4ExpShardFixture.textConfiguration().attentionConfiguration
    }

    /// The attention of the shard configuration on seeded random weights.
    private static func makeAttention() throws -> Qwen4ExpAttention {
        let configuration = try configuration()
        let attention = withRandomState(MLXRandom.RandomState(seed: weightSeed)) {
            Qwen4ExpAttention(configuration)
        }
        eval(attention)
        return attention
    }

    /// The share of process `rank` of the attention `whole`, made in one process.
    private static func share(of whole: Qwen4ExpAttention, rank: Int) throws
        -> Qwen4ExpAttention
    {
        let configuration = try configuration()
        let attention = Qwen4ExpAttention(configuration)
        try attention.update(parameters: whole.parameters(), verify: .all)
        TensorParallelShares.keep(
            rank: rank, of: groupSize, in: attention, Qwen4ExpAttention.headSplits)
        attention.adoptShardedHeads(
            try Qwen4ExpAttentionShares(configuration: configuration, groupSize: groupSize))
        let output = try TensorParallel.makeInputShard(
            whole.oProj, at: "self_attn.o_proj", rank: rank, groupSize: groupSize)
        attention.update(modules: ModuleChildren(values: ["o_proj": .value(output)]))
        return attention
    }

    /// The outputs of a quantized run of an attention, and the cache it left.
    private struct QuantizedRun {
        /// The output of the prefill, then of each decode step.
        let outputs: [MLXArray]
        /// The cache of the layer after the last step.
        let cache: CacheList
    }

    /// A prefill and ``decodeSteps`` decode steps of `attention` through one cache of
    /// ``parameters``, with the KV-cache plan applied after each step, as a generation does.
    private static func run(_ attention: Qwen4ExpAttention) throws -> QuantizedRun {
        let x = MLXRandom.normal(
            [1, prefillTokens + decodeSteps, try configuration().hiddenSize],
            key: MLXRandom.key(inputSeed))
        let plan = try parameters.kvCachePlan()
        var caches: [KVCache] = [
            try Qwen4ExpAttention.makeCache(
                parameters: parameters, start: .compressed(headDim: try configuration().headDim))
        ]
        func step(_ hidden: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode) throws
            -> MLXArray
        {
            let output = attention(hidden, mask: mask, cache: caches[0] as? CacheList)
            eval(output)
            try plan.applyAndValidate(to: &caches)
            return output
        }
        var outputs = [try step(x[0..., ..<prefillTokens], mask: .causal)]
        for token in prefillTokens ..< prefillTokens + decodeSteps {
            outputs.append(try step(x[0..., token ..< token + 1], mask: .none))
        }
        return QuantizedRun(outputs: outputs, cache: try #require(caches[0] as? CacheList))
    }

    @Test("each process quantizes the attention cache of its own key-value heads")
    func eachProcessQuantizesItsOwnHeads() throws {
        let whole = try Self.makeAttention()
        let shares = try Qwen4ExpAttentionShares(
            configuration: try Self.configuration(), groupSize: Self.groupSize)

        let heads = try (0 ..< Self.groupSize).map { rank in
            let cache = try Self.run(try Self.share(of: whole, rank: rank)).cache
            let attention = try #require(
                cache[Qwen4ExpAttentionCacheChild.attention] as? QuantizedKVCache)
            return try #require(attention.state.first).dim(Self.headAxis)
        }

        #expect(heads == Array(repeating: shares.kvHeads, count: Self.groupSize))
    }

    @Test(
        "the head shares over quantized caches sum to the whole attention over its quantized cache")
    func quantizedHeadSharesSumToTheWholeAttention() throws {
        let whole = try Self.makeAttention()
        let expected = try Self.run(whole).outputs

        let rankOutputs = try (0 ..< Self.groupSize).map { rank in
            try Self.run(try Self.share(of: whole, rank: rank)).outputs
        }
        let sums = expected.indices.map { step in
            rankOutputs.dropFirst().reduce(rankOutputs[0][step]) { $0 + $1[step] }
        }

        let largest = zip(sums, expected).map { maxAbsoluteDifference($0, $1) }.max() ?? 0
        #expect(largest < Self.tolerance)
    }
}
