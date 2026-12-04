// Copyright © 2026 Apple Inc.
//
// The layer-level tensor-parallel split of qwen4_exp, run in one process: the shares of two
// processes of each split layer must sum to the output of the whole layer, which the all-sum of
// a group of two computes. The QSA attention splits its heads, and the n-gram embedding of the
// PLE keeps the rows of the checkpoint shards of each process.

import Foundation
import IntegrationTestHelpers
import MLX
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The processes the shares of this file stand for.
private let groupSize = 2

/// The plan of the n-gram shards of `hasher`'s tables over ``groupSize`` processes.
private func makeNGramShardPlan(hasher: Qwen4ExpNGramHasher, shardCount: Int) throws
    -> Qwen4ExpNGramShardPlan
{
    try Qwen4ExpNGramShardPlan(hasher: hasher, shardCount: shardCount, groupSize: groupSize)
}

/// The QSA attention head split: the query projection (queries and gate of each head), the key
/// and value projections and the inputs of the output projection split; the indexer stays
/// whole.
struct Qwen4ExpAttentionTensorParallelTests {
    private typealias Reference = Qwen4ExpAttentionReferenceValues

    /// The seed of the weights of the whole attention.
    private static let weightSeed: UInt64 = 41

    /// The seed of the hidden states.
    private static let inputSeed: UInt64 = 42

    /// The tokens of the prefill: past the indexer budget, so the sparse mask decides the keys.
    private static let prefillTokens = 12

    /// The decode steps after the prefill.
    private static let decodeSteps = 3

    /// The largest difference float32 sums in another order leave.
    private static let tolerance: Float = 1e-4

    /// The configuration of the reference run.
    private static var configuration: Qwen4ExpAttentionConfiguration {
        get throws { try Reference.load().configuration }
    }

    /// The attention of the reference configuration on seeded random weights.
    private static func makeAttention() throws -> Qwen4ExpAttention {
        let configuration = try configuration
        let attention = withRandomState(MLXRandom.RandomState(seed: weightSeed)) {
            Qwen4ExpAttention(configuration)
        }
        eval(attention)
        return attention
    }

    /// The hidden states of the prefill and of every decode step.
    private static func inputs() throws -> MLXArray {
        MLXRandom.normal(
            [1, prefillTokens + decodeSteps, try configuration.hiddenSize],
            key: MLXRandom.key(inputSeed))
    }

    /// The output of each call of `attention` on ``inputs()``: one prefill, then one call per
    /// decode token, through one cache.
    private static func run(_ attention: Qwen4ExpAttention) throws -> [MLXArray] {
        let x = try inputs()
        let cache = Qwen4ExpAttention.makeCache()
        let prefill = attention(x[0..., ..<prefillTokens], mask: .causal, cache: cache)
        let decode = (prefillTokens ..< prefillTokens + decodeSteps).map { token in
            attention(x[0..., token ..< token + 1], mask: .none, cache: cache)
        }
        let outputs = [prefill] + decode
        eval(outputs)
        return outputs
    }

    /// The share of process `rank` of the attention `whole`, made in one process.
    private static func share(
        of whole: Qwen4ExpAttention, rank: Int, _ shares: Qwen4ExpAttentionShares
    ) throws -> Qwen4ExpAttention {
        let attention = try TensorParallelShares.copy(of: whole) {
            Qwen4ExpAttention(try configuration)
        }
        TensorParallelShares.keep(
            rank: rank, of: groupSize, in: attention, Qwen4ExpAttention.headSplits)
        attention.adoptShardedHeads(shares)
        try TensorParallelShares.replaceWithInputShard(
            of: attention, key: "o_proj", whole: whole.oProj, path: "self_attn.o_proj",
            rank: rank, groupSize: groupSize)
        return attention
    }

    @Test("each process keeps half of the query heads and one key-value head")
    func sharesSplitTheHeads() throws {
        let configuration = try Self.configuration
        let shares = try Qwen4ExpAttentionShares(
            configuration: configuration, groupSize: groupSize)

        #expect(
            shares
                == Qwen4ExpAttentionShares(
                    attentionHeads: configuration.attentionHeads / groupSize,
                    kvHeads: configuration.kvHeads / groupSize))
    }

    @Test("key-value heads that the group does not divide throw")
    func indivisibleKVHeadsThrow() throws {
        let configuration = try Self.configuration
        let processes = 4
        #expect(
            throws: TensorParallelShardingError.indivisible(
                quantity: "kvHeads", count: configuration.kvHeads,
                groupSize: processes)
        ) {
            try Qwen4ExpAttentionShares(
                configuration: configuration, groupSize: processes)
        }
    }

    @Test("the head shares sum to the whole attention through a sparse prefill and a decode")
    func headSharesSumToTheWholeAttention() throws {
        let whole = try Self.makeAttention()
        let shares = try Qwen4ExpAttentionShares(
            configuration: try Self.configuration, groupSize: groupSize)
        let expected = try Self.run(whole)

        let rankOutputs = try (0 ..< groupSize).map { rank in
            try Self.run(try Self.share(of: whole, rank: rank, shares))
        }
        let sums = TensorParallelShares.sumOfSteps(rankOutputs)

        let largest = zip(sums, expected).map { maxAbsoluteDifference($0, $1) }.max() ?? 0
        #expect(largest < Self.tolerance)
    }
}

/// The rows of the n-gram embedding of the real checkpoint that each process keeps:
/// `split_ngram_parts` 128 shards of 2,500,012 rows, 64 on each process.
struct Qwen4ExpRealNGramShardTests {

    /// The `split_ngram_parts` of the real config.
    private static let shardCount = 128

    /// The rows of each shard of the real checkpoint.
    private static let realShardRows = 2_500_012

    /// The head whose table holds the first row of process 1.
    private static let straddlingHead = 8

    /// The first row of process 1: 64 shards of 2,500,012 rows.
    private static let boundary = 160_000_768

    /// The first row of the straddling head.
    private static let straddlingHeadStart = 160_000_374

    private static let hasher = Qwen4ExpNGramHasher(
        configuration: realNGramConfiguration, pleLayerIndex: 0)

    private static func makePlan() throws -> Qwen4ExpNGramShardPlan {
        try makeNGramShardPlan(hasher: hasher, shardCount: shardCount)
    }

    /// The heads of which process `rank` holds rows.
    private static func headsHoldingRows(rank: Int) throws -> [Int] {
        let windows = try makePlan().windows(rank: rank)
        return windows.indices.filter { windows[$0].count > 0 }
    }

    @Test("each shard of the real checkpoint holds 2,500,012 rows")
    func shardRows() throws {
        #expect(try Self.makePlan().shardRows == Self.realShardRows)
    }

    @Test("process 0 holds rows of heads 0 to 8")
    func firstProcessHeads() throws {
        #expect(try Self.headsHoldingRows(rank: 0) == Array(0 ... Self.straddlingHead))
    }

    @Test("process 1 holds rows of heads 8 to 15")
    func secondProcessHeads() throws {
        #expect(
            try Self.headsHoldingRows(rank: 1)
                == Array(Self.straddlingHead ..< realNGramConfiguration.headCount))
    }

    @Test("process 0 holds the straddling head from its start to the boundary")
    func firstProcessStraddlingWindow() throws {
        let window = try Self.makePlan().windows(rank: 0)[Self.straddlingHead]

        #expect(
            window
                == Qwen4ExpNGramRowWindow(
                    start: Self.straddlingHeadStart,
                    count: Self.boundary - Self.straddlingHeadStart))
    }

    @Test("process 1 holds the straddling head from the boundary to its end")
    func secondProcessStraddlingWindow() throws {
        let window = try Self.makePlan().windows(rank: 1)[Self.straddlingHead]
        let end =
            Self.hasher.headOffsets[Self.straddlingHead]
            + Self.hasher.headVocabularySizes[Self.straddlingHead]

        #expect(window == Qwen4ExpNGramRowWindow(start: Self.boundary, count: end - Self.boundary))
    }

    @Test("shards that the group does not divide throw")
    func indivisibleShardsThrow() {
        let processes = 3
        #expect(
            throws: TensorParallelShardingError.indivisible(
                quantity: "split_ngram_parts", count: Self.shardCount, groupSize: processes)
        ) {
            try Qwen4ExpNGramShardPlan(
                hasher: Self.hasher, shardCount: Self.shardCount, groupSize: processes)
        }
    }
}

/// The shard rows of Qwen4-35B-A3B, whose config pads the rows of the head tables of a PLE layer
/// to `make_ngram_vocab_size_divisible_by` 512 before `split_ngram_parts` 128 split them.
struct Qwen4MoENGramShardRowsTests {

    /// The `split_ngram_parts` of the Qwen4-35B-A3B config.
    private static let shardCount = 128

    /// The `make_ngram_vocab_size_divisible_by` of the Qwen4-35B-A3B config.
    private static let paddingMultiple = 512

    /// The hash of the first PLE layer of Qwen4-35B-A3B (`ngram_vocab_size_base` 10,000,000):
    /// 16 head tables of 160,003,086 rows in all.
    private static let hasher: Qwen4ExpNGramHasher = {
        var configuration = realNGramConfiguration
        configuration.vocabularySizeBase = 10_000_000
        return Qwen4ExpNGramHasher(configuration: configuration, pleLayerIndex: 0)
    }()

    @Test("the head tables of the first PLE layer hold 160,003,086 rows")
    func headRows() {
        #expect(Self.hasher.headVocabularySizes.reduce(0, +) == 160_003_086)
    }

    @Test("each shard of mlx-community/Qwen4-35B-A3B-oQ4e-mtp holds 1,250,028 rows")
    func paddedShardRows() throws {
        let plan = try Qwen4ExpNGramShardPlan(
            hasher: Self.hasher, shardCount: Self.shardCount,
            paddingMultiple: Self.paddingMultiple, groupSize: groupSize)

        #expect(plan.shardRows == 1_250_028)
    }

    @Test("without the padding the shards would hold 1,250,025 rows")
    func unpaddedShardRows() {
        #expect(
            Qwen4ExpNGramShardPlan.shardRows(of: Self.hasher, shardCount: Self.shardCount)
                == 1_250_025)
    }

    @Test("the 128-row padding of Qwen3.8-Flash-Next keeps its 2,500,012-row shards")
    func flashNextPaddingKeepsItsShards() {
        let hasher = Qwen4ExpNGramHasher(configuration: realNGramConfiguration, pleLayerIndex: 0)

        #expect(
            Qwen4ExpNGramShardPlan.shardRows(
                of: hasher, shardCount: Self.shardCount, paddingMultiple: 128) == 2_500_012)
    }
}

/// The n-gram embedding of a tiny config, split as the real one: four head tables of 11, 13,
/// 17 and 19 rows in 8 shards of 8 rows, the last 4 of them padding. Process 1 starts at row 32,
/// inside head 2 (rows 24 to 40).
struct Qwen4ExpNGramEmbeddingTensorParallelTests {

    /// The shards of the tiny checkpoint.
    private static let shardCount = 8

    /// The width of the concatenated head embeddings: 4 heads of 64, whole 4-bit groups of 32.
    private static let embeddingDimensions = 256

    /// The quantization of the real n-gram tables.
    private static let quantizationGroupSize = 32

    /// The bits of the real n-gram tables.
    private static let quantizationBits = 4

    /// The seed of the table weights.
    private static let weightSeed: UInt64 = 43

    /// The prompt token ids.
    private static let prompt: [Int32] = [3, 9, 7, 21, 44, 2, 7, 7, 30]

    /// The decode token ids after the prompt.
    private static let decodeTokens: [Int32] = [12, 7, 48]

    /// The hash of the tiny goldens, with tables of ``embeddingDimensions``.
    private static let configuration = {
        var configuration = tinyNGramConfiguration
        configuration.embeddingDimensions = embeddingDimensions
        return configuration
    }()

    private static func makePlan(_ embedding: Qwen4ExpNGramEmbedding) throws
        -> Qwen4ExpNGramShardPlan
    {
        try makeNGramShardPlan(hasher: embedding.hasher, shardCount: shardCount)
    }

    /// An embedding of the configuration, quantized as the real tables are, of random weight.
    private static func makeQuantizedEmbedding() -> Qwen4ExpNGramEmbedding {
        let embedding = Qwen4ExpNGramEmbedding(configuration, pleLayerIndex: 0)
        quantize(model: embedding, groupSize: quantizationGroupSize, bits: quantizationBits)
        return embedding
    }

    /// The embedding on seeded random weights, quantized as the real tables are.
    private static func makeEmbedding() -> Qwen4ExpNGramEmbedding {
        let embedding = withRandomState(MLXRandom.RandomState(seed: weightSeed)) {
            makeQuantizedEmbedding()
        }
        eval(embedding)
        return embedding
    }

    /// A copy of `whole` that keeps the rows of process `rank`.
    private static func share(of whole: Qwen4ExpNGramEmbedding, rank: Int) throws
        -> Qwen4ExpNGramEmbedding
    {
        let embedding = try TensorParallelShares.copy(of: whole, makeQuantizedEmbedding)
        embedding.keepRows(try makePlan(whole).windows(rank: rank))
        return embedding
    }

    /// The embedding of the prompt, then of each decode token, through one cache.
    private static func run(_ embedding: Qwen4ExpNGramEmbedding) -> [MLXArray] {
        let cache = ArraysCache(size: Qwen4ExpPLECacheSlot.count)
        let prefill = embedding(MLXArray(prompt).reshaped(1, -1), cache: cache)
        let decode = decodeTokens.map { embedding(MLXArray([$0]).reshaped(1, 1), cache: cache) }
        let outputs = [prefill] + decode
        eval(outputs)
        return outputs
    }

    /// The packed weights of the head tables that the checkpoint helper splits from the shards
    /// of process `rank` alone, with the window sizes of the process.
    private static func tablesOfShards(of whole: Qwen4ExpNGramEmbedding, rank: Int) throws
        -> [MLXArray]
    {
        let plan = try makePlan(whole)
        let rows = plan.shardRows
        let concatenation = concatenated(whole.tables.map(\.weight))
        let padding = rows * shardCount - concatenation.dim(0)
        let padded = concatenated([
            concatenation,
            MLXArray.zeros(
                [padding] + concatenation.shape.dropFirst(),
                dtype: concatenation.dtype),
        ])
        let shards = (0 ..< shardCount).map { padded[($0 * rows) ..< (($0 + 1) * rows)] }
        let perProcess = shardCount / groupSize
        let rankShards = Array(shards[(rank * perProcess) ..< ((rank + 1) * perProcess)])
        return Qwen4ExpCheckpoint.splitRows(
            rankShards, sizes: plan.windows(rank: rank).map(\.count))
    }

    @Test("a head of the tiny tables straddles the boundary of the two processes")
    func aHeadStraddles() throws {
        let plan = try Self.makePlan(Self.makeEmbedding())
        let first = plan.windows(rank: 0)
        let second = plan.windows(rank: 1)

        #expect(zip(first, second).contains { $0.count > 0 && $1.count > 0 })
    }

    @Test(
        "the kept rows of each process are the tables the checkpoint helper splits from its own shards",
        arguments: [0, 1])
    func keptRowsAreTheTablesOfTheShards(rank: Int) throws {
        let whole = Self.makeEmbedding()
        let expected = try Self.tablesOfShards(of: whole, rank: rank)

        let kept = try Self.share(of: whole, rank: rank).tables.map(\.weight)

        #expect(kept.map(\.shape) == expected.map(\.shape))
        #expect(zip(kept, expected).allSatisfy { arrayEqual($0, $1).item(Bool.self) })
    }

    @Test(
        "the lookups of the two processes sum to the whole embedding through a prefill and a decode"
    )
    func lookupsSumToTheWholeEmbedding() throws {
        let whole = Self.makeEmbedding()
        let expected = Self.run(whole)

        let rankOutputs = try (0 ..< groupSize).map {
            Self.run(try Self.share(of: whole, rank: $0))
        }
        let sums = TensorParallelShares.sumOfSteps(rankOutputs)

        #expect(zip(sums, expected).allSatisfy { arrayEqual($0, $1).item(Bool.self) })
    }
}
