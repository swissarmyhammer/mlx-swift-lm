// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The QSA attention of qwen4_exp past the indexer budget, on random float32 weights at the real
/// budget and block size: the pooled key blocks that the indexer cache keeps, and the attention
/// over the gathered keys of the blocks each query picks, against the reference path of mlx-lm,
/// which pools every block again and masks every key at each call.
@Suite(.serialized)
struct Qwen4ExpSparseDecodeTests {
    /// A small attention with the budget and the block size of the checkpoint.
    private static let configuration = Qwen4ExpAttentionConfiguration(
        hiddenSize: 64, attentionHeads: 4, kvHeads: 2, headDim: 32, rmsNormEps: 1e-6,
        ropeTheta: 10_000, partialRotaryFactor: 0.25, indexerHeads: 4, indexerKVHeads: 1,
        indexerHeadDim: 32, indexerBudget: 2048, indexerCompressRatio: 4)

    /// The largest difference of a gathered output from the reference output: the two sum the
    /// same keys in another order.
    private static let tolerance: Float = 1e-4

    /// The tokens of one prefill call.
    private static let prefillChunk = 1024

    /// The contexts past the budget that the decode tests start from.
    static let contexts = [2500, 6000, 9000]

    /// The contexts past the budget that the verify tests start from: about 3k and 9k keys.
    static let verifyContexts = [3001, 9001]

    /// The context of the tests that need one context past the budget, not a multiple of the
    /// block size.
    private static let context = 2501

    /// The decode steps of a test: more than two blocks, so the steps complete blocks.
    private static let decodeSteps = 9

    /// The tokens of one speculative verify: the bonus token and three drafts.
    private static let verifyTokens = 4

    /// The drafts each verify round rejects, one round per entry.
    private static let rejectedDrafts = [3, 1, 2, 0]

    /// The left padding of the two rows of a padded batch.
    private static let leftPadding: [Int32] = [0, 7]

    /// The bits and the group size of a quantized attention cache.
    private static let kvBits = 8
    private static let kvGroupSize = 32

    /// The seed of the weights and of the inputs.
    private static let seed: UInt64 = 2026_12_01

    // MARK: - Fixtures

    /// The attention on random weights.
    private static func makeAttention() -> Qwen4ExpAttention {
        MLXRandom.seed(seed)
        let attention = Qwen4ExpAttention(configuration)
        eval(attention)
        return attention
    }

    /// Random hidden states of `rows` rows of `tokens` tokens, the `index`-th draw.
    private static func input(_ index: Int, rows: Int = 1, tokens: Int = 1) -> MLXArray {
        MLXRandom.normal(
            [rows, tokens, configuration.hiddenSize], key: MLXRandom.key(seed + UInt64(index)))
    }

    /// One call of `attention` over `cache`, on the gathered path or on the reference path.
    private static func call(
        _ attention: Qwen4ExpAttention, _ x: MLXArray, cache: CacheList, gathers: Bool,
        leftPadding: MLXArray? = nil
    ) -> MLXArray {
        attention.gathersSparseAttention = gathers
        let mask =
            leftPadding.map {
                Qwen4ExpModelInner.paddedCausalMask(
                    tokens: x.dim(1), cache: cache[Qwen4ExpAttentionCacheChild.attention],
                    leftPadding: $0)
            } ?? (x.dim(1) > 1 ? .causal : .none)
        let output = attention(x, mask: mask, cache: cache, leftPadding: leftPadding)
        eval(output)
        return output
    }

    /// A cache that holds `tokens` random tokens of `rows` rows, prefilled in chunks on the
    /// gathered path.
    private static func prefilled(
        _ attention: Qwen4ExpAttention, tokens: Int, rows: Int = 1,
        leftPadding: MLXArray? = nil, attentionCache: KVCache = KVCacheSimple()
    ) -> CacheList {
        let cache = CacheList(attentionCache, Qwen4ExpIndexerKeyCache())
        let x = input(0, rows: rows, tokens: tokens)
        for start in stride(from: 0, to: tokens, by: prefillChunk) {
            let chunk = x[0..., start ..< min(start + prefillChunk, tokens)]
            _ = call(attention, chunk, cache: cache, gathers: true, leftPadding: leftPadding)
        }
        return cache
    }

    /// A gathered cache and a copy of it for the reference path.
    private struct CachePair {
        let gathered: CacheList
        let reference: CacheList

        /// Takes back `count` tokens from both caches.
        func trim(_ count: Int) {
            gathered.trim(count)
            reference.trim(count)
        }
    }

    /// `cache` and a copy of it.
    private static func pair(_ cache: CacheList) throws -> CachePair {
        CachePair(gathered: cache, reference: try #require(cache.copy() as? CacheList))
    }

    /// Feeds `x` into both caches of `caches`, each on its path, and gives the largest
    /// difference of the two outputs.
    private static func difference(
        _ attention: Qwen4ExpAttention, _ x: MLXArray, _ caches: CachePair,
        leftPadding: MLXArray? = nil
    ) -> Float {
        let gathered = call(
            attention, x, cache: caches.gathered, gathers: true, leftPadding: leftPadding)
        let reference = call(
            attention, x, cache: caches.reference, gathers: false, leftPadding: leftPadding)
        return qwen4ExpMaxDifference(gathered, reference)
    }

    /// The largest difference over ``decodeSteps`` decode steps of both caches, with inputs from
    /// draw `firstInput` on.
    private static func decodeDifference(
        _ attention: Qwen4ExpAttention, _ caches: CachePair, rows: Int = 1,
        leftPadding: MLXArray? = nil, firstInput: Int = 1
    ) -> Float {
        (0 ..< decodeSteps).map {
            difference(
                attention, input(firstInput + $0, rows: rows), caches, leftPadding: leftPadding)
        }.max() ?? .infinity
    }

    /// The largest difference over verify rounds of both caches: each round verifies
    /// ``verifyTokens`` tokens, rejects the drafts of ``rejectedDrafts``, then decodes one token.
    private static func verifyRoundsDifference(_ attention: Qwen4ExpAttention, _ caches: CachePair)
        -> Float
    {
        Self.rejectedDrafts.enumerated().flatMap { round, rejected in
            let verify = difference(
                attention, input(2 * round + 1, tokens: verifyTokens), caches)
            caches.trim(rejected)
            return [verify, difference(attention, input(2 * round + 2), caches)]
        }.max() ?? .infinity
    }

    /// The indexer cache of `cache`.
    private static func indexerCache(_ cache: CacheList) throws -> Qwen4ExpIndexerKeyCache {
        try #require(cache[Qwen4ExpAttentionCacheChild.indexer] as? Qwen4ExpIndexerKeyCache)
    }

    /// The blocks that `attention` pools from every key of `cache` at once.
    private static func recomputedBlocks(_ attention: Qwen4ExpAttention, _ cache: CacheList)
        throws -> MLXArray
    {
        let keys = try #require(try indexerCache(cache).state.first)[0..., 0]
        return attention.indexer.pooledBlocks(
            keys, positions: Qwen4ExpPositions(cacheOffset: 0, leftPadding: nil))
    }

    /// Whether the blocks that the indexer cache of `cache` keeps are the blocks of a full
    /// recompute, bit for bit.
    private static func blocksEqualAFullRecompute(
        _ attention: Qwen4ExpAttention, _ cache: CacheList
    ) throws -> Bool {
        let cached = try #require(try indexerCache(cache).blocks)
        return arrayEqual(cached, try recomputedBlocks(attention, cache)).item(Bool.self)
    }

    // MARK: - Decode against the reference path

    @Test("Decode past the budget matches the reference path", arguments: contexts)
    func decodeMatchesTheReferencePath(context: Int) throws {
        let attention = Self.makeAttention()
        let caches = try Self.pair(Self.prefilled(attention, tokens: context))
        #expect(Self.decodeDifference(attention, caches) < Self.tolerance)
    }

    @Test("Verify rounds and their rewinds match the reference path")
    func verifyAndRewindMatchTheReferencePath() throws {
        let attention = Self.makeAttention()
        let caches = try Self.pair(Self.prefilled(attention, tokens: Self.context))
        #expect(Self.verifyRoundsDifference(attention, caches) < Self.tolerance)
    }

    @Test("Verify rounds past the budget match the reference path", arguments: verifyContexts)
    func verifyPastTheBudgetMatchesTheReferencePath(context: Int) throws {
        let attention = Self.makeAttention()
        let caches = try Self.pair(Self.prefilled(attention, tokens: context))
        #expect(Self.verifyRoundsDifference(attention, caches) < Self.tolerance)
    }

    /// The output of a verify of `x` over `cache` through
    /// ``Qwen4ExpGatheredAttention/attention(queries:keys:values:cache:selection:scale:)``,
    /// called directly with the blocks the indexer picks.
    private static func gatheredVerify(
        _ attention: Qwen4ExpAttention, _ x: MLXArray, cache: CacheList
    ) throws -> MLXArray {
        let attentionCache = cache[Qwen4ExpAttentionCacheChild.attention]
        let projections = attention.project(x)
        let rotated = attention.rotated(projections, offset: .scalar(attentionCache.offset))
        let selection = try #require(
            attention.indexer.select(
                projected: projections.indexer, cache: cache[Qwen4ExpAttentionCacheChild.indexer],
                leftPadding: nil, cachesBlocks: true))
        let heads = Qwen4ExpGatheredAttention.attention(
            queries: rotated.queries, keys: rotated.keys, values: rotated.values,
            cache: attentionCache, selection: selection, scale: attention.scale)
        let output = attention.mergeHeadsAndProject(heads, gate: projections.gate)
        eval(output)
        return output
    }

    @Test("A verify past the budget attends over the gathered keys", arguments: verifyContexts)
    func verifyPastTheBudgetTakesTheGatheredPath(context: Int) throws {
        let attention = Self.makeAttention()
        let caches = try Self.pair(Self.prefilled(attention, tokens: context))
        let x = Self.input(1, tokens: Self.verifyTokens)

        let got = Self.call(attention, x, cache: caches.gathered, gathers: true)
        let expected = try Self.gatheredVerify(attention, x, cache: caches.reference)

        #expect(arrayEqual(got, expected).item(Bool.self))
    }

    @Test("A left-padded batch decodes like the reference path")
    func leftPaddedDecodeMatchesTheReferencePath() throws {
        let attention = Self.makeAttention()
        let padding = MLXArray(Self.leftPadding)
        let caches = try Self.pair(
            Self.prefilled(
                attention, tokens: Self.context, rows: Self.leftPadding.count,
                leftPadding: padding))
        let worst = Self.decodeDifference(
            attention, caches, rows: Self.leftPadding.count, leftPadding: padding)
        #expect(worst < Self.tolerance)
    }

    @Test("A quantized attention cache decodes like the reference path")
    func quantizedCacheDecodeMatchesTheReferencePath() throws {
        let attention = Self.makeAttention()
        let caches = try Self.pair(
            Self.prefilled(
                attention, tokens: Self.context,
                attentionCache: QuantizedKVCache(groupSize: Self.kvGroupSize, bits: Self.kvBits)))
        #expect(Self.decodeDifference(attention, caches) < Self.tolerance)
    }

    // MARK: - The cached blocks

    @Test("The cached blocks equal a full recompute after decode, verify and rewind")
    func cachedBlocksEqualAFullRecompute() throws {
        let attention = Self.makeAttention()
        let caches = try Self.pair(Self.prefilled(attention, tokens: Self.context))
        _ = Self.decodeDifference(attention, caches)
        _ = Self.verifyRoundsDifference(attention, caches)
        #expect(try Self.blocksEqualAFullRecompute(attention, caches.gathered))
    }

    @Test("A rewind drops the blocks that it leaves incomplete")
    func rewindDropsIncompleteBlocks() throws {
        let attention = Self.makeAttention()
        let cache = Self.prefilled(attention, tokens: Self.context)
        _ = Self.call(
            attention, Self.input(1, tokens: Self.verifyTokens), cache: cache, gathers: true)
        cache.trim(Self.verifyTokens - 1)
        let indexer = try Self.indexerCache(cache)
        #expect(indexer.blockCount == indexer.offset / Self.configuration.indexerCompressRatio)
    }

    @Test("A copy keeps the cached blocks")
    func copyKeepsTheCachedBlocks() throws {
        let attention = Self.makeAttention()
        let cache = Self.prefilled(attention, tokens: Self.context)
        let copy = try #require(cache.copy() as? CacheList)
        #expect(try Self.indexerCache(copy).blockCount == Self.indexerCache(cache).blockCount)
    }

    // MARK: - Prompt cache files

    /// Saves `cache` to a prompt cache file and loads it back.
    private static func roundTripped(_ cache: CacheList) throws -> CacheList {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "Qwen4ExpSparseDecodeTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("cache.safetensors")
        try savePromptCache(url: url, cache: [cache])
        let (loaded, _) = try loadPromptCache(url: url)
        return try #require(loaded.first as? CacheList)
    }

    @Test("A cache loaded from a prompt cache file decodes like the reference path")
    func promptCacheRoundTripDecodesLikeTheReferencePath() throws {
        let attention = Self.makeAttention()
        let saved = Self.prefilled(attention, tokens: Self.context)
        let caches = CachePair(
            gathered: try Self.roundTripped(saved),
            reference: try #require(saved.copy() as? CacheList))
        #expect(Self.decodeDifference(attention, caches) < Self.tolerance)
    }

    @Test("A cache loaded from a prompt cache file pools its blocks again at its first decode")
    func promptCacheRoundTripPoolsTheBlocksAgain() throws {
        let attention = Self.makeAttention()
        let loaded = try Self.roundTripped(Self.prefilled(attention, tokens: Self.context))
        _ = Self.call(attention, Self.input(1), cache: loaded, gathers: true)
        #expect(try Self.blocksEqualAFullRecompute(attention, loaded))
    }

    // MARK: - The gathered tokens

    /// The shapes of the selection tests: the tokens of the call and the left padding.
    struct SelectionCase: CustomTestStringConvertible, Sendable {
        let tokens: Int
        let leftPadding: [Int32]?
        var testDescription: String { "\(tokens) tokens, padding \(leftPadding ?? [])" }
    }

    /// A decode step, a verify, and a padded decode step.
    static let selectionCases = [
        SelectionCase(tokens: 1, leftPadding: nil),
        SelectionCase(tokens: verifyTokens, leftPadding: nil),
        SelectionCase(tokens: 1, leftPadding: leftPadding),
    ]

    /// The keys that `tokens` mark, as a `[batch, queries, keys]` boolean mask.
    private static func marked(_ tokens: Qwen4ExpGatheredTokens, keyCount: Int) -> MLXArray {
        let indices =
            tokens.kept.map { which($0, tokens.columns, MLXArray(Int32(keyCount))) }
            ?? tokens.columns
        let empty = MLXArray.zeros(
            [indices.dim(0), indices.dim(1), keyCount + 1], dtype: .bool)
        return putAlong(empty, indices, values: MLXArray(true), axis: -1)[.ellipsis, ..<keyCount]
    }

    /// The selection of the indexer for one call of `selectionCase` past the budget.
    private static func selection(_ selectionCase: SelectionCase) throws
        -> Qwen4ExpBlockSelection
    {
        let attention = makeAttention()
        let padding = selectionCase.leftPadding.map { MLXArray($0) }
        let rows = selectionCase.leftPadding?.count ?? 1
        let cache = prefilled(attention, tokens: context, rows: rows, leftPadding: padding)
        let projected = attention.indexer.indexQKProj(
            input(1, rows: rows, tokens: selectionCase.tokens))
        return try #require(
            attention.indexer.select(
                projected: projected, cache: cache[Qwen4ExpAttentionCacheChild.indexer],
                leftPadding: padding, cachesBlocks: true))
    }

    @Test("The gathered tokens are the tokens of the reference mask", arguments: selectionCases)
    func gatheredTokensAreTheMaskedTokens(_ selectionCase: SelectionCase) throws {
        let selection = try Self.selection(selectionCase)
        let marked = Self.marked(selection.gatheredTokens(), keyCount: selection.keyCount)
        #expect(arrayEqual(marked, selection.mask.squeezed(axis: 1)).item(Bool.self))
    }

    @Test("The gathered tokens of a query hold no key twice", arguments: selectionCases)
    func gatheredTokensHoldNoKeyTwice(_ selectionCase: SelectionCase) throws {
        let selection = try Self.selection(selectionCase)
        let tokens = selection.gatheredTokens()
        let gatheredCount =
            tokens.kept.map { $0.asType(.int32).sum() } ?? MLXArray(Int32(tokens.columns.size))
        let maskedCount = selection.mask.asType(.int32).sum()
        #expect(gatheredCount.item(Int32.self) == maskedCount.item(Int32.self))
    }
}
