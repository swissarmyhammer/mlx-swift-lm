// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// A cluster `qwen4_exp` model whose generation asks for an 8-bit KV cache quantizes the
/// attention cache of each full-attention layer on every rank, keeps the indexer and the gated
/// delta caches in full precision, rewinds the rejected drafts of an MTP round in all three, and
/// reuses its prompt cache.
///
/// The worker is an ``InProcessRemoteModelWorker`` over the tiny checkpoint of
/// ``Qwen4ExpTinyFixture`` (``Qwen4ExpClusterFixture``). The prompt is longer than the indexer
/// budget of the tiny model, so the full-attention layers take the sparse mask.
@Suite("A cluster qwen4_exp model quantizes the attention caches of its workers", .serialized)
struct Qwen4ExpClusterQuantizedKVCacheTests {

    /// The tokens of the prompt of each generation: past the indexer budget of 8.
    private static let prompt = [1, 7, 3, 9, 2, 11, 5, 13, 4, 8, 7, 7]

    /// The tokens of the prompt of each turn of a chat session; the first is past the indexer
    /// budget.
    private static let chatPrompts = [[1, 7, 3, 9, 2, 11, 5, 13, 4, 8], [12, 6, 10]]

    /// The tokens each generation decodes.
    private static let maxTokens = 16

    /// The bits of the quantized KV cache.
    private static let kvBits = 8

    /// The full-attention layers of the tiny model, each of whose attention caches quantizes.
    private static let attentionLayerCount = 2

    /// The ranks of a worker with one follower.
    private static let followerCount = 1

    /// Greedy parameters of ``maxTokens`` tokens with an 8-bit KV cache.
    private static let quantized = Qwen4ExpClusterFixture.parameters(
        maxTokens: maxTokens, kvBits: kvBits)

    /// The caches every rank holds after a greedy generation of ``quantized`` on a worker of
    /// one follower, rank 0 first.
    private static func rankCachesAfterAGeneration() async throws -> [[KVCache]] {
        let fixture = try await Qwen4ExpClusterFixture.make()
        let worker = fixture.makeWorker(followerCount: followerCount)
        let context = try fixture.makeClusteredModelContext(worker: worker)
        let cache = try context.model.newCache(parameters: quantized)
        _ = try await Qwen35MTPFixture.collect(
            try generateTokens(
                input: Qwen4ExpClusterFixture.input(prompt), cache: cache, parameters: quantized,
                context: context))
        let remote = try #require(cache.first as? RemoteKVCache)
        let ranks = worker.rankLayerCaches(of: remote.id)
        try #require(ranks.count == followerCount + 1)
        return ranks
    }

    /// The tokens of one greedy generation of `parameters` on `context`.
    private static func decode(
        _ tokens: [Int], context: ModelContext, parameters: GenerateParameters
    ) async throws -> Qwen35MTPFixture.GreedyDecode {
        try await Qwen35MTPFixture.collect(
            try generateTokens(
                input: Qwen4ExpClusterFixture.input(tokens), parameters: parameters,
                context: context))
    }

    // MARK: - kvBits reaches the worker

    @Test("after a generation of kvBits 8 every rank holds quantized attention caches")
    func everyRankHoldsQuantizedAttentionCaches() async throws {
        let ranks = try await Self.rankCachesAfterAGeneration()

        let quantizedCounts = ranks.map { caches in
            Qwen4ExpClusterFixture.attentionCaches(caches).count { $0 is QuantizedKVCache }
        }
        #expect(quantizedCounts == [Self.attentionLayerCount, Self.attentionLayerCount])
    }

    @Test("the cache status of each rank reports its attention layers compressed")
    func theCacheStatusOfEachRankReportsTheAttentionLayersCompressed() async throws {
        let ranks = try await Self.rankCachesAfterAGeneration()
        let configuration = try #require(try Self.quantized.resolvedKVCacheConfiguration())

        let compressed = ranks.map {
            KVCacheStatus(cache: $0, configuration: configuration).compressedLayerCount
        }
        #expect(compressed == [Self.attentionLayerCount, Self.attentionLayerCount])
    }

    @Test("the indexer caches of every rank stay in full precision")
    func theIndexerCachesStayInFullPrecision() async throws {
        let ranks = try await Self.rankCachesAfterAGeneration()

        let indexers = ranks.flatMap(Qwen4ExpClusterFixture.indexerCaches)
        #expect(indexers.count == Self.attentionLayerCount * (Self.followerCount + 1))
        #expect(indexers.allSatisfy { $0 is Qwen4ExpIndexerKeyCache })
    }

    @Test("the gated delta caches of every rank stay in full precision")
    func theGatedDeltaCachesStayInFullPrecision() async throws {
        let ranks = try await Self.rankCachesAfterAGeneration()

        #expect(
            ranks.flatMap(Qwen4ExpClusterFixture.gatedDeltaCaches).allSatisfy {
                $0 is MambaCache
            })
    }

    @Test("a greedy generation of kvBits 8 writes the local tokens")
    func aGreedyGenerationOfKVBitsWritesTheLocalTokens() async throws {
        let fixture = try await Qwen4ExpClusterFixture.make()
        let local = try await Self.decode(
            Self.prompt, context: fixture.makeModelContext(), parameters: Self.quantized)

        let clustered = try await Self.decode(
            Self.prompt,
            context: fixture.makeClusteredModelContext(
                worker: fixture.makeWorker(followerCount: Self.followerCount)),
            parameters: Self.quantized)

        #expect(clustered.tokens == local.tokens)
    }

    // MARK: - MTP

    /// The tokens, the completion, the remote cache and the worker of one greedy MTP generation
    /// of ``quantized`` on a drafting worker of one follower.
    private static func speculate(_ fixture: Qwen4ExpClusterFixture) async throws -> (
        decode: Qwen35MTPFixture.GreedyDecode, cache: RemoteKVCache,
        worker: InProcessRemoteModelWorker
    ) {
        let worker = fixture.makeWorker(drafting: true, followerCount: followerCount)
        let context = try fixture.makeClusteredModelContext(worker: worker)
        let model = try #require(context.model as? ClusterLanguageModel)
        let cache = try model.newCache(parameters: quantized)
        let decode = try await Qwen35MTPFixture.collect(
            try generateTokens(
                input: Qwen4ExpClusterFixture.input(prompt), cache: cache, parameters: quantized,
                context: context, mtpDrafter: try #require(model.mtpDrafter)))
        return (decode, try #require(cache.first as? RemoteKVCache), worker)
    }

    @Test("a greedy MTP generation of kvBits 8 writes the plain tokens of kvBits 8")
    func aGreedyMTPGenerationOfKVBitsWritesThePlainTokens() async throws {
        let fixture = try await Qwen4ExpClusterFixture.make()
        let plain = try await Self.decode(
            Self.prompt, context: fixture.makeModelContext(), parameters: Self.quantized)

        let speculative = try await Self.speculate(fixture)

        #expect(speculative.decode.tokens == plain.tokens)
    }

    @Test("a greedy MTP generation of kvBits 8 rejects drafts")
    func aGreedyMTPGenerationOfKVBitsRejectsDrafts() async throws {
        let speculative = try await Self.speculate(try await Qwen4ExpClusterFixture.make())

        let info = speculative.decode.info
        #expect((info.proposedDraftTokens ?? 0) > (info.acceptedDraftTokens ?? 0))
    }

    @Test(
        "after the rejects of an MTP generation of kvBits 8 every cache of every rank holds the offset of rank 0"
    )
    func afterTheRejectsEveryCacheHoldsTheOffset() async throws {
        let speculative = try await Self.speculate(try await Qwen4ExpClusterFixture.make())

        let offsets = speculative.worker.rankLayerCaches(of: speculative.cache.id).flatMap {
            caches in
            Qwen4ExpClusterFixture.attentionCaches(caches)
                + Qwen4ExpClusterFixture.indexerCaches(caches)
                + Qwen4ExpClusterFixture.gatedDeltaCaches(caches)
        }.map(\.offset)
        #expect(!offsets.isEmpty)
        #expect(offsets.allSatisfy { $0 == speculative.cache.offset })
    }

    @Test("after the rejects of an MTP generation of kvBits 8 the attention caches stay quantized")
    func afterTheRejectsTheAttentionCachesStayQuantized() async throws {
        let speculative = try await Self.speculate(try await Qwen4ExpClusterFixture.make())

        let attention = speculative.worker.rankLayerCaches(of: speculative.cache.id).flatMap(
            Qwen4ExpClusterFixture.attentionCaches)
        #expect(attention.count == Self.attentionLayerCount * (Self.followerCount + 1))
        #expect(attention.allSatisfy { $0 is QuantizedKVCache })
    }

    // MARK: - Prompt cache

    /// The turns of ``chatPrompts`` on a clustered chat session of ``quantized``, and the
    /// caches every rank holds after the last turn, read while the session still holds them:
    /// a released session releases its caches on the worker.
    private static func clusteredTurns(_ fixture: Qwen4ExpClusterFixture) async throws -> (
        turns: [ChatTurn], rankCaches: [[KVCache]]
    ) {
        let worker = fixture.makeWorker(followerCount: followerCount)
        let session = ChatSession(
            try fixture.makeClusteredModelContext(worker: worker), generateParameters: quantized)
        var turns: [ChatTurn] = []
        for prompt in chatPrompts {
            turns.append(try await ChatTurn(session, prompt: fixture.text(for: prompt)))
        }
        return withExtendedLifetime(session) { (turns, liveRankCaches(worker)) }
    }

    /// The caches of every rank under each handle `worker` still holds: each cache a new-cache
    /// or a copy op made, and no release dropped.
    private static func liveRankCaches(_ worker: InProcessRemoteModelWorker) -> [[KVCache]] {
        let handles = worker.requests.compactMap { request -> RemoteCacheID? in
            switch request.op {
            case .newCache(let cache, _), .copy(_, into: let cache): cache
            default: nil
            }
        }
        return handles.flatMap { worker.rankLayerCaches(of: $0) }
    }

    @Test("after two chat turns of kvBits 8 every attention cache the worker holds is quantized")
    func afterTwoChatTurnsEveryAttentionCacheIsQuantized() async throws {
        let session = try await Self.clusteredTurns(try await Qwen4ExpClusterFixture.make())

        // A cache that holds no token has nothing to quantize yet.
        let attention = session.rankCaches.flatMap(
            Qwen4ExpClusterFixture.attentionCaches
        ).filter { $0.offset > 0 }
        #expect(!attention.isEmpty)
        #expect(attention.allSatisfy { $0 is QuantizedKVCache })
    }

    @Test("a second chat turn of kvBits 8 reuses the prompt cache of the first")
    func aSecondChatTurnReusesThePromptCache() async throws {
        let turns = try await Self.clusteredTurns(try await Qwen4ExpClusterFixture.make()).turns

        #expect(turns.dropFirst().allSatisfy { $0.cachedPromptTokenCount > 0 })
    }

    @Test("a second chat turn of kvBits 8 writes the tokens of a cold run of its conversation")
    func aSecondChatTurnWritesTheTokensOfAColdRun() async throws {
        let fixture = try await Qwen4ExpClusterFixture.make()
        let turns = try await Self.clusteredTurns(fixture).turns
        let firstReply = fixture.tokenizer.encode(text: turns[0].text, addSpecialTokens: false)
        let conversation = Self.chatPrompts[0] + firstReply + Self.chatPrompts[1]

        let cold = try await Self.decode(
            conversation,
            context: fixture.makeClusteredModelContext(
                worker: fixture.makeWorker(followerCount: Self.followerCount)),
            parameters: Self.quantized)

        #expect(fixture.text(for: cold.tokens) == turns[1].text)
    }
}
