// Copyright © 2026 Apple Inc.
//
// The buffers an MTP round of the Qwen 3.5 text target reuses from round to round.
//
// A verify writes the K/V of its tokens into the K/V buffer of each attention layer. MLX writes
// in place only when nothing else holds a view of that buffer; any other holder makes the write
// copy the whole buffer, which at 100k context tokens is about 0.4 GiB for each such layer and
// round. The shared K/V that the target emits for its drafter is such a view, and the Qwen MTP
// drafter never reads it: a round drops it before its verify, and the buffer stays the same
// from round to round within one capacity step of the cache.

import Foundation
import MLX
import MLXLMTestSupport
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct MTPRoundBufferReuseTests {

    /// The prompt of each decode of these tests.
    private static let prompt = [3, 14, 15, 9, 2, 6, 5, 35]

    /// The tokens each decode generates: a few rounds, within one capacity step of the K/V
    /// buffers, so that no round grows them.
    private static let generatedTokenCount = 40

    /// The keys and the values of every attention layer of `cache`.
    private static func keyValueBuffers(_ cache: [KVCache]) -> [MLXArray] {
        cache.compactMap { $0 as? KVCacheSimple }.flatMap { layer in
            [layer.keys, layer.values].compactMap { $0 }
        }
    }

    /// The rounds of a greedy MTP decode, and those of them that wrote the K/V of their verify
    /// into the buffers the round before wrote.
    ///
    /// - Parameters:
    ///   - mode: How the drafter of the fixture drafts.
    ///   - holdsBuffers: Whether something else holds a view of each buffer during a round, so
    ///     that no round can write in place.
    /// - Returns: The rounds, and the rounds in place.
    /// - Throws: The error of the fixture.
    private static func rounds(
        mode: Qwen35MTPFixture.DrafterMode, holdsBuffers: Bool = false
    ) throws -> (all: Int, inPlace: Int) {
        var iterator = try Qwen35MTPFixture(drafter: mode).greedyMTPIterator(
            over: prompt, blockSize: Qwen35MTPFixture.blockSize, maxTokens: generatedTokenCount)
        try #require(iterator.next() != nil)
        var roundCount = iterator.speculativeDecodingTelemetry?.roundCount ?? 0
        var addresses = keyValueBuffers(iterator.mainCache).map(BufferAddress.of)
        try #require(!addresses.isEmpty)
        var views: [MLXArray] = []
        var rounds = (all: 0, inPlace: 0)
        while true {
            if holdsBuffers {
                views = keyValueBuffers(iterator.mainCache).map { $0[.ellipsis, ..<1, 0...] }
                eval(views)
            }
            guard iterator.next() != nil else { return rounds }
            let count = iterator.speculativeDecodingTelemetry?.roundCount ?? 0
            guard count > roundCount else { continue }
            roundCount = count
            let written = keyValueBuffers(iterator.mainCache).map(BufferAddress.of)
            rounds.all += 1
            rounds.inPlace += written == addresses ? 1 : 0
            addresses = written
        }
    }

    /// The rounds of a greedy MTP decode write the K/V of their verify into the buffers the
    /// round before wrote: they copy the K/V buffer of no attention layer, the layer whose K/V
    /// the target emits for its drafter included.
    ///
    /// On a Mac with a busy CPU a single round can copy a buffer, which costs nothing a person
    /// notices. A holder of the buffers makes every round copy, thus most rounds must not.
    @Test(arguments: [Qwen35MTPFixture.DrafterMode.copiesTarget, .independent])
    func theRoundsWriteTheKeyValueBuffersInPlace(mode: Qwen35MTPFixture.DrafterMode) throws {
        let rounds = try Self.rounds(mode: mode)

        #expect(rounds.all > 1)
        #expect(rounds.inPlace * 2 > rounds.all)
    }

    /// A holder of the K/V buffers makes every round copy them, thus the count of
    /// ``theRoundsWriteTheKeyValueBuffersInPlace(mode:)`` shows such a holder.
    @Test(arguments: [Qwen35MTPFixture.DrafterMode.copiesTarget, .independent])
    func aHolderOfTheBuffersMakesEveryRoundCopy(mode: Qwen35MTPFixture.DrafterMode) throws {
        let rounds = try Self.rounds(mode: mode, holdsBuffers: true)

        #expect(rounds.all > 1)
        #expect(rounds.inPlace == 0)
    }

    /// Dropping the shared K/V before the verify changes no token: the greedy MTP stream still
    /// equals plain decode.
    @Test(arguments: [Qwen35MTPFixture.DrafterMode.copiesTarget, .independent])
    func theGreedyStreamStillEqualsPlainDecode(mode: Qwen35MTPFixture.DrafterMode) async throws {
        let fixture = try Qwen35MTPFixture(drafter: mode)
        let plain = try await fixture.decodeGreedily(
            prompt: Self.prompt, maxTokens: Self.generatedTokenCount, speculative: false)
        let speculative = try await fixture.decodeGreedily(
            prompt: Self.prompt, maxTokens: Self.generatedTokenCount, speculative: true)

        #expect(speculative.tokens == plain.tokens)
        #expect((speculative.info.proposedDraftTokens ?? 0) > 0)
    }
}
