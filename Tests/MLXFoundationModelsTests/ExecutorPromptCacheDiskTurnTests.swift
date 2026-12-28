// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLX
import MLXLMCommon
import MLXLMTestSupport
import Testing

@testable import MLXFoundationModels

/// A session whose prompt cache went to disk answers its next turn as if the cache had stayed in
/// memory: it reads as few tokens again, and it writes the same text.
///
/// Each model is a tiny hybrid model that speculates with its own drafter. A turn that extends
/// the conversation needs only the end of the caches. A turn that changes an earlier text goes
/// back to a checkpoint, because the caches cannot rewind.
@Suite("A turn after a trip to disk reuses what it reuses from memory", .serialized)
struct ExecutorPromptCacheDiskTurnTests {

    /// The session of every pass.
    private static let sessionID = "executor-prompt-cache-disk-turn"

    /// The tokens of the instructions: more than the narrow window of the sliding layers.
    private static let instructions = [7, 21, 4, 33, 12, 18, 25, 30, 9, 41, 16, 22]

    /// The tokens of the first prompt.
    private static let firstPrompt = [3, 14, 15, 9, 2, 6, 5, 35, 24, 10]

    /// The tokens of a prompt that parts from the first one at its first token.
    private static let otherPrompt = [11, 40, 8, 27, 19]

    /// The tokens an edit adds to the first prompt.
    private static let addedTokens = [50, 51, 52]

    /// The tokens each pass generates.
    private static let generatedTokenCount = 16

    /// The model of a conversation.
    enum HybridModel: CaseIterable, Sendable {

        /// The Qwen 3.5 layout: linear layers beside full attention.
        case qwen35

        /// The Inkling 2 layout, whose window is shorter than the instructions.
        case inklingNarrowWindow

        /// The Inkling 2 layout, whose window holds the whole conversation.
        case inklingWideWindow

        /// ``inklingNarrowWindow`` with 8-bit rows in the global layers.
        case inklingNarrowWindow8Bit

        /// ``inklingWideWindow`` with 8-bit rows in the global layers.
        case inklingWideWindow8Bit

        /// The bits of the rows in the global layers, or nil for full precision.
        var kvBits: Int? {
            switch self {
            case .qwen35, .inklingNarrowWindow, .inklingWideWindow: nil
            case .inklingNarrowWindow8Bit, .inklingWideWindow8Bit: 8
            }
        }

        /// The compression of the global layers, or nil for full precision.
        func kvCache() throws -> KVCacheConfiguration? {
            try kvBits.map {
                KVCacheConfiguration(
                    strategy: .affine(try AffineKVCacheConfiguration(bits: $0, groupSize: 32)))
            }
        }

        /// The window of the sliding layers, or nil for a model that has none.
        private var windowSize: Int? {
            switch self {
            case .qwen35: nil
            case .inklingNarrowWindow, .inklingNarrowWindow8Bit: 8
            case .inklingWideWindow, .inklingWideWindow8Bit: 256
            }
        }

        /// Makes the target of `fixture`, or an Inkling 2 target of its vocabulary, and the
        /// drafter that belongs to it.
        func make(
            _ fixture: Qwen35MTPFixture
        ) throws -> (target: any MLXLMCommon.LanguageModel, drafter: any ResumableMTPDrafterModel) {
            guard let windowSize else { return (fixture.target, fixture.drafter) }
            let json = Inkling2TinyModels.draftJSON(
                vocabularySize: Qwen35MTPFixture.vocabularySize,
                unpaddedVocabularySize: Qwen35MTPFixture.vocabularySize,
                slidingWindowSize: windowSize)
            return (
                try Inkling2TinyModels.target(json: json),
                try Inkling2TinyModels.drafter(json: json)
            )
        }
    }

    /// What the turn after the trip renders.
    enum NextTurn: CaseIterable, Sendable {

        /// The first prompt, the answer and a new prompt.
        case extends

        /// The first prompt with more text after it, and no answer.
        case editsTheLastMessage

        /// Another prompt after the instructions.
        case keepsTheInstructionsAlone

        /// The tokens the caches or a checkpoint already hold for this turn.
        ///
        /// - Parameter ledgerCount: The tokens the first turn left in the caches.
        func reusableTokenCount(ledgerCount: Int) -> Int {
            let instructionsCount = ExecutorPromptCacheDiskTurnTests.instructions.count
            return switch self {
            case .extends: ledgerCount
            case .editsTheLastMessage:
                instructionsCount + ExecutorPromptCacheDiskTurnTests.firstPrompt.count
            case .keepsTheInstructionsAlone: instructionsCount
            }
        }

        /// The entries after the instructions.
        @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
        func entries(after answer: String, fixture: Qwen35MTPFixture) -> [Transcript.Entry] {
            typealias Suite = ExecutorPromptCacheDiskTurnTests
            let prompt = { TestTranscript.prompt(fixture.text(for: $0)) }
            return switch self {
            case .extends:
                [
                    prompt(Suite.firstPrompt), TestTranscript.response(answer),
                    prompt(Suite.otherPrompt),
                ]
            case .editsTheLastMessage: [prompt(Suite.firstPrompt + Suite.addedTokens)]
            case .keepsTheInstructionsAlone: [prompt(Suite.otherPrompt)]
            }
        }
    }

    /// One session of one model, with a store and a drafter of its own.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private struct Session {

        private let fixture: Qwen35MTPFixture
        private let target: any MLXLMCommon.LanguageModel
        private let drafter: any ResumableMTPDrafterModel
        private let model: MLXLanguageModel
        private let folders: [URL]
        private let kvCache: KVCacheConfiguration?
        let store: ExecutorPromptCacheStore

        /// The key of the session in ``store``.
        var key: ExecutorPromptCacheKey {
            PromptCacheTestKey.make(
                modelID: .init(model.modelID),
                sessionID: .init(ExecutorPromptCacheDiskTurnTests.sessionID),
                kvCache: kvCache)
        }

        init(_ hybrid: HybridModel) throws {
            let weights = try makeScriptedWeightsDirectory()
            let spool = PromptCacheTestStore.folder(named: "ExecutorPromptCacheDiskTurnTests")
            folders = [weights, spool]
            kvCache = try hybrid.kvCache()
            fixture = try Qwen35MTPFixture()
            (target, drafter) = try hybrid.make(fixture)
            model = fixture.makeLanguageModel(
                weights: weights, target: target,
                speculativeDecoding: try Qwen35MTPFixture.makeSpeculativeDecoding(
                    drafter: { try hybrid.make(Qwen35MTPFixture()).drafter }),
                kvCache: kvCache)
            store = ExecutorPromptCacheStore(
                directory: spool,
                capacityReader: PromptCacheSpoolFixtureVolume.capacity(ofVolumeOf:))
        }

        /// Runs one greedy pass over the instructions and `entries`.
        func respond(to entries: [Transcript.Entry]) async throws -> MTPTurn {
            let instructions = TestTranscript.instructions(
                id: ExecutorPromptCacheDiskTurnTests.sessionID,
                fixture.text(for: ExecutorPromptCacheDiskTurnTests.instructions))
            return try await MTPExecutorTurns.respond(
                to: makeExecutorRequest(
                    transcript: Transcript(entries: [instructions] + entries),
                    generationOptions: GenerationOptions(
                        samplingMode: .greedy,
                        maximumResponseTokens: ExecutorPromptCacheDiskTurnTests.generatedTokenCount
                    )),
                model: model, inside: store)
        }

        /// Runs the first turn.
        func respondToTheFirstPrompt() async throws -> MTPTurn {
            try await respond(to: [
                TestTranscript.prompt(
                    fixture.text(for: ExecutorPromptCacheDiskTurnTests.firstPrompt))
            ])
        }

        /// Runs `turn` after the first turn, which answered `answer`.
        func respond(to turn: NextTurn, after answer: String) async throws -> MTPTurn {
            try await respond(to: turn.entries(after: answer, fixture: fixture))
        }

        /// The entry of the session, which must be in memory.
        func entryInMemory() async throws -> ExecutorPromptCacheEntry {
            try #require(await store.peek(key), "The turn must check in.")
        }

        /// Moves the entry of the session from memory to disk.
        func spill() async throws {
            await store.configure(memoryBudgetBytes: 0)
            await store.waitForSpills()
            try #require(await store.peek(key) == nil, "The entry must leave memory.")
            await store.configure(memoryBudgetBytes: .max)
        }

        /// Reads the entry of the session back from disk, as the next turn does.
        func entryFromDisk() async throws -> ExecutorPromptCacheEntry {
            let handle = try #require(await store.checkOut(key).spilledHandle)
            let parameters = GenerateParameters(kvCache: kvCache)
            return try ExecutorPromptCacheFile.read(
                from: handle.url, key: handle.fileKey,
                templates: target.newCache(parameters: parameters), drafter: drafter,
                parameters: parameters)
        }

        /// Deletes the folders of the session.
        func remove() {
            for folder in folders {
                try? FileManager.default.removeItem(at: folder)
            }
        }
    }

    /// Expects two lists of caches to hold the same tokens and the same arrays.
    private static func expectEqualCaches(
        _ actual: [KVCache], _ expected: [KVCache], _ label: String
    ) {
        #expect(actual.map(\.offset) == expected.map(\.offset), "\(label): offsets")
        #expect(actual.map(\.metaState) == expected.map(\.metaState), "\(label): meta state")
        PromptCacheArrayExpectations.expectEqual(
            actual.flatMap(\.state), expected.flatMap(\.state), label)
    }

    /// Expects two drafter states to stand at the same position and to hold the same arrays.
    private static func expectEqualDrafterStates(
        _ actual: MTPDrafterContinuation?, _ expected: MTPDrafterContinuation?, _ label: String
    ) throws {
        let actual = try #require(actual, "\(label): the state from disk")
        let expected = try #require(expected, "\(label): the state in memory")
        #expect(try actual.metadata() == expected.metadata(), "\(label): positions")
        let (actualArrays, expectedArrays) = (try actual.arrays(), try expected.arrays())
        let names = expectedArrays.keys.sorted()
        #expect(actualArrays.keys.sorted() == names, "\(label): names")
        PromptCacheArrayExpectations.expectEqual(
            names.compactMap { actualArrays[$0] }, names.compactMap { expectedArrays[$0] }, label)
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test("the caches and the drafter state come back equal", arguments: HybridModel.allCases)
    func theCachesAndTheDrafterStateComeBackEqual(_ hybrid: HybridModel) async throws {
        let session = try Session(hybrid)
        defer { session.remove() }
        _ = try await session.respondToTheFirstPrompt()
        let inMemory = try await session.entryInMemory()
        try await session.spill()

        let fromDisk = try await session.entryFromDisk()

        #expect(fromDisk.tokens == inMemory.tokens)
        let attention = fromDisk.caches.map { ($0 as? CacheList)?[0] ?? $0 }
        #expect(
            attention.contains { $0 is QuantizedKVCacheProtocol } == (hybrid.kvBits != nil))
        Self.expectEqualCaches(fromDisk.caches, inMemory.caches, "caches")
        try Self.expectEqualDrafterStates(
            fromDisk.drafterState, inMemory.drafterState, "drafter state")
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test("the checkpoints come back equal", arguments: HybridModel.allCases)
    func theCheckpointsComeBackEqual(_ hybrid: HybridModel) async throws {
        let session = try Session(hybrid)
        defer { session.remove() }
        _ = try await session.respondToTheFirstPrompt()
        let inMemory = try await session.entryInMemory()
        try await session.spill()

        let fromDisk = try await session.entryFromDisk()

        try #require(inMemory.checkpoints.count == 2)
        #expect(fromDisk.checkpoints.map(\.tokens) == inMemory.checkpoints.map(\.tokens))
        for (actual, expected) in zip(fromDisk.checkpoints, inMemory.checkpoints) {
            let label = "checkpoint at \(expected.tokens.count)"
            Self.expectEqualCaches(
                try #require(try actual.restoredCopy(of: fromDisk.caches)),
                try #require(try expected.restoredCopy(of: inMemory.caches)), label)
            try Self.expectEqualDrafterStates(
                actual.drafterContinuation, expected.drafterContinuation, label)
        }
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(
        "the next turn reuses the same tokens and writes the same text",
        arguments: HybridModel.allCases, NextTurn.allCases)
    func theNextTurnReusesTheSameTokens(_ hybrid: HybridModel, _ next: NextTurn) async throws {
        let inMemory = try Session(hybrid)
        let onDisk = try Session(hybrid)
        defer {
            inMemory.remove()
            onDisk.remove()
        }
        let answer = try await inMemory.respondToTheFirstPrompt().responseText
        try #require(try await onDisk.respondToTheFirstPrompt().responseText == answer)
        let ledgerCount = try await inMemory.entryInMemory().tokens.count
        try await onDisk.spill()

        let expected = try await inMemory.respond(to: next, after: answer)
        let actual = try await onDisk.respond(to: next, after: answer)

        #expect(
            expected.usage.first?.cachedPromptTokenCount
                == next.reusableTokenCount(ledgerCount: ledgerCount))
        #expect(
            actual.usage.first?.cachedPromptTokenCount
                == expected.usage.first?.cachedPromptTokenCount)
        #expect(!expected.responseText.isEmpty)
        #expect(actual.responseText == expected.responseText)
        #expect(actual.speculated == expected.speculated)
    }

    /// The turn after the trip extends the conversation past the window of the sliding layers.
    /// The instructions checkpoint it carries must still serve the turn after that one.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(
        "a checkpoint from disk still serves after another turn", arguments: HybridModel.allCases)
    func aCheckpointFromDiskServesAfterAnotherTurn(_ hybrid: HybridModel) async throws {
        let session = try Session(hybrid)
        defer { session.remove() }
        let answer = try await session.respondToTheFirstPrompt().responseText
        try await session.spill()
        _ = try await session.respond(to: .extends, after: answer)

        let turn = try await session.respond(to: .keepsTheInstructionsAlone, after: answer)

        #expect(turn.usage.first?.cachedPromptTokenCount == Self.instructions.count)
    }
}

#endif
