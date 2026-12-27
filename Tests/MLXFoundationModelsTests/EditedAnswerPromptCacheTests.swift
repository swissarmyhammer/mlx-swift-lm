// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMTestSupport
import Testing

@testable import MLXFoundationModels
@testable import MLXLMCommon

/// A host that changes the last answer of its transcript (an edit, a compaction, a redaction)
/// gets a next turn that reads the changed answer, and nothing of the old one.
///
/// The committed-turn rule of each protocol keeps the tokens the model wrote, because the render
/// cannot write them again. The rule must see that the host wrote something else.
@Suite(.serialized)
struct EditedAnswerPromptCacheTests {

    /// The reasoning the model writes in the first turn.
    private static let writtenReasoning = "old thought"

    /// The answer the model writes in the first turn. The template trims it.
    private static let writtenAnswer = "old answer\n"

    /// The prompt of the second turn.
    private static let secondPrompt = "go on"

    /// What the host left of the first turn.
    enum Edit: CaseIterable, Sendable {
        case unchanged
        case droppedReasoning
        case shorterAnswer
        case longerAnswer
        case answerOfTheSameLength
        case reasoningAlone

        /// Whether the transcript still says what the model wrote.
        var restatesTheTurn: Bool { self == .unchanged || self == .droppedReasoning }

        /// The reasoning the transcript of the second turn holds, or nil for none.
        var reasoning: String? {
            switch self {
            case .droppedReasoning: nil
            case .reasoningAlone: "new thought"
            default: writtenReasoning
            }
        }

        /// The answer the transcript of the second turn holds.
        var answer: String {
            switch self {
            case .unchanged, .droppedReasoning, .reasoningAlone: writtenAnswer
            case .shorterAnswer: "new"
            case .longerAnswer: "new answer that says more\n"
            case .answerOfTheSameLength: "new answer\n"
            }
        }
    }

    /// The text the cache held around the second turn.
    private struct SecondTurn {
        /// What the cache held after the first turn, or nil when it went to disk.
        let firstLedger: String?

        /// What the cache holds after the second turn, in the order the model read it, or nil
        /// when it went to disk.
        let ledger: String?

        /// What the second generation fed.
        let fed: String

        /// The prompt tokens the cache served.
        let reusedTokenCount: Int
    }

    /// Runs the first turn, applies `edit` to its entries, and runs the second turn.
    ///
    /// - Parameters:
    ///   - edit: What the host changes between the turns.
    ///   - turnProtocol: The protocol of the model.
    ///   - recurrentLayerCount: The layers whose state cannot rewind.
    ///   - memoryBudget: The bytes the store keeps in memory. Zero sends the cache to disk.
    /// - Returns: What the second turn read.
    /// - Throws: The error of a pass, or an issue when the first pass wrote something else.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func secondTurn(
        after edit: Edit, _ turnProtocol: CommittedTurnProtocol, recurrentLayerCount: Int = 0,
        memoryBudget: Int = .max
    ) async throws -> SecondTurn {
        let weights = try makeScriptedWeightsDirectory()
        let folder = PromptCacheTestStore.folder(named: "EditedAnswerPromptCacheTests")
        defer {
            for directory in [weights, folder] {
                try? FileManager.default.removeItem(at: directory)
            }
        }
        let recorder = ScriptedPromptRecorder()
        let model = CommittedTurnConversation.model(
            turnProtocol,
            rounds: [
                writtenReasoning + CommittedTurnByteTokenizer.close + writtenAnswer,
                "then" + CommittedTurnByteTokenizer.close + "done",
            ],
            weights: weights, recurrentLayerCount: recurrentLayerCount, recorder: recorder)
        let store = ExecutorPromptCacheStore(
            directory: folder, capacityReader: PromptCacheSpoolFixtureVolume.capacity(ofVolumeOf:))
        await store.configure(memoryBudgetBytes: memoryBudget)
        let sessionID = "edited-answer"
        let key = PromptCacheTestKey.make(
            modelID: .init(model.modelID), sessionID: .init(sessionID))
        let opening = [
            TestTranscript.instructions(id: sessionID, "be brief"), TestTranscript.prompt("begin"),
        ]

        let first = try await ScriptedExecutorPass.respond(
            over: Transcript(entries: opening), model: model, inside: store)
        try #require(first.responseText == writtenAnswer)
        try #require(first.reasoningText == writtenReasoning)
        await store.waitForSpills()
        let firstLedger = await store.peek(key)?.tokens

        let reasoning = edit.reasoning.map {
            Transcript.Entry.reasoning(
                Transcript.Reasoning(segments: TestTranscript.textSegments($0)))
        }
        let second = try await ScriptedExecutorPass.respond(
            over: Transcript(
                entries: opening + [TestTranscript.response(edit.answer)]
                    + [reasoning].compactMap { $0 } + [TestTranscript.prompt(secondPrompt)]),
            model: model, inside: store)
        await store.waitForSpills()
        let text = { (tokens: [Int]) in
            ScriptedByteTokenizer().decode(tokenIds: tokens, skipSpecialTokens: false)
        }
        return SecondTurn(
            firstLedger: firstLedger.map(text),
            ledger: await store.peek(key).map { text($0.tokens) },
            fed: text(try #require(recorder.prompts.last)),
            reusedTokenCount: second.reusedTokenCount)
    }

    /// The second turn reads the text the host left and nothing the host took out, on a model
    /// whose caches rewind and on a hybrid model.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(arguments: CommittedTurnProtocol.allCases, Edit.allCases.filter { !$0.restatesTheTurn })
    func theNextTurnReadsTheEditedTurn(_ turnProtocol: CommittedTurnProtocol, edit: Edit)
        async throws
    {
        for recurrentLayerCount in [0, 1] {
            let turn = try await Self.secondTurn(
                after: edit, turnProtocol, recurrentLayerCount: recurrentLayerCount)
            let ledger = try #require(turn.ledger)

            #expect(!turn.fed.contains("old") || edit == .reasoningAlone)
            #expect(ledger.contains("old answer") == (edit == .reasoningAlone))
            #expect(ledger.contains(edit.answer.trimmingCharacters(in: .newlines)))
            if edit == .reasoningAlone {
                #expect(!ledger.contains(Self.writtenReasoning))
                #expect(ledger.contains("new thought") == turnProtocol.replaysReasoning)
            }
            #expect(turn.reusedTokenCount > 0, "The tokens in front of the turn stay.")
        }
    }

    /// The turn of a host that changed nothing, or dropped the reasoning alone, keeps the whole
    /// cache and feeds only what follows the turn, from memory and from disk.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(arguments: CommittedTurnProtocol.allCases, Edit.allCases.filter(\.restatesTheTurn))
    func anUnchangedTurnKeepsTheWholeCache(_ turnProtocol: CommittedTurnProtocol, edit: Edit)
        async throws
    {
        for recurrentLayerCount in [0, 1] {
            let inMemory = try await Self.secondTurn(
                after: edit, turnProtocol, recurrentLayerCount: recurrentLayerCount)
            let firstLedger = try #require(inMemory.firstLedger)

            #expect(try #require(inMemory.ledger).hasPrefix(firstLedger))
            #expect(!inMemory.fed.contains("old"))

            let onDisk = try await Self.secondTurn(
                after: edit, turnProtocol, recurrentLayerCount: recurrentLayerCount,
                memoryBudget: 0)

            try #require(onDisk.firstLedger == nil, "The cache must go to disk.")
            #expect(onDisk.reusedTokenCount == inMemory.reusedTokenCount)
            #expect(!onDisk.fed.contains("old"))
        }
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels, _version: 2)
