// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMTestSupport
import Testing

@testable import MLXFoundationModels
@testable import MLXLMCommon

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct SearchArguments {
    var query: String
    var limit: Int
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct Verdict: Equatable {
    var passed: Bool
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private struct SearchTool: FoundationModels.Tool {
    let name = "search"
    let description = "Looks up a text."

    func call(arguments: SearchArguments) async throws -> String { "found \(arguments.query)" }
}

/// The transcript the framework itself builds says what the model wrote, thus a session nobody
/// edits keeps its whole cache from turn to turn.
///
/// Each test runs a real `LanguageModelSession`, which joins the streamed fragments, turns the
/// arguments of a call into `GeneratedContent` and back, and types a guided answer.
@Suite(.serialized)
struct UneditedSessionPromptCacheTests {

    /// The text that closes the reasoning of a turn.
    private static let close = CommittedTurnByteTokenizer.close

    /// A Qwen call whose arguments stand in another order than the template writes them.
    private static let call =
        "<tool_call>\n<function=search>\n<parameter=query>\nthe  weather \n</parameter>\n"
        + "<parameter=limit>\n2\n</parameter>\n</function>\n</tool_call>"

    /// Runs `turns` in one session, and gives the ledger of the cache after each turn.
    ///
    /// - Parameters:
    ///   - rounds: What the model writes in each generation, in order.
    ///   - reasons: Whether each turn opens a think block.
    ///   - tools: The tools of the session.
    ///   - turns: The requests to the session.
    /// - Returns: The text the cache held after each turn, and the text each generation fed.
    /// - Throws: The error of a turn, or an issue when a turn checked in no cache.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func ledgers(
        rounds: [String], reasons: Bool = true, tools: [any FoundationModels.Tool] = [],
        turns: [(LanguageModelSession) async throws -> Void]
    ) async throws -> (ledgers: [String], fed: [String]) {
        let weights = try makeScriptedWeightsDirectory()
        let folder = PromptCacheTestStore.folder(named: "UneditedSessionPromptCacheTests")
        defer {
            for directory in [weights, folder] {
                try? FileManager.default.removeItem(at: directory)
            }
        }
        let recorder = ScriptedPromptRecorder()
        let model = CommittedTurnConversation.model(
            .qwen, rounds: rounds, reasons: reasons, weights: weights, recorder: recorder)
        let store = PromptCacheTestStore.withoutWrites(in: folder)
        let session = LanguageModelSession(
            model: model, tools: tools, instructions: "be brief")
        var ledgers: [String] = []
        let text = { (tokens: [Int]) in
            ScriptedByteTokenizer().decode(tokenIds: tokens, skipSpecialTokens: false)
        }
        for turn in turns {
            try await ExecutorPromptCacheStore.$current.withValue(store) {
                try await turn(session)
            }
            let first = try #require(session.transcript.first)
            let key = PromptCacheTestKey.make(
                modelID: .init(model.modelID), sessionID: .init(first.id))
            ledgers.append(text(try #require(await store.peek(key)).tokens))
        }
        return (ledgers, recorder.prompts.map(text))
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test
    func aPlainAnswerKeepsItsCache() async throws {
        let run = try await Self.ledgers(
            rounds: [
                "\n a thought \n" + Self.close + "\n\n  the \r\n answer é \n\n",
                "more" + Self.close + "done",
            ],
            turns: [
                { _ = try await $0.respond(to: "begin") },
                { _ = try await $0.respond(to: "go on") },
            ])

        #expect(run.ledgers[1].hasPrefix(run.ledgers[0]))
        #expect(!run.fed[1].contains("answer"))
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test
    func anAnswerThatStoppedOnItsBudgetKeepsItsCache() async throws {
        let run = try await Self.ledgers(
            rounds: [
                "thought" + Self.close + "\n the answer never ends", "more" + Self.close + "done",
            ],
            turns: [
                {
                    _ = try await $0.respond(
                        to: "begin", options: GenerationOptions(maximumResponseTokens: 20))
                },
                { _ = try await $0.respond(to: "go on") },
            ])

        #expect(run.ledgers[1].hasPrefix(run.ledgers[0]))
        #expect(!run.fed[1].contains("answer"))
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test
    func eachToolRoundKeepsItsCache() async throws {
        let run = try await Self.ledgers(
            rounds: [
                "look" + Self.close + "I search first.\n" + Self.call,
                "again" + Self.close + Self.call,
                "enough" + Self.close + "\nit rains\n",
                "more" + Self.close + "done",
            ],
            tools: [SearchTool()],
            turns: [
                { _ = try await $0.respond(to: "begin") },
                { _ = try await $0.respond(to: "go on") },
            ])

        try #require(run.fed.count == 4)
        #expect(run.ledgers[1].hasPrefix(run.ledgers[0]))
        #expect(run.ledgers[1].components(separatedBy: Self.call).count == 3)
        #expect(run.fed.dropFirst().allSatisfy { !$0.contains("search") })
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test
    func aGuidedAnswerKeepsItsCache() async throws {
        let run = try await Self.ledgers(
            rounds: [#"{"passed":true}"#, "done"], reasons: false,
            turns: [
                {
                    _ = try await $0.respond(
                        to: "begin", generating: Verdict.self, includeSchemaInPrompt: false)
                },
                { _ = try await $0.respond(to: "go on") },
            ])

        #expect(run.ledgers[1].hasPrefix(run.ledgers[0]))
        #expect(run.fed[1] == "go on\nA:")
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels, _version: 2)
