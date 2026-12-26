// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMTestSupport
import Testing

@testable import MLXFoundationModels
@testable import MLXLMCommon

/// Each required tool round of a session feeds only what the round before it added to the
/// prompt, however many rounds there are and wherever the cache waited between them.
///
/// The scripted model is hybrid: it has a recurrent layer, thus its caches cannot rewind. The
/// template of ``CommittedTurnAlphabetTokenizer`` writes none of a tool call the model wrote,
/// thus no render extends the ledger, and only the Qwen committed-turn rule carries the cache
/// from round to round. That rule needs the render of the round before it.
@Suite(.serialized)
struct RequiredToolRoundsPromptCacheTests {

    /// Where the cache of the session waits between two rounds.
    enum Waiting: CaseIterable, Sendable {
        case inMemory
        case onDisk

        /// The memory budget of a store whose entries wait there.
        var memoryBudget: Int {
            switch self {
            case .inMemory: .max
            case .onDisk: 0
            }
        }
    }

    /// The rounds of each session: the first splice, the round after it, and one more of each.
    private static let roundCount = 5

    /// The text that opens the reasoning. The prompt of each round ends with it.
    private static let reasoningStart = "<think>"

    /// The text that closes the reasoning.
    private static let reasoningEnd = "</think>"

    /// The tool each round calls.
    private static let toolName = "lookup"

    /// The reasoning the model writes in each round that reasons.
    private static let reasoning = "look up the next one"

    /// The reasoning protocol of the model, which reasons unless a request asks it not to.
    private static let reasoningConfig = ReasoningConfig(
        startDelimiter: reasoningStart, endDelimiter: reasoningEnd,
        promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: true))

    /// The tool call the model writes.
    private static let call =
        "<tool_call>\n{\"name\": \"\(toolName)\", \"arguments\": \"next\"}\n</tool_call>"

    /// What one round streamed, and the entry it left.
    private struct Round {
        let pass: ScriptedPassResult
        let entry: ExecutorPromptCacheEntry?

        /// Where the caches of the entry stood when the round ended. A later round moves them.
        let cachePositions: [Int]

        /// The prompt tokens the round fed to the model.
        var fedTokenCount: Int { pass.promptTokenCount - pass.reusedTokenCount }
    }

    /// Runs ``roundCount`` required tool rounds of one session.
    ///
    /// - Parameters:
    ///   - waiting: Where the cache waits between two rounds.
    ///   - reasons: Whether each round reasons before it calls.
    /// - Returns: The rounds, in order.
    /// - Throws: The error of the executor.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func rounds(waiting: Waiting, reasons: Bool) async throws -> [Round] {
        let weights = try makeScriptedWeightsDirectory()
        let folder = PromptCacheTestStore.folder(named: "RequiredToolRoundsPromptCacheTests")
        defer {
            for directory in [weights, folder] {
                try? FileManager.default.removeItem(at: directory)
            }
        }
        let model = makeModel(weights: weights, reasons: reasons)
        let store = ExecutorPromptCacheStore(
            directory: folder, capacityReader: PromptCacheSpoolFixtureVolume.capacity(ofVolumeOf:))
        await store.configure(memoryBudgetBytes: waiting.memoryBudget)

        var entries = [
            TestTranscript.instructions(id: "required-rounds-\(UUID().uuidString)", "call tools"),
            TestTranscript.prompt("find all five" + reasoningStart),
        ]
        var rounds: [Round] = []
        for index in 0 ..< roundCount {
            let request = makeExecutorRequest(
                transcript: Transcript(entries: entries),
                enabledTools: [
                    Transcript.ToolDefinition(
                        name: toolName, description: "Looks up text.",
                        parameters: String.generationSchema)
                ],
                generationOptions: GenerationOptions(
                    samplingMode: .greedy, toolCallingMode: .required))
            let pass = try await ScriptedExecutorPass.respond(
                to: request, model: model, inside: store)
            await store.waitForSpills()
            let key = try #require(
                MLXLanguageModel.Executor.sessionCacheKey(
                    for: request, modelID: model.modelID, kvCache: nil))
            let entry = await store.peek(key)
            rounds.append(
                Round(
                    pass: pass, entry: entry, cachePositions: entry?.caches.map(\.offset) ?? []))
            entries += toolRoundEntries(index)
        }
        return rounds
    }

    /// The scripted hybrid model, whose rounds each write ``call``, after ``reasoning`` when
    /// the model reasons.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func makeModel(weights: URL, reasons: Bool) -> MLXLanguageModel {
        let tokenizer = CommittedTurnAlphabetTokenizer()
        let configuration = ModelConfiguration(
            id: "probe/required-rounds-\(UUID().uuidString)", toolCallFormat: .qwen35,
            reasoningConfig: reasoningConfig)
        let round = (reasons ? [reasoning + reasoningEnd] : []) + [call]
        let scripts = Array(repeating: round, count: roundCount).joined().map {
            tokenizer.encode(text: $0, addSpecialTokens: false)
        }
        return MLXLanguageModel(
            configuration: configuration,
            capabilities: (reasons ? [.reasoning] : []) + [.toolCalling, .guidedGeneration],
            weightsLocation: { _ in weights },
            load: { _, _ in
                ModelContainer(
                    context: ModelContext(
                        configuration: configuration,
                        model: ScriptedLanguageModel(
                            rounds: scripts, cacheLayerCount: 1, recurrentLayerCount: 1),
                        processor: ScalarTokenizerInputProcessor(
                            tokenizer: tokenizer, configuration: configuration),
                        tokenizer: tokenizer))
            })
    }

    /// The entries the framework appends after round `index`: its call, and the result, whose
    /// text ends with the opening of the next reasoning.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func toolRoundEntries(_ index: Int) -> [Transcript.Entry] {
        let callID = "call-\(index)"
        return [
            .toolCalls(
                Transcript.ToolCalls(
                    id: "calls-\(index)",
                    [
                        Transcript.ToolCall(
                            id: callID, toolName: toolName, arguments: GeneratedContent("next"))
                    ])),
            .toolOutput(
                Transcript.ToolOutput(
                    id: callID, toolName: toolName,
                    segments: TestTranscript.textSegments("found \(index)" + reasoningStart))),
        ]
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(arguments: Waiting.allCases, [true, false])
    func eachRoundFeedsOnlyWhatTheRoundBeforeItAdded(waiting: Waiting, reasons: Bool)
        async throws
    {
        let rounds = try await Self.rounds(waiting: waiting, reasons: reasons)

        for (previous, round) in zip(rounds, rounds.dropFirst()) {
            #expect(
                round.fedTokenCount
                    == round.pass.promptTokenCount - previous.pass.promptTokenCount)
        }
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(arguments: [true, false])
    func eachRoundCallsTheTool(reasons: Bool) async throws {
        let rounds = try await Self.rounds(waiting: .inMemory, reasons: reasons)

        #expect(rounds.map(\.pass.toolCallNames) == rounds.map { _ in [Self.toolName] })
        #expect(
            rounds.map(\.pass.reasoningText)
                == rounds.map { _ in reasons ? Self.reasoning : "" })
    }

    /// The ledger names the tokens the caches hold, the call the model wrote among them. The
    /// render names the prompt of the round, which holds no call.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(arguments: [true, false])
    func eachRoundLeavesTheRenderOfItsOwnPromptBesideTheTokensOfTheCaches(reasons: Bool)
        async throws
    {
        let tokenizer = CommittedTurnAlphabetTokenizer()
        let call = tokenizer.encode(text: Self.call, addSpecialTokens: false)

        for (index, round) in try await Self.rounds(waiting: .inMemory, reasons: reasons)
            .enumerated()
        {
            let entry = try #require(round.entry)
            #expect(entry.renderTokens.count == round.pass.promptTokenCount)
            #expect(Set(round.cachePositions) == [entry.tokens.count])
            #expect(entry.tokens.split(separator: call).count == index + 1)
            #expect(entry.tokens.suffix(call.count) == call[...])
        }
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels, _version: 2)
