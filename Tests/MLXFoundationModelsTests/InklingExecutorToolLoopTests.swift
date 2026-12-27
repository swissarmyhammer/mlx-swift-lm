// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMTestSupport
import Testing

@testable import MLXFoundationModels
@testable import MLXLMCommon

/// The arguments of the weather tool of the scripted Inkling 2 sessions.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct WeatherArguments {
    @Guide(description: "The city, for example Rome.")
    var city: String
}

/// A tool round of the executor in the Inkling 2 protocol, on a scripted hybrid model.
///
/// The scripted model writes the frames the real checkpoint writes: a thinking frame, a tool
/// frame, then `<|content_model_end_sampling|>`. The second pass carries the tool result in
/// the transcript the way the framework appends it, and the Inkling template of
/// ``InklingFrameTokenizer`` renders the past tool call as compact JSON, which differs from the
/// call the model wrote. The model has a recurrent layer, thus its caches cannot rewind into
/// the tool call.
@Suite("An Inkling 2 tool round on the executor")
struct InklingExecutorToolLoopTests {

    /// The instructions of the session.
    private static let instructions = "You report the weather."

    /// The question of the user.
    private static let question = "What is the weather in Rome?"

    /// The scripted weather loop: the reasoning before the call, the answer after the result,
    /// and the tokenizer whose vocabulary holds every text of the conversation.
    private static let loop = InklingWeatherToolLoop(
        reasoning: "I will look Rome up.", answer: "Rome is sunny.",
        otherPieces: [instructions, question])

    /// The tokenizer of ``loop``.
    private static var tokenizer: InklingFrameTokenizer { loop.tokenizer }

    /// The identifier of the call for `city` in the transcript of the second pass.
    private static func callID(_ city: String) -> String {
        "call_\(city.lowercased())"
    }

    /// The tool the transcript declares.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static var weatherTool: Transcript.ToolDefinition {
        Transcript.ToolDefinition(
            name: InklingWeatherToolLoop.toolName,
            description: InklingWeatherToolLoop.toolDescription,
            parameters: WeatherArguments.generationSchema)
    }

    /// A scripted hybrid Inkling 2 model under a fresh identity, whose passes write `rounds`.
    ///
    /// - Parameters:
    ///   - rounds: the tokens each pass writes, in the order of the passes.
    ///   - capabilities: the capabilities the model declares.
    ///   - weights: the directory that makes the model available.
    ///   - toolCallFormat: the tool-call format of the model.
    ///   - stopStrings: the stop strings of the model, or `nil` for none.
    ///   - opensTextFrame: whether the template ends a prompt with thinking off inside a text
    ///     frame of the model.
    ///   - recorder: the recorder of the prompt of each pass, or `nil` for none.
    /// - Returns: the model.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func makeModel(
        rounds: [[Int]], capabilities: [LanguageModelCapabilities.Capability], weights: URL,
        toolCallFormat: ToolCallFormat = .inkling,
        stopStrings: Set<String>? = nil, opensTextFrame: Bool = false,
        recorder: ScriptedPromptRecorder? = nil
    ) -> MLXLanguageModel {
        var tokenizer = tokenizer
        tokenizer.opensTextFrameWhenThinkingIsOff = opensTextFrame
        let configuration = ModelConfiguration(
            id: "probe/inkling-tool-loop-\(UUID().uuidString)", stopStrings: stopStrings,
            toolCallFormat: toolCallFormat, reasoningConfig: InklingReasoningProtocol.inkling2)
        return MLXLanguageModel(
            configuration: configuration, capabilities: capabilities,
            weightsLocation: { _ in weights },
            load: { [tokenizer] _, _ in
                ModelContainer(
                    context: ModelContext(
                        configuration: configuration,
                        model: ScriptedLanguageModel(
                            rounds: rounds, cacheLayerCount: 1, recurrentLayerCount: 1,
                            promptRecorder: recorder),
                        processor: ScalarTokenizerInputProcessor(
                            tokenizer: tokenizer, configuration: configuration),
                        tokenizer: tokenizer))
            })
    }

    /// The entries of the first pass: the instructions with the tool, then the question.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func firstEntries(sessionID: String) -> [Transcript.Entry] {
        [
            .instructions(
                Transcript.Instructions(
                    id: sessionID,
                    segments: [.text(Transcript.TextSegment(content: instructions))],
                    toolDefinitions: [weatherTool])),
            .prompt(
                Transcript.Prompt(segments: [.text(Transcript.TextSegment(content: question))])),
        ]
    }

    /// The entries the framework appends after the calling turn: its reasoning, its call for
    /// each of `cities` and the result of each call.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func toolRoundEntries(_ cities: [String]) throws -> [Transcript.Entry] {
        let calls = try cities.map { city in
            Transcript.ToolCall(
                id: callID(city), toolName: InklingWeatherToolLoop.toolName,
                arguments: try GeneratedContent(
                    json: #"{"\#(InklingWeatherToolLoop.cityArgument)":"\#(city)"}"#))
        }
        let outputs = cities.map { city in
            Transcript.Entry.toolOutput(
                Transcript.ToolOutput(
                    id: callID(city), toolName: InklingWeatherToolLoop.toolName,
                    segments: [
                        .text(
                            Transcript.TextSegment(
                                content: InklingWeatherToolLoop.weather[city] ?? ""))
                    ]))
        }
        return [
            .reasoning(Transcript.Reasoning(segments: [.text(.init(content: loop.reasoning))])),
            .toolCalls(Transcript.ToolCalls(id: "toolcalls_weather", calls)),
        ] + outputs
    }

    /// The request of one greedy pass over `entries`, with the weather tool enabled in
    /// `toolCallingMode`.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func request(
        _ entries: [Transcript.Entry], reasoningLevel: ContextOptions.ReasoningLevel?,
        toolCallingMode: GenerationOptions.ToolCallingMode = .allowed
    ) -> LanguageModelExecutorGenerationRequest {
        makeExecutorRequest(
            transcript: Transcript(entries: entries), enabledTools: [weatherTool],
            generationOptions: GenerationOptions(
                samplingMode: .greedy, toolCallingMode: toolCallingMode),
            contextOptions: ContextOptions(reasoningLevel: reasoningLevel))
    }

    /// The results of the calling pass and of the pass after the tool result, and the entry the
    /// second pass checked in.
    private struct ToolRound {
        let calling: ScriptedPassResult
        let answering: ScriptedPassResult
        let entry: ExecutorPromptCacheEntry?
    }

    /// Runs the calling pass, which calls the tool for each of `cities`, and the pass after the
    /// tool results of one session.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func runToolRound(cities: [String] = ["Rome"]) async throws -> ToolRound {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let model = makeModel(
            rounds: [loop.callingTurn(cities), loop.answeringTurn],
            capabilities: [.reasoning, .toolCalling], weights: weights)
        let store = PromptCacheTestStore.withoutWrites(folderNamed: "InklingExecutorToolLoop")
        let first = firstEntries(sessionID: "inkling-tool-round-\(UUID().uuidString)")
        let calling = try await ScriptedExecutorPass.respond(
            to: request(first, reasoningLevel: .moderate), model: model, inside: store)
        let second = request(first + (try toolRoundEntries(cities)), reasoningLevel: .moderate)
        let answering = try await ScriptedExecutorPass.respond(
            to: second, model: model, inside: store)
        let key = try #require(
            MLXLanguageModel.Executor.sessionCacheKey(
                for: second, modelID: model.modelID, kvCache: nil))
        return ToolRound(calling: calling, answering: answering, entry: await store.peek(key))
    }

    @Test("the calling pass streams the thinking frame as reasoning and the tool frame as a call")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func theCallingPassStreamsReasoningAndACall() async throws {
        let round = try await Self.runToolRound()

        #expect(round.calling.reasoningText == Self.loop.reasoning)
        #expect(round.calling.toolCallNames == [InklingWeatherToolLoop.toolName])
        #expect(round.calling.responseText.isEmpty)
    }

    @Test("the pass after the tool result reuses every token of the calling pass")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func thePassAfterTheToolResultReusesTheCallingPass() async throws {
        let round = try await Self.runToolRound()

        #expect(
            round.answering.reusedTokenCount
                == round.calling.promptTokenCount + Self.loop.callingTurn(["Rome"]).count)
        #expect(round.answering.responseText == Self.loop.answer)
    }

    @Test("the pass after the results of parallel calls reuses every token of the calling pass")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func thePassAfterParallelResultsReusesTheCallingPass() async throws {
        let cities = ["Rome", "Paris"]
        let round = try await Self.runToolRound(cities: cities)

        #expect(
            round.calling.toolCallNames == [
                InklingWeatherToolLoop.toolName, InklingWeatherToolLoop.toolName,
            ])
        #expect(
            round.answering.reusedTokenCount
                == round.calling.promptTokenCount + Self.loop.callingTurn(cities).count)
    }

    @Test("the history of the pass after the tool result renders the reasoning of the call")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func theHistoryRendersTheReasoningOfTheCall() async throws {
        let round = try await Self.runToolRound()

        let render = try #require(round.entry?.renderTokens)
        #expect(render.contains(Self.tokenizer.token(Self.loop.reasoning)))
    }

    @Test("each pass of a tool round reports the completion of its generation")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func eachPassReportsItsCompletion() async throws {
        let round = try await Self.runToolRound()

        #expect(round.calling.completionCount == 1)
        #expect(round.answering.completionCount == 1)
    }

    @Test("a pass that a stop string ends reports the completion and the usage of its generation")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func aPassThatAStopStringEndsReportsItsCompletion() async throws {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let stopString = "sunny"
        let model = Self.makeModel(
            rounds: [Self.loop.answeringTurn], capabilities: [.toolCalling], weights: weights,
            stopStrings: [stopString])
        let store = PromptCacheTestStore.withoutWrites(folderNamed: "InklingExecutorToolLoop")
        let request = Self.request(
            Self.firstEntries(sessionID: "inkling-stop-string-\(UUID().uuidString)"),
            reasoningLevel: nil)

        let pass = try await ScriptedExecutorPass.respond(
            to: request, model: model, inside: store)

        #expect(!pass.responseText.contains(stopString))
        #expect(pass.completionCount == 1)
        #expect(pass.promptTokenCount > 0)
        // The output usage counts every token the generation produced, the tail after the stop
        // included, as the caches and the prompt-cache ledger hold them.
        #expect(pass.generatedTokenCount == pass.completedTokenCount)
        #expect(pass.generatedTokenCount >= Self.tokensThroughTheAnswer)
        #expect(pass.generatedTokenCount <= Self.loop.answeringTurn.count)
    }

    /// The tokens of the answering turn through its answer: the message and content markers,
    /// then the answer, which holds the stop string.
    private static let tokensThroughTheAnswer = 3

    @Test("a model that does not declare reasoning renders the effort none")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func aModelWithoutReasoningRendersTheEffortNone() async throws {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let model = Self.makeModel(
            rounds: [Self.loop.answeringTurn], capabilities: [.toolCalling], weights: weights)
        let store = PromptCacheTestStore.withoutWrites(folderNamed: "InklingExecutorToolLoop")
        let request = Self.request(
            Self.firstEntries(sessionID: "inkling-thinking-off-\(UUID().uuidString)"),
            reasoningLevel: nil)

        let pass = try await ScriptedExecutorPass.respond(
            to: request, model: model, inside: store)

        let key = try #require(
            MLXLanguageModel.Executor.sessionCacheKey(
                for: request, modelID: model.modelID, kvCache: nil))
        let render = try #require(await store.peek(key)?.renderTokens)
        let effortNone = Self.tokenizer.effortToken(InklingReasoningProtocol.thinkingOffEffort)
        #expect(render.contains(effortNone))
        #expect(pass.responseText == Self.loop.answer)
    }

    // MARK: - Thinking off

    /// What the first pass of a session with thinking off leaves in the transcript.
    enum FirstTurn: CaseIterable {
        /// The model calls the tool at once.
        case call
        /// The model thinks although thinking is off, then calls the tool.
        case thinkingThenCall
        /// The model answers in text and calls no tool.
        case text
    }

    /// The tokens the model writes in `turn`.
    private static func written(_ turn: FirstTurn) -> [Int] {
        switch turn {
        case .call: loop.callFrame("Rome") + loop.tokens(.endSampling)
        case .thinkingThenCall: loop.callingTurn(["Rome"])
        case .text: loop.answeringTurn
        }
    }

    /// The entries after `turn`: what the model wrote, then the tool result or a next question.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func entries(after turn: FirstTurn) throws -> [Transcript.Entry] {
        switch turn {
        case .call: Array(try toolRoundEntries(["Rome"]).dropFirst())
        case .thinkingThenCall: try toolRoundEntries(["Rome"])
        case .text:
            [
                .response(
                    Transcript.Response(
                        assetIDs: [], segments: [.text(.init(content: loop.answer))])),
                .prompt(Transcript.Prompt(segments: [.text(.init(content: question))])),
            ]
        }
    }

    @Test(
        "with thinking off the model opens its own frame, and the next pass reuses what it wrote",
        arguments: FirstTurn.allCases, [false, true])
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func withThinkingOffTheModelOpensItsOwnFrame(turn: FirstTurn, opensTextFrame: Bool)
        async throws
    {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let recorder = ScriptedPromptRecorder()
        let model = Self.makeModel(
            rounds: [Self.written(turn), Self.loop.answeringTurn],
            capabilities: [.reasoning, .toolCalling], weights: weights,
            opensTextFrame: opensTextFrame, recorder: recorder)
        let store = PromptCacheTestStore.withoutWrites(folderNamed: "InklingExecutorToolLoop")
        let level = ContextOptions.ReasoningLevel.custom("no_think")
        let entries = Self.firstEntries(sessionID: "inkling-open-frame-\(UUID().uuidString)")

        let first = try await ScriptedExecutorPass.respond(
            to: Self.request(entries, reasoningLevel: level), model: model, inside: store)
        let second = try await ScriptedExecutorPass.respond(
            to: Self.request(entries + Self.entries(after: turn), reasoningLevel: level),
            model: model, inside: store)

        #expect(recorder.prompts.first?.last == Self.tokenizer.token(.endMessage))
        #expect(first.toolCallNames == (turn == .text ? [] : [InklingWeatherToolLoop.toolName]))
        #expect(first.reasoningText == (turn == .thinkingThenCall ? Self.loop.reasoning : ""))
        #expect(first.responseText == (turn == .text ? Self.loop.answer : ""))
        #expect(
            second.reusedTokenCount == first.promptTokenCount + Self.written(turn).count)
    }

    /// The most tokens the model can think in a turn with thinking off.
    private static let thinkingOffTokenLimit =
        InklingReasoningProtocol.inkling2.thinkingOffTokenLimit ?? 0

    /// `count` tokens of the reasoning of ``loop``.
    private static func thought(_ count: Int) -> [Int] {
        Array(repeating: tokenizer.token(loop.reasoning), count: count)
    }

    @Test(
        "with thinking off a thought that does not end is closed, and the model calls the tool",
        arguments: [false, true])
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func withThinkingOffAThoughtWithoutEndIsClosed(thinksAgain: Bool) async throws {
        let limit = Self.thinkingOffTokenLimit
        // The script goes on by its position, thus the frame end the limit forces takes the
        // place of the last token of each thought.
        let opening = Self.loop.tokens(.messageModel, .contentThinking)
        let script =
            opening + Self.thought(limit + 1) + (thinksAgain ? opening + Self.thought(1) : [])
            + Self.loop.callFrame("Rome") + Self.loop.tokens(.endSampling)

        let pass = try await Self.respondOnce(
            rounds: [script], reasoningLevel: .custom("no_think"))

        #expect(pass.reasoningText == String(repeating: Self.loop.reasoning, count: limit))
        #expect(pass.toolCallNames == [InklingWeatherToolLoop.toolName])
        #expect(pass.responseText.isEmpty)
    }

    @Test("with thinking on the model thinks as long as it wants")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func withThinkingOnTheModelThinksAsLongAsItWants() async throws {
        let count = Self.thinkingOffTokenLimit * 2
        let script =
            Self.loop.tokens(.messageModel, .contentThinking) + Self.thought(count)
            + Self.loop.tokens(.endMessage) + Self.loop.callFrame("Rome")
            + Self.loop.tokens(.endSampling)

        let pass = try await Self.respondOnce(rounds: [script], reasoningLevel: .moderate)

        #expect(pass.reasoningText == String(repeating: Self.loop.reasoning, count: count))
        #expect(pass.toolCallNames == [InklingWeatherToolLoop.toolName])
    }

    @Test(
        "a required pass whose thought the limit cuts goes on as after a thought the model closed")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func aRequiredPassGoesOnAfterAThoughtTheLimitCut() async throws {
        let thought = Self.thought(Self.thinkingOffTokenLimit)
        let call = Self.loop.callFrame("Rome") + Self.loop.tokens(.endSampling)
        // The first thought does not end, thus the limit writes the frame end of the second.
        for thinking in [thought + thought, thought + Self.loop.tokens(.endMessage)] {
            let recorder = ScriptedPromptRecorder()
            let pass = try await Self.respondOnce(
                rounds: [thinking, call], reasoningLevel: .custom("no_think"),
                toolCallingMode: .required, recorder: recorder)

            #expect(
                pass.reasoningText
                    == String(repeating: Self.loop.reasoning, count: thought.count))
            #expect(recorder.prompts.dropFirst() == [Self.loop.tokens(.endMessage)])
            #expect(pass.toolCallNames == [InklingWeatherToolLoop.toolName])
            #expect(pass.toolCallArguments == [Self.romeArguments])
        }
    }

    // MARK: - Required tool mode

    /// The arguments of the weather call for Rome, as the executor streams them.
    private static let romeArguments = #"{"\#(InklingWeatherToolLoop.cityArgument)":"Rome"}"#

    /// One pass of a fresh session of a model that writes `rounds`.
    ///
    /// - Parameters:
    ///   - rounds: the tokens each generation of the pass writes, in order.
    ///   - capabilities: the capabilities the model declares.
    ///   - reasoningLevel: the reasoning level of the request.
    ///   - toolCallFormat: the tool-call format of the model.
    ///   - toolCallingMode: the tool mode of the request.
    ///   - recorder: the recorder of the prompt of each generation, or `nil` for none.
    /// - Returns: what the pass streamed.
    /// - Throws: the error of the executor.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func respondOnce(
        rounds: [[Int]],
        capabilities: [LanguageModelCapabilities.Capability] = [.reasoning, .toolCalling],
        reasoningLevel: ContextOptions.ReasoningLevel?, toolCallFormat: ToolCallFormat = .inkling,
        toolCallingMode: GenerationOptions.ToolCallingMode = .allowed,
        recorder: ScriptedPromptRecorder? = nil
    ) async throws -> ScriptedPassResult {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let model = makeModel(
            rounds: rounds, capabilities: capabilities, weights: weights,
            toolCallFormat: toolCallFormat, recorder: recorder)
        let store = PromptCacheTestStore.withoutWrites(folderNamed: "InklingExecutorToolLoop")
        return try await ScriptedExecutorPass.respond(
            to: request(
                firstEntries(sessionID: "inkling-one-pass-\(UUID().uuidString)"),
                reasoningLevel: reasoningLevel, toolCallingMode: toolCallingMode),
            model: model, inside: store)
    }

    @Test(
        "a required pass that thinks reasons inside the thinking frame, then calls in the tool frame"
    )
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func aRequiredPassThinksThenCallsInTheToolFrame() async throws {
        // The turn opens the thinking frame, thus the reasoning phase writes the thinking and
        // closes the frame; the guided phase writes the tool frame.
        let thinking =
            [Self.tokenizer.token(Self.loop.reasoning)]
            + Self.loop.tokens(.endMessage)
        let call = Self.loop.callFrame("Rome") + Self.loop.tokens(.endSampling)

        let pass = try await Self.respondOnce(
            rounds: [thinking, call], reasoningLevel: .moderate, toolCallingMode: .required)

        #expect(pass.reasoningText == Self.loop.reasoning)
        #expect(pass.toolCallNames == [InklingWeatherToolLoop.toolName])
        #expect(pass.toolCallArguments == [Self.romeArguments])
        #expect(pass.responseText.isEmpty)
    }

    @Test("a required pass without declared reasoning still thinks in its frame, then calls")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func aRequiredPassWithoutReasoningThinksThenCalls() async throws {
        // The effort `none` still lets Inkling 2 think before it picks a tool, thus the turn
        // opens the thinking frame for it as it does with reasoning declared.
        let thinking =
            [Self.tokenizer.token(Self.loop.reasoning)]
            + Self.loop.tokens(.endMessage)
        let call = Self.loop.callFrame("Rome") + Self.loop.tokens(.endSampling)

        let pass = try await Self.respondOnce(
            rounds: [thinking, call], capabilities: [.toolCalling], reasoningLevel: nil,
            toolCallingMode: .required)

        #expect(pass.reasoningText == Self.loop.reasoning)
        #expect(pass.toolCallNames == [InklingWeatherToolLoop.toolName])
        #expect(pass.toolCallArguments == [Self.romeArguments])
        #expect(pass.responseText.isEmpty)
    }

    @Test(
        "a required pass of a frame protocol without a required frame throws before it generates",
        arguments: [ToolCallFormat.gptOSS, .atem])
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func aRequiredPassOfAnUnsupportedFrameProtocolThrows(format: ToolCallFormat) async throws {
        do {
            let pass = try await Self.respondOnce(
                rounds: [Self.loop.callFrame("Rome")], capabilities: [.toolCalling],
                reasoningLevel: nil, toolCallFormat: format, toolCallingMode: .required)
            Issue.record("expected a refusal, the pass called \(pass.toolCallNames)")
        } catch let error as LanguageModelError {
            guard case .unsupportedCapability(let unsupported) = error else {
                Issue.record("unexpected error \(error)")
                return
            }
            #expect(unsupported.capability == .toolCalling)
            #expect(unsupported.debugDescription.contains(format.rawValue))
        }
    }
}

#endif  // FoundationModelsIntegration
