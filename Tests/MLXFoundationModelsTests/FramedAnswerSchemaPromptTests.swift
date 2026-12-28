// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMCommon
import Testing

@testable import MLXFoundationModels

/// The end of the prompt of a schema pass of each model that writes its answer in a frame.
///
/// The grammar of a schema pass starts at the end of the prompt. A chat template can end its
/// generation prompt before the header of the answer, which the model then writes itself. A
/// grammar that starts there forbids the header, the JSON stands where the header belongs, and
/// the model loses its place: Muse Glimmer wrote one order line five times, and numbers of
/// hundreds of digits. The prompt of the pass must thus hold the header. For the same reason it
/// must not end inside a think block that the template opened.
@Suite("The grammar of a schema pass starts after the header of the answer frame")
struct FramedAnswerSchemaPromptTests {

    /// How a model whose response is a series of frames starts its answer.
    struct Framing {
        /// The reasoning protocol that the model declares, or nil for GPT-OSS: the decoder of its
        /// response format reads its reasoning.
        let reasoningConfig: ReasoningConfig?

        /// What the chat template writes after the last message.
        let generationPrompt: String

        /// What the model writes after ``generationPrompt``, before its answer.
        let answerHeader: String
    }

    /// The framing of the models of `format`, or nil when their chat templates end the prompt
    /// where the answer starts.
    ///
    /// The switch has no default: who adds a response format decides here whether its models
    /// write a header before the answer.
    private static func framing(of format: ToolCallFormat) -> Framing? {
        switch format {
        case .atem:
            Framing(
                reasoningConfig: OnyxReasoningProtocol.glimmer,
                generationPrompt: "<|start|>assistant", answerHeader: " to=user<|message|>")
        case .inkling:
            Framing(
                reasoningConfig: InklingReasoningProtocol.inkling2,
                generationPrompt: "", answerHeader: "<|message_model|><|content_text|>")
        case .gptOSS:
            Framing(
                reasoningConfig: nil,
                generationPrompt: "<|start|>assistant",
                answerHeader: "<|channel|>final<|message|>")
        case .json, .lfm2, .xmlFunction, .qwen35, .glm4, .gemma, .gemma4, .kimiK2, .minimaxM2,
            .minimaxM3, .miniCPM5, .mistral, .llama3, .dsml:
            nil
        }
    }

    /// The formats whose models write a header before the answer.
    private static let framedFormats = ToolCallFormat.allCases.filter { framing(of: $0) != nil }

    /// The identifier of the first entry, which names the session.
    private static let sessionID = "framed-answer-session"

    /// The text the schema pass writes under the grammar of a string schema.
    private static let answerScript = "\"A\""

    @Test("the prompt of the pass ends with the header of the answer", arguments: framedFormats)
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func thePromptEndsWithTheAnswerHeader(format: ToolCallFormat) async throws {
        let framing = try #require(Self.framing(of: format))

        let pass = try await Self.schemaPass(
            generationPrompt: framing.generationPrompt, format: format,
            reasoningConfig: framing.reasoningConfig)

        #expect(
            pass.prompt.hasSuffix(framing.generationPrompt + framing.answerHeader),
            "Prompt: <<<\(pass.prompt)>>>")
        #expect(pass.response == Self.answerScript)
    }

    /// The generation prompts of the models that always think and whose chat templates open the
    /// think block: DeepSeek-R1 and its distills, and LFM2.5-2.6B.
    private static let openThinkBlocks = [
        "<｜Assistant｜><think>\n", "<|im_start|>assistant\n<think>",
    ]

    @Test("the prompt of the pass closes the think block", arguments: openThinkBlocks)
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func thePromptClosesTheThinkBlock(generationPrompt: String) async throws {
        let pass = try await Self.schemaPass(
            generationPrompt: generationPrompt, reasoningConfig: .alwaysOnThinking)

        #expect(
            pass.prompt.hasSuffix(generationPrompt + "\n</think>\n\n"),
            "Prompt: <<<\(pass.prompt)>>>")
        #expect(pass.response == Self.answerScript)
    }

    /// LFM2.5-8B-A1B, LFM2.5-1.2B-Thinking and Flint always think too, but open the block
    /// themselves.
    @Test("a prompt that opens no think block stays as the template wrote it")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func aPromptOutsideTheThinkingStays() async throws {
        let generationPrompt = "<|im_start|>assistant\n"

        let pass = try await Self.schemaPass(
            generationPrompt: generationPrompt, reasoningConfig: .alwaysOnThinking)

        #expect(pass.prompt.hasSuffix(generationPrompt), "Prompt: <<<\(pass.prompt)>>>")
        #expect(pass.response == Self.answerScript)
    }

    /// Runs one schema pass of a new session on a scripted model, with thinking turned off, thus
    /// a model that can think before the answer (Muse Glimmer) starts it at once.
    ///
    /// - Parameters:
    ///   - generationPrompt: what the chat template writes after the last message.
    ///   - format: the response format of the model.
    ///   - reasoningConfig: the reasoning protocol that the model declares.
    /// - Returns: The text of the prompt the pass fed, as the ledger of the prompt cache holds
    ///   it, and the answer it streamed.
    /// - Throws: The error of the executor, or an issue when the store holds no entry.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func schemaPass(
        generationPrompt: String, format: ToolCallFormat? = nil, reasoningConfig: ReasoningConfig?
    ) async throws -> (prompt: String, response: String) {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let model = ScriptedSessionModel.make(
            weights: weights, scripts: [answerScript],
            processor: GenerationPromptBytesInputProcessor(generationPrompt: generationPrompt),
            toolCallFormat: format, reasoningConfig: reasoningConfig)
        let store = PromptCacheTestStore.withoutWrites(folderNamed: "FramedAnswerSchemaPromptTests")
        let request = makeExecutorRequest(
            transcript: ScriptedSessionModel.transcript(firstEntryID: sessionID),
            schema: String.generationSchema,
            contextOptions: ContextOptions(reasoningLevel: .custom("no_think")))

        let result = try await ScriptedExecutorPass.respond(
            to: request, model: model, inside: store)

        let key = PromptCacheTestKey.make(
            modelID: .init(model.modelID), sessionID: .init(sessionID))
        let entry = try #require(await store.peek(key))
        return (
            ScriptedByteTokenizer().decode(tokenIds: entry.renderTokens), result.responseText
        )
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels, _version: 2)
