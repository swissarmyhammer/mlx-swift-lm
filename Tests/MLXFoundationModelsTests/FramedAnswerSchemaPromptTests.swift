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
/// hundreds of digits. The prompt of the pass must thus hold the header.
@Suite("The grammar of a schema pass starts after the header of the answer frame")
struct FramedAnswerSchemaPromptTests {

    /// How a model whose response is a series of frames starts its answer.
    struct Framing {
        /// The reasoning protocol that the model declares.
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

        let pass = try await Self.schemaPass(framing)

        withKnownIssue("GPT-OSS declares no answer header (^3jkz0sb)") {
            #expect(
                pass.prompt.hasSuffix(framing.generationPrompt + framing.answerHeader),
                "Prompt: <<<\(pass.prompt)>>>")
        } when: {
            format == .gptOSS
        }
        #expect(pass.response == Self.answerScript)
    }

    /// Runs one schema pass of a new session on a scripted model.
    ///
    /// - Parameter framing: how the model starts its answer.
    /// - Returns: The text of the prompt the pass fed, as the ledger of the prompt cache holds
    ///   it, and the answer it streamed.
    /// - Throws: The error of the executor, or an issue when the store holds no entry.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func schemaPass(_ framing: Framing) async throws -> (
        prompt: String, response: String
    ) {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let model = ScriptedSessionModel.make(
            weights: weights, scripts: [answerScript],
            processor: GenerationPromptBytesInputProcessor(
                generationPrompt: framing.generationPrompt),
            reasoningConfig: framing.reasoningConfig)
        let store = PromptCacheTestStore.withoutWrites(folderNamed: "FramedAnswerSchemaPromptTests")
        let request = makeExecutorRequest(
            transcript: ScriptedSessionModel.transcript(firstEntryID: sessionID),
            schema: String.generationSchema)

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
