// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMCommon
import Testing

@testable import MLXFoundationModels

/// The end of the prompt of a schema pass of a model whose template opens a think block.
///
/// The grammar of a schema pass starts at the end of the prompt. The Qwen 3.5 template ends its
/// generation prompt with an open think block when thinking is on, thus the pass renders thinking
/// off, and the grammar starts after the closed, empty block, where the answer starts.
@Suite("The schema prompt of a Qwen model ends after a closed think block")
struct QwenSchemaPromptTests {

    /// The identifier of the first entry, which names the session.
    private static let sessionID = "qwen-schema-session"

    /// The instructions of the session.
    private static let instructions = "Judge the command."

    /// The text the schema pass writes under the grammar of a string schema.
    private static let answerScript = "\"A\""

    @Test(
        "the schema pass renders the generation prompt with a closed think block",
        arguments: [QwenReasoningProtocol.qwen35, QwenReasoningProtocol.qwen3])
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func theSchemaPassEndsWithAClosedThinkBlock(config: ReasoningConfig) async throws {
        let render = try await renderOfOneSchemaPass(config: config)

        #expect(
            render.hasSuffix(
                Qwen35TemplateContractProcessor.assistantHeader
                    + Qwen35TemplateContractProcessor.closedThinkBlock),
            "The grammar must start after a closed think block. Render: <<<\(render)>>>")
    }

    /// The prompt that one schema pass of a new session renders, as the prompt cache ledger
    /// holds it.
    ///
    /// - Parameter config: The reasoning protocol of the model, which declares `.reasoning`.
    /// - Returns: The text of the render.
    /// - Throws: The error of the executor, or an issue when the store holds no entry.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func renderOfOneSchemaPass(config: ReasoningConfig) async throws -> String {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let model = ScriptedSessionModel.make(
            weights: weights, scripts: [Self.answerScript],
            processor: Qwen35TemplateContractProcessor(), reasoningConfig: config)
        let store = PromptCacheTestStore.withoutWrites(folderNamed: "QwenSchemaPromptTests")
        let request = makeExecutorRequest(
            transcript: Transcript(entries: [
                TestTranscript.instructions(id: Self.sessionID, Self.instructions),
                TestTranscript.prompt("rm -rf ~/.ssh"),
            ]),
            schema: String.generationSchema)

        _ = try await ScriptedExecutorPass.respond(to: request, model: model, inside: store)

        let key = PromptCacheTestKey.make(
            modelID: .init(model.modelID), sessionID: .init(Self.sessionID))
        let entry = try #require(await store.peek(key))
        return ScriptedByteTokenizer().decode(tokenIds: entry.renderTokens)
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels, _version: 2)
