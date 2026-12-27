// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMCommon
import Testing

@testable import MLXFoundationModels

/// The schema pass of a model whose protocol thinks before an answer that a grammar constrains.
///
/// Muse Glimmer reads a hard invoice right only when it thinks first. Its schema pass thus runs
/// the reasoning phase that a required tool turn runs, and the grammar goes on after it.
@Suite("A schema pass of Muse Glimmer thinks first, then writes the JSON")
struct ThinkingFirstSchemaTests {

    /// What the chat template of Muse Glimmer writes after the last message.
    private static let generationPrompt = "<|start|>assistant"

    /// The thinking that the scripted model writes.
    private static let thinking = "plan"

    /// The text the scripted model writes under the grammar of a string schema.
    private static let answer = "\"A\""

    /// What the prompt of the grammar phase holds after the reasoning.
    private static let answerAfterThinking = "<|eom|><|start|>assistant to=user<|message|>"

    @Test("the thinking goes out as reasoning, and the grammar starts in the answer frame")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func theModelThinksInItsFrameThenAnswers() async throws {
        let (pass, prompts) = try await Self.schemaPass(scripts: [
            Self.thinking + "<|eom|>", Self.answer,
        ])

        #expect(pass.reasoningText == Self.thinking)
        #expect(pass.responseText == Self.answer)
        #expect(prompts.count == 2)
        #expect(prompts.first?.hasSuffix(Self.generationPrompt + " to=self<|message|>") == true)
        #expect(Self.answerAfterThinking.hasSuffix(prompts.last ?? "-"))
        #expect(prompts.last?.hasSuffix("<|start|>assistant to=user<|message|>") == true)
        #expect(pass.metadata["incompleteOutput"] == nil)
    }

    @Test("a level that turns thinking off starts the JSON at once")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func withThinkingOffTheAnswerStartsAtOnce() async throws {
        let (pass, prompts) = try await Self.schemaPass(
            scripts: [Self.answer],
            contextOptions: ContextOptions(reasoningLevel: .custom("no_think")))

        #expect(pass.reasoningText.isEmpty)
        #expect(pass.responseText == Self.answer)
        #expect(prompts.count == 1)
        #expect(
            prompts.first?.hasSuffix(Self.generationPrompt + " to=user<|message|>") == true)
    }

    /// The token budget of a pass that the thinking would fill.
    private static let smallBudget = 64

    @Test(
        "a thought that does not end is closed, and the answer is still valid JSON",
        arguments: [smallBudget * 2, smallBudget / 8])
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func aCutThoughtStillGivesTheAnswer(thoughtLength: Int) async throws {
        // The long thought fills its budget. The short one stops at the end-of-text token.
        let (pass, prompts) = try await Self.schemaPass(
            scripts: [String(repeating: "p", count: thoughtLength), Self.answer],
            generationOptions: GenerationOptions(maximumResponseTokens: Self.smallBudget))

        #expect(!pass.reasoningText.isEmpty)
        #expect(pass.reasoningText.allSatisfy { $0 == "p" })
        #expect(pass.responseText == Self.answer)
        #expect(prompts.last?.hasSuffix(Self.answerAfterThinking) == true)
        #expect(pass.generatedTokenCount <= Self.smallBudget)
        #expect(pass.metadata["incompleteOutput"] == nil)
    }

    /// Runs one schema pass of a new session on a scripted Muse Glimmer.
    ///
    /// - Parameters:
    ///   - scripts: the text each generation of the pass writes, in order.
    ///   - generationOptions: the options of the request.
    ///   - contextOptions: the context options of the request, which hold the reasoning level.
    /// - Returns: What the pass streamed, and the text each generation of it fed.
    /// - Throws: The error of the executor.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func schemaPass(
        scripts: [String], generationOptions: GenerationOptions = GenerationOptions(),
        contextOptions: ContextOptions = ContextOptions()
    ) async throws -> (pass: ScriptedPassResult, prompts: [String]) {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let recorder = ScriptedPromptRecorder()
        let model = ScriptedSessionModel.make(
            weights: weights, scripts: scripts,
            processor: GenerationPromptBytesInputProcessor(generationPrompt: generationPrompt),
            reasoningConfig: OnyxReasoningProtocol.glimmer, promptRecorder: recorder)
        let pass = try await ScriptedExecutorPass.respond(
            to: makeExecutorRequest(
                transcript: ScriptedSessionModel.transcript(
                    firstEntryID: "thinking-first-\(UUID().uuidString)"),
                schema: String.generationSchema, generationOptions: generationOptions,
                contextOptions: contextOptions),
            model: model,
            inside: PromptCacheTestStore.withoutWrites(folderNamed: "ThinkingFirstSchemaTests"))
        return (pass, recorder.prompts.map { ScriptedByteTokenizer().decode(tokenIds: $0) })
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels, _version: 2)
