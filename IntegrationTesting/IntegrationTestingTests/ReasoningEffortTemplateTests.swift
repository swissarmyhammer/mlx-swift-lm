// Copyright © 2026 Apple Inc.
//
// Renders the real chat templates of `mlx-community/Qwen4-35B-A3B-4bit` and
// `mlx-community/Qwen3.5-9B-4bit` through `ThinkingRender` with a named reasoning effort
// level (decision D218). The suite reads the tokenizers and the templates from the local
// Hugging Face cache and loads no weights.
//
// `ReasoningEffortLevelTests` in `MLXFoundationModelsTests` holds the executor to the same
// contract with a scripted processor, because the package has no Jinja engine.
//
// Run explicitly via:
// `xcodebuild test -project IntegrationTesting/IntegrationTesting.xcodeproj -scheme IntegrationTesting -destination 'platform=macOS' -only-testing:IntegrationTestingTests/ReasoningEffortTemplateTests`

import Foundation
import IntegrationTestHelpers
import Testing

@testable import MLXLMCommon

/// Renders the real Qwen4 and Qwen 3.5 templates with and without a named effort level.
@Suite(.serialized)
struct ReasoningEffortTemplateTests {

    /// The instructions of the conversation.
    private static let instructions = "You are a terse, literal assistant."

    /// The prompt of the conversation.
    private static let prompt = "What is 2 + 2?"

    /// The instructions that the Qwen4 template writes at the level `low`.
    private static let lowInstructions = "Reasoning effort is set to low."

    /// The instructions that the Qwen4 template writes at its default level.
    private static let defaultInstructions = "Reasoning effort is set to high."

    /// One tool, in the shape of a tool specification.
    private static let tool: [String: any Sendable] = [
        "type": "function",
        "function": [
            "name": "lookup",
            "description": "Looks a word up.",
            "parameters": [
                "type": "object",
                "properties": ["word": ["type": "string"]],
                "required": ["word"],
            ] as [String: any Sendable],
        ] as [String: any Sendable],
    ]

    @Test(arguments: [false, true])
    func `the Qwen4 template writes the named level`(withTools: Bool) async throws {
        let template = QwenTemplate.qwen4
        let tokenizer = try await template.tokenizer()

        let text = try render(
            effort: "low", withTools: withTools, template: template,
            tokenizer: tokenizer)

        #expect(text.contains(Self.lowInstructions), "<<<\(text)>>>")
        #expect(!text.contains(Self.defaultInstructions), "<<<\(text)>>>")
    }

    @Test(arguments: [false, true])
    func `the Qwen4 template keeps its default with no level`(withTools: Bool) async throws {
        let template = QwenTemplate.qwen4
        let tokenizer = try await template.tokenizer()

        let text = try render(
            effort: nil, withTools: withTools, template: template,
            tokenizer: tokenizer)

        #expect(text.contains(Self.defaultInstructions), "<<<\(text)>>>")
    }

    @Test(arguments: [false, true])
    func `the Qwen4 template with thinking off writes no level`(withTools: Bool) async throws {
        let template = QwenTemplate.qwen4
        let tokenizer = try await template.tokenizer()

        let withLevel = try render(
            effort: "low", thinking: false, withTools: withTools, template: template,
            tokenizer: tokenizer)
        let withoutLevel = try render(
            effort: nil, thinking: false, withTools: withTools, template: template,
            tokenizer: tokenizer)

        #expect(withLevel == withoutLevel, "<<<\(withLevel)>>>")
        #expect(!withLevel.contains(Self.lowInstructions))
    }

    @Test(arguments: [false, true])
    func `the Qwen 3.5 template does not change with a level`(withTools: Bool) async throws {
        let template = QwenTemplate.qwen35
        let tokenizer = try await template.tokenizer()

        let withLevel = try render(
            effort: "low", withTools: withTools, template: template,
            tokenizer: tokenizer)
        let withoutLevel = try render(
            effort: nil, withTools: withTools, template: template,
            tokenizer: tokenizer)

        #expect(withLevel == withoutLevel, "<<<\(withLevel)>>>")
    }

    // MARK: - Fixtures

    /// Renders the conversation with the variables of the protocol of
    /// `template`, and gives the text of the tokens.
    private func render(
        effort: String?, thinking: Bool = true, withTools: Bool,
        template: QwenTemplate, tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> String {
        let config = template.format.reasoningProtocol
        let thinkingRender = try ThinkingRender(
            config: config, thinkingEnabled: thinking, effort: effort)
        var tokens = try tokenizer.applyChatTemplate(
            messages: [
                ["role": "system", "content": Self.instructions],
                ["role": "user", "content": Self.prompt],
            ],
            tools: withTools ? [Self.tool] : nil,
            additionalContext: thinkingRender.additionalContext)
        if let block = config.promptStrategy.closedBlock(forThinkingEnabled: thinking) {
            tokens = config.closingReasoning(in: tokens, with: block, tokenizer: tokenizer)
        }
        return tokenizer.decode(tokenIds: tokens)
    }
}
