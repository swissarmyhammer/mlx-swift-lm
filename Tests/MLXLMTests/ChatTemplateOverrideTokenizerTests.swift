// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// A tokenizer that records the template each render takes, and renders the template's length.
private final class RecordingTokenizer: Tokenizer, LiteralChatTemplateRendering,
    @unchecked Sendable
{
    /// The template and the generation flag of each literal render, in order.
    var literalRenders: [(template: String, addGenerationPrompt: Bool)] = []

    /// The number of renders through the checkpoint's own template.
    var ownRenders = 0

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [text.count] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "\(tokenIds)" }
    func convertTokenToId(_ token: String) -> Int? { 7 }
    func convertIdToToken(_ id: Int) -> String? { "t\(id)" }
    var bosToken: String? { "<bos>" }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        ownRenders += 1
        return [-1]
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?, chatTemplate: String,
        addGenerationPrompt: Bool
    ) throws -> [Int] {
        literalRenders.append((chatTemplate, addGenerationPrompt))
        return [chatTemplate.count]
    }
}

/// A tokenizer that cannot render a template it is given.
private struct OwnTemplateTokenizer: Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [42] }
}

@Suite("ChatTemplateOverrideTokenizer")
struct ChatTemplateOverrideTokenizerTests {
    private static let template = "{{ messages[0].content }}"
    private static let messages: [[String: any Sendable]] = [["role": "user", "content": "hi"]]

    @Test("A render primed for generation takes the override template")
    func rendersWithTheOverride() throws {
        let base = RecordingTokenizer()
        let tokenizer = ChatTemplateOverrideTokenizer(wrapping: base, chatTemplate: Self.template)

        let tokens = try tokenizer.applyChatTemplate(
            messages: Self.messages, tools: nil, additionalContext: nil)

        #expect(tokens == [Self.template.count])
        #expect(base.ownRenders == 0)
        #expect(base.literalRenders.map(\.template) == [Self.template])
        #expect(base.literalRenders.map(\.addGenerationPrompt) == [true])
    }

    @Test("A render without the generation prompt takes the override template too")
    func rendersPastTurnsWithTheOverride() throws {
        let base = RecordingTokenizer()
        let tokenizer = ChatTemplateOverrideTokenizer(wrapping: base, chatTemplate: Self.template)

        let tokens = try tokenizer.applyChatTemplate(
            messages: Self.messages, tools: nil, additionalContext: nil,
            addGenerationPrompt: false)

        #expect(tokens == [Self.template.count])
        #expect(base.literalRenders.map(\.addGenerationPrompt) == [false])
    }

    @Test("A tokenizer that cannot render a given template keeps its own")
    func fallsBackToTheOwnTemplate() throws {
        let tokenizer = ChatTemplateOverrideTokenizer(
            wrapping: OwnTemplateTokenizer(), chatTemplate: Self.template)

        #expect(
            try tokenizer.applyChatTemplate(
                messages: Self.messages, tools: nil, additionalContext: nil) == [42])
    }

    @Test("Everything but the render forwards to the wrapped tokenizer")
    func forwardsTheVocabulary() {
        let tokenizer = ChatTemplateOverrideTokenizer(
            wrapping: RecordingTokenizer(), chatTemplate: Self.template)

        #expect(tokenizer.encode(text: "abc", addSpecialTokens: false) == [3])
        #expect(tokenizer.decode(tokenIds: [1, 2], skipSpecialTokens: true) == "[1, 2]")
        #expect(tokenizer.convertTokenToId("x") == 7)
        #expect(tokenizer.convertIdToToken(3) == "t3")
        #expect(tokenizer.bosToken == "<bos>")
        #expect(tokenizer.eosToken == "<eos>")
    }
}

@Suite("qwen4_moe prompt tokenizer")
struct Qwen4MoEPromptTokenizerTests {
    @Test("A qwen4_moe model renders with the Qwen4 template")
    func qwen4MoERendersWithTheQwen4Template() throws {
        var configuration = try Qwen4ExpTinyFixture.configuration()
        configuration.modelType = "qwen4_moe"
        let model = Qwen4ExpModel(configuration)

        let tokenizer = model.promptTokenizer(wrapping: RecordingTokenizer())

        let override = try #require(tokenizer as? ChatTemplateOverrideTokenizer)
        #expect(override.chatTemplate == Qwen4ChatTemplate.source)
    }

    @Test("A qwen4_exp model keeps the template of its checkpoint")
    func qwen4ExpKeepsItsTemplate() throws {
        let model = Qwen4ExpModel(try Qwen4ExpTinyFixture.configuration())

        let tokenizer = model.promptTokenizer(wrapping: RecordingTokenizer())

        #expect(tokenizer is RecordingTokenizer)
    }

    @Test("The Qwen4 template no longer names a loop variable call")
    func templateRenamesTheCallVariable() {
        #expect(!Qwen4ChatTemplate.source.contains("for call in"))
        #expect(Qwen4ChatTemplate.source.contains("for tool_call_entry in"))
    }
}

@Suite("Qwen4-35B-A3B registry")
struct Qwen4MoERegistryTests {
    @Test(
        "An MTP checkpoint id resolves to a configuration that borrows the 4-bit tokenizer",
        arguments: [
            "mlx-community/Qwen4-35B-A3B-oQ3e-mtp", "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
            "mlx-community/Qwen4-35B-A3B-oQ8e-mtp", "mlx-community/Qwen4-35B-A3B-affine8-mtp",
        ])
    func mtpCheckpointBorrowsTheFourBitTokenizer(id: String) {
        #expect(LLMRegistry.shared.contains(id: id))

        let configuration = LLMModelFactory.shared.configuration(id: id)

        #expect(configuration.name == id)
        guard case .id(let tokenizerID, let revision) = configuration.tokenizerSource else {
            Issue.record("tokenizerSource is \(String(describing: configuration.tokenizerSource))")
            return
        }
        #expect(tokenizerID == "mlx-community/Qwen4-35B-A3B-4bit")
        #expect(revision == "8f55c0174eea7d6ee46ccaefdc1b59b219800209")
    }

    @Test("The 4-bit id resolves to a configuration with its own tokenizer")
    func fourBitKeepsItsTokenizer() {
        let id = "mlx-community/Qwen4-35B-A3B-4bit"
        #expect(LLMRegistry.shared.contains(id: id))
        #expect(LLMModelFactory.shared.configuration(id: id).tokenizerSource == nil)
    }
}
