// Copyright © 2026 Apple Inc.

import Foundation

/// A tokenizer that renders a conversation with a chat template that the caller gives as text,
/// in place of the template of its checkpoint.
///
/// The Hugging Face tokenizer bridge of `MLXHuggingFace` (`#adaptHuggingFaceTokenizer`)
/// conforms. ``ChatTemplateOverrideTokenizer`` renders through it.
public protocol LiteralChatTemplateRendering {
    /// Renders `chatTemplate` over the conversation and encodes the result.
    ///
    /// - Parameters:
    ///   - messages: array of message dictionaries representing the conversation
    ///   - tools: optional array of tool specifications available to the model
    ///   - additionalContext: optional extra template variables
    ///   - chatTemplate: the Jinja source of the template
    ///   - addGenerationPrompt: whether to append the generation-priming region
    /// - Returns: token IDs for the rendered conversation
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?,
        chatTemplate: String,
        addGenerationPrompt: Bool
    ) throws -> [Int]
}

/// A tokenizer that renders every conversation with a chat template of the model's own, and
/// forwards everything else to the tokenizer it wraps.
///
/// A model installs it through `LLMModel.promptTokenizer(wrapping:)` when the template of its
/// checkpoint is missing, or uses Jinja that the Swift renderer cannot parse: the Qwen4 template
/// names a loop variable `call`, a keyword of swift-jinja. The wrapped tokenizer must conform
/// to ``LiteralChatTemplateRendering``; one that does not keeps its own template.
public struct ChatTemplateOverrideTokenizer: Tokenizer {
    /// The tokenizer that holds the vocabulary of the checkpoint.
    private let base: any Tokenizer

    /// The Jinja source the conversation renders with.
    public let chatTemplate: String

    /// Wraps `base`, to render with `chatTemplate`.
    ///
    /// - Parameters:
    ///   - base: the tokenizer loaded from the checkpoint.
    ///   - chatTemplate: the Jinja source of the template.
    public init(wrapping base: any Tokenizer, chatTemplate: String) {
        self.base = base
        self.chatTemplate = chatTemplate
    }

    /// Forwards to the wrapped tokenizer.
    public func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    /// Forwards to the wrapped tokenizer.
    public func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        base.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    /// Forwards to the wrapped tokenizer.
    public func convertTokenToId(_ token: String) -> Int? {
        base.convertTokenToId(token)
    }

    /// Forwards to the wrapped tokenizer.
    public func convertIdToToken(_ id: Int) -> String? {
        base.convertIdToToken(id)
    }

    /// Forwards to the wrapped tokenizer, which also decodes for this wrapper.
    public func makeStreamingDetokenizer() -> any StreamingDetokenizer {
        base.makeStreamingDetokenizer()
    }

    /// The beginning-of-sequence token of the wrapped tokenizer.
    public var bosToken: String? { base.bosToken }

    /// The end-of-sequence token of the wrapped tokenizer.
    public var eosToken: String? { base.eosToken }

    /// The unknown token of the wrapped tokenizer.
    public var unknownToken: String? { base.unknownToken }

    /// Renders the conversation with ``chatTemplate``, primed for generation.
    public func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        guard let renderer = base as? any LiteralChatTemplateRendering else {
            return try base.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        }
        return try renderer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: additionalContext,
            chatTemplate: chatTemplate, addGenerationPrompt: true)
    }

    /// Renders the conversation with ``chatTemplate``, with or without the generation prompt.
    public func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?,
        addGenerationPrompt: Bool
    ) throws -> [Int]? {
        guard let renderer = base as? any LiteralChatTemplateRendering else {
            return try base.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext,
                addGenerationPrompt: addGenerationPrompt)
        }
        return try renderer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: additionalContext,
            chatTemplate: chatTemplate, addGenerationPrompt: addGenerationPrompt)
    }
}
