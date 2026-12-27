// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import MLXLMTestSupport

@testable import MLXFoundationModels
@testable import MLXLMCommon

/// A response protocol whose committed-turn rule keeps the tokens the model wrote.
enum CommittedTurnProtocol: CaseIterable, Sendable {
    case qwen
    case deepSeek
    case inkling

    /// The response format, which contributes the rule.
    var toolCallFormat: ToolCallFormat {
        switch self {
        case .qwen: .qwen35
        case .deepSeek: .dsml
        case .inkling: .inkling
        }
    }

    /// Whether the history render writes the reasoning of an answered turn.
    var replaysReasoning: Bool { self != .deepSeek }

    /// Whether the end-of-turn marker closes the turn of the model alone, and not every message.
    var closesModelTurnsAlone: Bool { self != .qwen }

    /// The names of the markers that open a think block, close it, and close a turn.
    var markers: (open: String, close: String, endOfTurn: String) {
        switch self {
        case .qwen:
            (
                QwenCommittedTurnRule.openThinkMarker, QwenCommittedTurnRule.closeThinkMarker,
                QwenCommittedTurnRule.endOfTurnMarker
            )
        case .deepSeek:
            (
                DeepSeekV4ChatEncoder.SpecialToken.thinkStart,
                DeepSeekV4ChatEncoder.SpecialToken.thinkEnd,
                DeepSeekV4ChatEncoder.SpecialToken.endOfSentence
            )
        case .inkling:
            (
                InklingCommittedTurnRule.openThinkMarker,
                InklingCommittedTurnRule.closeThinkMarker,
                InklingCommittedTurnRule.endOfTurnMarker
            )
        }
    }
}

/// A byte tokenizer with the three markers of a ``CommittedTurnProtocol``, whose chat template
/// cannot write again what the model wrote: it trims the reasoning and the answer, and it writes
/// a tool call as JSON with sorted keys, as the shipped templates do.
struct CommittedTurnByteTokenizer: MLXLMCommon.Tokenizer {

    /// The text that opens a think block, one byte.
    static let open = "\u{1}"

    /// The text that closes a think block, one byte.
    static let close = "\u{2}"

    /// The protocol whose markers the tokenizer names.
    let turnProtocol: CommittedTurnProtocol

    /// Whether each turn of the model opens a think block.
    let reasons: Bool

    /// The tokenizer that spells each byte.
    private let base = ScriptedByteTokenizer()

    /// Makes the tokenizer of `turnProtocol`.
    init(_ turnProtocol: CommittedTurnProtocol, reasons: Bool = true) {
        self.turnProtocol = turnProtocol
        self.reasons = reasons
    }

    /// The text that opens a turn of the model: a generation prompt, and the think block of a
    /// model that reasons.
    private var turnOpening: String { "A:" + (reasons ? Self.open : "") }

    var bosToken: String? { base.bosToken }
    var eosToken: String? { base.eosToken }
    var unknownToken: String? { base.unknownToken }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        base.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        let markers = turnProtocol.markers
        return switch token {
        case markers.open: base.convertTokenToId(Self.open)
        case markers.close: base.convertTokenToId(Self.close)
        case markers.endOfTurn: ScriptedByteTokenizer.endOfTextByte
        default: base.convertTokenToId(token)
        }
    }

    func convertIdToToken(_ id: Int) -> String? { base.convertIdToToken(id) }

    /// Each message on a line of its own, then the opening of the next turn.
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools _: [[String: any Sendable]]?,
        additionalContext _: [String: any Sendable]?
    ) throws -> [Int] {
        try messages.flatMap(render) + encode(text: turnOpening, addSpecialTokens: false)
    }

    /// The tokens of one message.
    private func render(_ message: [String: any Sendable]) throws -> [Int] {
        let content = message["content"] as? String ?? ""
        guard message["role"] as? String == Chat.Message.Role.assistant.rawValue else {
            return encode(text: content + "\n", addSpecialTokens: false)
                + (turnProtocol.closesModelTurnsAlone ? [] : [ScriptedByteTokenizer.endOfTextByte])
        }
        let reasoning = message["reasoning_content"] as? String ?? ""
        let calls = try (message["tool_calls"] as? [[String: any Sendable]] ?? []).map {
            String(
                decoding: try JSONSerialization.data(
                    withJSONObject: $0["function"] as? [String: any Sendable] ?? [:],
                    options: .sortedKeys),
                as: UTF8.self)
        }
        let thought =
            reasons
            ? reasoning.trimmingCharacters(in: .whitespacesAndNewlines) + Self.close : ""
        let turn =
            turnOpening + thought + content.trimmingCharacters(in: .whitespacesAndNewlines)
            + calls.joined()
        return encode(text: turn, addSpecialTokens: false) + [ScriptedByteTokenizer.endOfTextByte]
    }
}

/// A scripted model of a ``CommittedTurnProtocol``, for a conversation of several turns.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
enum CommittedTurnConversation {

    /// Makes the model.
    ///
    /// - Parameters:
    ///   - turnProtocol: The protocol of the model.
    ///   - rounds: What the model writes in each generation, in order.
    ///   - reasons: Whether each turn opens a think block.
    ///   - weights: The folder that stands for the weights.
    ///   - recurrentLayerCount: The layers whose state cannot rewind, beside one attention layer.
    ///   - recorder: Records the tokens each generation feeds, or nil.
    /// - Returns: The model.
    static func model(
        _ turnProtocol: CommittedTurnProtocol, rounds: [String], reasons: Bool = true, weights: URL,
        recurrentLayerCount: Int = 0, recorder: ScriptedPromptRecorder? = nil
    ) -> MLXLanguageModel {
        let tokenizer = CommittedTurnByteTokenizer(turnProtocol, reasons: reasons)
        let configuration = ModelConfiguration(
            id: "probe/committed-turn-\(UUID().uuidString)",
            toolCallFormat: turnProtocol.toolCallFormat,
            reasoningConfig: reasons
                ? ReasoningConfig(
                    startDelimiter: CommittedTurnByteTokenizer.open,
                    endDelimiter: CommittedTurnByteTokenizer.close,
                    promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: true),
                    replaysReasoningIntoHistory: turnProtocol.replaysReasoning) : nil)
        return MLXLanguageModel(
            configuration: configuration,
            capabilities: (reasons ? [.reasoning] : []) + [.toolCalling, .guidedGeneration],
            weightsLocation: { _ in weights },
            load: { _, _ in
                ModelContainer(
                    context: ModelContext(
                        configuration: configuration,
                        model: ScriptedLanguageModel(
                            rounds: rounds.map(ScriptedByteTokenizer.tokenIDs(for:)),
                            cacheLayerCount: 1, recurrentLayerCount: recurrentLayerCount,
                            promptRecorder: recorder),
                        processor: ScalarTokenizerInputProcessor(
                            tokenizer: tokenizer, configuration: configuration),
                        tokenizer: tokenizer))
            })
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels, _version: 2)
