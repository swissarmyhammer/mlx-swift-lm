// Copyright © 2026 Apple Inc.

/// What an assistant turn says: its answer, its tool calls and its reasoning.
///
/// A prompt cache holds the tokens the model wrote, and a chat template often cannot write
/// those tokens again: it trims an answer and reorders the arguments of a call. The tokens, and
/// the text they render to, thus cannot tell a rendered turn from an edited one. The turn as a
/// message can. ``CommittedTurnSplice`` compares the turn the model wrote with the turn the
/// transcript now holds, and keeps the tokens of the model only when both say the same.
package struct CommittedTurn: Codable, Equatable, Sendable {

    /// The answer, or empty for a turn that only calls tools.
    package let content: String

    /// The name and the arguments of each tool call, in order. The identifier of a call says
    /// nothing, and a host may give a new one.
    package let calls: [ToolCall.Function]

    /// The reasoning, or nil when the turn holds none.
    package let reasoning: String?

    /// What `message` says.
    ///
    /// - Parameter message: a message of a conversation.
    /// - Returns: nil when `message` is not an assistant message.
    package init?(_ message: Chat.Message) {
        guard message.role == .assistant else { return nil }
        self.content = message.content
        self.calls = message.tool?.calls?.map(\.function) ?? []
        self.reasoning = message.reasoning
    }

    /// Whether `turn` of a transcript still says what this turn, which the model wrote, says.
    ///
    /// A transcript without the reasoning is no edit: hosts and templates drop old reasoning by
    /// design. Reasoning that is there must be the reasoning of the model.
    ///
    /// - Parameter turn: the turn the transcript holds in the place of this turn.
    /// - Returns: `true` when a host changed nothing of what the model wrote.
    package func isRestated(by turn: CommittedTurn) -> Bool {
        turn.content == content && turn.calls == calls
            && (turn.reasoning == nil || turn.reasoning == reasoning)
    }
}
