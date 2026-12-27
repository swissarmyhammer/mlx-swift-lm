// Copyright © 2026 Apple Inc.

import MLXLMCommon

extension CommittedTurn {

    /// A turn that says `content`, calls `calls` and holds `reasoning`.
    ///
    /// - Parameters:
    ///   - content: The answer.
    ///   - calls: The tool calls.
    ///   - reasoning: The reasoning, or nil for none.
    /// - Returns: The turn.
    package static func saying(
        _ content: String, calls: [ToolCall] = [], reasoning: String? = nil
    ) -> CommittedTurn {
        guard
            let turn = CommittedTurn(
                .assistant(content, toolCalls: calls.isEmpty ? nil : calls, reasoning: reasoning))
        else { preconditionFailure("an assistant message is a turn") }
        return turn
    }

    /// The turn of a rule test whose host changed nothing: the model wrote it, and the transcript
    /// holds it.
    package static let unchanged = CommittedTurn.saying("the answer")
}
