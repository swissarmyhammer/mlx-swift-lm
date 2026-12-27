// Copyright © 2026 Apple Inc.

import MLXLMTestSupport
import Testing

@testable import MLXLMCommon

/// Each committed-turn rule keeps the tokens the model wrote only while the transcript says what
/// the model wrote.
@Suite
struct CommittedTurnEditTests {

    /// Stands in for the marker that closes an assistant turn.
    private static let commit = 1

    /// Stands in for the render of the previous prompt.
    private static let previousRender = [10, 11]

    /// The ledger: the previous render, and the turn as the model wrote it.
    private static let ledger = previousRender + [70, commit]

    /// The next render: the turn in other tokens, and a new message.
    private static let nextRender = previousRender + [71, commit, 20]

    /// A call of the tool `name` with `arguments`.
    private static func call(
        _ arguments: [String: JSONValue], of name: String = "read", id: String? = "a"
    ) -> ToolCall {
        ToolCall(function: .init(name: name, arguments: arguments), id: id)
    }

    /// The arguments of the call the model wrote.
    private static let arguments: [String: JSONValue] = [
        "path": .string("notes.txt"), "limit": .int(2),
    ]

    /// The turn the model wrote.
    private static let written = CommittedTurn.saying(
        "I read it.", calls: [call(arguments)], reasoning: "The file has it.")

    /// What a host left of ``written``, and whether the rule still splices.
    struct TranscriptCase: Sendable, CustomTestStringConvertible {
        let testDescription: String
        let written: CommittedTurn?
        let transcript: CommittedTurn?
        let splices: Bool
    }

    /// The cases, one row for each thing a host can do.
    static let transcriptCases: [TranscriptCase] = [
        TranscriptCase(
            testDescription: "an unchanged turn", written: written, transcript: written,
            splices: true),
        TranscriptCase(
            testDescription: "a turn whose reasoning the host dropped", written: written,
            transcript: .saying("I read it.", calls: [call(arguments)]), splices: true),
        TranscriptCase(
            testDescription: "a call with a new identifier", written: written,
            transcript: .saying(
                "I read it.", calls: [call(arguments, id: "b")], reasoning: "The file has it."),
            splices: true),
        TranscriptCase(
            testDescription: "another answer", written: written,
            transcript: .saying(
                "I lost it.", calls: [call(arguments)], reasoning: "The file has it."),
            splices: false),
        TranscriptCase(
            testDescription: "another reasoning", written: written,
            transcript: .saying(
                "I read it.", calls: [call(arguments)], reasoning: "The file has not."),
            splices: false),
        TranscriptCase(
            testDescription: "a reasoning the model did not write",
            written: .saying("I read it."),
            transcript: .saying("I read it.", reasoning: "The file has it."), splices: false),
        TranscriptCase(
            testDescription: "another tool", written: written,
            transcript: .saying(
                "I read it.", calls: [call(arguments, of: "write")], reasoning: "The file has it."),
            splices: false),
        TranscriptCase(
            testDescription: "another argument", written: written,
            transcript: .saying(
                "I read it.", calls: [call(["path": .string("notes.txt"), "limit": .int(3)])],
                reasoning: "The file has it."),
            splices: false),
        TranscriptCase(
            testDescription: "a dropped call", written: written,
            transcript: .saying("I read it.", reasoning: "The file has it."), splices: false),
        TranscriptCase(
            testDescription: "a transcript without the turn", written: written, transcript: nil,
            splices: false),
        TranscriptCase(
            testDescription: "a cache with no turn on record", written: nil, transcript: written,
            splices: false),
    ]

    @Test(arguments: CommittedTurnThinkBlockTests.ruleCases, transcriptCases)
    func `the splice onto the turn the model wrote, for`(
        _ rule: CommittedTurnThinkBlockTests.RuleCase, _ row: TranscriptCase
    ) {
        let decision = rule.markerlessRule(Self.commit).reuse(
            turn: PromptCacheTurn(promptTokens: Self.nextRender, transcriptTurn: row.transcript),
            cache: .aligned(
                Self.ledger, previousRender: Self.previousRender, writtenTurn: row.written))

        #expect(
            decision
                == (row.splices
                    ? .appendSuffix(suffixStart: 4, representedTokens: Self.ledger + [20]) : nil))
    }

    @Test func `a message that is no assistant message is no turn`() {
        #expect(CommittedTurn(.user("hello")) == nil)
        #expect(CommittedTurn(.tool("found", id: "a")) == nil)
    }
}
