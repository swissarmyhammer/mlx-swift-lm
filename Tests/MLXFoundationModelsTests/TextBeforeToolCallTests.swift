// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLX
import MLXLMCommon
import Testing
import os

@testable import MLXFoundationModels

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct ProbeArguments {
    var query: String
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct Verdict: Equatable {
    var passed: Bool
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private struct ProbeTool: FoundationModels.Tool {
    let name = "probe"
    let description = "Looks up a text."

    func call(arguments: ProbeArguments) async throws -> String { "found \(arguments.query)" }
}

/// What a model writes in a session with tools goes to the reader while the model writes it.
///
/// A model can write text and then call a tool in one turn. That text is part of the answer: the
/// reader gets it before the call, and the transcript keeps it for the next prompt.
@Suite("The text of a turn with tools")
struct TextBeforeToolCallTests {

    /// The text the scripted model writes before its call.
    private static let textBeforeCall = "I look that up first."

    /// The call the scripted model writes.
    private static let call =
        #"<tool_call>{"name":"probe","arguments":{"query":"weather"}}</tool_call>"#

    /// The answer the scripted model gives after the result of the tool.
    private static let answer = "The probe answered."

    /// Runs one prompt over a scripted model with ``ProbeTool``.
    ///
    /// - Parameters:
    ///   - rounds: what the model writes in each generation, in order.
    ///   - respond: the request to the session.
    /// - Returns: the result of `respond`, the events of the executor with adjacent text as one,
    ///   each piece of text and each end of a generation as the executor gave it, and the
    ///   transcript.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func run<Result>(
        rounds: [String], _ respond: (LanguageModelSession) async throws -> Result
    ) async throws -> Turn<Result> {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        // A fresh identity for each run keeps the process-wide model cache out of other tests.
        let modelID = "probe/text-before-call-\(UUID().uuidString)"
        let model = MLXLanguageModel(
            configuration: ModelConfiguration(id: modelID),
            capabilities: [.toolCalling, .guidedGeneration],
            weightsLocation: { _ in weights },
            load: { _, _ in makeScriptedContainer(modelID: modelID, rounds: rounds) })
        let session = LanguageModelSession(
            model: model, tools: [ProbeTool()], instructions: nil)
        let log = OSAllocatedUnfairLock(initialState: (events: [String](), pieces: [String]()))
        let result = try await MLXLanguageModel.Executor.$generationObserver.withValue({ event in
            log.withLock { log in
                switch event {
                case .appendText(let text, _, .response):
                    if log.pieces.last != endOfGeneration,
                        log.events.last?.hasPrefix("text ") == true
                    {
                        log.events[log.events.count - 1] += text
                    } else {
                        log.events.append("text " + text)
                    }
                    log.pieces.append(text)
                case .toolCall(_, let name, _): log.events.append("call " + name)
                case .completion: log.pieces.append(endOfGeneration)
                default: break
                }
            }
        }) {
            try await respond(session)
        }
        let (events, pieces) = log.withLock { $0 }
        return Turn(
            result: result, events: events, pieces: pieces, transcript: session.transcript)
    }

    /// What ``run(rounds:_:)`` gives.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private struct Turn<Result> {
        let result: Result
        let events: [String]
        let pieces: [String]
        let transcript: Transcript
    }

    /// The mark of the end of a generation between the pieces of text.
    private static let endOfGeneration = "<end>"

    /// The contents a stream shows, and the error that ends it.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func contents(
        of session: LanguageModelSession
    ) async -> (shown: [String], error: (any Error)?) {
        var shown: [String] = []
        do {
            for try await snapshot in session.streamResponse(to: "Use the probe tool.") {
                shown.append(snapshot.content)
            }
            return (shown, nil)
        } catch {
            return (shown, error)
        }
    }

    /// The kind of each entry of `transcript`, with the text of a response.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func outline(_ transcript: Transcript) -> [String] {
        transcript.map { entry in
            switch entry {
            case .instructions: "instructions"
            case .prompt: "prompt"
            case .response(let response):
                "response "
                    + response.segments.map {
                        if case .text(let text) = $0 { text.content } else { "\($0)" }
                    }.joined()
            case .toolCalls: "calls"
            case .toolOutput: "output"
            default: "other"
            }
        }
    }

    @Test("The text reaches the reader before the call, and the transcript keeps it")
    func textBeforeACallIsPartOfTheTurn() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let turn = try await Self.run(rounds: [Self.textBeforeCall + Self.call, Self.answer]) {
            try await $0.respond(to: "Use the probe tool.").content
        }
        #expect(
            turn.events == ["text " + Self.textBeforeCall, "call probe", "text " + Self.answer])
        #expect(
            Self.outline(turn.transcript) == [
                "instructions", "prompt", "response " + Self.textBeforeCall, "calls", "output",
                "response " + Self.answer,
            ])
        #expect(turn.result == Self.answer)
    }

    @Test("White space before a call is not an answer")
    func whiteSpaceBeforeACallIsNotSent() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let turn = try await Self.run(rounds: ["\n\n" + Self.call, Self.answer]) {
            try await $0.respond(to: "Use the probe tool.").content
        }
        #expect(turn.events == ["call probe", "text " + Self.answer])
        #expect(turn.result == Self.answer)
    }

    @Test("A typed answer decodes when the model wrote text before its call")
    func textBeforeACallDoesNotReachTheTypedAnswer() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let turn = try await Self.run(
            rounds: [Self.textBeforeCall + Self.call, Self.answer, #"{"passed": true}"#]
        ) {
            try await $0.respond(to: "Use the probe tool.", generating: Verdict.self).content
        }
        #expect(turn.events.first == "call probe")
        #expect(turn.result == Verdict(passed: true))
    }

    @Test("A typed stream decodes when the model wrote text before its call")
    func textBeforeACallDoesNotReachTheTypedStream() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let turn = try await Self.run(
            rounds: [Self.textBeforeCall + Self.call, Self.answer, #"{"passed": true}"#]
        ) { session in
            var passed: [Bool?] = []
            let stream = session.streamResponse(
                to: "Use the probe tool.", generating: Verdict.self)
            for try await snapshot in stream { passed.append(snapshot.content.passed) }
            return passed
        }
        #expect(turn.result.last == true)
    }

    @Test("A stream shows the text and then the final answer")
    func aStreamShowsTheTextAndThenTheAnswer() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let turn = try await Self.run(rounds: [Self.textBeforeCall + Self.call, Self.answer]) {
            await Self.contents(of: $0)
        }
        #expect(turn.result.shown.contains(Self.textBeforeCall))
        #expect(turn.result.shown.last == Self.answer)
    }

    @Test("An answer arrives in pieces while the model writes it")
    func anAnswerArrivesInPieces() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let turn = try await Self.run(rounds: [Self.answer]) {
            try await $0.respond(to: "Is it done?").content
        }
        #expect(turn.pieces.count > 2)
        #expect(turn.pieces.last == Self.endOfGeneration)
        #expect(turn.pieces.dropLast().joined() == Self.answer)
        #expect(turn.result == Self.answer)
    }

    @Test(
        "The transcript holds the reply byte for byte",
        arguments: ["\n\n The \"probe\" [1] is `<b>` {done}.\n", "a < b", " \n", ""])
    func theTranscriptHoldsTheReply(reply: String) async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let turn = try await Self.run(rounds: [reply]) {
            try await $0.respond(to: "Is it done?").content
        }
        #expect(Self.outline(turn.transcript).last == "response " + reply)
        #expect(turn.result == reply)
    }

    @Test("White space before a text goes out with its first word")
    func whiteSpaceWaitsForTheFirstWord() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let turn = try await Self.run(rounds: ["\n\n" + Self.answer]) {
            try await $0.respond(to: "Is it done?").content
        }
        #expect(turn.pieces.first == "\n\nT")
    }

    @Test("A rejected call with no word beside it sends no response text", arguments: ["", "\n\n"])
    func aRejectedCallAloneSendsNoText(blank: String) async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let turn = try await Self.run(rounds: [blank + "<tool_call>{broken}</tool_call>"]) {
            await Self.contents(of: $0)
        }
        #expect(turn.result.error is RejectedToolCallError)
        #expect(turn.events.isEmpty)
    }

    @Test(
        "No text of a call that cannot run goes out, and the transcript drops the turn",
        arguments: [
            #"<tool_call>{"name":"probe","arg"#,
            #"<tool_call>{"name":"other","arguments":{}}</tool_call> and more"#,
            #"<tool_call>{broken}</tool_call> and more"#,
        ])
    func noTextOfARejectedCallGoesOut(call: String) async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let turn = try await Self.run(rounds: [Self.textBeforeCall + call, Self.answer]) {
            session in
            await #expect(throws: RejectedToolCallError.self) {
                try await session.respond(to: "Use the probe tool.")
            }
            return try await session.respond(to: "Is it done?").content
        }
        #expect(turn.events == ["text " + Self.textBeforeCall, "text " + Self.answer])
        #expect(turn.result == Self.answer)
        #expect(
            Self.outline(turn.transcript).suffix(2) == ["prompt", "response " + Self.answer])
    }

    @Test("Text that went out before the GPU had no memory does not go out again")
    func aFailedAnswerIsNotRepeated() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        // The generation runs one token ahead, thus the B is lost with the step that fails.
        let turn = try await Self.run(
            rounds: ["AB" + ScriptedLanguageModel.outOfMemoryCharacter, Self.answer]
        ) {
            await Self.contents(of: $0)
        }
        #expect(turn.result.error is MLXError)
        #expect(turn.events == ["text A"])
    }

    @Test("White space that waits is no answer: the reply is made on the second try")
    func waitingWhiteSpaceAllowsASecondTry() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let turn = try await Self.run(
            rounds: ["\n\n" + ScriptedLanguageModel.outOfMemoryCharacter, Self.answer]
        ) {
            try await $0.respond(to: "Is it done?").content
        }
        #expect(turn.events == ["text " + Self.answer])
        #expect(turn.result == Self.answer)
    }
}

#endif
