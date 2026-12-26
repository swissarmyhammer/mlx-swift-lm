// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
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

/// A model can write text and then call a tool in one turn. That text is part of the answer: the
/// reader gets it before the call, and the transcript keeps it for the next prompt.
@Suite("Text before a tool call")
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
    /// - Returns: the result of `respond`, the events of the executor, and the transcript.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func run<Result>(
        rounds: [String], _ respond: (LanguageModelSession) async throws -> Result
    ) async throws -> (result: Result, events: [String], transcript: Transcript) {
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
        let events = OSAllocatedUnfairLock(initialState: [String]())
        let result = try await MLXLanguageModel.Executor.$generationObserver.withValue({ event in
            switch event {
            case .appendText(let text, _, .response): events.withLock { $0.append("text " + text) }
            case .toolCall(_, let name, _): events.withLock { $0.append("call " + name) }
            default: break
            }
        }) {
            try await respond(session)
        }
        return (result, events.withLock { $0 }, session.transcript)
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
            session in
            var contents: [String] = []
            for try await snapshot in session.streamResponse(to: "Use the probe tool.") {
                contents.append(snapshot.content)
            }
            return contents
        }
        #expect(turn.result.first == Self.textBeforeCall)
        #expect(turn.result.last == Self.answer)
    }
}

#endif
