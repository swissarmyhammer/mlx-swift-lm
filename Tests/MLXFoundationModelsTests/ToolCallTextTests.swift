// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMCommon
import Synchronization
import Testing

@testable import MLXFoundationModels

/// The framework gets a tool call only when it is complete. The observer of the host reads it
/// while the model writes it.
@Suite("Text of a tool call that the model writes")
struct ToolCallTextTests {

    /// What the scripted model writes before its call: its thinking and a text.
    private static let beforeCall = "<think>I need the weather.</think>I look if 1 < 2. "

    /// The opening marker of the call. Only its last token is a part of the call for the parser:
    /// before it, the text can still turn out to be an answer.
    private static let openingMarker = "<tool_call>"

    /// The call, with a character of more than one byte and an escape.
    private static let call =
        #"{"name":"lookup","arguments":{"query":"Zürich 🌧\nBern"}}</tool_call>"#

    /// What reached the host in one pass, in order.
    private enum Event: Equatable {
        case text(String)
        case call
    }

    /// Runs one pass of a scripted model that thinks, writes a text and calls a tool twice.
    ///
    /// - Parameter tools: The tools of the request.
    /// - Returns: What the observer and the executor gave, in order.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func events(tools: [Transcript.ToolDefinition]) async throws -> [Event] {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let modelID = "probe/tool-call-text-\(UUID().uuidString)"
        let model = MLXLanguageModel(
            configuration: ModelConfiguration(
                id: modelID, reasoningConfig: QwenReasoningProtocol.tagged),
            capabilities: [.toolCalling, .reasoning],
            weightsLocation: { _ in weights },
            load: { _, _ in
                makeScriptedContainer(
                    modelID: modelID,
                    rounds: [beforeCall + openingMarker + call + " and " + openingMarker + call],
                    reasoningConfig: QwenReasoningProtocol.tagged)
            })
        let request = makeExecutorRequest(
            transcript: ScriptedSessionModel.transcript(firstEntryID: modelID),
            enabledTools: tools)
        let executor = try makeMLXExecutor(for: model)
        let channel = LanguageModelExecutorGenerationChannel()
        let consumer = Task { for try await _ in channel {} }
        defer { consumer.cancel() }

        let events = Mutex<[Event]>([])
        try await MLXLanguageModel.Executor.$generationObserver.withValue({ event in
            if case .toolCall = event { events.withLock { $0.append(.call) } }
        }) {
            try await MLXLanguageModel.$toolCallTextObserver.withValue({ text in
                events.withLock { $0.append(.text(text)) }
            }) {
                try await executor.respond(to: request, model: model, streamingInto: channel)
            }
        }
        return events.withLock { $0 }
    }

    /// The tool of the scripted model.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static var lookup: Transcript.ToolDefinition {
        Transcript.ToolDefinition(
            name: "lookup", description: "Looks up text.", parameters: String.generationSchema)
    }

    @Test("The host reads each call in pieces, before the framework gets a call")
    func aCallIsReadWhileItIsWritten() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let events = try await Self.events(tools: [Self.lookup])

        #expect(events.suffix(2) == [.call, .call])
        let pieces = events.compactMap { if case .text(let text) = $0 { text } else { nil } }
        #expect(pieces.count == events.count - 2)
        #expect(pieces.count > Self.call.utf8.count / ToolCallTextRelay.tokensPerPiece)
        #expect(pieces.joined() == ">" + Self.call + ">" + Self.call)
    }

    @Test("A pass with no tools gives the host nothing")
    func aPassWithNoToolsGivesNothing() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        #expect(try await Self.events(tools: []).isEmpty)
    }

    @Test("The host reads a required call as the grammar lets the model write it")
    func aRequiredCallIsRead() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let models = try GuidedExecutorModels(weights: weights, capabilities: [.toolCalling])
        let request = makeExecutorRequest(
            transcript: models.transcript(prompt: [3, 14, 15, 9, 2, 6, 5, 35]),
            enabledTools: [Self.lookup],
            generationOptions: GenerationOptions(
                samplingMode: .greedy,
                maximumResponseTokens: GuidedExecutorModels.responseTokenBudget,
                toolCallingMode: .required))

        let written = Mutex("")
        let turns = try await MLXLanguageModel.$toolCallTextObserver.withValue({ text in
            written.withLock { $0 += text }
        }) {
            try await models.respond(to: request)
        }

        let buffers = [turns.plain, turns.speculative].compactMap(\.sink.finalBuffer).joined()
        #expect(!buffers.isEmpty)
        #expect(written.withLock { $0 } == buffers)
    }
}

#endif
