// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMCommon
import Synchronization

/// What one `respond` call of an ``MLXLanguageModel`` streamed into the transcript of its
/// session: the text of its response, its reasoning and its tool calls.
///
/// The prompt cache of the session keeps it as the ``CommittedTurn`` of the call, thus the next
/// call can tell whether the host changed that turn.
///
/// A `Mutex` holds the stream: the passes of one call run in sequence, but across actor hops, so
/// each read and write takes the lock.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
final class RespondedTurn: Sendable {

    /// The turn of the call the current task runs, or `nil` outside a call.
    @TaskLocal static var current: RespondedTurn?

    /// One tool call, as the call streamed it.
    private struct Call {
        let id: String
        let name: String
        let arguments: String
    }

    /// What the passes so far streamed.
    private struct Stream {
        var response = ""
        var reasoning = ""
        var calls: [Call] = []
    }

    private let stream = Mutex(Stream())

    /// Records a fragment of text.
    ///
    /// - Parameters:
    ///   - text: The fragment.
    ///   - destination: The entry the fragment goes to.
    func append(
        _ text: String, to destination: MLXLanguageModel.Executor.GenerationEvent.Destination
    ) {
        stream.withLock {
            switch destination {
            case .response: $0.response += text
            case .reasoning: $0.reasoning += text
            }
        }
    }

    /// Records a tool call.
    ///
    /// - Parameters:
    ///   - id: The identifier of the call.
    ///   - name: The name of the tool.
    ///   - arguments: The arguments, as JSON text.
    func appendCall(id: String, name: String, arguments: String) {
        stream.withLock {
            $0.calls.append(Call(id: id, name: name, arguments: arguments))
        }
    }

    /// The turn the transcript of the session holds after the call.
    ///
    /// The entries go through ``TranscriptConverter``, as the entries of the next request do,
    /// thus an unchanged turn gives the same value on both sides whatever that conversion does
    /// to a number or to a line break.
    ///
    /// - Parameter isTyped: Whether the call answers with the JSON of a schema, which the
    ///   framework stores as structured content and not as text.
    /// - Returns: The turn, or nil when the call streamed nothing.
    /// - Throws: The error of a typed answer or of tool-call arguments that are no JSON.
    func committedTurn(isTyped: Bool) throws -> CommittedTurn? {
        let stream = stream.withLock { $0 }
        var entries: [Transcript.Entry] = []
        if !stream.response.isEmpty {
            let answer: Transcript.Segment =
                isTyped
                ? .structure(
                    Transcript.StructuredSegment(
                        schemaName: "", content: try GeneratedContent(json: stream.response)))
                : .of(stream.response)
            entries.append(.response(Transcript.Response(assetIDs: [], segments: [answer])))
        }
        if !stream.reasoning.isEmpty {
            entries.append(
                .reasoning(Transcript.Reasoning(segments: [.of(stream.reasoning)])))
        }
        if !stream.calls.isEmpty {
            entries.append(
                .toolCalls(
                    Transcript.ToolCalls(
                        try stream.calls.map {
                            Transcript.ToolCall(
                                id: $0.id, toolName: $0.name,
                                arguments: try GeneratedContent(json: $0.arguments))
                        })))
        } else if stream.response.isEmpty, !stream.reasoning.isEmpty {
            // The framework opens the response entry with the turn, thus a turn that stopped
            // inside its reasoning leaves an empty one.
            entries.insert(
                .response(Transcript.Response(assetIDs: [], segments: [])), at: 0)
        }
        return try TranscriptConverter.turns(of: entries).first ?? nil
    }
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
extension Transcript.Segment {

    /// A text segment of `text`.
    fileprivate static func of(_ text: String) -> Transcript.Segment {
        .text(Transcript.TextSegment(content: text))
    }
}

#endif  // canImport(FoundationModels)
#endif  // FoundationModelsIntegration
