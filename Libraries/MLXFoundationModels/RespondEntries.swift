// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import Synchronization

/// The transcript entries of one `respond` call of an ``MLXLanguageModel``: their identifiers, the
/// metadata they have, and whether the app has any of their content.
///
/// The SDK replaces the metadata of an entry with each metadata event: it keeps no key of an
/// earlier event. Each metadata event of a call thus carries every key the call sent to that entry
/// before it, and a later value of a key replaces the earlier one. The model identifier and the
/// request identifier the call sends first, the `incompleteOutput` mark, the MTP outcome
/// (``SpeculativeDecodingOutcome``) and the step times (``RespondStepTimes``) then all stay on the
/// response entry.
///
/// A second try of the call writes into the same entries, so the app sees one reply.
///
/// A `Mutex` holds what was sent: the passes of one call run in sequence, but across actor hops,
/// so each read and write takes the lock.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
final class RespondEntries: Sendable {

    /// The values of the metadata of one entry, by key.
    typealias Metadata = [String: any ConvertibleToGeneratedContent & Sendable]

    /// The entries of the call the current task runs, or `nil` outside a call.
    @TaskLocal static var current: RespondEntries?

    // Response and tool-calls entries each need a fresh UUID — they live in separate transcript
    // entries. The identifier the framework gave the request goes into the response metadata for
    // tracing, and is not an entry identifier.
    let responseID = MLXLanguageModel.Executor.ResponseEntryID()
    let toolCallsID = MLXLanguageModel.Executor.ToolCallsEntryID()
    let reasoningID = MLXLanguageModel.Executor.ReasoningEntryID()

    /// What the call sent so far.
    private struct Sent {
        var metadata: [String?: Metadata] = [:]
        var hasContent = false
    }

    private let sent = Mutex(Sent())

    /// Whether the call sent text, a tool call or a usage. The app can show it already, so the
    /// reply cannot start again.
    var haveContent: Bool { sent.withLock { $0.hasContent } }

    /// Records that the call sends content.
    func addContent() {
        sent.withLock { $0.hasContent = true }
    }

    /// Adds `values` to the metadata the call sent to the entry `entryID`, and gives the whole.
    ///
    /// - Parameters:
    ///   - values: The values of a new metadata event.
    ///   - entryID: The entry of the event.
    /// - Returns: Every value the call sent to the entry, `values` included.
    func merging(_ values: Metadata, entryID: String?) -> Metadata {
        sent.withLock { sent in
            let merged = (sent.metadata[entryID] ?? [:]).merging(values) { _, later in later }
            sent.metadata[entryID] = merged
            return merged
        }
    }
}

#endif  // canImport(FoundationModels, _version: 2)
#endif  // FoundationModelsIntegration
