// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import Synchronization

/// The metadata one `respond` call of an ``MLXLanguageModel`` has sent, for each entry.
///
/// The SDK replaces the metadata of an entry with each metadata event: it keeps no key of an
/// earlier event. Each metadata event of a call thus carries every key the call sent to that entry
/// before it, and a later value of a key replaces the earlier one. The model identifier and the
/// request identifier the call sends first, the `incompleteOutput` mark, the MTP outcome
/// (``SpeculativeDecodingOutcome``) and the step times (``RespondStepTimes``) then all stay on the
/// response entry.
///
/// A `Mutex` holds the metadata: the passes of one call run in sequence, but across actor hops,
/// so each read and write takes the lock.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
final class RespondMetadata: Sendable {

    /// The values of the metadata of one entry, by key.
    typealias Values = [String: any ConvertibleToGeneratedContent & Sendable]

    /// The metadata of the call the current task runs, or `nil` outside a call.
    @TaskLocal static var current: RespondMetadata?

    /// The metadata the call sent so far, by entry identifier.
    private let sent = Mutex<[String?: Values]>([:])

    /// Adds `values` to the metadata the call sent to the entry `entryID`, and gives the whole.
    ///
    /// - Parameters:
    ///   - values: The values of a new metadata event.
    ///   - entryID: The entry of the event.
    /// - Returns: Every value the call sent to the entry, `values` included.
    func merging(_ values: Values, entryID: String?) -> Values {
        sent.withLock { sent in
            let merged = (sent[entryID] ?? [:]).merging(values) { _, later in later }
            sent[entryID] = merged
            return merged
        }
    }
}

#endif  // canImport(FoundationModels, _version: 2)
#endif  // FoundationModelsIntegration
