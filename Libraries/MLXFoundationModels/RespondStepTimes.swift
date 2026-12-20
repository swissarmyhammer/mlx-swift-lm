// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMCommon
import Synchronization

/// The step times of one `respond` call of an ``MLXLanguageModel``, which the call reports in the
/// metadata of its response entry, in seconds.
///
/// Every generation pass of the call feeds it:
///
/// - ``MetadataKey/prefillDuration``: the prompt time of each pass, summed. A pass of the
///   generation loop -- text, reasoning, allowed tools, the reasoning phase of think-then-call
///   -- gives the `promptTime` of its `GenerateCompletionInfo`, which runs to its first token. A
///   guided pass -- schema output, the grammar phase of a required tool call -- gives the time
///   from the start of its guided loop to the end of its first decision, which evaluates the
///   logits of its prompt. The tokens a pass feeds to take a checkpoint before its generation
///   are not in it.
/// - ``MetadataKey/grammarSetupDuration``: the grammar setup of each guided pass, summed: the
///   grammar tokenizer, the compile of the grammar (or a fresh matcher over the cached compile),
///   the tokenizer biases and the closing reserves. A call with no guided pass has no such value.
///
/// A key is absent when no pass of the call measured it. A call that is cancelled or throws
/// reports what its passes measured before they stopped.
///
/// These are the keys and the unit of the step times of FoundationModelsLlamaCpp, thus a
/// consumer reads both backends alike.
///
/// A `Mutex` holds the tally: the passes of one call run in sequence, but across actor hops, so
/// each read and write takes the lock.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
final class RespondStepTimes: Sendable {

    /// The keys of the metadata a call reports. Consumers read these exact names.
    enum MetadataKey {
        /// The prompt time of the passes of the call, in seconds: `Double`.
        static let prefillDuration = "prefillDuration"

        /// The grammar setup time of the guided passes of the call, in seconds: `Double`.
        static let grammarSetupDuration = "grammarSetupDuration"
    }

    /// The step times of the call the current task runs, or `nil` outside a call.
    @TaskLocal static var current: RespondStepTimes?

    /// What the passes so far measured.
    private struct Tally {
        /// The prompt time of the passes so far, or nil before the first.
        var prefill: Duration?

        /// The grammar setup time of the guided passes so far, or nil before the first.
        var grammarSetup: Duration?
    }

    private let tally = Mutex(Tally())

    /// Records the prompt time of one pass of the generation loop.
    ///
    /// - Parameter info: The completion report of the pass.
    func record(_ info: GenerateCompletionInfo) {
        recordPrefill(.seconds(info.promptTime))
    }

    /// Records the prompt time of one pass.
    ///
    /// - Parameter duration: The prompt time of the pass.
    func recordPrefill(_ duration: Duration) {
        tally.withLock { $0.prefill = ($0.prefill ?? .zero) + duration }
    }

    /// Records the grammar setup time of one guided pass.
    ///
    /// - Parameter duration: The grammar setup time of the pass.
    func recordGrammarSetup(_ duration: Duration) {
        tally.withLock { $0.grammarSetup = ($0.grammarSetup ?? .zero) + duration }
    }

    /// Records the grammar setup time of one guided pass, from `start` to now.
    ///
    /// - Parameter start: The instant the setup started, on the continuous clock.
    func recordGrammarSetup(since start: ContinuousClock.Instant) {
        recordGrammarSetup(ContinuousClock.now - start)
    }

    /// The metadata the response entry of the call reports: each step time in seconds.
    var metadata: [String: any ConvertibleToGeneratedContent & Sendable] {
        let times = tally.withLock { $0 }
        let durations: [(String, Duration?)] = [
            (MetadataKey.prefillDuration, times.prefill),
            (MetadataKey.grammarSetupDuration, times.grammarSetup),
        ]
        return Dictionary(
            uniqueKeysWithValues: durations.compactMap { key, duration in
                duration.map {
                    (key, $0 / .seconds(1) as any ConvertibleToGeneratedContent & Sendable)
                }
            })
    }
}

#endif  // canImport(FoundationModels, _version: 2)
#endif  // FoundationModelsIntegration
