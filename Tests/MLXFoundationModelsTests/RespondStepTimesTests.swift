// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMCommon
import Testing

@testable import MLXFoundationModels

/// The step times of one call: what each pass of the call measured, and the response metadata
/// that says it.
///
/// These tests feed the step times by hand. `RespondStepTimesMetadataTests` runs the executor.
@Suite
struct RespondStepTimesTests {

    /// The prompt time of the first pass of a call, in seconds.
    private static let firstPromptSeconds = 0.25

    /// The prompt time of the second pass of a call, in seconds.
    private static let secondPromptSeconds = 0.5

    /// The grammar setup time of one guided pass.
    private static let grammarSetup: Duration = .milliseconds(125)

    /// The completion report of one pass whose prompt took `promptSeconds`.
    private func completion(promptSeconds: Double) -> GenerateCompletionInfo {
        GenerateCompletionInfo(
            promptTokenCount: 1, generationTokenCount: 1, promptTime: promptSeconds,
            generationTime: 0)
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test("the prefill time sums the prompt time of every pass")
    func thePrefillTimeSumsThePromptTimeOfEveryPass() {
        let stepTimes = RespondStepTimes()

        stepTimes.record(completion(promptSeconds: Self.firstPromptSeconds))
        stepTimes.record(completion(promptSeconds: Self.secondPromptSeconds))

        #expect(
            stepTimes.metadata[RespondStepTimes.MetadataKey.prefillDuration] as? Double
                == Self.firstPromptSeconds + Self.secondPromptSeconds)
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test("the grammar setup time sums the setup of every guided pass")
    func theGrammarSetupTimeSumsEveryGuidedPass() {
        let stepTimes = RespondStepTimes()

        stepTimes.recordGrammarSetup(Self.grammarSetup)
        stepTimes.recordGrammarSetup(Self.grammarSetup)

        #expect(
            stepTimes.metadata[RespondStepTimes.MetadataKey.grammarSetupDuration] as? Double
                == (Self.grammarSetup * 2) / .seconds(1))
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test("a call with no grammar reports no grammar setup time")
    func aCallWithNoGrammarReportsNoGrammarSetupTime() {
        let stepTimes = RespondStepTimes()

        stepTimes.record(completion(promptSeconds: Self.firstPromptSeconds))

        #expect(stepTimes.metadata[RespondStepTimes.MetadataKey.grammarSetupDuration] == nil)
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test("a call that measured nothing reports nothing")
    func aCallThatMeasuredNothingReportsNothing() {
        #expect(RespondStepTimes().metadata.isEmpty)
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test("a grammar setup records the time since its start")
    func aGrammarSetupRecordsTheTimeSinceItsStart() throws {
        let stepTimes = RespondStepTimes()

        stepTimes.recordGrammarSetup(since: ContinuousClock.now - Self.grammarSetup)

        let seconds = try #require(
            stepTimes.metadata[RespondStepTimes.MetadataKey.grammarSetupDuration] as? Double)
        #expect(seconds >= Self.grammarSetup / .seconds(1))
    }
}

#endif  // FoundationModelsIntegration
