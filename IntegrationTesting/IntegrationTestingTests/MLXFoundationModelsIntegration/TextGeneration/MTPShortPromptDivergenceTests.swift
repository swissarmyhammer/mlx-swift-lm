// Copyright © 2026 Apple Inc.
//
// Greedy MTP against plain greedy decode on the one short prompt where the FoundationModels router
// once saw them part (148f227e): MTP reasoned about 30 tokens longer, and at a 512-token cap it
// ended inside its reasoning. This suite decodes that prompt on Qwen4-35B-A3B-oQ4e-mtp with its
// MTP head and without it, finds the first token where the two part, and holds that token to
// `MTPChatTokenMatch`. Run it in Release:
// `xcodebuild test -project IntegrationTesting/IntegrationTesting.xcodeproj -scheme IntegrationTesting -destination 'platform=macOS,arch=arm64' -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES -only-testing:IntegrationTestingTests/MTPShortPromptDivergenceTests`
//
// Every measurement line goes to the unified log under the `MTP SHORT PROMPT:` prefix:
// `log show --info --start <time> --predicate 'subsystem == "com.apple.FoundationModels-MLX" AND category == "MTPShortPrompt"'`

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import BenchmarkHelpers
import Foundation
import FoundationModels
import MLX
import MLXLMCommon
import Testing

@testable import MLXFoundationModels

/// The time limit of each test, in minutes: one model load, two decodes of 512 tokens, and one
/// token-by-token replay of the shared prefix.
private let shortPromptTimeLimitMinutes = 30

/// The first token where greedy MTP parts from plain greedy decode on the router's prompt is one
/// that rounding parts: both decodes wrote one of the best tokens of plain decode's row there
/// (``MTPChatTokenMatch``).
@Suite(.serialized, .timeLimit(.minutes(shortPromptTimeLimitMinutes)))
struct MTPShortPromptDivergenceTests {

    /// The prompt the router sent, with no instructions.
    private static let prompt =
        "Write the numbers from 1 to 80 in words, separated by commas. Output only the list."

    /// The token cap the router decoded under.
    private static let tokenBudget = 512

    /// The log every measurement line of this suite goes to, each under the `MTP SHORT PROMPT:`
    /// prefix.
    private static let measurementLog = MTPMeasurementLog(
        prefix: "MTP SHORT PROMPT:", category: "MTPShortPrompt", level: .info)

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(.enabled(if: Qwen4MTPModel.isLocal))
    func mtpWritesTheTokensOfPlainDecodeUpToRounding() async throws {
        await releaseAllGPUMemory()
        let plainRunner = try SessionRunner(
            model: try Qwen4MTPModel.make(speculates: false, reasons: true),
            label: "plain")
        let mtpRunner = try SessionRunner(
            model: try Qwen4MTPModel.make(speculates: true, reasons: true),
            label: "MTP")
        let container = try await plainRunner.model.loadContainer()
        try await plainRunner.warmUp()
        try await mtpRunner.warmUp()

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("MTPShortPromptDivergenceTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ExecutorPromptCacheStore(directory: directory)
        // No entry spills, thus the ledger of each decode stays readable.
        await store.configure(memoryBudgetBytes: Int.max)
        let (plain, mtp) = try await ExecutorPromptCacheStore.$current.withValue(store) {
            let plain = try await plainRunner.run(
                [SWEBenchTranscript.prompt(Self.prompt)], tokenBudget: Self.tokenBudget,
                declaresTool: false)
            let mtp = try await mtpRunner.run(
                [SWEBenchTranscript.prompt(Self.prompt)], tokenBudget: Self.tokenBudget,
                declaresTool: false)
            return (plain, mtp)
        }
        for (name, pass) in [("plain", plain), ("MTP", mtp)] {
            Self.measurementLog.write(
                """
                \(name): generated \(pass.completion.generationTokenCount) tokens \
                (stop \(pass.completion.stopReason)), reasoning \(pass.events.reasoning.count) \
                characters, response \(pass.events.text.count) characters, accepted \
                \(pass.completion.acceptedDraftTokens ?? 0) of \
                \(pass.completion.proposedDraftTokens ?? 0) drafts
                """)
        }
        #expect((mtp.completion.proposedDraftTokens ?? 0) > 0, "MTP drafted nothing")
        #expect(mtp.completion.passthroughReason == nil)

        let divergence = try await MTPReplayedDivergence.find(
            container, render: plain.renderTokens, mtp: mtp.generatedTokens,
            plain: plain.generatedTokens)
        Self.measurementLog.write(divergence?.summary ?? "MTP wrote the tokens of plain decode")
        #expect(mtp.renderTokens == plain.renderTokens)
        #expect(divergence?.match.holds ?? true, "\(divergence?.summary ?? "")")
        await releaseAllGPUMemory()
    }
}

#endif
