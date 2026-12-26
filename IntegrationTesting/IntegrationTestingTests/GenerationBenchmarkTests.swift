// Copyright © 2026 Apple Inc.
//
// Throughput and system prompt cache benchmarks on recently tuned checkpoints,
// measured with `BenchmarkHelpers`. The suite downloads nothing.
//
// Build for Release, or the numbers measure the debug build:
// `xcodebuild test -project IntegrationTesting/IntegrationTesting.xcodeproj -scheme IntegrationTesting -destination 'platform=macOS' -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES -only-testing:IntegrationTestingTests/GenerationBenchmarkTests`

import BenchmarkHelpers
import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing
import Tokenizers

/// Why a benchmark checkpoint could not load.
private enum BenchmarkCheckpointError: Error, CustomStringConvertible {
    /// The Hugging Face cache holds no copy of the checkpoint, and the suite downloads nothing.
    case notLocal(String)

    var description: String {
        switch self {
        case .notLocal(let id):
            return "no local copy of \(id); download it before running the benchmark"
        }
    }
}

/// A checkpoint under benchmark, loaded at most once per test process, on the
/// first ``container()`` call.
///
/// A test that needs a checkpoint gates itself with `.enabled(if: checkpoint.isLocal)`, so
/// Swift Testing reports it skipped when the checkpoint is missing, never passed.
private actor BenchmarkCheckpoint {
    /// The configuration of the checkpoint, with its revision when it pins one.
    private nonisolated let configuration: ModelConfiguration
    /// The factory that loads the checkpoint.
    private let factory: any ModelFactory
    /// The load the first ``container()`` call started.
    private var loading: Task<ModelContainer, Error>?

    /// Names the checkpoint of `configuration`, loaded by `factory`. Loads nothing.
    init(_ configuration: ModelConfiguration, factory: any ModelFactory) {
        self.configuration = configuration
        self.factory = factory
    }

    /// The Hugging Face id of the checkpoint.
    nonisolated var id: String { configuration.name }

    /// Whether the Hugging Face cache holds a copy of the checkpoint.
    nonisolated var isLocal: Bool { configuration.isLocal }

    /// The loaded checkpoint: the first call starts the load, and every call
    /// shares it.
    ///
    /// - Throws: ``BenchmarkCheckpointError/notLocal(_:)`` when the checkpoint is not
    ///   local, or the error of the load.
    func container() async throws -> ModelContainer {
        guard isLocal else { throw BenchmarkCheckpointError.notLocal(id) }
        if let loading {
            return try await loading.value
        }
        let factory = factory
        let configuration = configuration
        let load = Task {
            try await factory.loadContainer(
                from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
                configuration: configuration)
        }
        loading = load
        return try await load.value
    }
}

private let qwen4 = BenchmarkCheckpoint(qwen4MoEFourBit, factory: LLMModelFactory.shared)

/// The target of the MTP chat benchmark, whose own checkpoint holds its MTP head.
private let qwen4WithMTP = BenchmarkCheckpoint(
    qwen4MoEAffine8MTP, factory: LLMModelFactory.shared)

private let museGlimmer = BenchmarkCheckpoint(
    ModelConfiguration(id: "mlx-community/Muse-Glimmer-30B-4bit"),
    factory: VLMModelFactory.shared)

/// One expectation that the MTP chat benchmark holds each turn to.
private enum MTPChatCheck: String, CaseIterable {
    /// A follow-up turn of the MTP session reuses part of its prompt cache.
    case mtpReusesCache
    /// A follow-up turn of the plain session reuses part of its prompt cache.
    case plainReusesCache
    /// A follow-up turn of the MTP session feeds the drafter only the prompt past the cached prefix.
    case drafterPrefillsOnlyTheSuffix
    /// The MTP session writes the tokens of the plain session, or parts from
    /// them only at a near-tie of plain's two best tokens
    /// (``MTPChatTokenMatch/nearTieLogitTolerance``). A turn whose prompt
    /// differs from the plain turn's, because an earlier turn parted at such a
    /// near-tie, has no plain tokens to match and holds.
    case matchesPlainTokens
    /// A follow-up turn of the MTP session decodes faster than the plain session.
    case decodesFasterThanPlain

    /// Whether the first turn of a chat is held to the check: it has no cache to reuse.
    var appliesToFirstTurn: Bool { self == .matchesPlainTokens }

    /// Whether the turn pair meets the check.
    func holds(mtp: MTPChatTurn, plain: MTPChatTurn) -> Bool {
        switch self {
        case .mtpReusesCache:
            return mtp.cachedPromptTokenCount > 0
        case .plainReusesCache:
            return plain.cachedPromptTokenCount > 0
        case .drafterPrefillsOnlyTheSuffix:
            return mtp.cachedPromptTokenCount > 0
                && mtp.drafterPrefillTokenCount == mtp.promptTokenCount
        case .matchesPlainTokens:
            let samePrompt =
                mtp.cachedPromptTokenCount + mtp.promptTokenCount
                == plain.cachedPromptTokenCount + plain.promptTokenCount
            return !samePrompt || MTPChatTokenMatch(mtp: mtp.tokens, plain: plain.tokens).holds
        case .decodesFasterThanPlain:
            return mtp.decodeTokensPerSecond > plain.decodeTokensPerSecond
        }
    }
}

/// A check that one turn of one chat fails today.
private struct MTPChatGap: Hashable {
    let scenario: String
    let turn: Int
    let check: MTPChatCheck
}

/// The checks the current code fails, each with the task that closes the gap.
/// A fix makes its known issue unrecorded, which fails the benchmark until the
/// row is removed.
private let mtpChatKnownGaps: [MTPChatGap: String] = [:]

@Suite(.serialized, .timeLimit(.minutes(60)))
struct GenerationBenchmarkTests {

    /// Muse Glimmer reasons before it answers and has no switch to turn that off. A
    /// turn with no answer text is not recorded, so give it room to answer.
    private static let museGlimmerMaxTokens = 512
    private static let museGlimmerContext: [String: any Sendable] = ["reasoning_strength": "low"]

    /// The rows past the sliding window that
    /// ``museGlimmerSystemPromptCacheWithRewindReserve()`` keeps, so a fork can rewind them.
    private static let museGlimmerRewindReserve = 512

    /// Measures generation of `checkpoint`, writes its throughput, and expects each
    /// run to prefill and generate tokens at a positive, finite rate.
    private func generation(_ checkpoint: BenchmarkCheckpoint) async throws {
        let container = try await checkpoint.container()
        let stats = try await Benchmark.llmGeneration(container: container)
        stats.logSummary(label: checkpoint.id)
        #expect(stats.promptTokenCount > 0, "\(checkpoint.id) prefilled no prompt tokens")
        #expect(stats.generationTokenCount > 0, "\(checkpoint.id) generated no tokens")
        let rates = [
            ("prefill", stats.prefillTokensPerSecond), ("decode", stats.decodeTokensPerSecond),
        ]
        for (phase, tokensPerSecond) in rates {
            #expect(
                tokensPerSecond.isFinite && tokensPerSecond > 0,
                "\(checkpoint.id) \(phase) \(tokensPerSecond) tok/s")
        }
    }

    /// Measures the reuse of a cached system prompt by `checkpoint`, and expects
    /// every fork and follow-up turn to reuse part of the cache.
    private func systemPromptCache(
        _ checkpoint: BenchmarkCheckpoint, maxTokens: Int = 16,
        kvCache: KVCacheConfiguration? = nil,
        additionalContext: [String: any Sendable]? = nil
    ) async throws {
        let container = try await checkpoint.container()
        let stats = try await Benchmark.systemPromptCache(
            container: container, maxTokens: maxTokens, kvCache: kvCache,
            additionalContext: additionalContext)
        stats.logSummary(label: checkpoint.id)
        #expect(stats.followUp.allSatisfy { $0.cachedPromptTokenCount > 0 })
        #expect(stats.fork.allSatisfy { $0.cachedPromptTokenCount > 0 })
    }

    @Test(.enabled(if: qwen4.isLocal))
    func qwen4Generation() async throws {
        try await generation(qwen4)
    }

    @Test(.enabled(if: qwen4.isLocal))
    func qwen4SystemPromptCache() async throws {
        try await systemPromptCache(qwen4)
    }

    @Test(.enabled(if: museGlimmer.isLocal))
    func museGlimmerGeneration() async throws {
        try await generation(museGlimmer)
    }

    @Test(.enabled(if: museGlimmer.isLocal))
    func museGlimmerSystemPromptCache() async throws {
        try await systemPromptCache(
            museGlimmer, maxTokens: Self.museGlimmerMaxTokens,
            additionalContext: Self.museGlimmerContext)
    }

    /// The sliding layers keep ``museGlimmerRewindReserve`` rows past the window, so a fork
    /// can rewind them.
    @Test(.enabled(if: museGlimmer.isLocal))
    func museGlimmerSystemPromptCacheWithRewindReserve() async throws {
        try await systemPromptCache(
            museGlimmer, maxTokens: Self.museGlimmerMaxTokens,
            kvCache: KVCacheConfiguration(
                rewind: try .init(maxTokens: Self.museGlimmerRewindReserve)),
            additionalContext: Self.museGlimmerContext)
    }

    /// The temperature of ``qwen4MTPSampledGeneration()``.
    private static let mtpSampledTemperature: Float = 0.7

    /// The top-p of ``qwen4MTPSampledGeneration()``.
    private static let mtpSampledTopP: Float = 0.95

    /// The seed of ``qwen4MTPSampledGeneration()``, so each run samples the same tokens.
    private static let mtpSampledSeed: UInt64 = 38

    /// The prompt whose throughput the sampled MTP benchmark holds above plain decoding.
    private static let mtpSampledCheckedPrompt = "math"

    /// Plain against MTP decoding of Qwen4-35B-A3B-affine8-mtp with its MTP head, at each block
    /// size and confidence floor of ``MTPBlockSetting/sweep``.
    ///
    /// The shipped default (``MTPBlockSetting/shipped``) writes the plain tokens up to a
    /// near-tie of plain's two best tokens, and is the fastest setting over the math, code and
    /// prose prompts combined among the settings that decode no prompt slower than one draft for
    /// each round (``MTPBlockSetting/singleDraft``). Each comparison allows
    /// ``MTPBlockSweep/noiseAllowance``: the noise the sweep measured, and at least the noise of
    /// repeated quiet-load sweeps (``MTPBlockSweep/quietLoadNoiseFloor``).
    @Test(.enabled(if: qwen4MoEAffine8MTP.isLocal))
    func qwen4MTPGeneration() async throws {
        let (context, drafter) = try await loadQwen4MoEAffine8MTP()
        let sweep = try await Benchmark.mtpBlockSweep(context: context, drafter: drafter)
        let shipped = try #require(sweep.row(for: .shipped))
        let fastest = try #require(sweep.fastestNoSlowerThanSingleDraft)

        #expect(sweep.rows.allSatisfy { $0.results.allSatisfy { $0.acceptanceRate > 0 } })
        #expect(sweep.isNoSlowerThanSingleDraft(shipped), "shipped \(shipped.setting)")
        #expect(
            shipped.meanMTPTokensPerSecond
                >= fastest.meanMTPTokensPerSecond * (1 - sweep.noiseAllowance),
            """
            shipped \(shipped.setting) \(shipped.meanMTPTokensPerSecond) tok/s, fastest \
            \(fastest.setting) \(fastest.meanMTPTokensPerSecond) tok/s
            """)
        for result in shipped.results {
            #expect(
                result.tokenMatch?.holds == true,
                "\(result.prompt): \(result.tokenMatch?.summary ?? "no plain candidates")")
        }
    }

    /// Plain against MTP decoding of Qwen4-35B-A3B-affine8-mtp at temperature 0.7 and top-p 0.95, in
    /// each ``MTPSampledVerification`` mode, the default mode first.
    ///
    /// The default mode decodes the math prompt faster than plain decoding.
    @Test(.enabled(if: qwen4MoEAffine8MTP.isLocal))
    func qwen4MTPSampledGeneration() async throws {
        let (context, drafter) = try await loadQwen4MoEAffine8MTP()
        let defaultVerification = GenerateParameters().mtpSampledVerification
        let modes =
            [defaultVerification]
            + MTPSampledVerification.allCases.filter { $0 != defaultVerification }
        for verification in modes {
            var sampling = GenerateParameters(
                temperature: Self.mtpSampledTemperature, topP: Self.mtpSampledTopP,
                seed: Self.mtpSampledSeed)
            sampling.mtpSampledVerification = verification
            let results = try await Benchmark.mtpGeneration(
                context: context, drafter: drafter, sampling: sampling)
            #expect(results.allSatisfy { $0.acceptanceRate > 0 }, "\(verification)")
            let checked = try #require(
                results.first { $0.prompt == Self.mtpSampledCheckedPrompt })
            if verification == defaultVerification {
                #expect(
                    checked.mtpTokensPerSecond > checked.baselineTokensPerSecond,
                    """
                    \(verification) \(checked.prompt): MTP \(checked.mtpTokensPerSecond) tok/s, \
                    plain \(checked.baselineTokensPerSecond) tok/s
                    """)
            }
        }
    }

    /// MTP against plain decoding of Qwen4-35B-A3B-affine8-mtp in multi-turn chat sessions
    /// with a system prompt: follow-ups, follow-ups with thinking on, and an edit.
    ///
    /// Each follow-up turn reuses the prompt cache, feeds the drafter only the new
    /// suffix, writes the tokens of the plain session at temperature 0 up to a
    /// near-tie of plain's two best tokens, and decodes faster than the plain
    /// session. A check the current code fails stands in
    /// ``mtpChatKnownGaps`` with the task that closes it.
    @Test(.enabled(if: qwen4MoEAffine8MTP.isLocal))
    func qwen4MTPSystemPromptCache() async throws {
        let container = try await qwen4WithMTP.container()
        let drafter = MTPDrafterContainer(
            context: try await loadQwen4MoEAffine8MTPDrafter())
        let results = try await Benchmark.mtpSystemPromptCache(
            container: container, drafter: drafter)
        #expect(results.count == MTPChatScenario.defaults.count)
        for result in results {
            expectMTPChat(result)
        }
    }

    /// Holds each turn pair of `result` to each ``MTPChatCheck`` that applies to it.
    private func expectMTPChat(_ result: MTPChatScenarioResult) {
        #expect(result.mtp.count == result.plain.count)
        for (mtp, plain) in zip(result.mtp, result.plain) {
            let checks = MTPChatCheck.allCases.filter { mtp.index > 0 || $0.appliesToFirstTurn }
            for check in checks {
                expect(check, holdsFor: mtp, beside: plain, in: result.scenario.name)
            }
        }
    }

    /// Expects `check` to hold for the turn pair, as a known issue when
    /// ``mtpChatKnownGaps`` names it.
    private func expect(
        _ check: MTPChatCheck, holdsFor mtp: MTPChatTurn, beside plain: MTPChatTurn,
        in scenario: String
    ) {
        let holds = check.holds(mtp: mtp, plain: plain)
        let comment: Comment = """
            [\(scenario)] turn \(mtp.index) \(check.rawValue): \
            MTP cached \(mtp.cachedPromptTokenCount) prefilled \(mtp.promptTokenCount) \
            drafter \(mtp.drafterPrefillTokenCount.map(String.init) ?? "-") \
            speculation \(mtp.speculationDescription) \
            tokens \(MTPChatTokenMatch(mtp: mtp.tokens, plain: plain.tokens).summary) \
            \(String(format: "%.1f", mtp.decodeTokensPerSecond)) tok/s; \
            plain cached \(plain.cachedPromptTokenCount) \
            \(String(format: "%.1f", plain.decodeTokensPerSecond)) tok/s
            """
        let gap = MTPChatGap(scenario: scenario, turn: mtp.index, check: check)
        if let task = mtpChatKnownGaps[gap] {
            withKnownIssue("\(task)") {
                #expect(holds, comment)
            }
        } else {
            #expect(holds, comment)
        }
    }
}
