// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import BenchmarkHelpers
import IntegrationTestHelpers
import MLX
import MLXLMCommon
import Testing
import os

@testable import MLXFoundationModels
@testable import MLXGuidedGeneration

/// Writes given tokens in place of the greedy ones, then leaves the logits as they are.
private struct ForcedTokenProcessor: LogitProcessor {

    /// The tokens still to write, first to last.
    var tokens: ArraySlice<Int>

    func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        guard let token = tokens.first else { return logits }
        return which(MLXArray(0 ..< logits.dim(-1)) .== token, 0, -Float.infinity)
            .reshaped(logits.shape)
    }

    mutating func didSample(token: MLXArray) { tokens = tokens.dropFirst() }
}

/// The first token where an MTP decode parts from plain decode: the token each decode wrote
/// there, and the best tokens of plain decode's own row.
///
/// Neither decode reports its logits through the executor, thus the row comes from a replay:
/// plain decode of the same render, which writes the shared tokens again.
struct MTPReplayedDivergence {

    /// The index of the divergence among the generated tokens.
    let step: Int

    /// The token plain decode wrote at `step`.
    let plainToken: Int

    /// The token MTP wrote at `step`.
    let mtpToken: Int

    /// The best tokens of plain decode's row at `step`, as many as ``MTPChatTokenMatch`` reads.
    let candidates: [GenerateTokenLogProbability]

    /// Whether the two tokens part as rounding parts them.
    var match: MTPChatTokenMatch {
        MTPChatTokenMatch(
            partingAt: step, mtpToken: mtpToken, plainToken: plainToken, candidates: candidates)
    }

    /// The place, the two tokens and plain's row, as one measurement line.
    var summary: String {
        """
        \(match.summary): plain wrote \(plainToken), MTP wrote \(mtpToken); plain's row \
        \(candidates)
        """
    }

    /// Finds where `mtp` first parts from `plain`, and replays plain decode up to there.
    ///
    /// - Parameters:
    ///   - container: The loaded target.
    ///   - render: The prompt tokens of both decodes.
    ///   - mtp: The tokens MTP wrote after it.
    ///   - plain: The tokens plain decode wrote after it.
    /// - Returns: The divergence, or `nil` when the two wrote the same tokens.
    /// - Throws: When a decode wrote no token at the divergence, or the replay fails.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    static func find(
        _ container: ModelContainer, render: [Int], mtp: [Int], plain: [Int]
    ) async throws -> MTPReplayedDivergence? {
        guard mtp != plain else { return nil }
        let step = commonPrefixLength(plain, mtp)
        let plainToken = try #require(
            plain.indices.contains(step) ? plain[step] : nil, "plain decode ended at token \(step)")
        let mtpToken = try #require(
            mtp.indices.contains(step) ? mtp[step] : nil, "MTP ended at token \(step)")
        let candidates = try await container.perform { context in
            var iterator = try TokenIterator(
                input: LMInput(tokens: MLXArray(render.map(Int32.init))), model: context.model,
                parameters: GenerateParameters(
                    maxTokens: step + 1, temperature: 0,
                    logProbabilities: MTPChatTokenMatch.candidateCount),
                components: GenerationComponents(logitProcessorFactory: {
                    ForcedTokenProcessor(tokens: plain[..<step])
                }))
            while iterator.next() != nil {}
            return iterator.lastLogProbabilities?.materialize().topLogProbabilities
        }
        return MTPReplayedDivergence(
            step: step, plainToken: plainToken, mtpToken: mtpToken,
            candidates: try #require(candidates, "the replay reports its candidates"))
    }
}

extension GuidedGenerationDiagnosticSink {

    /// Where the decisions of this turn first part from the decisions of `plain`, in words with
    /// plain's margin there, or `nil` when they write the same tokens.
    func divergence(from plain: GuidedGenerationDiagnosticSink) -> String? {
        guard sampledTokenIDs != plain.sampledTokenIDs else { return nil }
        let index = commonPrefixLength(sampledTokenIDs, plain.sampledTokenIDs)
        let margins = plain.decisionMargins
        return "\(index) margin \(margins.indices.contains(index) ? "\(margins[index])" : "none")"
    }
}

/// The unified log a measurement suite writes its lines to, each line under the suite's prefix.
struct MTPMeasurementLog {

    /// The level a suite writes its measurement lines at, which decides what the unified log keeps.
    enum Level {

        /// Info level: `log show --info` shows the lines, and the log keeps them in memory only.
        case info

        /// Notice level: `log show` shows the lines, and the log persists them.
        case notice
    }

    /// The subsystem of every measurement log.
    private static let subsystem = "com.apple.FoundationModels-MLX"

    /// Prefix that makes each measurement line greppable in the log.
    let prefix: String

    /// The level every measurement line is written at.
    let level: Level

    /// The log the measurement lines go to.
    private let logger: Logger

    /// A log of the measurement subsystem.
    ///
    /// - Parameters:
    ///   - prefix: Prefix that makes each measurement line greppable in the log.
    ///   - category: The category of the log, which `log show` filters on.
    ///   - level: The level every measurement line is written at.
    init(prefix: String, category: String, level: Level) {
        self.prefix = prefix
        self.level = level
        logger = Logger(subsystem: Self.subsystem, category: category)
    }

    /// Writes `measurement` under the prefix, at the log's level.
    ///
    /// - Parameter measurement: The measurement line.
    func write(_ measurement: String) {
        switch level {
        case .info:
            logger.info("\(prefix, privacy: .public) \(measurement, privacy: .public)")
        case .notice:
            logger.notice("\(prefix, privacy: .public) \(measurement, privacy: .public)")
        }
    }
}

#endif
