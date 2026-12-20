// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import IntegrationTestHelpers
import MLX
import MLXLMCommon
import Testing
import os

@testable import MLXFoundationModels

/// The rows of a replay of plain decode at the first token where MTP parts from it: the
/// one-token row plain decode reads there, and the row a verify pass reads there.
///
/// Neither decode reports its logits through the executor, thus the logits at the divergence
/// come from a replay of plain decode over the shared prefix: the render in one forward pass,
/// then one token at a time, as plain decode feeds it. From that cache, a one-token forward of
/// the last shared token gives plain decode's row, and a two-token forward of the last shared
/// token and MTP's token gives the row a verify pass reads for that position: row 0 of a
/// two-row forward, which the batched kernels round apart from a one-row forward.
struct MTPDivergenceRows {

    /// The two best tokens of plain decode's one-token row.
    let plain: [GenerateTokenLogProbability]

    /// The two best tokens of the verify pass's row: row 0 of a two-token forward.
    let verify: [GenerateTokenLogProbability]

    /// The gap of the two best logits of `candidates`.
    static func gap(_ candidates: [GenerateTokenLogProbability]) -> Float {
        candidates[0].logProbability - candidates[1].logProbability
    }

    /// Replays plain decode over `ledger` up to `step` and reads plain decode's row and the
    /// verify row there.
    ///
    /// - Parameters:
    ///   - container: The loaded target.
    ///   - ledger: The tokens of plain decode: its render, then what it decoded.
    ///   - renderCount: The tokens of the render.
    ///   - step: The first position where MTP parts from plain decode.
    ///   - mtpToken: The token MTP wrote at `step`.
    /// - Returns: The two rows.
    /// - Throws: When the render holds one token or none.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    static func replay(
        _ container: ModelContainer, ledger: [Int], renderCount: Int, step: Int, mtpToken: Int
    ) async throws -> MTPDivergenceRows {
        try await container.perform { modelContext in
            let model = modelContext.model
            let cache = try model.newCache(parameters: nil)
            let forward = { (tokens: [Int], cache: [KVCache], state: LMOutput.State?) in
                model(
                    LMInput.Text(tokens: MLXArray(tokens.map(Int32.init))[.newAxis, 0...]),
                    cache: cache, state: state)
            }
            // Plain decode prefills the render but its last token, then feeds one token at a
            // time from there; the last shared token is fed apart, from a copy of the cache.
            let lastShared = step - 1
            let prefillEnd = min(renderCount - 1, lastShared)
            try #require(prefillEnd > 0, "the render must hold more than one token")
            let prefilled = forward(Array(ledger[0 ..< prefillEnd]), cache, nil)
            eval(cache.flatMap(\.state))
            let state = ledger[prefillEnd ..< lastShared].reduce(prefilled.state) { state, token in
                let output = forward([token], cache, state)
                eval(cache.flatMap(\.state))
                return output.state
            }
            let plainRow = forward([ledger[lastShared]], cache.map { $0.copy() }, state)
            let verifyRow = forward(
                [ledger[lastShared], mtpToken], cache.map { $0.copy() }, state)
            return MTPDivergenceRows(
                plain: Qwen38FourBitMTPModel.topCandidates(of: plainRow.logits[0, -1]),
                verify: Qwen38FourBitMTPModel.topCandidates(of: verifyRow.logits[0, 0]))
        }
    }
}

/// The first token where an MTP decode parts from plain decode: its position, the token each
/// decode wrote there, and the rows of a replay of plain decode at that position.
struct MTPReplayedDivergence {

    /// The first position of the ledgers where the two decodes part.
    let step: Int

    /// The tokens of the render, which both decodes share.
    let renderCount: Int

    /// The token plain decode wrote at `step`.
    let plainToken: Int

    /// The token MTP wrote at `step`.
    let mtpToken: Int

    /// The rows of the replay of plain decode at `step`.
    let rows: MTPDivergenceRows

    /// The index of `step` among the generated tokens.
    var generatedIndex: Int { step - renderCount }

    /// The position, the two tokens and the two rows of the replay, as one measurement line.
    var summary: String {
        """
        first divergence at generated token \(generatedIndex) (ledger \(step)): plain wrote \
        \(plainToken), MTP wrote \(mtpToken); plain row top-2 \(rows.plain), gap \
        \(MTPDivergenceRows.gap(rows.plain)); verify row top-2 \(rows.verify), gap \
        \(MTPDivergenceRows.gap(rows.verify))
        """
    }

    /// Finds where `mtpLedger` first parts from `plainLedger` and replays plain decode there.
    ///
    /// Expects the renders to match, and requires both decodes to write a token at the
    /// divergence.
    ///
    /// - Parameters:
    ///   - container: The loaded target.
    ///   - plainLedger: The tokens of plain decode: its render, then what it decoded.
    ///   - mtpLedger: The tokens of the MTP decode: its render, then what it decoded.
    ///   - renderCount: The tokens of plain decode's render.
    ///   - label: Names the decodes in each failure message.
    /// - Returns: The divergence, with the rows of the replay.
    /// - Throws: When a decode wrote no token at the divergence, or the replay fails.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    static func make(
        _ container: ModelContainer, plainLedger: [Int], mtpLedger: [Int], renderCount: Int,
        label: String
    ) async throws -> MTPReplayedDivergence {
        let step = commonPrefixLength(plainLedger, mtpLedger)
        #expect(step >= renderCount, "\(label): the renders part at token \(step)")
        let plainToken = try #require(
            plainLedger.indices.contains(step) ? plainLedger[step] : nil,
            "\(label): plain decode ended at the divergence, token \(step - renderCount)")
        let mtpToken = try #require(
            mtpLedger.indices.contains(step) ? mtpLedger[step] : nil,
            "\(label): MTP ended at the divergence, token \(step - renderCount)")
        let rows = try await MTPDivergenceRows.replay(
            container, ledger: plainLedger, renderCount: renderCount, step: step,
            mtpToken: mtpToken)
        return MTPReplayedDivergence(
            step: step, renderCount: renderCount, plainToken: plainToken, mtpToken: mtpToken,
            rows: rows)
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
