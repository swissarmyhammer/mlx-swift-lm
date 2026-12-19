// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import MLX
import MLXLMCommon
import Testing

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

#endif
