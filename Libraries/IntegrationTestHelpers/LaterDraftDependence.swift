// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// Where a speculative verify of `model` depends on a draft it must not read.
///
/// The drafts after a token are not part of the text that token ends. A mask, an n-gram table, a
/// block indexer or an expert router that let a row read them, or a rollback that left something
/// of them in the cache, would make MTP decode a text of its own. So each verify runs again with
/// other drafts after the kept tokens, and the rows of the kept tokens and the caches after the
/// rollback must be the same bit for bit: the verifies have one shape, thus rounding cannot part
/// them.
///
/// - Parameters:
///   - model: A target that verifies in place.
///   - prompt: The tokens the cache holds before the verify.
///   - tokens: The tokens of the verify: the bonus token and its drafts.
///   - shifts: The amounts that turn each later draft into another token.
///   - vocabularySize: The tokens of the vocabulary.
///   - taps: The layers whose features the verify also returns for a draft, or `nil` for none.
/// - Returns: One line for each dependence, and for each verify that did not read its own drafts;
///   none for a correct verify.
/// - Throws: The error of the cache.
public func laterDraftDependences(
    of model: any LanguageModel, after prompt: [Int], verifying tokens: [Int], shifts: [Int],
    vocabularySize: Int, taps: [Int]? = nil
) throws -> [String] {
    let prefilled = try model.newCache(parameters: nil)
    eval(model(batch(prompt), cache: prefilled)[0, -1])
    eval(prefilled.flatMap(\.state))

    func verify(keeping kept: Int, shift: Int) -> (logits: MLXArray, state: [MLXArray]) {
        let cache = prefilled.map { $0.copy() }
        let drafts = tokens[kept...].map { ($0 + shift) % vocabularySize }
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpVerifyKeepsSnapshotsKey] = true
        state[mtpTargetLayerIdsKey] = taps
        let logits = model(
            LMInput.Text(tokens: batch(tokens[..<kept] + drafts)), cache: cache, state: state
        ).logits[0]
        eval(logits)
        let rejected = drafts.count
        precondition(
            rewindSpeculativePromptCache(cache, numTokens: rejected) == rejected,
            "the target rewinds every draft of the verify")
        let kept = cache.flatMap(\.state)
        eval(kept)
        return (logits, kept)
    }
    func same(_ first: MLXArray, _ second: MLXArray) -> Bool {
        arrayEqual(first, second).item(Bool.self)
    }

    return (1 ..< tokens.count).flatMap { kept in
        let expected = verify(keeping: kept, shift: 0)
        return shifts.flatMap { shift in
            let other = verify(keeping: kept, shift: shift)
            let place =
                "\(prompt.count) prompt tokens, \(kept) of \(tokens.count) kept, drafts + \(shift): "
            let rows = (0 ..< kept).filter { !same(expected.logits[$0], other.logits[$0]) }
            let states = zip(expected.state, other.state).enumerated().filter {
                !same($1.0, $1.1)
            }.map(\.offset)
            return [
                rows.isEmpty ? nil : "rows \(rows) read a later draft",
                states.isEmpty ? nil : "cache arrays \(states) hold a rejected draft",
                same(expected.logits[kept], other.logits[kept])
                    ? "row \(kept) does not read its own token" : nil,
            ].compactMap { $0.map { place + $0 } }
        }
    }
}

/// `tokens` as a batch of one.
private func batch(_ tokens: some Sequence<Int>) -> MLXArray {
    MLXArray(tokens.map(Int32.init))[.newAxis]
}
