// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// How an MTP stream with a stateful drafter (Qwen MTP) verifies its drafts when it samples,
/// that is at a temperature above zero.
///
/// Both modes emit tokens with the distribution of plain decode. At temperature zero neither
/// applies: the drafts are argmax tokens, and the verifier keeps the drafts its argmax tokens
/// match.
public enum MTPSampledVerification: Sendable, CaseIterable {

    /// The drafter proposes argmax tokens, which read no random state. The verifier samples
    /// each verify row with the stream's sampler and keeps the drafts its samples match, then
    /// emits its first sample after them.
    ///
    /// A draft is accepted with the probability the target gives the draft token. The
    /// default: one GPU readback verifies a round, and on Qwen3.8-27B-4bit at temperature 0.7
    /// and top-p 0.95 it decoded faster than ``rejectionSampling`` overall.
    case sampleAndMatch

    /// The drafter samples each proposal from its own distribution `q`, with a random state of
    /// its own. The verifier accepts a draft `x` with probability `min(1, p(x) / q(x))`, and on a
    /// rejection samples the correction from the normalized residual `max(p - q, 0)`.
    ///
    /// A draft is accepted with probability `1 - TV(p, q)`.
    case rejectionSampling
}

/// The verify walks of an MTP round. Each keeps the first drafts of the round and emits one
/// token of the target after them, and each emits samples of the target: a verify row
/// conditions on the drafts before it, which are the emitted tokens up to the first draft the
/// walk drops, and the rows past that draft are discarded.
///
/// ``sampled(logits:draftTokens:sampler:)`` and
/// ``rejectionSampled(target:draft:draftTokens:randomState:)`` decide a whole round on the GPU
/// and read it back once. ``walk(draftTokens:draw:)`` reads each row, for a processor that must
/// learn of a token before it can shape the next row.
enum BatchedMTPVerification {

    /// The emitted tokens of a walk, the drafts it accepted, and its final token.
    typealias Result = (tokens: [Int], accepted: Int, finalToken: MLXArray)

    /// Verifies `draftTokens` against the target tokens `sampler` draws from each row of `logits`.
    ///
    /// - Parameters:
    ///   - logits: The processed target logits of the verify rows, shape `[numDraft + 1, vocabulary]`.
    ///   - draftTokens: The drafts, shape `[numDraft]`.
    ///   - sampler: The sampler of the stream.
    /// - Returns: The accepted drafts and the sample after them, the number of accepted drafts,
    ///   and the final token, shape `[1]`.
    static func sampled(
        logits: MLXArray, draftTokens: MLXArray, sampler: any LogitSampler
    ) -> Result {
        matching(targetTokens: sampler.sample(logits: logits), draftTokens: draftTokens)
    }

    /// Verifies drafts that were sampled from a distribution of their own, by speculative
    /// rejection sampling (Leviathan et al.).
    ///
    /// A draft `x` is kept with probability `min(1, p(x) / q(x))`. The final token is a sample of
    /// the normalized residual `max(p - q, 0)` at the first draft that is not kept, or of `p`
    /// after a round that keeps every draft: the row of the bonus has no draft, thus its `q` is
    /// zero everywhere and its residual is `p`.
    ///
    /// - Parameters:
    ///   - p: The distribution the target gives each verify row, `numDraft + 1` rows.
    ///   - q: The distribution each draft was sampled from, `numDraft` rows.
    ///   - draftTokens: The drafts, shape `[numDraft]`.
    ///   - randomState: The random state of the decisions and of the final token.
    /// - Returns: The kept drafts and the final token, the number of kept drafts, and the final
    ///   token, shape `[1]`.
    static func rejectionSampled(
        target p: TokenDistribution, draft q: TokenDistribution, draftTokens: MLXArray,
        randomState: MLXRandom.RandomState
    ) -> Result {
        let numDraft = draftTokens.size
        let drafts = draftTokens.expandedDimensions(axis: -1)
        let ratios =
            p[..<numDraft].logProbabilities(of: drafts) - q.logProbabilities(of: drafts)

        let (accepted, finalToken) = withRandomState(randomState) {
            let keeps = log(MLXRandom.uniform(Float(0) ..< Float(1), [numDraft])) .< ratios[0..., 0]
            // The product turns to zero at the first draft that is not kept, and stays there.
            let accepted = cumprod(keeps.asType(.int32)).sum(keepDims: true)
            let residual = p[accepted].residual(
                subtracting: q.appendingImpossibleRow()[accepted])
            return (accepted, residual.draw().asType(draftTokens.dtype))
        }

        let round = concatenated([draftTokens, finalToken, accepted.asType(draftTokens.dtype)])
            .asArray(Int.self, count: numDraft + 2)
        let acceptedCount = round[numDraft + 1]
        return (
            Array(round[..<acceptedCount]) + [round[numDraft]], acceptedCount, finalToken
        )
    }

    /// Verifies `draftTokens` row by row: draws the target token of each verify row in turn,
    /// and stops at the first that differs from its draft, so a processor that learns of each
    /// drawn token learns of the emitted tokens alone.
    ///
    /// - Parameters:
    ///   - draftTokens: The drafts.
    ///   - draw: Draws the target token of the verify row it is given, shape `[1]`.
    /// - Returns: The accepted drafts, and the emitted tokens: the target token of each
    ///   accepted draft, then the final token of the round.
    static func walk(draftTokens: [Int], draw: (Int) -> MLXArray) -> (
        accepted: Int, emitted: [MLXArray]
    ) {
        var emitted: [MLXArray] = []
        emitted.reserveCapacity(draftTokens.count + 1)
        for (row, draft) in draftTokens.enumerated() {
            let token = draw(row)
            eval(token)
            emitted.append(token)
            guard token.item(Int.self) == draft else { return (row, emitted) }
        }
        // Every draft matched: the final verify row predicts one extra target-only token.
        emitted.append(draw(draftTokens.count))
        return (draftTokens.count, emitted)
    }

    /// Accepts the longest prefix of `draftTokens` that `targetTokens` matches.
    ///
    /// - Parameters:
    ///   - targetTokens: The target token of each verify row, shape `[numDraft + 1]`.
    ///   - draftTokens: The drafts, shape `[numDraft]`.
    /// - Returns: The accepted drafts and the target token after them, the number of accepted
    ///   drafts, and the final token, shape `[1]`.
    static func matching(targetTokens: MLXArray, draftTokens: MLXArray) -> Result {
        // Materialize drafts and target tokens together with one GPU readback.
        let numDraft = draftTokens.size
        let tokens = concatenated([draftTokens.asType(targetTokens.dtype), targetTokens])
            .asArray(Int.self, count: 2 * numDraft + 1)
        var accepted = 0
        while accepted < numDraft, tokens[accepted] == tokens[numDraft + accepted] {
            accepted += 1
        }
        return (
            Array(tokens[numDraft ..< (numDraft + accepted + 1)]), accepted,
            targetTokens[accepted].reshaped([1])
        )
    }
}
