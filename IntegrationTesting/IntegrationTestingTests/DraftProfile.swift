// Copyright © 2026 Apple Inc.

import BenchmarkHelpers
import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// Runs the speculative decode of a target and a stateful drafter one part at a time, and prints
/// where the time goes and what the drafter knows. It holds nothing of the times.
struct DraftProfile {
    /// The start of each printed line, to find them in the log of a test run.
    let label: String
    let target: any LanguageModel
    let drafter: any StatefulMTPDrafterModel

    /// The model state that asks the target for what the drafter reads.
    private var emitting: LMOutput.State {
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpTargetLayerIdsKey] = drafter.targetLayerIds
        return state
    }

    /// The target hidden rows a forward pass gave the drafter.
    private func hiddenRows(_ output: LMOutput) throws -> MLXArray {
        try #require(output.state?[mtpLastHiddenStatesKey])
    }

    /// Prints the time of each part of a round, and the drafts accepted at each depth, over a
    /// greedy decode of `rounds` rounds.
    ///
    /// Each part ends before the next one starts, so their sum is more than the time of a round of
    /// the token iterator, which builds the verify pass while the GPU drafts. The target must
    /// verify in place, as the iterator runs the hybrid targets.
    func measureRounds(_ name: String, prompt: [Int], blockSize: Int, rounds: Int) throws {
        let cache = try target.newCache(parameters: nil)
        try #require(
            MTPSpeculativeTokenIterator.verifiesInPlace(
                mainModel: target, mainCache: cache, drafts: blockSize - 1))
        let sampler = ArgMaxSampler()
        let promptIDs = MLXArray(prompt.map(Int32.init))[.newAxis]
        let prefill = target(LMInput.Text(tokens: promptIDs), cache: cache, state: emitting)
        var hidden = try hiddenRows(prefill)
        var token = argMax(prefill.logits[0, -1], axis: -1).reshaped(1)
        var state = drafter.makeState(parameters: nil)
        drafter.prepareDrafterState(
            target: target, promptTokens: promptIDs, targetHidden: hidden, firstBonus: token,
            positionDeltas: nil, state: &state, sampler: sampler)
        hidden = hidden[0..., (-1)..., 0...]
        eval([token, hidden] + state.seedArrays + state.cache.flatMap { $0.innerState() })

        var verifying = emitting
        verifying[mtpVerifyKeepsSnapshotsKey] = true
        var draftTimes = StepSplit()
        var verifyTimes = StepSplit()
        var settleTimes = StepSplit()
        var acceptedCounts = [Int]()
        var position = prompt.count
        for _ in 0 ..< rounds {
            discardSpeculativePromptCacheCheckpoints(cache)
            var drafts = token
            draftTimes.time {
                drafts = drafter.draftBlock(
                    target: target, lastToken: token, lastHidden: hidden, sharedKV: [:],
                    positionDeltas: nil, queryOffset: position, blockSize: blockSize,
                    state: &state, sampler: sampler)
                return [drafts]
            }
            var picks = token
            var rows = hidden
            verifyTimes.time {
                let output = target(
                    LMInput.Text(
                        tokens: concatenated([token, drafts.flattened()])[.newAxis]),
                    cache: cache, state: verifying)
                rows = output.state?[mtpLastHiddenStatesKey] ?? hidden
                picks = argMax(output.logits[0], axis: -1)
                return [picks, rows]
            }
            let drafted = drafts.flattened().asArray(Int.self)
            let accepted = zip(drafted, picks.asArray(Int.self)).prefix { $0 == $1 }.count
            acceptedCounts.append(accepted)
            token = picks[accepted ..< (accepted + 1)]
            settleTimes.time {
                let rejected = drafted.count - accepted
                if rejected > 0 { rewindSpeculativePromptCache(cache, numTokens: rejected) }
                drafter.commitDrafterState(
                    target: target, targetHidden: rows, draftTokens: drafts,
                    acceptedCount: accepted, finalToken: token, positionDeltas: nil,
                    state: &state, sampler: sampler)
                return cache.flatMap(\.state) + state.seedArrays
                    + state.cache.flatMap { $0.innerState() }
            }
            hidden = rows[0..., accepted ..< (accepted + 1), 0...]
            position += accepted + 1
        }

        let perRound = Double(position - prompt.count) / Double(rounds)
        let acceptance = (1 ..< blockSize).map { depth in
            let reached = acceptedCounts.filter { $0 >= depth - 1 }.count
            let kept = acceptedCounts.filter { $0 >= depth }.count
            return (Double(kept) / Double(max(reached, 1)))
                .formatted(.number.precision(.fractionLength(2)))
        }
        print(
            "\(label): rounds \(name) block \(blockSize): tokens per round \(perRound), "
                + "acceptance after the drafts before it \(acceptance.joined(separator: " "))")
        for (part, times) in [
            ("draft", draftTimes), ("verify", verifyTimes), ("settle", settleTimes),
        ] {
            print(
                "\(label): rounds \(name) block \(blockSize): \(part) \(times.total) ms, \(times)")
        }
    }

    /// Prints what a rule for the draft length can use: at every position of a greedy answer, the
    /// confidence of the drafter in each draft of a whole block, and how many the target accepts.
    ///
    /// - Parameters:
    ///   - drafts: The drafts of a block.
    ///   - tokens: The tokens of the answer.
    func traceConfidence(_ name: String, prompt: [Int], drafts: Int, tokens count: Int) throws {
        let sampler = ConfidenceSampler()
        try draftAtEachPosition(prompt: prompt, drafts: drafts, tokens: count, sampler: sampler) {
            position, answer, draft in
            let proposed = draft()
            let confidences = concatenated(sampler.confidences).asArray(Float.self)
            sampler.confidences = []
            let accepted = zip(proposed.reshaped(-1).asArray(Int.self), answer)
                .prefix { $0 == $1 }.count
            print(
                "\(label): trace \(name) \(position) \(accepted) "
                    + confidences.map { "\($0)" }.joined(separator: " "))
        }
    }

    /// Prints what a tree of drafts can win: at every position of a greedy answer, the rank of the
    /// target's token among the candidates of each slot, after the target's own tokens before it.
    /// Rank 1 is the draft of a chain; 0 says that the slot does not hold the token, and the slots
    /// after it, which then follow a wrong token, are not printed.
    ///
    /// The parameters are those of ``traceConfidence(_:prompt:drafts:tokens:)``. The drafter must
    /// draw each slot of a block after the token its sampler gave for the slot before it.
    func traceCandidateRanks(_ name: String, prompt: [Int], drafts: Int, tokens count: Int) throws {
        let sampler = TargetRankSampler()
        try draftAtEachPosition(prompt: prompt, drafts: drafts, tokens: count, sampler: sampler) {
            position, answer, draft in
            sampler.start(answer: answer.prefix(drafts))
            _ = draft()
            print(
                "\(label): ranks \(name) \(position) "
                    + sampler.ranks.map(String.init).joined(separator: " "))
        }
    }

    /// Decodes a greedy answer, then gives `visit` each position of it, the tokens after the
    /// position, and a call that drafts a block there after the target's own tokens.
    private func draftAtEachPosition(
        prompt: [Int], drafts: Int, tokens count: Int, sampler: any LogitSampler,
        visit: (_ position: Int, _ answer: ArraySlice<Int>, _ draft: () -> MLXArray) -> Void
    ) throws {
        var iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))), model: target,
            parameters: GenerateParameters(maxTokens: count, temperature: 0))
        var tokens = prompt
        while let token = iterator.next() { tokens.append(token) }

        let ids = MLXArray(tokens.map(Int32.init))[.newAxis]
        let features = try hiddenRows(
            target(
                LMInput.Text(tokens: ids), cache: try target.newCache(parameters: nil),
                state: emitting))
        eval(features)

        // A drafter that seeds a round in the commit before it draws the first draft there.
        var state = drafter.makeState(parameters: nil)
        drafter.prepareDrafterState(
            target: target, promptTokens: ids[0..., ..<prompt.count],
            targetHidden: features[0..., ..<prompt.count],
            firstBonus: ids[0, prompt.count ..< (prompt.count + 1)], positionDeltas: nil,
            state: &state, sampler: sampler)
        for anchor in prompt.count ..< (tokens.count - drafts) {
            var proposed = ids
            visit(anchor - prompt.count, tokens[(anchor + 1)...]) {
                proposed = drafter.draftBlock(
                    target: target, lastToken: ids[0..., anchor ..< (anchor + 1)],
                    lastHidden: features[0..., (anchor - 1) ..< anchor], sharedKV: [:],
                    positionDeltas: nil, queryOffset: anchor, blockSize: drafts + 1, state: &state,
                    sampler: sampler)
                return proposed
            }
            drafter.commitDrafterState(
                target: target, targetHidden: features[0..., anchor ..< (anchor + 1)],
                draftTokens: proposed, acceptedCount: 0,
                finalToken: ids[0, (anchor + 1) ..< (anchor + 2)], positionDeltas: nil,
                state: &state, sampler: sampler)
        }
    }
}

/// Takes the token of the target at each slot, and keeps its rank among the candidates of the slot.
private final class TargetRankSampler: LogitSampler {
    private var answer = [Int]()
    private(set) var ranks = [Int]()

    /// Starts a block whose slots the target fills with `answer`.
    func start(answer: ArraySlice<Int>) {
        self.answer = Array(answer)
        ranks = []
    }

    func sample(logits: MLXArray) -> MLXArray {
        guard ranks.last != 0, ranks.count < answer.count else { return argMax(logits, axis: -1) }
        let token = answer[ranks.count]
        let score = logits[0, token]
        let isCandidate = score.item(Float.self) > -.infinity
        ranks.append(isCandidate ? 1 + (logits .> score).sum().item(Int.self) : 0)
        return isCandidate ? MLXArray([Int32(token)]) : argMax(logits, axis: -1)
    }
}

/// Takes the best token and keeps its probability among the candidates of its slot.
private final class ConfidenceSampler: LogitSampler {
    var confidences = [MLXArray]()

    func sample(logits: MLXArray) -> MLXArray {
        confidences.append(softmax(logits, axis: -1).max(axis: -1))
        return argMax(logits, axis: -1)
    }
}
