// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLXLMCommon

/// A drafted reply samples each token from the distribution plain decode samples it from.
///
/// The target is a Markov chain: its logits depend on the last token alone, thus the exact
/// distribution of each token of a long reply is known, and one reply gives thousands of draws.
/// The drafter is another chain, so rounds end at every depth: at the first draft, after some
/// accepted drafts, and after all of them with the bonus.
@Suite(.serialized)
struct MTPSampledDistributionTests {

    /// The sampling settings of the suite, one for each filter and penalty of the library.
    enum Setting: CaseIterable {
        case temperature, topP, topK, minP, allFilters, repetitionPenalty, frequencyPenalty

        /// The parameters of a reply of `maxTokens` tokens.
        func parameters(maxTokens: Int) -> GenerateParameters {
            var parameters = GenerateParameters(maxTokens: maxTokens, temperature: 1, seed: 11)
            switch self {
            case .temperature: parameters.temperature = 0.6
            case .topP: parameters.topP = 0.8
            case .topK: parameters.topK = 3
            case .minP: parameters.minP = 0.2
            case .allFilters:
                parameters.temperature = 1.3
                parameters.topP = 0.9
                parameters.topK = 4
                parameters.minP = 0.05
            case .repetitionPenalty:
                parameters.repetitionPenalty = 1.8
                parameters.repetitionContextSize = MTPSampledDistributionTests.contextSize
            case .frequencyPenalty:
                parameters.frequencyPenalty = 0.9
                parameters.frequencyContextSize = MTPSampledDistributionTests.contextSize
            }
            return parameters
        }
    }

    /// How the drafter of the suite writes a block.
    enum Drafting: CaseIterable {
        /// One token after another, each from the whole vocabulary, as an MTP head drafts.
        case chain

        /// The walk of a DFlash 2 draft: each slot draws among a few candidates, and the walk
        /// ends at a slot below the confidence floor.
        case dflash2Walk

        /// The confidence floor of a round.
        var floor: Float { self == .chain ? 0 : 0.45 }

        /// The settings to check: every one for a chain, and for the walk one without a processor
        /// and one with it.
        var settings: [Setting] {
            self == .chain ? Setting.allCases : [.topP, .repetitionPenalty]
        }
    }

    /// The tokens a draw depends on: the last one through the chain, and both through a penalty.
    static let contextSize = 2

    /// The drafts of a round and the bonus.
    private static let blockSize = 4

    /// The tokens of each reply.
    private static let replyTokens = 6_000

    /// The smallest expected count that stands as a chi-square cell of its own; the smaller
    /// cells of a context pool into one.
    private static let minimumExpectedCount = 5.0

    /// The p-value below which the counts reject the distribution of plain decode. The seed is
    /// fixed, thus a correct verifier passes every time.
    private static let significance = 0.001

    @Test(
        "each token of a drafted reply has the distribution of plain decode",
        arguments: Drafting.allCases.flatMap { drafting in
            drafting.settings.map { (drafting, $0) }
        }, MTPSampledVerification.allCases)
    func draftedReplyFollowsPlainDecode(
        drafted: (drafting: Drafting, setting: Setting), verification: MTPSampledVerification
    ) throws {
        let (drafting, setting) = drafted
        var parameters = setting.parameters(maxTokens: Self.replyTokens)
        parameters.mtpSampledVerification = verification
        let prompt = [0, 1]
        var iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            mainModel: MarkovTarget(), drafter: MarkovDrafter(drafting), parameters: parameters,
            blockSize: Self.blockSize, minimumDraftProbability: drafting.floor)

        let reply = prompt + drain(&iterator)

        #expect(iterator.passthroughReason == nil)
        #expect(iterator.acceptedCount > 0)
        #expect(iterator.acceptedCount < iterator.proposedCount)
        var counts: [[Int]: [Int]] = [:]
        for position in Self.contextSize ..< reply.count {
            let context = Array(reply[(position - Self.contextSize) ..< position])
            counts[context, default: Array(repeating: 0, count: MarkovChain.vocabularySize)][
                reply[position]] += 1
        }
        let pValue = Self.pValue(of: counts, parameters: parameters)
        #expect(pValue > Self.significance, "p = \(pValue)")
    }

    /// The chi-square p-value of the tokens counted after each context, against the
    /// distribution plain decode draws them from; zero when a token it never draws was counted.
    private static func pValue(
        of counts: [[Int]: [Int]], parameters: GenerateParameters
    ) -> Double {
        var statistic = 0.0
        var degreesOfFreedom = 0
        for (context, observed) in counts {
            let probabilities = plainProbabilities(after: context, parameters: parameters)
            let total = Double(observed.reduce(0, +))
            var cells: [(observed: Double, expected: Double)] = []
            var pool = (observed: 0.0, expected: 0.0)
            for (count, probability) in zip(observed, probabilities) {
                let expected = probability * total
                if expected == 0, count > 0 { return 0 }
                if expected >= minimumExpectedCount {
                    cells.append((Double(count), expected))
                } else {
                    pool.observed += Double(count)
                    pool.expected += expected
                }
            }
            if pool.expected > 0 { cells.append(pool) }
            statistic += cells.reduce(0) {
                $0 + ($1.observed - $1.expected) * ($1.observed - $1.expected) / $1.expected
            }
            degreesOfFreedom += cells.count - 1
        }
        return RegularizedGamma.chiSquareSurvival(
            statistic: statistic, degreesOfFreedom: degreesOfFreedom)
    }

    /// The probability of each token plain decode samples after `context`.
    private static func plainProbabilities(
        after context: [Int], parameters: GenerateParameters
    ) -> [Double] {
        let tokens = MLXArray(context.map(Int32.init))
        var logits = MarkovChain.target.logits(after: tokens[(-1)...])
        if var processor = parameters.makeProcessor() {
            processor.prompt(tokens)
            logits = processor.process(logits: logits)
        }
        guard let sampler = parameters.makeSampler() as? any DistributionLogitSampler else {
            preconditionFailure("A sampled reply has a sampler that states its distribution")
        }
        return exp(sampler.logProbabilities(logits: logits)).asArray(Float.self).map(Double.init)
    }
}

/// A chain whose next-token logits depend on the last token alone.
private struct MarkovChain: Sendable {

    /// The tokens of the chain.
    static let vocabularySize = 6

    /// The chain of the target.
    static let target = MarkovChain { from, to in 1.6 * sin(Float(1 + 3 * from + 5 * to)) }

    /// The chain of the drafter: near the target, and never equal to it.
    static let drafter = MarkovChain { from, to in
        1.6 * sin(Float(1 + 3 * from + 5 * to)) + cos(Float(2 + 7 * from + 2 * to))
    }

    /// The logits after each token, one row of ``vocabularySize`` logits for each.
    private let table: [Float]

    private init(logit: (Int, Int) -> Float) {
        let tokens = 0 ..< Self.vocabularySize
        table = tokens.flatMap { from in tokens.map { logit(from, $0) } }
    }

    /// The logits after each of `tokens`, one row more than the shape of `tokens`.
    func logits(after tokens: MLXArray) -> MLXArray {
        MLXArray(table, [Self.vocabularySize, Self.vocabularySize])[tokens]
    }
}

/// A target that decodes ``MarkovChain/target``.
private final class MarkovTarget: Module, LanguageModel, KVCacheDimensionProvider {
    var kvCacheStart: KVCacheStart { .deferred }
    var kvHeads: [Int] { [1] }

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [CountingKVCache()] }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        (cache?.first as? MutableOffsetKVCache)?.offset += inputs.dim(-1)
        return MarkovChain.target.logits(after: inputs)
    }

    func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        var output = LMOutput.State()
        output[mtpLastHiddenStatesKey] = MLXArray.zeros([
            1, input.tokens.dim(-1), SyntheticMTPValues.rowWidth,
        ])
        output[mtpSharedKVStatesKey] = [:]
        output[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: self(input.tokens, cache: cache), state: output)
    }
}

/// A drafter that draws its drafts from ``MarkovChain/drafter`` and states their distribution.
/// Its state is empty; it is stateful because only such a drafter is verified in either
/// ``MTPSampledVerification`` mode.
private final class MarkovDrafter: Module, StatefulMTPDistributionDrafterModel {
    /// The candidates of each slot of a DFlash 2 walk.
    private static let candidateCount = 3

    private let drafting: MTPSampledDistributionTests.Drafting

    init(_ drafting: MTPSampledDistributionTests.Drafting) {
        self.drafting = drafting
    }

    var requiresSharedTargetKV: Bool { false }

    func validateCompatibility(with target: any LanguageModel) throws {}

    func makeState(parameters: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: [])
    }

    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        return draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: sharedKV,
            positionDeltas: positionDeltas, queryOffset: queryOffset, blockSize: blockSize,
            state: &state, sampler: sampler)
    }

    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray {
        draftBlockWithLogits(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: sharedKV,
            positionDeltas: positionDeltas, queryOffset: queryOffset, blockSize: blockSize,
            state: &state, processor: nil, sampler: sampler
        ).tokens
    }

    func draftBlockWithLogits(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, state: inout MTPDrafterState, processor: (any LogitProcessor)?,
        sampler: any LogitSampler
    ) -> MTPDraftBlockOutput {
        if drafting == .dflash2Walk {
            return walk(
                after: lastToken, drafts: blockSize - 1, floor: state.minimumDraftProbability,
                processor: processor, sampler: sampler)
        }
        var processor = processor
        var token = lastToken
        var tokens: [MLXArray] = []
        var rows: [MLXArray] = []
        for _ in 1 ..< blockSize {
            var logits = MarkovChain.drafter.logits(after: token)
            logits = processor?.process(logits: logits) ?? logits
            token = sampler.sample(logits: logits)
            processor?.didSample(token: token)
            tokens.append(token)
            rows.append(logits)
        }
        return MTPDraftBlockOutput(
            tokens: stacked(tokens, axis: 1), processedLogits: stacked(rows, axis: 1))
    }

    /// The walk of a DFlash 2 draft whose slots all take the likely tokens after `lastToken` as
    /// their candidates, and score them after the draft before.
    private func walk(
        after lastToken: MLXArray, drafts: Int, floor: Float, processor: (any LogitProcessor)?,
        sampler: any LogitSampler
    ) -> MTPDraftBlockOutput {
        let anchor = normalizedMTPColumn(lastToken).asType(.int32)
        let logits = broadcast(
            MarkovChain.drafter.logits(after: anchor),
            to: [anchor.dim(0), drafts, MarkovChain.vocabularySize])
        let candidates = argSort(-logits, axis: -1)[.ellipsis, ..<Self.candidateCount]
        return DFlash2DraftModel.walk(
            anchor: anchor, logits: logits, candidates: candidates,
            scores: { slot, previous in
                takeAlong(
                    MarkovChain.drafter.logits(after: previous)[0..., 0], candidates[0..., slot],
                    axis: -1)
            },
            floor: floor, processor: processor, sampler: sampler)
    }
}
