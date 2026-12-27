// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// What the prefill of a guided generation gives: the logits of the last prompt position and,
/// when the prefill fed an MTP drafter, the prompt segment the final forward evaluated with one
/// target hidden row for each of its tokens.
///
/// A target whose `prepare` evaluates the prompt itself, as the vision-language Qwen 3.5 does,
/// gives the same segment as one whose `prepare` leaves the final forward to the caller.
struct GuidedPrefill {

    /// The logits of the final prefill forward, shape `[B, positions, vocabulary]`.
    let logits: MLXArray

    /// The prompt tokens the final forward evaluated, or `nil` when `prepare` evaluated the
    /// whole prompt itself and the prefill fed no drafter.
    let segmentTokens: MLXArray?

    /// One target hidden row for each token of ``segmentTokens``, or `nil` when the forward
    /// emitted none.
    let segmentHidden: MLXArray?

    /// The target position deltas of the final forward, or `nil` for a target without them.
    let positionDeltas: MLXArray?
}

/// The target model of one guided generation, with its key/value cache and the model state its
/// forwards carry from one to the next.
///
/// Plain decoding feeds the target one token per forward. An MTP round feeds it a verify of
/// several tokens that asks for its drafter state, and rewinds the rejected tail in place.
struct GuidedTarget {

    /// The target model.
    let model: any LanguageModel

    /// The cache of the target and its timeline.
    let cacheStorage: KVCacheStorage

    /// The model state the next forward carries, without the MTP exchange values.
    private(set) var state: LMOutput.State?

    /// The target layers whose hidden states the drafter reads, which each forward that asks
    /// for drafter state names, or `nil` for the target's own choice. Only
    /// ``draft(with:)`` sets it, when ``GuidedSpeculation/drafter(of:for:)`` selects the
    /// drafter.
    private(set) var drafterTargetLayerIds: [Int]?

    /// The cache of each layer.
    var cache: [KVCache] { cacheStorage.cache }

    /// Makes the target of `model` over the cache and the model state a caller carries, or over
    /// a new cache.
    ///
    /// - Parameters:
    ///   - model: The target model.
    ///   - parameters: The parameters of the cache.
    ///   - carried: The cache and the model state an earlier generation left, which this one
    ///     continues, or `nil` for a new cache.
    /// - Throws: The error of the cache plan, or of a new cache.
    init(
        model: any LanguageModel, parameters: GenerateParameters,
        carried: GuidedCarriedCache? = nil
    ) throws {
        let plan = try parameters.kvCachePlan()
        self.model = model
        self.cacheStorage = try plan.validated(
            KVCacheStorage(try carried?.cache ?? model.newCache(parameters: parameters), plan: plan)
        )
        self.state = carried?.state
    }

    /// Prefills the prompt, after the tokens a carried cache holds, from the model state that
    /// cache carries.
    ///
    /// With a drafter feed, `prepare` hands the feed the hidden rows of each prompt chunk, and
    /// the final forward emits the hidden rows of the segment after the chunks, whether the
    /// caller runs that forward or `prepare` runs it and returns logits.
    ///
    /// - Parameters:
    ///   - input: The prompt.
    ///   - parameters: The prefill parameters.
    ///   - drafterFeed: The feed that takes each prefill chunk's hidden rows, or `nil`.
    /// - Returns: The logits of the prompt and the segment the final forward evaluated.
    /// - Throws: The error of the prefill or of the cache plan, or the failure of a forward of a
    ///   ``ClusterLanguageModel`` (see ``checkFailure()``).
    mutating func prefill(
        _ input: LMInput, parameters: PrefillParameters, drafterFeed: MTPDrafterPrefillFeed?
    ) throws -> GuidedPrefill {
        let inputLength = input.text.cacheSequenceLength
        let output: LMOutput
        let segment: MLXArray?
        switch try model.prepare(
            input, cache: cache,
            state: drafterFeed.map { emittingState(from: state).feeding($0) } ?? state,
            prefill: parameters)
        {
        case .tokens(let tokens):
            let remainingLength = tokens.cacheSequenceLength
            precondition(
                remainingLength <= inputLength,
                "LanguageModel.prepare returned more tokens than it received")
            cacheStorage.commitProcessedTokens(inputLength - remainingLength)
            output = model(
                tokens[text: .newAxis], cache: cache,
                state: drafterFeed == nil ? state : emittingState(from: state))
            cacheStorage.commitProcessedTokens(remainingLength)
            segment = tokens.tokens
        case .logits(let result):
            cacheStorage.commitProcessedTokens(inputLength)
            output = result
            segment = drafterFeed?.finalSegment(of: input.text.tokens)
        }
        try checkFailure()
        try cacheStorage.plan.applyAndValidate(to: cacheStorage)
        state = drafterFeed == nil ? output.state : output.state?.withoutMTPExchange
        evaluateStep(with: [output.logits])
        return GuidedPrefill(
            logits: output.logits, segmentTokens: segment,
            segmentHidden: output.state?[mtpLastHiddenStatesKey],
            positionDeltas: output.state?[mtpPositionDeltasKey])
    }

    /// Schedules the ``MLXLMCommon/decodeStepState(of:with:)`` of the target: after the prefill,
    /// after each plain feed, and after each speculative round.
    ///
    /// - Parameters:
    ///   - outputs: What the next decision reads, or nothing when it is already evaluated.
    ///   - drafterCache: The cache of the drafter, when the step wrote one.
    func evaluateStep(with outputs: [MLXArray] = [], drafterCache: [KVCache] = []) {
        asyncEval(decodeStepState(of: cache + drafterCache, with: outputs))
    }

    /// Feeds `tokens` one forward at a time, as plain guided decoding feeds them.
    ///
    /// One-token forwards take the optimized single-query attention kernel. Only a target that a
    /// drafter drafts for takes several tokens in one forward: see ``verifiesInPlace(tokens:)``.
    ///
    /// - Parameter tokens: The tokens, at least one.
    /// - Returns: The logits of the last token, unevaluated.
    /// - Throws: The failure of a forward of a ``ClusterLanguageModel`` (see ``checkFailure()``).
    mutating func feedOneAtATime(_ tokens: [Int32]) throws -> MLXArray {
        var logits: MLXArray?
        for token in tokens {
            let input = LMInput.Text(tokens: MLXArray([token]))
            let result = model(
                input[text: .newAxis], cache: cache.isEmpty ? nil : cache, state: state)
            try checkFailure()
            cacheStorage.commitProcessedTokens(input.cacheSequenceLength)
            state = result.state
            logits = result.logits
        }
        cacheStorage.plan.apply(to: cacheStorage)
        guard let logits else {
            preconditionFailure("A guided feed holds at least one token")
        }
        return logits
    }

    /// One forward over `tokens` that asks the target for its drafter state. A forward of
    /// several tokens also keeps the snapshot slots that ``keepVerified(_:of:)`` rewinds into.
    ///
    /// - Parameter tokens: The tokens of the verify.
    /// - Returns: The logits and the drafter state of each token.
    /// - Throws: The failure of a forward of a ``ClusterLanguageModel`` (see ``checkFailure()``).
    mutating func verify(_ tokens: [Int32]) throws -> LMOutput {
        var verifyState = emittingState(from: state)
        verifyState[mtpVerifyKeepsSnapshotsKey] = tokens.count > 1 ? true : nil
        let output = model(
            LMInput.Text(tokens: MLXArray(tokens))[text: .newAxis], cache: cache,
            state: verifyState)
        try checkFailure()
        state = output.state?.withoutMTPExchange
        return output
    }

    /// Throws the failure that a forward or a draft round kept: an MLX error, or the failure of a
    /// ``ClusterLanguageModel`` target.
    ///
    /// Such a forward cannot throw: it returns zero logits and keeps its failure, and inside
    /// ``ClusterLanguageModel/withoutCancellingOnFailure(_:)`` it leaves the task uncancelled.
    /// The generation thus checks after each forward, and ends at the forward that failed with
    /// the failure itself. A local target keeps no failure.
    ///
    /// - Throws: The kept failure, for example ``ClusterModelError/memberLost(_:)``.
    func checkFailure() throws {
        try MLXFailureScope.check()
        try (model as? ClusterLanguageModel)?.checkFailure()
    }

    /// Keeps the first `kept` of the `verified` tokens of the last verify, and rewinds the rest
    /// of them in place.
    ///
    /// - Parameters:
    ///   - kept: The tokens to keep, at least one.
    ///   - verified: The tokens of the last verify.
    func keepVerified(_ kept: Int, of verified: Int) {
        let rejected = verified - kept
        if rejected > 0 {
            let rewound = rewindSpeculativePromptCache(cache, numTokens: rejected)
            precondition(
                rewound == rejected,
                "The target verifies in place, but rewound \(rewound) of \(rejected) tokens")
        }
        cacheStorage.commitProcessedTokens(kept)
        cacheStorage.plan.apply(to: cacheStorage)
    }

    /// Runs one speculative round of `model`, the cluster target, on its cache: every rank
    /// rewinds the `rejectedCount` drafts of the round before, rank 0 drafts after `token`
    /// without the grammar mask, and one forward verifies `token` and the drafts.
    ///
    /// The timeline drops the rewound drafts and takes the verified tokens, which the caches of
    /// every rank then hold, and the caches convert after the round as the cache plan asks.
    ///
    /// - Parameters:
    ///   - model: The target, a cluster model whose rank 0 holds the drafter.
    ///   - token: The token the round starts from, which no forward fed.
    ///   - rejectedCount: The drafts of the round before that the generation did not keep.
    ///   - draftLimit: The most drafts of the round.
    ///   - minimumDraftProbability: The confidence floor of a chaining drafter.
    /// - Returns: The drafts and the target logits of each verified position, shape
    ///   `[1, drafts + 1, vocabulary]`.
    /// - Throws: The failure the round kept, for example ``ClusterModelError/memberLost(_:)``.
    func speculate(
        on model: ClusterLanguageModel, from token: Int32, rejectedCount: Int, draftLimit: Int,
        minimumDraftProbability: Float
    ) throws -> (drafts: [Int32], logits: MLXArray) {
        let round = try model.speculate(
            in: cache, from: token, rejectedCount: rejectedCount, draftLimit: draftLimit,
            minimumDraftProbability: minimumDraftProbability)
        cacheStorage.commitDroppedTokens(rejectedCount)
        cacheStorage.commitProcessedTokens(round.drafts.count + 1)
        cacheStorage.plan.apply(to: cacheStorage)
        return round
    }

    /// Trims the last `count` positions of a cluster target's cache, drafts the generation did
    /// not keep, from the caches of every rank and from the timeline, so the cache holds the
    /// prompt and each token a forward fed.
    ///
    /// - Parameter count: The positions to trim.
    /// - Throws: The failure the trim kept, for example ``ClusterModelError/memberLost(_:)``.
    func trimSpeculated(_ count: Int) throws {
        guard count > 0 else { return }
        // A cluster target makes one remote cache, whose trim the worker runs on every rank.
        let trimmed = cache.first?.trim(count) ?? 0
        try checkFailure()
        cacheStorage.commitDroppedTokens(trimmed)
        if trimmed != count {
            assertionFailure("The worker trimmed \(trimmed) of \(count) speculated tokens")
            Self.logger.error(
                "The worker trimmed \(trimmed) of \(count) speculated tokens; the cache holds "
                    + "positions no generated token names")
        }
    }

    /// The logger of the target.
    private static let logger = MLXLogger(label: "GuidedTarget")

    /// The most tokens one forward of the target's verify holds: the token at its head, and the
    /// drafts its recurrent layers rewind and its narrowest sliding layer shows. Unbounded for a
    /// target with neither.
    var mostVerifiedTokens: Int {
        MTPSpeculativeTokenIterator.maximumBlockSize(for: cache, of: model)
    }

    /// Whether a verify of `count` tokens runs in place: each query attends as a one-token
    /// forward at its position would, and the target can rewind all but the first token.
    ///
    /// - Parameter count: The tokens of the verify.
    /// - Returns: `true` when the verify runs in place.
    func verifiesInPlace(tokens count: Int) -> Bool {
        let rewound = count - 1
        guard rewound > 0 else { return true }
        return MTPSpeculativeTokenIterator.verifiesInPlace(
            mainModel: model, mainCache: cache, drafts: rewound)
    }

    /// Makes each forward that asks for drafter state emit the hidden states that `drafter`
    /// reads.
    ///
    /// - Parameter drafter: The drafter of the generation.
    mutating func draft(with drafter: any MTPDrafterModel) {
        drafterTargetLayerIds = drafter.targetLayerIds
    }

    /// `state`, asking the target's forward for its drafter state at
    /// ``drafterTargetLayerIds``.
    private func emittingState(from state: LMOutput.State?) -> LMOutput.State {
        var emitting = state ?? LMOutput.State()
        emitting[mtpEmitFlagKey] = true
        emitting[mtpTargetLayerIdsKey] = drafterTargetLayerIds
        return emitting
    }
}
