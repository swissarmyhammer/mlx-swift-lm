// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// A drafter guided generation speculates with: a stateful drafter that drafts through a logit
/// processor, so each draft step takes the grammar mask and biases, and that resumes from the
/// prompt chunks the prefill feeds it. The Qwen 3.5 MTP heads, the Inkling 2 DSpark head and the
/// DFlash 2 drafts are such drafters.
typealias GuidedMTPDrafter = ResumableMTPDrafterModel & StatefulMTPDistributionDrafterModel

/// How a guided generation speculates: with a drafter of this process, or with the drafter rank 0
/// of a cluster target holds.
enum GuidedDrafter {

    /// A drafter of this process, which drafts through the grammar mask: see
    /// ``GuidedSpeculation``.
    case local(any GuidedMTPDrafter)

    /// The drafter rank 0 of a ``ClusterLanguageModel`` target holds, which drafts without the
    /// grammar mask: see ``GuidedClusterSpeculation``.
    case cluster(GuidedClusterSpeculation)
}

/// MTP speculation of one guided generation.
///
/// Each round drafts after a decided token. Every draft step's logits take the mask and the
/// biases of its position, and its argmax goes to the grammar matcher. One verify forward then
/// gives the target logits of every drafted position, and the target accepts each draft its own
/// constrained argmax equals. After a rejection the matcher rolls back over the rejected drafts
/// and their forced tokens, the target decides the token there as plain decoding does, and the
/// main cache rewinds the rejected tail in place. Guided output with MTP is thus the output of
/// plain guided decoding, up to a near tie: the verify forward scores several tokens at once,
/// and its cache took the tokens of earlier rounds in such forwards too, so its logits round
/// apart from plain decoding's one-token forwards by a fraction of a logit. Where plain's two
/// best constrained logits lie that close, MTP can write the second, and the outputs part from
/// there: a guided judge turn of Qwen4-35B-A3B-affine8-mtp parted where plain's margin was 0.25.
///
/// The tokens a draft feeds the target are the tokens plain decoding feeds for it, the draft and
/// then the tokens its commit forced: see
/// ``GuidedGenerationLoop/modelFeed(sampled:fastForward:)``. A draft whose commit forces tokens
/// ends its chain, and the draft with its forced tokens joins the verify of its round. A decision
/// of the target that forces tokens feeds itself and them in verify-shaped forwards of their own.
/// Both run on the targets that verify in place only, where a verify forward of several tokens on
/// a populated cache gives each row the one-token logits: the hybrids that rewind their recurrent
/// layers, such as Qwen 3.5 and Inkling 2, and targets with attention layers alone, such as Muse
/// Glimmer. Every other target decodes plainly.
struct GuidedSpeculation {

    /// The drafter.
    private let drafter: any GuidedMTPDrafter

    /// The drafter's own state, in the form ``drafterAlignment`` names.
    private var drafterState: MTPDrafterState

    /// Where the drafter state stands against the main cache.
    private var drafterAlignment = DrafterAlignment.awaitingNextToken

    /// The most drafts of one round.
    private let maximumDrafts: Int

    /// The target hidden row of the last position the main cache keeps.
    private var lastKeptHidden: MLXArray

    /// The target position deltas of the last forward, or `nil` for a target without them.
    private var positionDeltas: MLXArray?

    /// The test sink that records each round, or `nil`.
    private let diagnosticSink = GuidedGenerationDiagnosticSink.current

    /// Where the drafter state stands against the main cache.
    private enum DrafterAlignment {

        /// One entry for each token the main cache holds, and one for the token the next forward
        /// feeds first, which pairs it with ``lastKeptHidden``.
        case awaitingNextToken

        /// One entry for each token the main cache holds but the last, whose target hidden row
        /// is ``lastKeptHidden``: the form of a finalized ``MTPDrafterContinuation``. The
        /// generation stopped after a forward, and no token follows, or it finalized the state.
        case atCacheEnd

        /// The drafter state does not follow the main cache: the speculation stood down, and
        /// plain decoding fed the rest, or the last forward gave no hidden rows.
        case lost
    }

    /// The tokens a verify feeds for a round and whether they hold the feed of its last draft.
    private struct VerifyBatch {

        /// The decided token the round drafts after, then the feed of each draft the verify
        /// holds.
        let tokens: [Int32]

        /// Whether ``tokens`` hold the feed of the last draft. They do not when the last draft
        /// terminated the grammar, or forced more tokens than one verify holds.
        let feedsLastDraft: Bool

        /// The verified positions the main cache keeps when the target accepts `accepted` of
        /// `draftCount` drafts: the decided token and the accepted drafts, or every position.
        func keptPositions(accepted: Int, of draftCount: Int) -> Int {
            accepted < draftCount ? 1 + accepted : tokens.count
        }
    }

    /// The drafter of `speculation`, when guided generation can speculate with it on `target`.
    ///
    /// The drafter rank 0 of a ``ClusterLanguageModel`` target holds speculates over the
    /// rounds of the worker (``GuidedClusterSpeculation``). A drafter that cannot draft for the
    /// target, a drafter of this process that drafts for the target but not under a grammar
    /// (``SpeculativeDecodingFallbackReason/unsupportedGuidance``), or a target that cannot
    /// verify in place, is logged once and recorded on the diagnostic sink with its stated
    /// reason.
    ///
    /// A selected drafter of this process is set on `target`, so that each of its forwards that
    /// asks for drafter state emits the hidden states the drafter reads.
    ///
    /// - Parameters:
    ///   - speculation: The speculation of the generation, or `nil`.
    ///   - target: The target and its new cache.
    /// - Returns: The drafter, or `nil` for plain decoding.
    static func drafter(
        of speculation: MTPSpeculation?, for target: inout GuidedTarget
    ) -> GuidedDrafter? {
        guard let speculation else { return nil }
        if let fallback = MTPDrafterFallback.incompatibility(
            of: speculation.drafter, with: target.model)
        {
            report(fallback)
            return nil
        }
        if let remote = speculation.drafter as? RemoteMTPDrafter,
            let cluster = target.model as? ClusterLanguageModel
        {
            return .cluster(
                GuidedClusterSpeculation(speculation: speculation, drafter: remote, model: cluster))
        }
        guard let drafter = speculation.drafter as? any GuidedMTPDrafter,
            !drafter.requiresSharedTargetKV
        else {
            report(
                MTPDrafterFallback(
                    reason: .unsupportedGuidance,
                    statedReason: unguidedDrafterReason(of: speculation.drafter)))
            return nil
        }
        guard target.verifiesInPlace(tokens: MTPDraftBlockOutput.minimumChainedMTPBlockSize) else {
            report(
                MTPDrafterFallback(
                    reason: .unsupportedCache,
                    statedReason: noInPlaceVerifyReason(of: target.model)))
            return nil
        }
        target.draft(with: drafter)
        return .local(drafter)
    }

    /// Reports why a generation decodes without speculation: the generation records the fallback
    /// on its diagnostic sink, which the response metadata reads, and
    /// ``MTPDrafterFallbackLog/shared`` logs the stated reason once.
    ///
    /// - Parameter fallback: The fallback of the generation.
    private static func report(_ fallback: MTPDrafterFallback) {
        MTPDrafterFallbackLog.shared.report(fallback)
        GuidedGenerationDiagnosticSink.current?.recordSpeculationFallback(
            fallback.statedReason, reason: fallback.reason)
    }

    /// The words of a fallback: what happened, then what the generation does about it.
    ///
    /// - Parameters:
    ///   - subject: The drafter or the target the fallback is about.
    ///   - clause: What the subject cannot do, or stopped doing.
    ///   - scope: The part of the generation that decodes without speculation.
    /// - Returns: The reason in words.
    private static func fallbackReason(
        _ subject: String, _ clause: String, scope: String = "the generation"
    ) -> String {
        "\(subject) \(clause), so \(scope) decodes without speculation"
    }

    /// The stated reason of a drafter that cannot draft under a grammar.
    ///
    /// - Parameter drafter: The configured drafter.
    /// - Returns: The reason in words.
    private static func unguidedDrafterReason(of drafter: any MTPDrafterModel) -> String {
        fallbackReason(
            "the MTP drafter \(type(of: drafter))", "cannot draft through a grammar mask")
    }

    /// The stated reason of a target that cannot verify a round in place.
    ///
    /// - Parameter model: The target model.
    /// - Returns: The reason in words.
    private static func noInPlaceVerifyReason(of model: any LanguageModel) -> String {
        fallbackReason("the target \(type(of: model))", "cannot verify a guided round in place")
    }

    /// The stated reason of a drafter that could not start over the prefilled prompt.
    ///
    /// - Parameters:
    ///   - drafter: The drafter.
    ///   - model: The target model.
    /// - Returns: The reason in words.
    private static func unprimedDrafterReason(
        of drafter: any MTPDrafterModel, on model: any LanguageModel
    ) -> String {
        fallbackReason(
            "the MTP drafter \(type(of: drafter))",
            "could not start over the prompt of the target \(type(of: model))")
    }

    /// Primes the drafter over the prompt the target just prefilled, up to the first decided
    /// token.
    ///
    /// - Parameters:
    ///   - speculation: The speculation of the generation.
    ///   - drafter: The drafter of `speculation`.
    ///   - feed: The feed the prefill chunks went through, or `nil` when the drafter gave none.
    ///   - prefill: What the prefill gave.
    ///   - firstFeed: The tokens the first decision feeds the target.
    ///   - target: The target.
    /// - Returns: The speculation, or `nil` when the drafter cannot start: the generation then
    ///   decodes plainly, and reports an
    ///   ``SpeculativeDecodingFallbackReason/unavailableContinuation`` fallback.
    init?(
        speculation: MTPSpeculation, drafter: any GuidedMTPDrafter, feed: MTPDrafterPrefillFeed?,
        prefill: GuidedPrefill, firstFeed: [Int32], target: GuidedTarget
    ) {
        let blockSize = min(
            speculation.blockSize, drafter.maximumBlockSize ?? speculation.blockSize,
            target.mostVerifiedTokens)
        guard let feed, let first = firstFeed.first, blockSize > 1,
            let segmentTokens = prefill.segmentTokens, let segmentHidden = prefill.segmentHidden,
            var state = feed.primedState(
                finalSegment: segmentTokens, segmentHidden: segmentHidden,
                firstBonus: MLXArray([first]), positionDeltas: prefill.positionDeltas)
        else {
            Self.report(
                MTPDrafterFallback(
                    reason: .unavailableContinuation,
                    statedReason: Self.unprimedDrafterReason(of: drafter, on: target.model)))
            return nil
        }
        state.minimumDraftProbability = speculation.minimumDraftProbability
        self.drafter = drafter
        self.drafterState = state
        self.maximumDrafts = blockSize - 1
        self.lastKeptHidden = segmentHidden[0..., (-1)..., 0...]
        self.positionDeltas = prefill.positionDeltas
    }

    /// Decodes the rest of the generation from `pending`, the tokens the last decision feeds
    /// the target, and finalizes the drafter state where the main cache ends.
    ///
    /// A round that cannot verify in place hands the rest of the generation to plain decoding,
    /// and reports it. A generation whose budget leaves no draft has nothing to report.
    ///
    /// - Parameters:
    ///   - pending: The tokens of the last decision, which no forward fed yet.
    ///   - decoder: The decisions and the output of the generation.
    ///   - target: The target.
    /// - Returns: The drafter continuation at the end of the main cache, which a next generation
    ///   over the caches resumes, or `nil` when plain decoding fed the rest of the generation or
    ///   the last forward gave no hidden rows.
    /// - Throws: `CancellationError`, the failure of a forward of a cluster target
    ///   (``GuidedTarget/checkFailure()``), or the error of the matcher.
    mutating func decode(
        from pending: [Int32], decoder: inout GuidedDecoder, target: inout GuidedTarget
    ) throws -> MTPDrafterContinuation? {
        try decodeRounds(from: pending, decoder: &decoder, target: &target)
        return finalizedContinuation(target: target)
    }

    /// Decodes the rest of the generation from `pending` in speculative rounds, and plainly once
    /// the speculation ends.
    ///
    /// - Parameters:
    ///   - pending: The tokens of the last decision, which no forward fed yet.
    ///   - decoder: The decisions and the output of the generation.
    ///   - target: The target.
    /// - Throws: As ``decode(from:decoder:target:)`` throws.
    private mutating func decodeRounds(
        from pending: [Int32], decoder: inout GuidedDecoder, target: inout GuidedTarget
    ) throws {
        var feed = pending
        while decoder.hasBudget {
            try Task.checkCancellation()
            guard drafterAlignment != .lost,
                let drafts = draftsThisRound(decoder: decoder, target: target)
            else {
                // Plain decoding feeds tokens the drafter state does not take.
                drafterAlignment = .lost
                try GuidedGenerationLoop.decodePlainly(
                    from: feed, decoder: &decoder, target: &target)
                return
            }
            let next =
                feed.count == 1
                ? try speculate(after: feed[0], drafts: drafts, decoder: &decoder, target: &target)
                : try feedForcedTokens(
                    feed, chunkLength: Self.forcedChunkLength(drafts: drafts, target: target),
                    decoder: &decoder, target: &target)
            target.evaluateStep(drafterCache: drafterState.cache)
            guard let next else { return }
            feed = next
        }
    }

    /// The drafts of the next round, or `nil` when the budget leaves no draft, or when the target
    /// cannot verify a round in place, which ends the speculation.
    private mutating func draftsThisRound(decoder: GuidedDecoder, target: GuidedTarget) -> Int? {
        let drafts = min(maximumDrafts, decoder.rules.maxTokens - decoder.tokenCount)
        guard drafts > 0 else { return nil }
        guard target.verifiesInPlace(tokens: drafts + 1) else {
            standDown(reason: Self.lostInPlaceVerifyReason(of: target.model))
            return nil
        }
        return drafts
    }

    /// One round: drafts after `bonus`, verifies the drafts, emits the drafts the target
    /// accepted, and decides the token after them.
    ///
    /// - Returns: The tokens the round's last decision feeds the target, or `nil` when the
    ///   generation stops.
    private mutating func speculate(
        after bonus: Int32, drafts maximum: Int, decoder: inout GuidedDecoder,
        target: inout GuidedTarget
    ) throws -> [Int32]? {
        discardSpeculativePromptCacheCheckpoints(target.cache)
        try decoder.advance()
        guard !decoder.stopsBeforeDeciding() else { return nil }
        let chain = try draft(after: bonus, drafts: maximum, decoder: decoder, target: target)
        let drafts = chain.drafts
        let batch = Self.verifyBatch(after: bonus, drafts: drafts, target: target)
        let output = try target.verify(batch.tokens)
        let (accepted, refusing) = try Self.verdict(
            on: drafts, verifyLogits: output.logits, decoder: &decoder)
        diagnosticSink?.recordSpeculativeRound(
            draftedTokenCount: drafts.count, acceptedDraftTokenCount: accepted)

        var lastFeed = [bonus]
        for (index, draft) in drafts.prefix(accepted).enumerated() {
            guard let feed = decoder.accept(draft) else {
                // The generation stops at this draft. The main cache keeps the decided token and
                // the drafts before it, which the output holds whole.
                target.keepVerified(1 + index, of: batch.tokens.count)
                commitVerified(batch, kept: 1 + index, output: output, next: nil, target: target)
                return nil
            }
            lastFeed = feed
        }
        let kept = batch.keptPositions(accepted: accepted, of: drafts.count)
        let next: [Int32]?
        if accepted < drafts.count {
            try rollBack(chain, from: accepted)
            try decoder.restore(to: drafts[accepted].position)
            next = try decoder.settle(refusing, from: output.logits.row(at: kept - 1))
        } else if !batch.feedsLastDraft {
            next = lastFeed
        } else {
            try decoder.advance(reusing: chain.nextPosition)
            next = try Self.decide(at: kept - 1, of: output.logits, decoder: &decoder)
        }
        // The main cache keeps the verified positions the output counted even when the
        // generation stops here: no rejected draft stays in it.
        target.keepVerified(kept, of: batch.tokens.count)
        commitVerified(batch, kept: kept, output: output, next: next, target: target)
        return next
    }

    /// Drafts up to `maximum` tokens after `bonus`, each under the grammar.
    private mutating func draft(
        after bonus: Int32, drafts maximum: Int, decoder: GuidedDecoder, target: GuidedTarget
    ) throws -> GuidedDraftChain {
        let chain = GuidedDraftChain(rules: decoder.rules, start: decoder.position)
        _ = drafter.draftBlockWithLogits(
            target: target.model, lastToken: MLXArray([bonus]), lastHidden: lastKeptHidden,
            sharedKV: [:], positionDeltas: positionDeltas,
            queryOffset: target.cacheStorage.processedTokenCount, blockSize: maximum + 1,
            state: &drafterState, processor: chain.processor, sampler: ArgMaxSampler())
        try target.checkFailure()
        if let failure = chain.failure {
            throw failure
        }
        return chain
    }

    /// The tokens of each forward that feeds forced tokens: a whole verify where the target
    /// verifies one in place, else the verify of this round's drafts.
    private static func forcedChunkLength(drafts: Int, target: GuidedTarget) -> Int {
        target.verifiesInPlace(tokens: target.mostVerifiedTokens)
            ? target.mostVerifiedTokens : drafts + 1
    }

    /// Feeds `feed`, a decided token and the tokens its commit forced, in verify-shaped forwards
    /// of `chunkLength` tokens at most, and decides the token after them.
    ///
    /// - Returns: The tokens the decision feeds the target, or `nil` when the generation stops.
    private mutating func feedForcedTokens(
        _ feed: [Int32], chunkLength: Int, decoder: inout GuidedDecoder,
        target: inout GuidedTarget
    ) throws -> [Int32]? {
        let outputs = try stride(from: 0, to: feed.count, by: chunkLength).map { start in
            discardSpeculativePromptCacheCheckpoints(target.cache)
            let chunk = Array(feed[start ..< min(start + chunkLength, feed.count)])
            let output = try target.verify(chunk)
            target.keepVerified(chunk.count, of: chunk.count)
            return output
        }
        guard let last = outputs.last else {
            preconditionFailure("A guided feed holds at least one token")
        }
        asyncEval(last.logits)
        try decoder.advance()
        let next = try decoder.decide(from: last.logits)
        let hiddenRows = outputs.compactMap { $0.state?[mtpLastHiddenStatesKey] }
        commitDrafter(
            fed: feed, kept: feed.count,
            hidden: hiddenRows.count == outputs.count ? concatenated(hiddenRows, axis: 1) : nil,
            positionDeltas: last.state?[mtpPositionDeltasKey], next: next, target: target)
        return next
    }

    /// Commits the positions of a round's verify the main cache kept to the drafter, with the
    /// hidden rows and the position deltas the verify gave.
    ///
    /// - Parameters:
    ///   - batch: The verify of the round.
    ///   - kept: The verified positions the main cache kept.
    ///   - output: What the verify forward gave.
    ///   - next: The tokens the round's last decision feeds the target, or `nil` when the
    ///     generation stops.
    ///   - target: The target.
    private mutating func commitVerified(
        _ batch: VerifyBatch, kept: Int, output: LMOutput, next: [Int32]?, target: GuidedTarget
    ) {
        commitDrafter(
            fed: batch.tokens, kept: kept, hidden: output.state?[mtpLastHiddenStatesKey],
            positionDeltas: output.state?[mtpPositionDeltasKey], next: next, target: target)
    }

    /// Commits the fed tokens the main cache kept, and the first token `next` feeds, to the
    /// drafter, each paired with the target hidden row of the position before it.
    ///
    /// A forward that reported no hidden rows ends the speculation. When the generation stops,
    /// no token follows: see ``commitDrafterAtStop(fed:kept:hidden:positionDeltas:target:)``.
    private mutating func commitDrafter(
        fed: [Int32], kept: Int, hidden: MLXArray?, positionDeltas: MLXArray?, next: [Int32]?,
        target: GuidedTarget
    ) {
        guard let next else {
            commitDrafterAtStop(
                fed: fed, kept: kept, hidden: hidden, positionDeltas: positionDeltas,
                target: target)
            return
        }
        guard let hidden, let first = next.first else {
            standDown(reason: Self.missingDrafterStateReason(of: target.model))
            return
        }
        self.positionDeltas = positionDeltas ?? self.positionDeltas
        drafter.commitDrafterState(
            target: target.model, targetHidden: hidden,
            draftTokens: MLXArray(Array(fed.dropFirst()))[.newAxis], acceptedCount: kept - 1,
            finalToken: MLXArray([first]), positionDeltas: self.positionDeltas,
            state: &drafterState, sampler: mtpDrafterSeedSampler)
        lastKeptHidden = hidden[0..., (kept - 1) ..< kept, 0...]
    }

    /// Commits the fed tokens the main cache kept to the drafter when the generation stops after
    /// them.
    ///
    /// No token follows, thus the drafter takes an entry for each kept token after the first --
    /// the first has its entry already -- each paired with the target hidden row of the position
    /// before it, and the row of the last kept position becomes the boundary: the form
    /// ``DrafterAlignment/atCacheEnd`` names. The tentative entries of the round's drafts go
    /// first, as a commit removes them.
    ///
    /// A forward that reported no hidden rows, or a drafter that refuses the entries, leaves the
    /// drafter state ``DrafterAlignment/lost``. The generation ends here, thus nothing reports a
    /// stand-down.
    private mutating func commitDrafterAtStop(
        fed: [Int32], kept: Int, hidden: MLXArray?, positionDeltas: MLXArray?,
        target: GuidedTarget
    ) {
        self.positionDeltas = positionDeltas ?? self.positionDeltas
        guard let hidden, drafterState.removeLastEntries(drafterState.proposalAppended),
            kept == 1
                || drafter.appendDrafterState(
                    target: target.model, tokens: MLXArray(Array(fed[1 ..< kept]))[.newAxis],
                    targetHidden: hidden[0..., ..<(kept - 1), 0...],
                    positionDeltas: self.positionDeltas, state: &drafterState,
                    sampler: mtpDrafterSeedSampler)
        else {
            drafterAlignment = .lost
            return
        }
        // No round drafts after the stop, and a finalized continuation holds no seed.
        drafterState.dropSeed()
        lastKeptHidden = hidden[0..., (kept - 1) ..< kept, 0...]
        drafterAlignment = .atCacheEnd
    }

    /// The drafter continuation at the end of the main cache, finalized as the plain MTP
    /// iterator finalizes its own (``ResumableMTPDrafterModel/finalizeDrafterState(target:targetBoundaryHidden:targetProcessedTokenCount:discardedTargetTokens:positionDeltas:state:)``).
    ///
    /// The main cache holds no rejected draft when the generation ends, thus the finalize
    /// discards no target token.
    ///
    /// - Parameter target: The target, whose cache the generation ended.
    /// - Returns: The continuation, with its arrays evaluated, or `nil` when the drafter state is
    ///   ``DrafterAlignment/lost``, or when it unexpectedly does not stand where the main cache
    ///   ends.
    private mutating func finalizedContinuation(target: GuidedTarget) -> MTPDrafterContinuation? {
        let mainTokenCount = target.cacheStorage.processedTokenCount
        switch drafterAlignment {
        case .lost:
            return nil
        case .awaitingNextToken:
            guard
                drafter.finalizeDrafterState(
                    target: target.model, targetBoundaryHidden: lastKeptHidden,
                    targetProcessedTokenCount: mainTokenCount, discardedTargetTokens: 0,
                    positionDeltas: positionDeltas, state: &drafterState)
            else {
                return discardedContinuation(reason: "could not be finalized")
            }
            drafterAlignment = .atCacheEnd
        case .atCacheEnd:
            break
        }
        let continuation = MTPDrafterContinuation(
            state: drafterState, targetBoundaryHidden: lastKeptHidden,
            targetProcessedTokenCount: mainTokenCount, drafterID: drafter.drafterID)
        guard
            continuation.isAligned(withMainTokenCount: mainTokenCount, drafterID: drafter.drafterID)
        else {
            return discardedContinuation(reason: "does not stand where the main cache ends")
        }
        // The continuation leaves the generation only once its lazy values are settled.
        eval(continuation.heldArrays)
        return continuation
    }

    /// Records that the drafter state of a generation that speculated to its end could not
    /// become a continuation, which is unexpected. The caches stay authoritative, thus the next
    /// generation over them starts its drafter cold, and its output does not change.
    ///
    /// - Parameter reason: What the drafter state did, in words.
    /// - Returns: `nil`, the continuation the generation hands over.
    private func discardedContinuation(reason: String) -> MTPDrafterContinuation? {
        let message = "The guided MTP drafter state \(reason); the continuation is discarded"
        assertionFailure(message)
        Self.logger.error(message)
        return nil
    }

    /// The logger of the speculation.
    private static let logger = MLXLogger(label: "GuidedSpeculation")

    /// Ends the speculation of the generation, and reports the
    /// ``SpeculativeDecodingFallbackReason/unavailableContinuation`` fallback once.
    ///
    /// - Parameter reason: The stated reason.
    private mutating func standDown(reason: String) {
        guard drafterAlignment != .lost else { return }
        drafterAlignment = .lost
        Self.report(MTPDrafterFallback(reason: .unavailableContinuation, statedReason: reason))
    }

    /// The stated reason of a stand-down: the target and the drafter state it did not give.
    ///
    /// - Parameter model: The target model.
    /// - Returns: The reason in words.
    static func missingDrafterStateReason(of model: any LanguageModel) -> String {
        fallbackReason(
            "the target \(type(of: model))", "gave no drafter hidden state for a guided forward",
            scope: "the rest of the generation")
    }

    /// The stated reason of a stand-down: the target stopped verifying rounds in place.
    ///
    /// - Parameter model: The target model.
    /// - Returns: The reason in words.
    private static func lostInPlaceVerifyReason(of model: any LanguageModel) -> String {
        fallbackReason(
            "the target \(type(of: model))", "stopped verifying guided rounds in place",
            scope: "the rest of the generation")
    }

    /// Rolls the matcher back over the drafts from `index` on.
    private func rollBack(_ chain: GuidedDraftChain, from index: Int) throws {
        let rejected = chain.drafts[index...]
        try chain.rollBack(draftsFrom: index)
        diagnosticSink?.recordRollback(
            GuidedRollbackRecord(
                rejectedDraftCount: rejected.count,
                acceptanceCount: rejected.reduce(0) { $0 + $1.acceptanceCount }))
    }

    /// Decides the token after verify position `row`, when the budget allows a decision.
    private static func decide(
        at row: Int, of logits: MLXArray, decoder: inout GuidedDecoder
    ) throws -> [Int32]? {
        guard decoder.hasBudget else { return nil }
        return try decoder.decide(from: logits.row(at: row))
    }

    /// The verify of a round: the decided token, every draft but the last, and the feed of the
    /// last draft when one verify holds it.
    private static func verifyBatch(
        after bonus: Int32, drafts: [GuidedDraft], target: GuidedTarget
    ) -> VerifyBatch {
        let tokens = [bonus] + drafts.dropLast().map { Int32($0.token) }
        guard let last = drafts.last else {
            return VerifyBatch(tokens: tokens, feedsLastDraft: true)
        }
        let withLast = tokens + last.feed
        guard !last.commit.isTerminated, target.verifiesInPlace(tokens: withLast.count) else {
            return VerifyBatch(tokens: tokens, feedsLastDraft: false)
        }
        return VerifyBatch(tokens: withLast, feedsLastDraft: true)
    }

    /// How many drafts the target accepts, the longest run whose every draft is the target's own
    /// decision at its position, and the decision that refuses the draft after them.
    ///
    /// An argmax decides every position in one readback. A caller's processor or sampler decides
    /// them in order and stops at the first that differs, so both see the decisions of plain
    /// decoding and no other: a sampler with a seed draws the random numbers of plain decoding.
    ///
    /// - Parameters:
    ///   - drafts: The drafts of the round.
    ///   - verifyLogits: The target logits: row `i` decides at the position of draft `i`.
    ///   - decoder: The decisions of the generation.
    /// - Returns: The accepted drafts, and the target's token in place of the next one, which
    ///   has no meaning when the target accepts every draft.
    /// - Throws: As ``GuidedDecoder/choose(from:at:)`` throws, and the MLX error of the evaluation
    ///   of `verifyLogits`.
    private static func verdict(
        on drafts: [GuidedDraft], verifyLogits: MLXArray, decoder: inout GuidedDecoder
    ) throws -> (accepted: Int, refusing: Int) {
        var decisions: [Int] = []
        if decoder.decidesByArgmax, !drafts.isEmpty {
            let rows = drafts.enumerated().map { index, draft in
                decoder.rules.constrainedLogits(
                    verifyLogits[0..., index, 0...], at: draft.position)
            }
            decisions = argMax(concatenated(rows, axis: 0), axis: -1).asArray(Int.self)
            try MLXFailureScope.check()
        } else {
            for (index, draft) in drafts.enumerated() {
                decisions.append(
                    try decoder.choose(from: verifyLogits.row(at: index), at: draft.position))
                guard decisions[index] == draft.token else { break }
            }
        }
        let accepted = zip(decisions, drafts).prefix { $0.0 == $0.1.token }.count
        return (accepted, accepted < drafts.count ? decisions[accepted] : 0)
    }
}
