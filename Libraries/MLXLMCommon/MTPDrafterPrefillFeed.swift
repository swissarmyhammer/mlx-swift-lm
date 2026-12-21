// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// The sampler of a stateful drafter's seed proposals: argmax, so a seed reads no random state,
/// and the target's own sampler never draws for the drafter.
///
/// Every call that commits, resumes or extends a stateful drafter state draws its seed with this
/// sampler: the MTP iterator's rounds and the prompt chunks of an ``MTPDrafterPrefillFeed``, whose
/// seeds are discarded.
package var mtpDrafterSeedSampler: ArgMaxSampler { ArgMaxSampler() }

/// Feeds a shifted MTP drafter the target hidden rows of a prompt, one prefill chunk at a time.
///
/// A shifted drafter (see ``ResumableMTPDrafterModel``) pairs each token with the target hidden
/// row of the position before it. After the chunks have fed the target positions up to `p`, the
/// drafter state holds an entry for each fed position but the last, and ``boundaryHidden`` holds
/// the row of the last one: the form of a finalized ``MTPDrafterContinuation`` at `p`. The final
/// prompt segment and the first bonus token then resume the drafter from that boundary.
///
/// The MTP iterator feeds the prompt it prefills this way, and `ChatSession` feeds the prompt it
/// prefills to a prompt cache checkpoint, so the drafter continuation stands at the checkpoint
/// (see ``continuation``).
///
/// A class, because the target's prefill reaches it through the ``MTPPrefillChunkHandler`` it
/// captures, and the iterator reads what the chunks left once the prefill returns.
package final class MTPDrafterPrefillFeed {

    private let drafter: any ResumableMTPDrafterModel
    private let target: any LanguageModel

    /// The drafter state the chunks extend.
    private(set) var state: MTPDrafterState

    /// The target hidden row of the last fed position, whose entry waits for the token after it.
    /// `nil` before the first chunk of a drafter that starts without a boundary.
    private(set) var boundaryHidden: MLXArray?

    /// The target cache position of the first prompt token the chunks feed.
    private let startPosition: Int

    /// The prompt tokens the chunks fed.
    package private(set) var fedTokenCount = 0

    /// Whether each chunk reached the drafter state. Once an append is refused, the chunks after it
    /// are only counted.
    private(set) var isIntact = true

    /// The position the drafter state restarts at when the first chunk arrives, or `nil` when the
    /// chunks extend the state as it is.
    ///
    /// The restart waits for a chunk because the state's cache layers are the stream's own: a
    /// prefill that calls no chunk handler must leave them as the stream had them.
    private var pendingRestartPosition: Int?

    /// Starts a feed at `cachePosition`, the position of the first prompt token the target
    /// prefills. Nothing in `state` changes before the first chunk arrives.
    ///
    /// - Parameters:
    ///   - drafter: The drafter the chunks feed.
    ///   - target: The target model of the drafter.
    ///   - state: The drafter state of the stream: the state of `continuation` when there is one.
    ///   - cachePosition: The target cache position before the prefill.
    ///   - continuation: The drafter continuation carried with the target cache, if any. A
    ///     continuation aligned with `cachePosition` keeps its entries and its boundary; else the
    ///     first chunk starts the drafter empty at `cachePosition`.
    init(
        drafter: any ResumableMTPDrafterModel, target: any LanguageModel,
        state: MTPDrafterState, cachePosition: Int, continuation: MTPDrafterContinuation?
    ) {
        boundaryHidden = continuation?.alignedBoundary(
            withMainTokenCount: cachePosition, drafterID: drafter.drafterID)
        if boundaryHidden == nil {
            pendingRestartPosition = cachePosition
        }
        self.drafter = drafter
        self.target = target
        self.state = state
        self.startPosition = cachePosition
    }

    /// A copy of `feed` that shares no drafter cache with it, so a chunk the copy takes leaves
    /// `feed` as it is.
    ///
    /// - Parameter feed: The feed to copy.
    private init(copying feed: MTPDrafterPrefillFeed) {
        drafter = feed.drafter
        target = feed.target
        state = feed.state
        state.cache = feed.state.cache.map { $0.copy() }
        boundaryHidden = feed.boundaryHidden
        startPosition = feed.startPosition
        fedTokenCount = feed.fedTokenCount
        isIntact = feed.isIntact
        pendingRestartPosition = feed.pendingRestartPosition
    }

    /// A feed of `drafter` at `cachePosition` that extends `continuation` when it is aligned
    /// there, and else starts a new drafter state there.
    ///
    /// - Parameters:
    ///   - drafter: The drafter of the stream.
    ///   - target: The target model of the drafter.
    ///   - parameters: The generation parameters, which give the new drafter state.
    ///   - cachePosition: The target cache position before the prefill.
    ///   - continuation: The drafter continuation carried with the target cache, if any. The
    ///     feed extends its drafter caches in place.
    /// - Returns: The feed, or `nil` when `drafter` cannot take a prompt chunk by chunk.
    package static func starting(
        drafter: any MTPDrafterModel, target: any LanguageModel, parameters: GenerateParameters,
        cachePosition: Int, continuation: MTPDrafterContinuation?
    ) -> MTPDrafterPrefillFeed? {
        guard let resumableDrafter = drafter as? any ResumableMTPDrafterModel else { return nil }
        let alignedContinuation = continuation.flatMap {
            $0.isAligned(withMainTokenCount: cachePosition, drafterID: resumableDrafter.drafterID)
                ? $0 : nil
        }
        return MTPDrafterPrefillFeed(
            drafter: resumableDrafter, target: target,
            state: alignedContinuation?.state ?? resumableDrafter.makeState(parameters: parameters),
            cachePosition: cachePosition, continuation: alignedContinuation)
    }

    /// The target layers whose outputs the drafter reads, or `nil` for the default of the target.
    package var targetLayerIds: [Int]? { drafter.targetLayerIds }

    /// The handler a target's chunked prefill calls with each chunk.
    package var chunkHandler: MTPPrefillChunkHandler {
        { [self] tokens, hiddenStates, positionDeltas in
            append(tokens: tokens, hiddenStates: hiddenStates, positionDeltas: positionDeltas)
        }
    }

    /// The drafter continuation at the position after the fed tokens, or `nil` when no chunk
    /// came or a chunk did not reach the drafter state.
    ///
    /// The continuation shares the drafter caches of the feed: a later chunk extends both.
    package var continuation: MTPDrafterContinuation? {
        guard isIntact, let boundaryHidden else { return nil }
        let position = startPosition + fedTokenCount
        let continuation = MTPDrafterContinuation(
            state: state, targetBoundaryHidden: boundaryHidden,
            targetProcessedTokenCount: position, drafterID: drafter.drafterID)
        return continuation.isAligned(withMainTokenCount: position, drafterID: drafter.drafterID)
            ? continuation : nil
    }

    /// The drafter continuation at the end of the prompt: the state the chunks left, extended
    /// over the final prompt segment the target's last forward evaluated as one more chunk
    /// extends it. A prompt cache checkpoint at the end of the prompt keeps it.
    ///
    /// The extension runs on a copy of the drafter caches, thus the feed does not change, and
    /// ``primedState`` still resumes the drafter from the boundary the chunks left.
    ///
    /// - Parameters:
    ///   - finalSegment: The prompt tokens after the fed chunks, shape `[B, n]` or `[n]`.
    ///   - segmentHidden: At least one target hidden row for each token of `finalSegment`.
    ///   - positionDeltas: The target position deltas of the last forward, or `nil`.
    /// - Returns: The continuation, or `nil` when the segment is empty, when its hidden rows are
    ///   missing, or when a chunk did not reach the drafter state.
    package func promptEndContinuation(
        finalSegment: MLXArray, segmentHidden: MLXArray, positionDeltas: MLXArray?
    ) -> MTPDrafterContinuation? {
        guard let rows = Self.rows(of: finalSegment, in: segmentHidden) else { return nil }
        let extended = MTPDrafterPrefillFeed(copying: self)
        extended.append(tokens: finalSegment, hiddenStates: rows, positionDeltas: positionDeltas)
        return extended.continuation
    }

    /// The target hidden rows of the tokens of `finalSegment`: one for each token.
    ///
    /// - Parameters:
    ///   - finalSegment: The prompt tokens after the fed chunks, shape `[B, n]` or `[n]`.
    ///   - segmentHidden: The hidden rows the target's last forward emitted, shape
    ///     `[B, m, hidden]`.
    /// - Returns: The first `n` rows, or `nil` when the segment is empty or `m` is less than `n`.
    private static func rows(of finalSegment: MLXArray, in segmentHidden: MLXArray) -> MLXArray? {
        let segmentLength = normalizedMTPTokenBatch(finalSegment).dim(-1)
        guard segmentLength > 0, segmentHidden.dim(1) >= segmentLength else { return nil }
        return segmentHidden[0..., ..<segmentLength, 0...]
    }

    /// The tokens of `prompt` the chunks did not feed: the segment the target's last forward
    /// evaluated, when `prepare` evaluated the whole prompt and returned logits.
    ///
    /// - Parameter prompt: The prompt tokens the target prefilled, shape `[B, n]` or `[n]`.
    /// - Returns: The tokens after the fed chunks, which ``primedState`` takes.
    package func finalSegment(of prompt: MLXArray) -> MLXArray {
        prompt[.ellipsis, fedTokenCount...]
    }

    /// The drafter state after the whole prompt: the state the chunks left, extended over the
    /// final prompt segment the target's last forward evaluated, up to the first bonus token.
    ///
    /// The segment resumes the drafter from the boundary the chunks left. When no chunk reached
    /// the drafter, or the drafter refuses the resume, the drafter cold-starts at the segment.
    ///
    /// - Parameters:
    ///   - finalSegment: The prompt tokens after the fed chunks, shape `[B, n]` or `[n]`.
    ///   - segmentHidden: At least one target hidden row for each token of `finalSegment`.
    ///   - firstBonus: The token the target decided after the prompt.
    ///   - positionDeltas: The target position deltas of the last forward, or `nil`.
    /// - Returns: The state, or `nil` when the drafter can neither resume nor cold-start.
    package func primedState(
        finalSegment: MLXArray, segmentHidden: MLXArray, firstBonus: MLXArray,
        positionDeltas: MLXArray?
    ) -> MTPDrafterState? {
        guard let rows = Self.rows(of: finalSegment, in: segmentHidden) else { return nil }
        var primed = state
        if isIntact, let boundaryHidden,
            drafter.resumeDrafterState(
                target: target, suffixTokens: finalSegment, suffixTargetHidden: rows,
                targetBoundaryHidden: boundaryHidden, firstBonus: firstBonus,
                positionDeltas: positionDeltas, state: &primed, sampler: mtpDrafterSeedSampler)
        {
            return primed
        }
        guard
            drafter.coldStartDrafterState(
                target: target, suffixTokens: finalSegment, suffixTargetHidden: rows,
                firstBonus: firstBonus, position: startPosition + fedTokenCount,
                positionDeltas: positionDeltas, state: &primed, sampler: mtpDrafterSeedSampler)
        else { return nil }
        return primed
    }

    /// Appends the entries one prefill chunk completes, and keeps the chunk's last hidden row as
    /// the new boundary.
    ///
    /// The drafter cache is evaluated asynchronously right away, so the chunk's hidden rows are
    /// released once the next chunk replaces the boundary, and no row is copied to the CPU.
    ///
    /// - Parameters:
    ///   - tokens: The tokens of the chunk, shape `[B, n]` or `[n]`.
    ///   - hiddenStates: One target hidden row per token of the chunk, shape `[B, n, hidden]`.
    ///   - positionDeltas: The position deltas the drafter applies to the chunk.
    func append(tokens: MLXArray, hiddenStates: MLXArray, positionDeltas: MLXArray?) {
        let tokens = normalizedMTPTokenBatch(tokens)
        let count = tokens.dim(-1)
        guard count > 0 else { return }
        restartIfPending()
        let leadingRows = hiddenStates[0..., ..<(count - 1), 0...]
        let entryTokens = boundaryHidden == nil ? tokens[0..., 1...] : tokens
        let entryHidden =
            boundaryHidden.map { concatenated([$0, leadingRows], axis: 1) } ?? leadingRows
        if isIntact, entryTokens.dim(-1) > 0 {
            isIntact = drafter.appendDrafterState(
                target: target, tokens: entryTokens, targetHidden: entryHidden,
                positionDeltas: positionDeltas, state: &state, sampler: mtpDrafterSeedSampler)
        }
        // Only the final segment's seed starts the first round, and an unused seed would keep
        // this chunk's graph alive.
        state.dropSeed()
        let boundary = hiddenStates[0..., (count - 1)..., 0...]
        boundaryHidden = boundary
        fedTokenCount += count
        asyncEval(state.cache.flatMap(\.state) + [boundary])
    }

    /// Starts the drafter state empty at ``pendingRestartPosition`` before the first chunk, so the
    /// chunks append to an empty cache. When the entries cannot be removed, no chunk reaches the
    /// drafter state.
    private func restartIfPending() {
        guard let position = pendingRestartPosition else { return }
        pendingRestartPosition = nil
        if !state.restart(at: position) {
            isIntact = false
        }
    }
}
