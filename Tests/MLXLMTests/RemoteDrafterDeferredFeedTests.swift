// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLXLMCommon

/// The drafter of rank 0 takes the tokens of the plain forwards of a handle only when a round
/// drafts: a plain forward keeps its tokens and their target hidden rows, and the first round
/// that drafts catches the drafter up, so its drafts are those of a drafter fed at each forward.
///
/// The model is the target of the tiny Qwen 3.5 fixture, whose drafter copies the target.
@Suite("The drafter of rank 0 takes plain forwards when a round drafts", .serialized)
struct RemoteDrafterDeferredFeedTests {

    /// The tokens of the prompt the first forward runs.
    private static let prompt: [Int32] = [3, 14, 15, 9, 2, 6, 5, 35]

    /// The tokens a plain decode feeds after the prompt, one forward each.
    private static let plainStretch: [Int32] = [4, 6, 9]

    /// The token a round after a plain stretch starts from.
    private static let roundToken: Int32 = 2

    /// The token the first round of a two-turn test starts from.
    private static let firstTurnRoundToken: Int32 = 4

    /// The plain suffix the second turn of a two-turn test feeds to its copy.
    private static let secondTurnSuffix: [Int32] = [9, 2]

    /// The token the round of the second turn of a two-turn test starts from.
    private static let secondTurnRoundToken: Int32 = 6

    /// The positions a trim inside the plain stretch drops.
    private static let trimmedCount = 2

    /// The most drafts of each round.
    private static let draftLimit = 3

    /// The tokens a drafter whose feed defers at most this many tokens catches up on.
    private static let smallFeedDeferralLimit = 4

    /// The cache handle of a test.
    private static let cache = RemoteCacheID(rawValue: 7)

    /// The handle a two-turn test copies ``cache`` to.
    private static let copiedCache = RemoteCacheID(rawValue: 8)

    /// The request every test begins.
    private static let request = RemoteRequestID(rawValue: 1)

    /// A worker over a new fixture whose rank 0 holds a counting drafter.
    private struct Worker {

        /// The target the worker runs.
        let target: Qwen35TextModel

        /// The drafter the counting drafter keeps the state and the drafts of.
        let baseDrafter: Qwen35MTPDraftModel

        /// The drafter of rank 0, which counts the tokens it takes.
        let drafter: CountingDrafter

        /// The executor of rank 0.
        let executor: RemoteModelExecutor

        /// Makes a worker over `target`, or over the target of a new fixture when it is nil,
        /// whose rank 0 holds the drafter of a new fixture.
        ///
        /// - Parameter target: The target, or nil for the target of the fixture.
        init(target: Qwen35TextModel? = nil) throws {
            let fixture = try Qwen35MTPFixture()
            self.target = target ?? fixture.target
            baseDrafter = fixture.drafter
            drafter = CountingDrafter(wrapping: fixture.drafter)
            executor = RemoteModelExecutor(
                model: self.target,
                configuration: .init(vocabularySize: Qwen35MTPFixture.vocabularySize),
                drafter: drafter)
        }

        /// Runs `ops` from the first sequence, and returns the reply of each.
        ///
        /// - Parameter ops: The ops.
        /// - Returns: The replies, in the order of the ops.
        func run(_ ops: [RemoteModelOp]) throws -> [RemoteModelReply] {
            try ops.enumerated().map { index, op in
                try executor.handle(
                    RemoteModelRequest(
                        requestID: RemoteDrafterDeferredFeedTests.request,
                        sequence: UInt64(index + 1), op: op))
            }
        }
    }

    /// The ops that begin a request, make ``cache``, prefill ``prompt`` and decode
    /// ``plainStretch`` into it, one plain forward per token.
    private static let plainDecode: [RemoteModelOp] =
        [.begin, .newCache(cache), .forward(tokens: prompt, cache: cache, logits: .lastPosition)]
        + plainStretch.map { .forward(tokens: [$0], cache: cache, logits: .lastPosition) }

    /// A round of `cache` from `token` that rewinds no drafts.
    private static func round(of cache: RemoteCacheID, token: Int32) -> RemoteModelOp {
        .speculate(
            RemoteDraftRound(
                cache: cache, token: token, rejectedCount: 0, draftLimit: draftLimit,
                minimumDraftProbability: 0))
    }

    /// The drafts of a drafted `reply`, or nil for another reply.
    private static func drafts(of reply: RemoteModelReply?) -> [Int32]? {
        guard case .drafted(_, let drafts, _) = reply else { return nil }
        return drafts
    }

    /// The drafts a drafter prefilled over `tokens` in one pass proposes for a round from
    /// `token`, as a local MTP generation drafts after a prompt of `tokens`.
    ///
    /// - Parameters:
    ///   - tokens: The tokens the target cache holds.
    ///   - token: The token the round starts from.
    ///   - target: The target.
    ///   - drafter: The drafter.
    /// - Returns: The drafts.
    private static func referenceDrafts(
        after tokens: [Int32], from token: Int32, target: Qwen35TextModel,
        drafter: Qwen35MTPDraftModel
    ) throws -> [Int32] {
        let hidden = try targetHidden(of: tokens, target: target)
        let drafting = RemoteDrafting(drafter: drafter, target: target)
        var state = drafter.makeState(parameters: nil)
        drafter.prepareDrafterState(
            target: target, promptTokens: MLXArray(tokens)[.newAxis],
            targetHidden: hidden, firstBonus: MLXArray([token]), positionDeltas: nil,
            state: &state, sampler: mtpDrafterSeedSampler)
        return drafter.draftBlock(
            target: target, lastToken: MLXArray([token]),
            lastHidden: hidden[0..., (-1)..., 0...], sharedKV: [:], positionDeltas: nil,
            queryOffset: tokens.count, blockSize: draftLimit + 1, state: &state,
            sampler: drafting.draftSampler
        ).flattened().asType(.int32).asArray(Int32.self)
    }

    /// The target hidden row of each of `tokens`, from one forward over a new cache.
    ///
    /// - Parameters:
    ///   - tokens: The tokens.
    ///   - target: The target.
    /// - Returns: The rows, shape `[1, tokens, hidden]`.
    private static func targetHidden(of tokens: [Int32], target: Qwen35TextModel) throws
        -> MLXArray
    {
        var emitting = LMOutput.State()
        emitting[mtpEmitFlagKey] = true
        let output = target(
            LMInput.Text(tokens: MLXArray(tokens)[.newAxis]),
            cache: try target.newCache(parameters: nil), state: emitting)
        return try #require(output.state?[mtpLastHiddenStatesKey])
    }

    // MARK: - Plain forwards

    @Test("a plain decode feeds the drafter no token")
    func aPlainDecodeFeedsTheDrafterNoToken() throws {
        let worker = try Worker()

        _ = try worker.run(Self.plainDecode)

        #expect(worker.drafter.appendedTokenCount == 0)
    }

    @Test("a round after a plain decode drafts as a drafter prefilled over the held tokens")
    func aRoundAfterAPlainDecodeDraftsAsAPrefilledDrafter() throws {
        let worker = try Worker()

        let replies = try worker.run(
            Self.plainDecode + [Self.round(of: Self.cache, token: Self.roundToken)])

        #expect(
            Self.drafts(of: replies.last)
                == (try Self.referenceDrafts(
                    after: Self.prompt + Self.plainStretch, from: Self.roundToken,
                    target: worker.target, drafter: worker.baseDrafter)))
    }

    @Test("a round after a trim inside a plain decode drafts as a drafter of the kept tokens")
    func aRoundAfterATrimInsideAPlainDecodeDraftsAsADrafterOfTheKeptTokens() throws {
        // A recurrent layer cannot trim, thus the target holds attention layers alone.
        let worker = try Worker(target: Qwen35AttentionOnlyTarget.make())
        let kept = Self.prompt + Self.plainStretch.dropLast(Self.trimmedCount)

        let replies = try worker.run(
            Self.plainDecode + [
                .trim(Self.cache, count: Self.trimmedCount),
                Self.round(of: Self.cache, token: Self.roundToken),
            ])

        #expect(
            Self.drafts(of: replies.last)
                == (try Self.referenceDrafts(
                    after: kept, from: Self.roundToken, target: worker.target,
                    drafter: worker.baseDrafter)))
    }

    // MARK: - Prompt-cache reuse

    @Test("a round on a copy after a speculative turn and a plain suffix drafts warm")
    func aRoundOnACopyAfterASpeculativeTurnAndAPlainSuffixDraftsWarm() throws {
        let worker = try Worker()
        let firstTurn = try worker.run(
            [
                .begin, .newCache(Self.cache),
                .forward(tokens: Self.prompt, cache: Self.cache, logits: .lastPosition),
                Self.round(of: Self.cache, token: Self.firstTurnRoundToken),
            ])
        let firstDrafts = try #require(Self.drafts(of: firstTurn.last))
        let secondTurnOps: [RemoteModelOp] = [
            .copy(Self.cache, into: Self.copiedCache),
            .forward(tokens: Self.secondTurnSuffix, cache: Self.copiedCache, logits: .lastPosition),
            Self.round(of: Self.copiedCache, token: Self.secondTurnRoundToken),
        ]

        let secondTurn = try secondTurnOps.enumerated().map { index, op in
            try worker.executor.handle(
                RemoteModelRequest(
                    requestID: Self.request, sequence: UInt64(firstTurn.count + index + 1), op: op))
        }

        let held = Self.prompt + [Self.firstTurnRoundToken] + firstDrafts + Self.secondTurnSuffix
        #expect(
            Self.drafts(of: secondTurn.last)
                == (try Self.referenceDrafts(
                    after: held, from: Self.secondTurnRoundToken, target: worker.target,
                    drafter: worker.baseDrafter)))
    }

    // MARK: - The deferral limit

    @Test("a plain forward that reaches the deferral limit catches the drafter up")
    func aPlainForwardThatReachesTheDeferralLimitCatchesTheDrafterUp() throws {
        let fixture = try Qwen35MTPFixture()
        let drafter = CountingDrafter(wrapping: fixture.drafter)
        var track = RemoteDrafterTrack(
            drafting: RemoteDrafting(drafter: drafter, target: fixture.target),
            feedDeferralLimit: Self.smallFeedDeferralLimit)

        track.didForward(
            Self.prompt, at: 0,
            hidden: try Self.targetHidden(of: Self.prompt, target: fixture.target))

        #expect(drafter.appendedTokenCount == Self.prompt.count - 1)
    }

    @Test("a round after a catch-up at the deferral limit drafts as a prefilled drafter")
    func aRoundAfterACatchUpAtTheDeferralLimitDraftsAsAPrefilledDrafter() throws {
        let fixture = try Qwen35MTPFixture()
        var track = RemoteDrafterTrack(
            drafting: RemoteDrafting(drafter: fixture.drafter, target: fixture.target),
            feedDeferralLimit: Self.smallFeedDeferralLimit)
        track.didForward(
            Self.prompt, at: 0,
            hidden: try Self.targetHidden(of: Self.prompt, target: fixture.target))

        let drafts = track.propose(
            after: Self.roundToken, rejectedCount: 0, draftLimit: Self.draftLimit,
            minimumDraftProbability: 0, position: Self.prompt.count)

        #expect(
            drafts
                == (try Self.referenceDrafts(
                    after: Self.prompt, from: Self.roundToken, target: fixture.target,
                    drafter: fixture.drafter)))
    }
}

/// A resumable drafter that keeps the state and the drafts of a Qwen MTP drafter, and counts
/// the tokens each append of its state takes.
private final class CountingDrafter: Module, ResumableMTPDrafterModel {

    /// The Qwen MTP drafter whose state and drafts this drafter keeps.
    private let base: Qwen35MTPDraftModel

    /// The tokens the appends of the drafter state took, in all.
    private(set) var appendedTokenCount = 0

    var maximumBlockSize: Int? { base.maximumBlockSize }
    var requiresSharedTargetKV: Bool { base.requiresSharedTargetKV }
    var requiresPromptPrefill: Bool { base.requiresPromptPrefill }
    var requiresGreedySampling: Bool { base.requiresGreedySampling }
    var targetLayerIds: [Int]? { base.targetLayerIds }
    var drafterID: MTPDrafterID { base.drafterID }
    var hiddenSize: Int? { base.hiddenSize }

    /// - Parameter base: The Qwen MTP drafter whose state and drafts this drafter keeps.
    init(wrapping base: Qwen35MTPDraftModel) {
        self.base = base
    }

    func validateCompatibility(with target: any LanguageModel) throws {
        try base.validateCompatibility(with: target)
    }

    func makeState(parameters: GenerateParameters?) -> MTPDrafterState {
        base.makeState(parameters: parameters)
    }

    func appendDrafterState(
        target: any LanguageModel, tokens: MLXArray, targetHidden: MLXArray,
        positionDeltas: MLXArray?, state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> Bool {
        appendedTokenCount += tokens.dim(-1)
        return base.appendDrafterState(
            target: target, tokens: tokens, targetHidden: targetHidden,
            positionDeltas: positionDeltas, state: &state, sampler: sampler)
    }

    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        base.draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: sharedKV,
            positionDeltas: positionDeltas, queryOffset: queryOffset, blockSize: blockSize,
            sampler: sampler)
    }

    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray {
        base.draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: sharedKV,
            positionDeltas: positionDeltas, queryOffset: queryOffset, blockSize: blockSize,
            state: &state, sampler: sampler)
    }
}
