// Copyright © 2026 Apple Inc.

import Foundation
import MLX

private let clusterDecodeLogger = MLXLogger(label: "cluster-decode-iterator")

/// Generator of tokens on a ``ClusterLanguageModel`` whose rank 0 samples them: each op is one
/// ``RemoteModelOp/decode(_:)`` of several steps, whose reply carries token ids, not logits.
///
/// A stream decodes here when the worker runs the op and the app has nothing to do between the
/// logits and the token: no log probabilities, and no logit processor but the suppressed tokens
/// (``make(input:model:cacheStorage:parameters:components:)`` decides). Rank 0 then draws with
/// the sampler the app would draw with, from the same keys for a seeded sampler (see
/// ``RemoteSampling``), so the stream writes the tokens a ``TokenIterator`` writes.
///
/// An op runs only as many steps as the cache can rewind. A worker of
/// ``RemoteModelProtocol/decodeRewindVersion`` or later keeps checkpoints of the steps of an op
/// on a recurrent layer, so an op on a hybrid cache runs as many steps as it keeps checkpoints
/// (``RemoteCacheStatus/decodeRewindLimit``). On an older worker such a cache runs
/// one step per op, which still saves the logits and the sampling in the app but keeps one round
/// trip per token.
///
/// As a ``TokenIterator``, the iterator returns a token only after a forward fed it, and holds
/// the last token it sampled until the next op feeds it. The tokens an op fed stay in the caches
/// of the worker before the consumer takes them. When the generation ends,
/// ``finalizeGeneration()`` trims the fed tokens the consumer did not take, so the cache then
/// holds the prompt and each emitted token, as the token ledger of a prompt cache expects.
package struct ClusterDecodeTokenIterator: TokenIteratorProcessing {

    /// The steps of one op once the generation decodes: one round trip to the worker per this
    /// many tokens. The last op of a generation can run up to this many steps less one past
    /// its end, which ``finalizeGeneration()`` trims.
    package static let defaultStepsPerOp = 8

    /// The model whose worker samples.
    private let model: ClusterLanguageModel

    /// The one remote cache of the generation.
    private let remote: RemoteKVCache

    /// The cache and its timeline.
    private let cacheStorage: KVCacheStorage

    /// The logit processor of the stream: nil, or the mask of the suppressed tokens, which rank
    /// 0 applies. It learns of the prompt and of the end of the generation.
    var processor: LogitProcessor?

    /// The sampler rank 0 samples with, at the first draw of the stream.
    private let sampling: RemoteSampling

    /// The draws the stream took: one per sampled token.
    private var drawCount: UInt64 = 0

    /// Whether the end of the generation takes the last token back out of the caches.
    var withholdsLastToken = false

    /// The maximum number of tokens to generate, or `nil` for no limit.
    package let maxTokens: Int?

    /// The steps of each op after the first.
    private let stepsPerOp: Int

    /// Wall-clock time spent priming the cache with the prompt before the first generated token.
    package var promptPrefillTime: TimeInterval = 0

    /// The tokens the generation returned.
    package private(set) var tokenCount = 0

    /// The tokens the next op feeds: the tail of the prompt, then the last token sampled, which
    /// no forward fed.
    private var nextFeed: [Int32] = []

    /// Whether ``nextFeed`` holds a sampled token, which the consumer takes once an op fed it,
    /// rather than the tail of the prompt.
    private var nextFeedIsSampled = false

    /// The fed tokens of the last op that the consumer has yet to take, and the next to take.
    private var pendingTokens: [Int] = []
    private var pendingIndex = 0

    /// Whether an op failed, which ends the generation.
    private var failed = false

    /// The cadence that returns the freed buffers of the MLX pool to the system.
    private var bufferPoolClearing = GenerationBufferPoolClearing()

    /// The iterator of a stream that samples on rank 0 of `model`, after its prefill, or nil
    /// when the stream cannot: `model` is no ``ClusterLanguageModel``, its worker does not run
    /// ``RemoteModelOp/decode(_:)``, the stream asks for log probabilities, or a logit processor
    /// other than the suppressed tokens shapes its logits.
    ///
    /// - Parameters:
    ///   - input: The prompt, or the suffix of the prompt that the cache does not hold.
    ///   - model: The model of the generation.
    ///   - cacheStorage: Gives the cache of `model` and its timeline; called only for a stream
    ///     that samples on rank 0.
    ///   - parameters: The generation parameters.
    ///   - components: Optional behavioral components, e.g. a custom ``LogitProcessor``.
    /// - Returns: The iterator, or nil.
    /// - Throws: The error of the parameters, of the cache, or of the prefill.
    package static func make(
        input: LMInput, model: any LanguageModel, cacheStorage: () throws -> KVCacheStorage,
        parameters: GenerateParameters, components: GenerationComponents
    ) throws -> ClusterDecodeTokenIterator? {
        guard let cluster = model as? ClusterLanguageModel, cluster.workerCapabilities.runsDecode,
            parameters.logProbabilities == nil
        else { return nil }
        let processor = components.logitProcessor(parameters: parameters, model: model)
        guard processor == nil || processor is SuppressTokensProcessor else { return nil }
        let sampling = RemoteSampling(
            parameters: parameters, suppressedTokens: suppressedTokenIds(for: model),
            drawIndex: 0)
        guard RemoteDecodeStep.maximumTokenCount(sampling: sampling) > 0 else { return nil }
        try components.validate(parameters: parameters)
        return try ClusterDecodeTokenIterator(
            input: input, model: cluster, cacheStorage: cacheStorage(), processor: processor,
            sampling: sampling, maxTokens: parameters.maxTokens, prefill: parameters.prefill)
    }

    /// Prefills `input` on the worker and samples the first token on rank 0.
    ///
    /// - Parameters:
    ///   - input: The prompt, or the suffix of the prompt that the cache does not hold.
    ///   - model: The cluster model.
    ///   - cacheStorage: The cache of `model` and its timeline.
    ///   - processor: The logit processor of the stream: nil or the suppressed tokens.
    ///   - sampling: The sampler of the stream, at its first draw.
    ///   - maxTokens: The maximum number of tokens to generate, or `nil` for no limit.
    ///   - prefill: The prefill parameters.
    ///   - stepsPerOp: The steps of each op after the first.
    /// - Throws: ``ClusterModelError/foreignCache`` for a cache `model` did not make, or the
    ///   error of the prefill.
    init(
        input: LMInput, model: ClusterLanguageModel, cacheStorage: KVCacheStorage,
        processor: LogitProcessor?, sampling: RemoteSampling, maxTokens: Int?,
        prefill: PrefillParameters, stepsPerOp: Int = defaultStepsPerOp
    ) throws {
        let cacheStorage = try cacheStorage.plan.validated(cacheStorage)
        self.model = model
        self.remote = try model.remoteCache(of: cacheStorage.cache)
        self.cacheStorage = cacheStorage
        self.processor = processor
        self.sampling = sampling
        self.maxTokens = maxTokens
        self.stepsPerOp = Swift.min(stepsPerOp, RemoteModelProtocol.maximumDecodeStepCount)

        let prefillStart = Date.timeIntervalSinceReferenceDate
        try prepare(input, prefill: prefill)
        promptPrefillTime = Date.timeIntervalSinceReferenceDate - prefillStart
    }

    /// Prefills the prompt, and samples the first token with an op of one step.
    private mutating func prepare(_ input: LMInput, prefill: PrefillParameters) throws {
        processor?.prompt(input.text.tokens)
        prefill.prefix?(cacheStorage.processedTokenCount)
        let prepared = try model.prepare(
            input, cache: cacheStorage.cache, state: nil, prefill: prefill)
        cacheStorage.commitPrefill(
            of: input, result: prepared, role: "ClusterLanguageModel.prepare")
        guard case .tokens(let rest) = prepared else {
            throw ClusterModelError.unexpectedReply(
                op: "prepare", reply: "the logits of a prompt, which a cluster model never gives")
        }
        let tail = rest.tokens.flattened().asType(.int32).asArray(Int32.self)
        nextFeed = try feedingAllButTheLastChunk(of: tail)
        runOp(stepCount: 1)
        let total = input.text.tokens.size
        prefill.progress?(total, total)
        // A local generation converts its caches here, after the prompt.
        try cacheStorage.plan.applyAndValidate(to: cacheStorage)
        try model.checkFailure()
    }

    /// Feeds every token of `tail` but those the first op carries, and returns those.
    ///
    /// - Parameter tail: The tokens of the prompt the caller still has to run.
    /// - Returns: The last tokens of `tail`, as many as an op carries.
    /// - Throws: The error of the forward.
    private func feedingAllButTheLastChunk(of tail: [Int32]) throws -> [Int32] {
        let carried = Swift.min(tail.count, RemoteDecodeStep.maximumTokenCount(sampling: sampling))
        let fed = Array(tail.dropLast(carried))
        if !fed.isEmpty {
            _ = try remote.forward(fed, logits: .none)
            cacheStorage.commitProcessedTokens(fed.count)
        }
        return Array(tail.suffix(carried))
    }

    /// The next token: a token the last op left, or the first of a new op. `nil` at the token
    /// limit, and after an op failed.
    ///
    /// - Returns: The token, or `nil`.
    package mutating func next() -> Int? {
        guard !isAtTokenLimit, !failed else { return nil }
        if pendingIndex == pendingTokens.count {
            autoreleasepool { runOp(stepCount: nextStepCount) }
        }
        guard pendingIndex < pendingTokens.count else { return nil }
        let token = pendingTokens[pendingIndex]
        pendingIndex += 1
        tokenCount += 1
        bufferPoolClearing.clearPoolIfDue(tokenCount: tokenCount)
        return token
    }

    /// Un-counts the most recently emitted token.
    package mutating func discardGeneratedToken() {
        tokenCount -= 1
    }

    /// The steps of the next op: ``stepsPerOp``, no more than the token limit leaves. One for the
    /// op that feeds the first token, which the consumer waits on: the op returns its tokens
    /// together, thus each step after its first would delay the first token. One while
    /// a layer of the cache waits to convert, so the caches convert after the same step a local
    /// generation converts them after; and no more than the cache can rewind, so that
    /// ``finalizeGeneration()`` can rewind the steps the consumer does not take and no op leaves
    /// a token the ledger would not name.
    private var nextStepCount: Int {
        guard tokenCount > 0, !remote.status.awaitsQuantization else { return 1 }
        let steps =
            maxTokens.map { Swift.max(1, Swift.min(stepsPerOp, $0 - tokenCount)) }
            ?? stepsPerOp
        guard steps > 1 else { return 1 }
        return (2 ... steps).last { canRewindOp(appending: nextFeed.count + $0 - 1) } ?? 1
    }

    /// Whether the cache can rewind the steps of an op that appends `positions` positions: through
    /// the checkpoints of a worker that keeps them on a recurrent layer, else by a trim.
    ///
    /// - Parameter positions: The positions the op would append.
    /// - Returns: The answer the worker reported.
    private func canRewindOp(appending positions: Int) -> Bool {
        model.workerCapabilities.rewindsDecodeSteps
            ? remote.isDecodeRewindable(after: positions) : remote.isTrimmable(after: positions)
    }

    /// Runs one op of `stepCount` steps on the worker, and fills the pending buffer with the
    /// tokens it fed: the sampled token it fed first, then each token it sampled but the last,
    /// which the next op feeds.
    private mutating func runOp(stepCount: Int) {
        pendingTokens.removeAll(keepingCapacity: true)
        pendingIndex = 0
        guard
            let tokens = model.decode(
                on: remote, feeding: nextFeed, stepCount: stepCount,
                sampling: sampling.at(drawIndex: drawCount)),
            let last = tokens.last
        else {
            failed = true
            return
        }
        cacheStorage.commitProcessedTokens(nextFeed.count + tokens.count - 1)
        // A local generation converts its caches after each step.
        cacheStorage.plan.apply(to: cacheStorage)
        drawCount += UInt64(tokens.count)
        pendingTokens = ((nextFeedIsSampled ? nextFeed : []) + tokens.dropLast()).map(Int.init)
        nextFeed = [last]
        nextFeedIsSampled = true
    }
}

extension ClusterDecodeTokenIterator: LastTokenWithholdingIterator {

    /// Trims the fed tokens the consumer did not take from the caches of every rank, and the last
    /// token it took when the stream withholds it: each token was fed before it was returned.
    mutating func finalizeGeneration() {
        defer { processor?.finalizeGeneration() }
        let discarded = pendingTokens.count - pendingIndex
        pendingTokens.removeLast(discarded)
        guard !failed else { return }
        let trimmed = cacheStorage.trimTail(
            of: remote, discarded: discarded, andLastToken: withholdsLastToken && tokenCount > 0)
        if trimmed < discarded {
            assertionFailure("The worker trimmed \(trimmed) of \(discarded) decoded tokens")
            clusterDecodeLogger.error(
                "The worker trimmed \(trimmed) of \(discarded) decoded tokens; the cache holds "
                    + "positions no token ledger names, and the prompt cache drops it")
        }
    }
}

extension ClusterDecodeTokenIterator: GenerationCacheProviding {

    /// The cache of the generation.
    package var generationCache: [KVCache] { cacheStorage.cache }
}
