// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// The caches of a hybrid model at one position, kept so that a later turn can
/// go back to that position.
///
/// An attention cache rewinds to any earlier position, but a recurrent cache
/// (the linear layers of Qwen 3.5) holds one state that sums every token it
/// saw, and it cannot rewind. A rotating cache (a sliding-window layer) rewinds
/// only until its window wraps, which a later prefill can do. The checkpoint
/// thus keeps a copy of each cache that can lose its rewind, and nothing for
/// any other cache: a restore trims that cache back to the checkpoint. A
/// variance-normalized cache trims exactly only inside its raw tail, thus the
/// checkpoint keeps that tail alone (``VarianceNormalizedKVCache/Checkpoint``),
/// and a restore keeps the completed tiles of the live cache before it.
///
/// The rule applies to each child of a ``CacheList`` on its own. A layer of
/// Inkling 2 with global attention beside its convolutions thus copies the
/// convolutions alone.
///
/// A copy shares the arrays of the live cache. MLX does not write into an array
/// that another array still holds, thus a copy keeps the state of the
/// checkpoint while the live caches move on. A rotating cache copy keeps only
/// its configured history (``RotatingKVCache/copyForCheckpoint()``), so it does
/// not pin the rows a multi-token prefill adds past the window.
///
/// `ChatSession` and the executor of `MLXFoundationModels` both keep
/// checkpoints. Each one takes a checkpoint at the end of the last message of a
/// prompt (see ``boundaryProbeText``), because the generation prompt that
/// follows is the region a next render writes again.
package struct PromptCacheCheckpoint {

    /// The text of the user message that a caller adds to the messages of a
    /// prompt to find the end of the last message. The render of the messages
    /// plus this message parts from the prompt where the generation prompt
    /// starts. The text does not matter: the render parts before it.
    package static let boundaryProbeText = "."

    /// The tokens the caches represented at the checkpoint, in order.
    package let tokens: [Int]

    /// What a restore needs for one cache: a layer, or a child of a ``CacheList``.
    enum Saved {
        /// A trim takes the cache back to the checkpoint.
        case trim
        /// A copy of a cache that cannot rewind.
        case copy(KVCache)
        /// The raw tail of a variance-normalized cache.
        case tile(VarianceNormalizedKVCache.Checkpoint)

        /// The bytes this cache holds in one place: on a worker, or in the memory of this
        /// process. A copy of a remote cache lives on its worker; a copy of a local cache and
        /// the tail of a tile live in this process.
        ///
        /// - Parameter onWorker: true for the bytes on a worker, false for the bytes of this
        ///   process.
        /// - Returns: the bytes this cache holds in that place.
        func bytes(onWorker: Bool) -> Int {
            switch self {
            case .trim: 0
            case .copy(let copy): copy.residentByteCount(onWorker: onWorker)
            case .tile(let checkpoint): onWorker ? 0 : checkpoint.retainedBytes
            }
        }

        /// The arrays this cache holds in the memory of this process.
        var arrays: [MLXArray] {
            switch self {
            case .trim: []
            case .copy(let copy): copy.innerState()
            case .tile(let checkpoint): checkpoint.innerState()
            }
        }

        /// The sum of ``bytes(onWorker:)`` over `copies`.
        ///
        /// - Parameters:
        ///   - copies: what a restore needs, one for each cache.
        ///   - onWorker: true for the bytes on a worker, false for the bytes of this process.
        /// - Returns: the bytes the caches hold in that place.
        static func bytes(of copies: [Saved], onWorker: Bool) -> Int {
            copies.reduce(0) { $0 + $1.bytes(onWorker: onWorker) }
        }

        /// The cache that stands at the checkpoint, made from `cache`, or nil when `cache`
        /// cannot go back there.
        ///
        /// - Parameters:
        ///   - cache: the live cache. A trim and a tile change it.
        ///   - position: the number of tokens at the checkpoint.
        func restored(onto cache: KVCache, at position: Int) -> KVCache? {
            switch self {
            case .copy(let copy):
                return copy.copy()
            case .tile(let checkpoint):
                guard let tiles = cache as? VarianceNormalizedKVCache,
                    tiles.canRestore(checkpoint)
                else { return nil }
                tiles.restore(checkpoint)
                return tiles
            case .trim:
                return rewindPromptCache([cache], to: position) ? cache : nil
            }
        }
    }

    /// What a restore needs for each of ``leaves(of:)``, in that order.
    let copies: [Saved]

    /// The model state the prefill left at the checkpoint, or nil.
    package let state: LMOutput.State?

    /// A compacted copy of the MTP drafter continuation at the checkpoint (see
    /// ``MTPDrafterContinuation/compacted()``), or nil when the caller gave
    /// none or gave one that does not end at the checkpoint.
    package let drafterContinuation: MTPDrafterContinuation?

    /// The bytes the copies, `state` and the drafter continuation hold in the
    /// memory of this process.
    package let byteCount: Int

    /// The arrays the copies, `state` and the drafter continuation hold in the memory of this
    /// process.
    package var heldArrays: [MLXArray] {
        copies.flatMap(\.arrays) + (state?.arrays ?? []) + (drafterContinuation?.heldArrays ?? [])
    }

    /// The bytes the copies of remote caches hold on their worker. A copy of a remote cache
    /// is a cache of its own there, beside the live cache it was taken from.
    package let workerByteCount: Int

    /// Takes a checkpoint of `caches`, which represent `tokens`.
    ///
    /// - Parameters:
    ///   - caches: the live caches, one for each layer of the model.
    ///   - tokens: the tokens `caches` represents.
    ///   - state: the model state the prefill left at this position, or nil.
    ///   - drafterContinuation: the live MTP drafter continuation at this
    ///     position, or nil. The checkpoint keeps a compacted copy of it, so
    ///     the live one can move on, and only when it is aligned with
    ///     `tokens`: a restore must never hand a drafter a state of another
    ///     position.
    /// - Returns: nil when no cache can lose its rewind, because then a rewind
    ///   serves every later render and a checkpoint adds nothing, or when a
    ///   cache does not stand at the end of `tokens`.
    package init?(
        caches: [KVCache], tokens: [Int], state: LMOutput.State?,
        drafterContinuation: MTPDrafterContinuation? = nil
    ) {
        guard Self.applies(to: caches), caches.allSatisfy({ $0.offset == tokens.count }) else {
            return nil
        }
        self.init(
            tokens: tokens,
            copies: Self.leaves(of: caches).map { Self.saved($0, at: tokens.count) },
            state: state,
            drafterContinuation: drafterContinuation.flatMap { continuation in
                continuation.isAligned(
                    withMainTokenCount: tokens.count, drafterID: continuation.drafterID)
                    ? continuation.compacted() : nil
            })
    }

    /// Makes the checkpoint of parts that all stand at the end of `tokens`.
    init(
        tokens: [Int], copies: [Saved], state: LMOutput.State?,
        drafterContinuation: MTPDrafterContinuation?
    ) {
        self.tokens = tokens
        self.copies = copies
        self.state = state
        self.drafterContinuation = drafterContinuation
        self.byteCount =
            Saved.bytes(of: copies, onWorker: false)
            + (state?.residentByteCount ?? 0) + (drafterContinuation?.byteCount ?? 0)
        self.workerByteCount = Saved.bytes(of: copies, onWorker: true)
    }

    /// A copy of the drafter continuation this checkpoint keeps, which a
    /// restore hands to the generation that resumes the drafter `drafterID`
    /// here.
    ///
    /// Forks share a checkpoint, and a generation writes into the drafter
    /// caches it resumes. A restore thus hands out a copy, and the checkpoint
    /// keeps its own continuation for the next restore.
    ///
    /// - Parameter drafterID: the identity of the drafter of the generation.
    /// - Returns: the copy, or nil when the checkpoint keeps no continuation or
    ///   keeps one that the drafter `drafterID` cannot resume at this
    ///   checkpoint. The drafter then cold-starts here.
    package func drafterContinuation(resumableBy drafterID: MTPDrafterID)
        -> MTPDrafterContinuation?
    {
        guard let drafterContinuation,
            drafterContinuation.isAligned(withMainTokenCount: tokens.count, drafterID: drafterID)
        else {
            return nil
        }
        return drafterContinuation.copy()
    }

    /// Whether a model has a layer that cannot rewind, thus whether a
    /// checkpoint can serve it.
    ///
    /// A ``CacheRewindLossDescribing`` model answers itself. Any other model
    /// makes fresh caches, which this function reads.
    ///
    /// - Parameter model: the model to ask.
    /// - Returns: `true` for a hybrid or sliding-window model.
    package static func applies(to model: any LanguageModel) -> Bool {
        if let describing = model as? CacheRewindLossDescribing {
            return describing.cachesCanLoseRewind
        }
        guard let caches = try? model.newCache(parameters: nil) else { return false }
        return applies(to: caches)
    }

    /// Whether `caches` holds a cache that cannot rewind, or can stop being able
    /// to, thus whether a checkpoint can serve them.
    ///
    /// - Parameter caches: one cache for each layer of the model.
    /// - Returns: `true` for the caches of a hybrid or sliding-window model.
    package static func applies(to caches: [KVCache]) -> Bool {
        leaves(of: caches).contains(where: canLoseRewind)
    }

    /// Whether `caches` can lose a rewind while they take `positions` more
    /// tokens, thus whether a pass that feeds that many needs checkpoints.
    ///
    /// A rotating cache whose window the pass cannot wrap still rewinds after
    /// it, and a checkpoint would only cost a copy.
    ///
    /// - Parameters:
    ///   - caches: the live caches, one for each layer of the model.
    ///   - positions: the most tokens the pass can add, prompt and generation.
    /// - Returns: `true` when some cache cannot rewind after the pass.
    package static func applies(to caches: [KVCache], adding positions: Int) -> Bool {
        caches.contains { !$0.isTrimmable(after: positions) }
    }

    /// The caches a checkpoint handles one by one: each layer, or each child of
    /// a layer that is a ``CacheList``.
    static func leaves(of caches: [KVCache]) -> [KVCache] {
        KVCacheTree.leaves(in: caches, includingAuxiliary: true).map(\.cache)
    }

    /// Whether `cache` cannot rewind now or can stop being able to: a cache with
    /// a window (``KVCache/maxSize``, as a rotating cache reports it) rewinds
    /// until its window wraps, a recurrent or convolution cache (an
    /// ``ArraysCache``) rewinds at most inside its rollback, and a
    /// variance-normalized cache rewinds exactly only inside its raw tail. A
    /// remote cache answers for the layers it holds on its worker.
    ///
    /// It reads no ``KVCache/isTrimmable(after:)``, which a cache may answer
    /// with a side effect for the width of a pass it is asked about.
    private static func canLoseRewind(_ cache: KVCache) -> Bool {
        if let remote = cache as? RemoteKVCache {
            return remote.status.canLoseRewind
        }
        return !cache.isTrimmable || cache.maxSize != nil || cache is ArraysCache
            || cache is VarianceNormalizedKVCache
    }

    /// What a restore of `cache` to `position`, where it stands now, needs.
    ///
    /// A child of a ``CacheList`` that the model does not feed stands elsewhere,
    /// and no trim takes it back to `position`: the checkpoint copies it.
    private static func saved(_ cache: KVCache, at position: Int) -> Saved {
        switch cache {
        case _ where cache.offset != position:
            .copy(cache.copy())
        case let tiles as VarianceNormalizedKVCache:
            .tile(tiles.checkpoint())
        case let rotating as RotatingKVCache:
            .copy(rotating.copyForCheckpoint())
        case _ where canLoseRewind(cache):
            .copy(cache.copy())
        default:
            .trim
        }
    }

    /// What a restore of `cache` to the earlier `position` needs, taken from a
    /// copy of `cache` that goes back there.
    ///
    /// - Returns: what a restore needs, or nil when the copy cannot go back.
    static func saved(rewinding cache: KVCache, to position: Int) -> Saved? {
        guard canLoseRewind(cache) else { return .trim }
        let rewound = cache.copy()
        return rewindPromptCache([rewound], to: position) ? saved(rewound, at: position) : nil
    }

    /// Whether this checkpoint can serve `promptTokens`: the prompt starts with
    /// the tokens of the checkpoint and has at least one token more to feed.
    ///
    /// - Parameter promptTokens: the whole rendered prompt.
    /// - Returns: `true` when a restore can serve the prompt.
    package func serves(_ promptTokens: [Int]) -> Bool {
        promptTokens.count > tokens.count && promptTokens.starts(with: tokens)
    }

    /// Takes `caches` back to this checkpoint.
    ///
    /// A cache that cannot rewind is replaced by a copy of its checkpoint copy,
    /// thus the checkpoint itself stays as it is. Any other cache is trimmed
    /// back to the checkpoint.
    ///
    /// - Parameter caches: the live caches, one for each layer of the model.
    /// - Returns: the caches at the checkpoint, or nil when a cache did not land
    ///   on the checkpoint and the caller must build new ones.
    package func restored(onto caches: [KVCache]) -> [KVCache]? {
        restored(from: caches) { $0 }
    }

    /// The caches at this checkpoint, made from copies, thus neither `caches`
    /// nor this checkpoint changes.
    ///
    /// A cache that cannot rewind is a copy of its checkpoint copy, as in
    /// ``restored(onto:)``. Any other cache is a copy of the live cache
    /// (``KVCache/checkedCopy()``), trimmed back to the checkpoint.
    ///
    /// - Parameter caches: the live caches, one for each layer of the model.
    /// - Returns: the caches at the checkpoint, or nil when a cache did not land
    ///   on the checkpoint.
    /// - Throws: the error of the copy of a ``RemoteKVCache`` on its worker.
    package func restoredCopy(of caches: [KVCache]) throws -> [KVCache]? {
        try restored(from: caches) { try $0.checkedCopy() }
    }

    /// The caches at this checkpoint, made from `caches`.
    ///
    /// - Parameters:
    ///   - caches: the live caches, one for each layer of the model.
    ///   - target: gives the cache a trim or a tile may change, from the live
    ///     one. A copy never reads the live cache, thus it asks for none.
    private func restored(
        from caches: [KVCache], onto target: (KVCache) throws -> KVCache
    ) rethrows -> [KVCache]? {
        let leaves = Self.leaves(of: caches)
        guard leaves.count == copies.count else { return nil }
        var restored: [KVCache] = []
        for (leaf, saved) in zip(leaves, copies) {
            let live =
                switch saved {
                case .copy: leaf
                case .tile, .trim: try target(leaf)
                }
            guard let cache = saved.restored(onto: live, at: tokens.count) else { return nil }
            restored.append(cache)
        }
        return KVCacheTree.replacingLeaves(of: caches, with: restored)
    }

    /// Feeds `tokens` into `caches` in forward passes, the way a prefill does,
    /// and gives the model state the last pass left.
    ///
    /// A caller feeds the prompt up to a checkpoint with this function, takes
    /// the checkpoint, and leaves the rest of the prompt to the prefill of the
    /// generation.
    ///
    /// - Parameters:
    ///   - tokens: the tokens to feed, which follow what `caches` holds.
    ///   - caches: the live caches, one for each layer of the model.
    ///   - state: the model state to seed the first pass with, or nil.
    ///   - model: the model that feeds the caches.
    ///   - prefill: cuts the tokens into forward passes, in steps of the
    ///     ``LanguageModel/defaultPrefillStepSize`` of `model` when it sets no
    ///     step size, and never above the
    ///     ``LanguageModel/maximumPrefillStepSize`` of `model`.
    ///   - drafterFeed: takes the target hidden rows of each forward pass into
    ///     an MTP drafter, or nil. The returned state then holds none of the
    ///     values the model emits for the drafter.
    /// - Returns: the model state the last pass left.
    /// - Throws: `CancellationError` when the task is cancelled between two
    ///   forward passes.
    package static func prefill(
        _ tokens: [Int], into caches: [KVCache], state: LMOutput.State?,
        model: any LanguageModel, prefill: PrefillParameters,
        drafterFeed: MTPDrafterPrefillFeed? = nil
    ) throws -> LMOutput.State? {
        var state = state
        let forward = { (range: Range<Int>) in
            let chunk = MLXArray(Array(tokens[range])).expandedDimensions(axis: 0)
            let chunkState = drafterFeed.map { (state ?? LMOutput.State()).feeding($0) } ?? state
            // The logits are never read, thus the model may skip all but the last row.
            let output = model.nextTokenLogits(
                LMInput.Text(tokens: chunk), cache: caches, state: chunkState)
            chunkState?.feedMTPPrefillChunk(tokens: chunk, output: output)
            state = drafterFeed == nil ? output.state : output.state?.withoutMTPExchange
            asyncEval(decodeStepState(of: caches))
        }
        let chunked = try prefill.forEachChunk(
            total: tokens.count, reserving: 0, defaultStepSize: model.defaultPrefillStepSize,
            maximumStepSize: model.maximumPrefillStepSize, forward)
        if chunked < tokens.count {
            forward(chunked ..< tokens.count)
        }
        eval(decodeStepState(of: caches))
        return state
    }

    /// Feeds `uncommittedTokens` and then the prompt from `start` up to
    /// `boundary` into `caches`, and takes a checkpoint there.
    ///
    /// - Parameters:
    ///   - boundary: the index of the prompt where the checkpoint goes.
    ///   - promptTokens: the whole rendered prompt of the pass.
    ///   - representedTokens: the tokens the caches represent once the pass has
    ///     fed the whole prompt. A protocol rule can keep generated tokens here
    ///     that the render does not hold.
    ///   - start: the leading prompt tokens the caches already hold.
    ///   - uncommittedTokens: the tokens the previous generation returned and
    ///     the caches miss, which a splice feeds ahead of the prompt (see
    ///     ``PromptCacheReuse/uncommittedTokens``). They go in the same forward
    ///     passes as the prompt tokens.
    ///   - caches: the live caches, one for each layer of the model.
    ///   - state: the model state to seed the first forward pass with, or nil.
    ///   - model: the model that feeds the caches.
    ///   - prefill: cuts the tokens into forward passes.
    ///   - drafterFeed: the feed of an MTP drafter that stands at `start`, or
    ///     nil. The fed tokens go into the drafter too, so the drafter
    ///     continuation stands at `boundary` and the checkpoint keeps it.
    ///   - realize: runs after the feed and before the checkpoint, and gives
    ///     the caches to checkpoint, or nil to checkpoint `caches`. A cache
    ///     plan whose conversion must run before a checkpoint (see
    ///     ``KVCachePlan/requiresRealizedCheckpoint``) applies it here.
    /// - Returns: the model state the fed tokens left, the checkpoint at
    ///   `boundary`, which is nil when a cache did not stand there, and the live
    ///   drafter continuation at `boundary`, which is nil without a feed or
    ///   when a chunk did not reach the drafter. Nil when `boundary` is not
    ///   after `start` or not before the end of the prompt: the caches hold
    ///   that position already, or only the prefill of the generation reaches
    ///   it.
    /// - Throws: `CancellationError` when the task is cancelled between two
    ///   forward passes.
    package static func prefillToCheckpoint(
        at boundary: Int, of promptTokens: [Int], representing representedTokens: [Int],
        from start: Int, after uncommittedTokens: [Int] = [], into caches: [KVCache],
        state: LMOutput.State?, model: any LanguageModel, prefill: PrefillParameters,
        drafterFeed: MTPDrafterPrefillFeed? = nil,
        realize: (() throws -> [KVCache])? = nil
    ) throws -> (
        state: LMOutput.State?, checkpoint: PromptCacheCheckpoint?,
        drafterContinuation: MTPDrafterContinuation?
    )? {
        guard boundary > start, boundary < promptTokens.count else { return nil }
        let fedState = try Self.prefill(
            uncommittedTokens + promptTokens[start ..< boundary], into: caches, state: state,
            model: model, prefill: prefill, drafterFeed: drafterFeed)
        let drafterContinuation = drafterFeed?.continuation
        let checkpoint = PromptCacheCheckpoint(
            caches: try realize?() ?? caches,
            tokens: Array(representedTokens.dropLast(promptTokens.count - boundary)),
            state: fedState, drafterContinuation: drafterContinuation)
        return (fedState, checkpoint, drafterContinuation)
    }

    /// The index of `prompt` where its last message ends: the start of the
    /// generation prompt that the chat template writes after it.
    ///
    /// A chat template writes a generation prompt after the last message (Qwen
    /// 3.8: `<think>\n`), and a next render can write the same assistant turn
    /// in a different form (`<think>\n\n</think>`). The next render thus parts
    /// from the cached tokens inside the generation prompt, where the recurrent
    /// caches of a hybrid model cannot rewind. A checkpoint at the end of the
    /// last message serves that render.
    ///
    /// The index is the prefix that `prompt` shares with a render of
    /// `messages` plus one user message with the text ``boundaryProbeText``
    /// (the full probe). With no generation prompt, the index is the end of
    /// `prompt`.
    ///
    /// The full probe costs as much as the render of `prompt`, thus this
    /// function renders the full probe only when it must. When the last
    /// message is a user message, it finds the tail that the generation prompt
    /// writes from a small sample conversation (see
    /// ``generationPromptTail(ofSample:of:render:)``). When `prompt` ends with that
    /// tail, the index is the start of the tail. Else, and when the last
    /// message is not a user message, it renders the full probe.
    ///
    /// - Parameters:
    ///   - prompt: the prepared prompt of `messages`.
    ///   - messages: the chat messages `prompt` renders from.
    ///   - render: renders messages the way `prompt` was rendered, with the
    ///     same template variables and tools.
    /// - Returns: the index, or nil when `render` throws. A template can refuse
    ///   two user messages after each other, and then the pass takes no
    ///   checkpoint at the end of the last message.
    package static func lastMessageEnd(
        of prompt: LMInput, messages: [Chat.Message],
        render: ([Chat.Message]) async throws -> LMInput
    ) async -> Int? {
        let sampleTokens =
            messages.last?.role == .user
            ? await renderedSample(of: messages, render: render) : nil
        return await lastMessageEnd(
            of: prompt.text.tokens.asArray(Int.self), messages: messages,
            sampleTokens: sampleTokens, render: render)
    }

    /// The index of `promptTokens` where its leading system messages end: the
    /// prefix it shares with a render of those messages plus one user message
    /// with the text ``boundaryProbeText``.
    ///
    /// A checkpoint there serves every conversation that starts with the same
    /// instructions and tools, such as a fork with a new history.
    ///
    /// - Parameters:
    ///   - promptTokens: the tokens of the prepared prompt of `messages`.
    ///   - messages: the chat messages the prompt renders from.
    ///   - render: renders messages the way the prompt was rendered.
    /// - Returns: the index, or nil when `messages` does not start with a
    ///   system message followed by another message, or when `render` throws.
    package static func leadingSystemEnd(
        of promptTokens: [Int], messages: [Chat.Message],
        render: ([Chat.Message]) async throws -> LMInput
    ) async -> Int? {
        guard startsWithSystemBeforeAnotherMessage(messages) else { return nil }
        return leadingSystemEnd(
            of: promptTokens, messages: messages,
            sampleTokens: await renderedSample(of: messages, render: render))
    }

    /// The index of `prompt` where its leading system messages end, and the
    /// index where its last message ends: ``leadingSystemEnd(of:messages:render:)``
    /// and ``lastMessageEnd(of:messages:render:)`` from one render of the
    /// sample conversation that both read (see ``renderedSample(of:render:)``).
    ///
    /// - Parameters:
    ///   - prompt: the prepared prompt of `messages`.
    ///   - messages: the chat messages `prompt` renders from.
    ///   - render: renders messages the way `prompt` was rendered, with the
    ///     same template variables and tools.
    /// - Returns: the two indexes. Each one is nil where the function of its
    ///   own gives nil.
    package static func leadingSystemAndLastMessageEnds(
        of prompt: LMInput, messages: [Chat.Message],
        render: ([Chat.Message]) async throws -> LMInput
    ) async -> (leadingSystemEnd: Int?, lastMessageEnd: Int?) {
        let promptTokens = prompt.text.tokens.asArray(Int.self)
        let hasLeadingSystem = startsWithSystemBeforeAnotherMessage(messages)
        let endsWithUser = messages.last?.role == .user
        let sampleTokens =
            hasLeadingSystem || endsWithUser
            ? await renderedSample(of: messages, render: render) : nil
        let leadingSystemEnd = leadingSystemEnd(
            of: promptTokens, messages: messages, sampleTokens: sampleTokens)
        let lastMessageEnd = await lastMessageEnd(
            of: promptTokens, messages: messages, sampleTokens: endsWithUser ? sampleTokens : nil,
            render: render)
        return (leadingSystemEnd, lastMessageEnd)
    }

    /// The index of `promptTokens` where its leading system messages end, as
    /// ``leadingSystemEnd(of:messages:render:)`` finds it, from a render of the
    /// sample conversation made already.
    ///
    /// - Parameters:
    ///   - promptTokens: the tokens of the prepared prompt of `messages`.
    ///   - messages: the chat messages the prompt renders from.
    ///   - sampleTokens: the render of the sample conversation of `messages`
    ///     (see ``renderedSample(of:render:)``), or nil when that render threw.
    /// - Returns: the index, or nil when `messages` does not start with a
    ///   system message followed by another message, or when `sampleTokens`
    ///   is nil.
    private static func leadingSystemEnd(
        of promptTokens: [Int], messages: [Chat.Message], sampleTokens: [Int]?
    ) -> Int? {
        guard startsWithSystemBeforeAnotherMessage(messages), let sampleTokens else {
            return nil
        }
        return commonPrefixLength(of: promptTokens, and: sampleTokens)
    }

    /// The index of `promptTokens` where its last message ends, as
    /// ``lastMessageEnd(of:messages:render:)`` finds it.
    ///
    /// - Parameters:
    ///   - promptTokens: the tokens of the prepared prompt of `messages`.
    ///   - messages: the chat messages the prompt renders from.
    ///   - sampleTokens: the render of the sample conversation of `messages`
    ///     when the last message is a user message, or nil.
    ///   - render: renders messages the way the prompt was rendered.
    /// - Returns: the index, or nil when `render` throws.
    private static func lastMessageEnd(
        of promptTokens: [Int], messages: [Chat.Message], sampleTokens: [Int]?,
        render: ([Chat.Message]) async throws -> LMInput
    ) async -> Int? {
        if let sampleTokens,
            let tail = await generationPromptTail(
                ofSample: sampleTokens, of: messages, render: render),
            promptTokens.suffix(tail.count).elementsEqual(tail)
        {
            return promptTokens.count - tail.count
        }
        return await probedLastMessageEnd(of: promptTokens, messages: messages, render: render)
    }

    /// Whether `messages` starts with system messages that another message
    /// follows, thus whether a prompt of them has leading instructions to end.
    private static func startsWithSystemBeforeAnotherMessage(_ messages: [Chat.Message]) -> Bool {
        let system = leadingSystemMessages(of: messages)
        return !system.isEmpty && system.count < messages.count
    }

    /// The system messages `messages` starts with: its leading instructions.
    private static func leadingSystemMessages(
        of messages: [Chat.Message]
    ) -> ArraySlice<Chat.Message> {
        messages.prefix { $0.role == .system }
    }

    /// The small sample conversation of `messages`: its leading system
    /// messages and one user message with the text ``boundaryProbeText``.
    private static func sampleConversation(of messages: [Chat.Message]) -> [Chat.Message] {
        Array(leadingSystemMessages(of: messages)) + [.user(boundaryProbeText)]
    }

    /// The tokens of the render of the sample conversation of `messages`
    /// (see ``sampleConversation(of:)``).
    ///
    /// A render of the leading system messages plus one user message parts
    /// from a prompt of the same system messages where those messages end,
    /// thus the prefix the two share is the end of the leading instructions.
    ///
    /// - Parameters:
    ///   - messages: the chat messages of the prompt.
    ///   - render: renders messages the way the prompt was rendered.
    /// - Returns: the tokens, or nil when `render` throws.
    private static func renderedSample(
        of messages: [Chat.Message], render: ([Chat.Message]) async throws -> LMInput
    ) async -> [Int]? {
        try? await render(sampleConversation(of: messages)).text.tokens.asArray(Int.self)
    }

    /// The index of `promptTokens` where its last message ends, from a render
    /// of `messages` plus one user message with the text ``boundaryProbeText``:
    /// the prefix that render and `promptTokens` share.
    ///
    /// - Parameters:
    ///   - promptTokens: the tokens of the prepared prompt of `messages`.
    ///   - messages: the chat messages the prompt renders from.
    ///   - render: renders messages the way the prompt was rendered.
    /// - Returns: the index, or nil when `render` throws.
    private static func probedLastMessageEnd(
        of promptTokens: [Int], messages: [Chat.Message],
        render: ([Chat.Message]) async throws -> LMInput
    ) async -> Int? {
        guard let probe = try? await render(messages + [.user(boundaryProbeText)]) else {
            return nil
        }
        return commonPrefixLength(of: promptTokens, and: probe.text.tokens.asArray(Int.self))
    }

    /// The tokens that a render writes after the end of the last message when
    /// that message is a user message: the generation prompt, from the point
    /// where one more user message parts from it.
    ///
    /// The function reads the render of the small sample conversation of the
    /// prompt (see ``sampleConversation(of:)``). The full probe of that sample
    /// gives the end of its last message, and the tokens after that end are
    /// the tail. The sample is small, thus its two renders cost little.
    ///
    /// The tail serves only a conversation whose last message is a user
    /// message. One more user message does not change how a template such as
    /// Qwen 3.8 renders the messages before it then. After a tool message, the
    /// Qwen 3.8 template can render the reasoning of a past assistant turn in
    /// a different way, thus the caller must render the full probe.
    ///
    /// - Parameters:
    ///   - sampleTokens: the render of the sample conversation of `messages`.
    ///   - messages: the chat messages of the prompt, whose last message is a
    ///     user message.
    ///   - render: renders messages the way the prompt was rendered.
    /// - Returns: the tail, or nil when `render` throws.
    private static func generationPromptTail(
        ofSample sampleTokens: [Int], of messages: [Chat.Message],
        render: ([Chat.Message]) async throws -> LMInput
    ) async -> [Int]? {
        guard
            let end = await probedLastMessageEnd(
                of: sampleTokens, messages: sampleConversation(of: messages), render: render)
        else {
            return nil
        }
        return Array(sampleTokens[end...])
    }
}

/// The checkpoints a session keeps of its caches, and the choice of the one a
/// new prompt goes back to.
package struct PromptCacheCheckpoints {

    /// The checkpoints of the last pass, in the order the session took them.
    private var checkpoints: [PromptCacheCheckpoint] = []

    /// Whether the last pass answered a tool message.
    private var lastPassAnsweredTool = false

    /// The checkpoints of the last pass that answered a user message, kept
    /// through the tool steps that follow it.
    ///
    /// A template such as Qwen3 drops the reasoning of every reply after the
    /// last user message when it renders the next user turn. That render thus
    /// parts from the ledger inside the first reply of a tool loop, and only a
    /// checkpoint of the pass before that reply can serve it.
    private var turn: [PromptCacheCheckpoint] = []

    /// The checkpoint at the end of the leading system messages, which outlives
    /// the other checkpoints while each prompt starts with it.
    private(set) var leading: PromptCacheCheckpoint?

    /// Creates an empty set.
    package init() {}

    /// Keeps `checkpoint` as the checkpoint at the end of the leading system
    /// messages.
    package mutating func setLeading(_ checkpoint: PromptCacheCheckpoint?) {
        leading = checkpoint
    }

    /// Forgets every checkpoint but the leading one, and that one too when
    /// `promptTokens` does not start with it.
    package mutating func removeAllButLeading(servingPrompt promptTokens: [Int]) {
        beginPass(servingPrompt: promptTokens, answeringTool: false)
    }

    /// Forgets the checkpoints a new pass replaces.
    ///
    /// A pass that answers a tool message keeps the checkpoints of the last
    /// pass that answered a user message, while `promptTokens` starts with
    /// them, and drops those of the tool step before it: the next step
    /// rewrites the call that step made. Any other pass keeps only the leading
    /// checkpoint. The leading checkpoint is dropped too when `promptTokens`
    /// does not start with it.
    ///
    /// - Parameters:
    ///   - promptTokens: the whole rendered prompt of the new pass.
    ///   - answeringTool: whether the new pass answers a tool message.
    package mutating func beginPass(servingPrompt promptTokens: [Int], answeringTool: Bool) {
        if answeringTool {
            if !lastPassAnsweredTool {
                turn = checkpoints
            }
            turn.removeAll { !$0.serves(promptTokens) }
        } else {
            turn.removeAll()
        }
        checkpoints.removeAll()
        lastPassAnsweredTool = answeringTool
        if let leading, !leading.serves(promptTokens) {
            self.leading = nil
        }
    }

    /// Adds `checkpoint` to the set.
    ///
    /// - Parameter checkpoint: the checkpoint to keep, or nil when the session
    ///   could not take one, which adds nothing.
    package mutating func append(_ checkpoint: PromptCacheCheckpoint?) {
        if let checkpoint {
            checkpoints.append(checkpoint)
        }
    }

    /// Every checkpoint: those of the last user turn that a tool loop keeps,
    /// those of the last pass in the order the session took them, then the
    /// leading one.
    package var all: [PromptCacheCheckpoint] {
        turn + checkpoints + [leading].compactMap { $0 }
    }

    /// Forgets every checkpoint.
    package mutating func removeAll() {
        checkpoints.removeAll()
        turn.removeAll()
        lastPassAnsweredTool = false
        leading = nil
    }

    /// The longest checkpoint that `promptTokens` starts with, thus the one
    /// that leaves the fewest tokens to feed.
    ///
    /// - Parameter promptTokens: the whole rendered prompt.
    /// - Returns: the checkpoint, or nil when none serves the prompt.
    package func longest(serving promptTokens: [Int]) -> PromptCacheCheckpoint? {
        all
            .filter { $0.serves(promptTokens) }
            .max { $0.tokens.count < $1.tokens.count }
    }
}

/// A model that knows whether its caches can lose their rewind without making
/// fresh caches, which ``PromptCacheCheckpoint/applies(to:)`` would otherwise
/// make for it. A model whose caches live in a worker conforms, because
/// fresh caches cost it a round trip to every rank.
package protocol CacheRewindLossDescribing {

    /// Whether some cache of the model cannot rewind, or can stop being able to:
    /// what ``PromptCacheCheckpoint/applies(to:)`` answers for the fresh caches
    /// of the model, or `false` when the model cannot make them.
    var cachesCanLoseRewind: Bool { get }
}
