// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// Runs grammar-constrained generation with fast-forward token support.
///
/// When the grammar forces deterministic tokens (e.g. JSON structural
/// characters `{`, `}`, `,`, `:`), they're fed through the model one at
/// a time to update the KV cache. Each pass uses the optimized T_q=1
/// Metal kernel.
///
/// The loop overlaps grammar mask computation (CPU) with the model forward
/// pass (GPU). After committing a token, the grammar state is ready for the
/// next mask computation. We compute it while the GPU processes the forward
/// pass, hiding the ~50us CPU cost behind the 10-100ms GPU latency.
///
/// This is a self-contained loop that has direct access to the grammar state
/// and can inject fast-forwarded tokens into both the output stream and the
/// KV cache.
///
/// With an MTP drafter the loop speculates (see `GuidedSpeculation`, and
/// `GuidedClusterSpeculation` for a cluster target) and writes the output plain
/// decoding writes.
public enum GuidedGenerationLoop {

    /// Runs the guided generation loop, yielding text deltas through `emit`.
    ///
    /// Overlaps grammar mask computation with GPU forward passes: after
    /// committing a token, the next mask is computed on the CPU while the
    /// model forward pass runs on the GPU.
    ///
    /// - Parameters:
    ///   - input: Prepared model input (prompt already tokenized)
    ///   - context: Model context (model, tokenizer, configuration)
    ///   - constraint: The xgrammar constraint (must have `fastForward: true`)
    ///   - maxTokens: Maximum tokens to generate
    ///   - completionReserve: Number of tokens before maxTokens at which closing
    ///     bias activates. When `tokenCount >= maxTokens - completionReserve`,
    ///     the bias nudges sampling toward JSON-closing tokens.
    ///   - hardReserve: Number of tokens before maxTokens at which a *hard*
    ///     closing zone activates: closing tokens are forced and all others
    ///     suppressed (plus an EOS penalty), more aggressively than
    ///     `completionReserve`'s soft nudge. Defaults to 0, which disables it.
    ///   - vocabSize: Number of tokens in the grammar's vocabulary. May differ
    ///     from the model's logit dimension (e.g. added special tokens beyond
    ///     the embedding size). Used to correctly interpret the grammar bitmask.
    ///   - kvCache: Typed KV-cache capacity and compression configuration. Prefer
    ///     this over the legacy scalar quantization parameters.
    ///   - kvBits: Bit width for KV-cache quantization, or nil to disable. When
    ///     set, the KV cache is quantized after each forward pass to reduce
    ///     memory use, mirroring the unconstrained `TokenIterator`. nil is a
    ///     no-op, so models that don't quantize are unaffected.
    ///   - kvGroupSize: Group size for KV-cache quantization (default 64, matching
    ///     `GenerateParameters`). Only used when `kvBits` is non-nil.
    ///   - quantizedKVStart: Token offset at which quantization begins (default 0).
    ///     Only used when `kvBits` is non-nil.
    ///   - closingBias: Pre-computed logit bias array favoring closing tokens
    ///     (from `ClosingTokenBias.compute`). Nil disables forced completion.
    ///   - whitespaceBias: Pre-computed negative logit bias array penalizing
    ///     whitespace-only tokens (from `WhitespaceTokenBias.compute`). Nil
    ///     disables whitespace suppression.
    ///   - whitespaceTokenIDs: Set of token IDs classified as whitespace-only.
    ///     Used by the run tracker to detect consecutive whitespace runs.
    ///   - stringTokens: The tokens that move the JSON string state, with the
    ///     string-closing tokens (``JSONStringTokens/stringClosingTokenIDs``)
    ///     the hard zone prefers inside an open string (from
    ///     `JSONStringTokens.compute`). Nil computes them from the tokenizer of
    ///     `context` when the generation has a hard zone and a `closingBias`;
    ///     a caller that caches them per tokenizer passes them. `.empty` turns
    ///     the preference off.
    ///   - diagnosticLog: When true, flush the grammar constraint's diagnostic
    ///     logs after the run completes. Defaults to false.
    ///   - logitProcessor: Optional processor, such as
    ///     `GenerateParameters.processor()` for repetition, presence and
    ///     frequency penalties. It processes the raw logits before the grammar
    ///     mask. As in `TokenIterator`, `didSample` sees every sampled token,
    ///     including a stop token, and `didEmit` every token in the output.
    ///     Fast-forward tokens get both calls but are not processed or sampled.
    ///   - logitSampler: Sampler applied to the masked logits, such as
    ///     `GenerateParameters.sampler()` for temperature, top-p, top-k and
    ///     min-p. Nil samples greedily.
    ///   - prefill: Prompt prefill parameters (step size, chunking strategy,
    ///     progress callback). Defaults to no step size, which lets the model
    ///     prefill with its own default step, and balanced chunking.
    ///   - emit: Callback for each text delta. Return `false` to stop.
    /// - Returns: Total number of tokens generated (including FF tokens).
    /// - Throws: `GuidedGenerationError.incompleteOutput` if maxTokens is
    ///   exhausted before the grammar reaches a stop state.
    ///   `GuidedGenerationError.prematureEOS` if the model emits EOS
    ///   before the grammar accepts. The failure a `ClusterLanguageModel`
    ///   keeps, for example `ClusterModelError.memberLost`, at the first
    ///   forward after it failed.
    @discardableResult
    public static func run(
        input: LMInput,
        context: ModelContext,
        constraint: GrammarConstraint,
        maxTokens: Int,
        vocabSize: Int,
        kvCache: KVCacheConfiguration? = nil,
        kvBits: Int? = nil,
        kvGroupSize: Int = 64,
        quantizedKVStart: Int = 0,
        completionReserve: Int = 64,
        hardReserve: Int = 0,
        closingBias: MLXArray? = nil,
        whitespaceBias: MLXArray? = nil,
        whitespaceTokenIDs: Set<Int> = [],
        stringTokens: JSONStringTokens? = nil,
        diagnosticLog: Bool = false,
        logitProcessor: (any LogitProcessor)? = nil,
        logitSampler: (any LogitSampler)? = nil,
        prefill: PrefillParameters = .init(),
        emit: (String) -> Bool
    ) throws -> Int {
        try run(
            input: input, context: context, constraint: constraint, maxTokens: maxTokens,
            vocabSize: vocabSize, kvCache: kvCache, kvBits: kvBits, kvGroupSize: kvGroupSize,
            quantizedKVStart: quantizedKVStart, completionReserve: completionReserve,
            hardReserve: hardReserve, closingBias: closingBias, whitespaceBias: whitespaceBias,
            whitespaceTokenIDs: whitespaceTokenIDs, stringTokens: stringTokens,
            diagnosticLog: diagnosticLog,
            logitProcessor: logitProcessor, logitSampler: logitSampler,
            prefill: prefill, speculation: nil, emit: emit)
    }

    /// Runs the guided generation loop, speculating with the MTP drafter of `speculation`
    /// when the target can verify its rounds in place, or with the drafter rank 0 of a cluster
    /// target holds.
    ///
    /// The generation continues the cache a caller carries, when it carries one: `input` is
    /// then the rest of the prompt, after the tokens that cache holds. The prefill feeds a
    /// drafter of this process the hidden rows of each prompt chunk, from the drafter
    /// continuation of the carried cache when it stands where the cache ends, and from a cold
    /// drafter state there otherwise. Rank 0 of a cluster target feeds its drafter itself. The
    /// generation gives what it leaves to `handOff`: the model state of its prefill with the
    /// drafter continuation at the end of the prompt, and then the tokens it counted with the
    /// caches of its target, which hold the prompt and every token a forward fed, and the drafter
    /// continuation a drafter of this process finalized where those caches end. The output is
    /// the output of plain guided decoding up to a near tie, where a batched verify and a
    /// one-token forward order the two best logits of a decision apart: see
    /// ``GuidedSpeculation`` and ``GuidedClusterSpeculation``. A drafter that cannot draft for the
    /// target, or a target that cannot verify in place, leaves the generation to plain decoding,
    /// and the generation records why on its diagnostic sink, which the response metadata reads.
    ///
    /// A caller's processor or sampler decodes plainly: the MTP round verifies its drafts
    /// greedily, and its output is the output of plain greedy decoding only, up to a near tie.
    ///
    /// - Parameters:
    ///   - speculation: The MTP drafter of the generation, or `nil` for plain decoding.
    ///   - bufferPoolClearing: The cadence that clears the MLX pool as tokens are emitted.
    ///   - carried: The cache an earlier generation left, which this one continues, or `nil`
    ///     for a new cache.
    ///   - handOff: Receives what the generation leaves for the prompt cache of the caller.
    ///   - Other parameters: As ``run(input:context:constraint:maxTokens:vocabSize:kvCache:kvBits:kvGroupSize:quantizedKVStart:completionReserve:hardReserve:closingBias:whitespaceBias:whitespaceTokenIDs:stringTokens:diagnosticLog:logitProcessor:logitSampler:prefill:emit:)``
    ///     takes them.
    /// - Returns: Total number of tokens generated (including FF tokens).
    /// - Throws: As the plain overload throws.
    @discardableResult
    package static func run(
        input: LMInput,
        context: ModelContext,
        constraint: GrammarConstraint,
        maxTokens: Int,
        vocabSize: Int,
        kvCache: KVCacheConfiguration? = nil,
        kvBits: Int? = nil,
        kvGroupSize: Int = 64,
        quantizedKVStart: Int = 0,
        completionReserve: Int = 64,
        hardReserve: Int = 0,
        closingBias: MLXArray? = nil,
        whitespaceBias: MLXArray? = nil,
        whitespaceTokenIDs: Set<Int> = [],
        stringTokens: JSONStringTokens? = nil,
        diagnosticLog: Bool = false,
        logitProcessor: (any LogitProcessor)? = nil,
        logitSampler: (any LogitSampler)? = nil,
        prefill: PrefillParameters = .init(),
        speculation: MTPSpeculation?,
        bufferPoolClearing: GenerationBufferPoolClearing = GenerationBufferPoolClearing(),
        carried: GuidedCarriedCache? = nil,
        handOff: GuidedCacheHandOff = GuidedCacheHandOff(),
        emit: (String) -> Bool
    ) throws -> Int {
        let parameters = GenerateParameters(
            kvCache: kvCache, kvBits: kvBits, kvGroupSize: kvGroupSize,
            quantizedKVStart: quantizedKVStart)
        var target = try GuidedTarget(
            model: context.model, parameters: parameters, carried: carried)
        let speculation = logitProcessor == nil && logitSampler == nil ? speculation : nil
        let drafter = GuidedSpeculation.drafter(of: speculation, for: &target)
        var feed: MTPDrafterPrefillFeed?
        if case .local = drafter {
            feed = speculation?.prefillFeed(
                target: context.model, parameters: parameters,
                cachePosition: target.cacheStorage.processedTokenCount,
                continuation: carried?.drafterContinuation)
        }
        let prefilled = try target.prefill(
            input, parameters: prefill, drafterFeed: feed)
        handOff.prefillDidEnd(target.state) {
            promptEndContinuation(of: feed, prefilled: prefilled)
        }
        let logitDim = prefilled.logits.shape[prefilled.logits.ndim - 1]
        let rules = GuidedDecisionRules(
            constraint: constraint, maxTokens: maxTokens, vocabSize: vocabSize,
            logitDim: logitDim,
            stopTokenIDs: buildStopTokenIDs(
                tokenizer: context.tokenizer, configuration: context.configuration),
            unknownTokenID: context.tokenizer.unknownTokenId,
            completionReserve: completionReserve, hardReserve: hardReserve,
            closingBias: closingBias, whitespaceBias: whitespaceBias,
            whitespaceTokenIDs: whitespaceTokenIDs,
            stringTokens: stringTokens
                ?? (hardReserve > 0 && closingBias != nil
                    ? JSONStringTokens.compute(tokenizer: context.tokenizer) : .empty))

        return try withoutActuallyEscaping(emit) { emit in
            var decoder = try GuidedDecoder(
                rules: rules, tokenizer: context.tokenizer, diagnosticLog: diagnosticLog,
                bufferPoolClearing: bufferPoolClearing, logitProcessor: logitProcessor,
                logitSampler: logitSampler, prompt: input.text.tokens, emit: emit)
            defer { decoder.finalizeProcessor() }
            var drafterContinuation: MTPDrafterContinuation?
            if decoder.hasBudget {
                let first = try decoder.decide(from: prefilled.logits)
                handOff.firstDecisionDidEnd()
                if let first {
                    drafterContinuation = try decode(
                        from: first, drafter: drafter, speculation: speculation, feed: feed,
                        prefilled: prefilled, decoder: &decoder, target: &target)
                }
            }
            handOff.generationDidEnd(
                GuidedGeneratedCache(
                    countedTokens: decoder.countedTokens, cache: target.cache,
                    drafterContinuation: drafterContinuation))
            return try decoder.finish()
        }
    }

    /// The MTP drafter continuation at the end of the prompt a prefill fed `feed`: the state
    /// its chunks left, extended over the segment of the final forward.
    ///
    /// - Parameters:
    ///   - feed: The feed the prefill chunks went through, or `nil`.
    ///   - prefilled: What the prefill gave.
    /// - Returns: The continuation, or `nil` without a feed, or when the final forward gave no
    ///   segment or no hidden rows.
    private static func promptEndContinuation(
        of feed: MTPDrafterPrefillFeed?, prefilled: GuidedPrefill
    ) -> MTPDrafterContinuation? {
        guard let feed, let segmentTokens = prefilled.segmentTokens,
            let segmentHidden = prefilled.segmentHidden
        else { return nil }
        return feed.promptEndContinuation(
            finalSegment: segmentTokens, segmentHidden: segmentHidden,
            positionDeltas: prefilled.positionDeltas)
    }

    /// Decodes the rest of a generation from `first`, the tokens its first decision feeds the
    /// target: speculating with `drafter` when it can, and plainly otherwise.
    ///
    /// - Parameters:
    ///   - first: The tokens of the first decision, which no forward fed yet.
    ///   - drafter: The drafter of the generation, or `nil` for plain decoding.
    ///   - speculation: The speculation of the generation, or `nil`.
    ///   - feed: The feed the prefill chunks went through, or `nil`.
    ///   - prefilled: What the prefill gave.
    ///   - decoder: The decisions and the output of the generation.
    ///   - target: The target.
    /// - Returns: The MTP drafter continuation at the end of the caches of the target, which a
    ///   drafter of this process leaves when it speculated to the end of the generation, or
    ///   `nil`. Rank 0 of a cluster target keeps the state of its own drafter.
    /// - Throws: `CancellationError`, the failure of a forward of a cluster target, or the error
    ///   of the matcher.
    private static func decode(
        from first: [Int32], drafter: GuidedDrafter?, speculation: MTPSpeculation?,
        feed: MTPDrafterPrefillFeed?, prefilled: GuidedPrefill, decoder: inout GuidedDecoder,
        target: inout GuidedTarget
    ) throws -> MTPDrafterContinuation? {
        switch drafter {
        case .cluster(var speculating):
            try speculating.decode(from: first, decoder: &decoder, target: target)
        case .local(let drafter):
            if let speculation,
                var speculating = GuidedSpeculation(
                    speculation: speculation, drafter: drafter, feed: feed,
                    prefill: prefilled, firstFeed: first, target: target)
            {
                return try speculating.decode(from: first, decoder: &decoder, target: &target)
            }
            try decodePlainly(from: first, decoder: &decoder, target: &target)
        case nil:
            try decodePlainly(from: first, decoder: &decoder, target: &target)
        }
        return nil
    }

    /// Decodes the rest of a generation one token per decision, from `pending`, the tokens the
    /// last decision feeds the target.
    ///
    /// Each forward runs on the GPU while the CPU computes the grammar mask of the next
    /// decision.
    ///
    /// - Parameters:
    ///   - pending: The tokens of the last decision, which no forward fed yet.
    ///   - decoder: The decisions and the output of the generation.
    ///   - target: The target.
    /// - Throws: `CancellationError`, the failure of a forward of a cluster target
    ///   (``GuidedTarget/checkFailure()``), or the error of the matcher.
    static func decodePlainly(
        from pending: [Int32], decoder: inout GuidedDecoder, target: inout GuidedTarget
    ) throws {
        var feed = pending
        while true {
            let logits = try target.feedOneAtATime(feed)
            // Kick off GPU computation, and compute the next mask and its array on the CPU
            // while the GPU runs the forward pass.
            asyncEval(logits)
            try decoder.advance()
            eval(logits)
            guard decoder.hasBudget, let next = try decoder.decide(from: logits) else { return }
            feed = next
        }
    }

    // MARK: - Internal (visible for testing)

    /// The tokens a guided decision feeds the target: the decided token, then the tokens the
    /// grammar fast-forwarded after it.
    ///
    /// The target's cache thus holds every token the generation emits, and each later decision
    /// reads logits conditioned on all of them. An MTP round feeds the same tokens for each of
    /// its drafts, so its output stays the output of plain decoding.
    ///
    /// - Parameters:
    ///   - sampled: The decided token.
    ///   - fastForward: The tokens the grammar forced after it.
    /// - Returns: The tokens of the next forward, the decided token first.
    static func modelFeed(sampled: Int32, fastForward: [Int32]) -> [Int32] {
        [sampled] + fastForward
    }

    /// The set of token ids that terminate generation: the stop set of every generation path.
    static func buildStopTokenIDs(
        tokenizer: any Tokenizer,
        configuration: ModelConfiguration
    ) -> Set<Int> {
        buildStopTokenIds(modelConfiguration: configuration, tokenizer: tokenizer)
    }

    /// Apply an optional processor, then a *prebuilt* grammar mask and optional bias to logits,
    /// then sample: with `logitSampler`, or argmax.
    ///
    /// The mask is built once per token in the eval loop's overlap window (see
    /// `buildMaskArray`) and passed in here, so this runs no `bitmaskToMLXArray`
    /// work on the sampling critical path.
    ///
    /// - Parameters:
    ///   - rawLogits: Raw model output logits (shape: [batch, seq, vocab]).
    ///   - maskArray: Prebuilt additive grammar mask (length == logit dim;
    ///     0.0 allowed, -inf disallowed), or nil when the grammar forces all
    ///     tokens (no mask to apply).
    ///   - closingBias: Optional logit bias favoring closing tokens. Applied
    ///     after the grammar mask so masked-out tokens remain at -inf.
    ///   - logitProcessor: Optional processor, applied before the grammar mask.
    ///   - logitSampler: Sampler for the masked logits. Nil samples greedily.
    /// - Returns: The sampled token ID.
    static func applyMaskAndSample(
        logits rawLogits: MLXArray,
        maskArray: MLXArray?,
        closingBias: MLXArray? = nil,
        logitProcessor: (any LogitProcessor)? = nil,
        logitSampler: (any LogitSampler)? = nil
    ) -> UInt32 {
        // Extract last-position logits: [batch, seq, vocab] -> [vocab]
        var logits = rawLogits[0..., -1, 0...]
        logits = logitProcessor?.process(logits: logits) ?? logits
        logits = constrainedLogits(logits, maskArray: maskArray, bias: closingBias)

        let sampled = logitSampler?.sample(logits: logits) ?? argMax(logits, axis: -1)
        return sampled.item(UInt32.self)
    }

    /// Whether `mask` allows `tokenId`. Ids at or beyond `vocabSize` are never
    /// allowed, matching `bitmaskToMLXArray`.
    static func maskAllows(_ mask: MaskResult, tokenId: Int, vocabSize: Int) -> Bool {
        guard tokenId >= 0, tokenId < vocabSize, tokenId / 32 < mask.mask.count else {
            return false
        }
        return (UInt32(bitPattern: mask.mask[tokenId / 32]) >> UInt32(tokenId % 32)) & 1 == 1
    }

    /// `logits` with a prebuilt grammar mask and an optional bias added.
    ///
    /// - Parameters:
    ///   - logits: Logits of one or more rows, shape `[..., logit dim]`.
    ///   - maskArray: Prebuilt additive grammar mask, or nil when the grammar
    ///     forces all tokens.
    ///   - bias: Optional logit bias, added after the mask so masked-out tokens
    ///     remain at -inf.
    /// - Returns: The constrained logits.
    static func constrainedLogits(
        _ logits: MLXArray, maskArray: MLXArray?, bias: MLXArray?
    ) -> MLXArray {
        var logits = logits

        if let maskArray {
            logits = logits + maskArray
        }

        if let bias {
            let logitDim = logits.shape[logits.ndim - 1]
            let biasDim = bias.shape[0]
            if biasDim < logitDim {
                // Model logit dimension can exceed tokenizer vocab (padding/special tokens).
                // Pad with zeros so the bias has no effect on extra positions.
                let padding = MLXArray.zeros([logitDim - biasDim])
                logits = logits + concatenated([bias, padding])
            } else if biasDim > logitDim {
                // Tokenizer vocab can exceed model logit dimension (added special tokens
                // beyond the embedding size). Truncate to match.
                logits = logits + bias[0 ..< logitDim]
            } else {
                logits = logits + bias
            }
        }
        return logits
    }

    /// Build the additive grammar-mask array for a freshly computed `MaskResult`,
    /// or nil when the grammar needs no mask applied (unconditional FF splice).
    ///
    /// Hoisted out of `applyMaskAndSample` so the loop can build it in the
    /// CPU/GPU overlap window (alongside `computeMask`) instead of on the
    /// critical path at sample time. `logitDim` is the model's logit dimension
    /// (constant across the generation); `vocabSize` is the grammar bitmask's
    /// valid-bit count.
    static func buildMaskArray(for mask: MaskResult, vocabSize: Int, logitDim: Int) -> MLXArray? {
        guard mask.needsApply else { return nil }
        return mask.mask.withUnsafeBufferPointer { buffer in
            guard let words = buffer.baseAddress else {
                preconditionFailure("A grammar mask that needs applying has no words")
            }
            let ptr = UnsafeRawPointer(words).assumingMemoryBound(to: UInt32.self)
            return bitmaskToMLXArray(ptr, maskBitCount: vocabSize, totalCount: logitDim)
        }
    }

    /// The token bits each word of a packed grammar bitmask holds.
    private static let bitsPerMaskWord = UInt32.bitWidth

    /// Convert a packed bitmask (1 bit per token) to an MLXArray of floats.
    /// Allowed tokens get 0.0, disallowed tokens get -inf.
    ///
    /// `maskBitCount` is the number of valid bits in the mask (= tokenizer vocab
    /// size). `totalCount` is the model's logit dimension. When the tokenizer
    /// has more tokens than the model has logits (e.g. added special tokens
    /// beyond the embedding dimension), we only read `min(maskBitCount, totalCount)`
    /// bits. Positions beyond the mask are left at -inf.
    ///
    /// The CPU copies only the packed words. The expansion to one float per
    /// logit runs on the GPU, because a Swift loop over a 248k vocabulary costs
    /// about 15 ms per token in a debug build.
    ///
    /// Internal (not private) so the mask-build microbenchmark can time it in
    /// isolation.
    static func bitmaskToMLXArray(
        _ maskPtr: UnsafePointer<UInt32>,
        maskBitCount: Int,
        totalCount: Int
    ) -> MLXArray {
        let words = MLXArray(
            maskWords(maskPtr, readCount: min(maskBitCount, totalCount), totalCount: totalCount))
        let bits = (words.expandedDimensions(axis: -1) >> MLXArray(maskWordBitShifts)) & 1
        return which(bits.flattened()[0 ..< totalCount], Float(0), -Float.infinity)
    }

    /// The shift of each token bit in a packed mask word, lowest bit first.
    private static let maskWordBitShifts = Array(0 ..< UInt32(bitsPerMaskWord))

    /// The packed words that cover `totalCount` logits, with every bit at or
    /// past `readCount` cleared.
    ///
    /// - Parameters:
    ///   - maskPtr: The packed grammar bitmask, at least `readCount` bits long.
    ///   - readCount: The number of leading bits to keep.
    ///   - totalCount: The number of logits the words must cover.
    /// - Returns: `ceil(totalCount / 32)` words.
    private static func maskWords(
        _ maskPtr: UnsafePointer<UInt32>, readCount: Int, totalCount: Int
    ) -> [UInt32] {
        let fullWordCount = readCount / bitsPerMaskWord
        let partialBitCount = readCount % bitsPerMaskWord
        var words = Array(UnsafeBufferPointer(start: maskPtr, count: fullWordCount))
        if partialBitCount > 0 {
            words.append(maskPtr[fullWordCount] & ((1 << partialBitCount) - 1))
        }
        let coveringWordCount = (totalCount + bitsPerMaskWord - 1) / bitsPerMaskWord
        words.append(contentsOf: repeatElement(0, count: coveringWordCount - words.count))
        return words
    }
}
