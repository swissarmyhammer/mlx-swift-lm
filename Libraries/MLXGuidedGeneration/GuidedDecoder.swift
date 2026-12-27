// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// The decisions and the output of one guided generation: the position of the next decision,
/// the tokens counted so far, and the text emitted from them.
///
/// Plain decoding decides each token here from the target's logits. An MTP round emits each
/// draft the target accepted through ``accept(_:)``, which the matcher already took, and decides
/// the token after the accepted drafts here as plain decoding does. Both paths thus emit the same
/// text from the same decisions.
struct GuidedDecoder {

    /// The logger of the guided generation loop.
    private static let logger = MLXLogger(label: "GuidedGenerationLoop")

    /// The tokens between two progress lines of the diagnostic log.
    private static let progressLogInterval = 50

    /// The characters of output a progress line of the diagnostic log shows.
    private static let progressLogPrefixLength = 200

    /// The index, from the end of the sorted constrained logits, of the second-best logit.
    private static let runnerUpLogitIndex = -2

    /// The milliseconds in one second.
    private static let millisecondsPerSecond: Int64 = 1000

    /// The attoseconds in one millisecond.
    private static let attosecondsPerMillisecond: Int64 = 1_000_000_000_000_000

    /// The rules of the generation.
    let rules: GuidedDecisionRules

    /// The position of the next decision.
    private(set) var position: GuidedPosition

    /// The tokens counted so far, sampled and fast-forwarded.
    private(set) var tokenCount = 0

    /// Each token counted so far, in order: ``tokenCount`` of them.
    ///
    /// Every token a forward feeds the target is one of them, in the same order, thus a prompt
    /// cache whose target holds the prompt and the first `n` fed tokens names them with the
    /// prompt and the first `n` of these.
    private(set) var countedTokens: [Int] = []

    /// Whether the grammar stopped the generation: it terminated, or allowed a stop token.
    private(set) var grammarStopped = false

    /// Whether the consumer of the output stopped the generation.
    private(set) var consumerStopped = false

    /// The whitespace run after the last decision.
    private var whitespace: WhitespaceRunTracker

    /// The string state after the last decision and the tokens the grammar forced after it.
    private var stringState: JSONStringState

    /// Decodes the emitted tokens into text.
    private var detokenizer: any StreamingDetokenizer

    /// The text emitted so far, for the diagnostic log.
    private var emittedText = ""

    /// Takes each piece of text; `false` stops the generation.
    private let emit: (String) -> Bool

    /// The cadence that returns the freed buffers of the MLX pool to the system.
    private let bufferPoolClearing: GenerationBufferPoolClearing

    /// The caller's processor of the raw logits, or `nil`. It sees every sampled token and
    /// every emitted token.
    private var logitProcessor: (any LogitProcessor)?

    /// The caller's sampler of the constrained logits, or `nil` to decide greedily.
    private let logitSampler: (any LogitSampler)?

    /// Whether the generation writes the diagnostic log.
    private let diagnosticLog: Bool

    /// The test sink that records the decisions of the generation, or `nil`: a bound sink
    /// that does not record decoding (``GuidedGenerationDiagnosticSink/recordsDecoding``)
    /// reaches no decision.
    private let diagnosticSink: GuidedGenerationDiagnosticSink?

    /// The clock of the diagnostic log.
    private let clock = ContinuousClock()

    /// When the decoding started, for the diagnostic log.
    private let startInstant: ContinuousClock.Instant

    /// Starts the decisions of a generation at the matcher's first position.
    ///
    /// - Parameters:
    ///   - rules: The rules of the generation.
    ///   - tokenizer: The tokenizer that decodes the output.
    ///   - diagnosticLog: Whether the generation writes the diagnostic log.
    ///   - bufferPoolClearing: The cadence that clears the MLX pool as tokens are emitted.
    ///   - logitProcessor: The caller's processor of the raw logits, or `nil`.
    ///   - logitSampler: The caller's sampler of the constrained logits, or `nil` to decide
    ///     greedily.
    ///   - prompt: The prompt tokens, which the processor reads first.
    ///   - emit: Takes each piece of text; `false` stops the generation.
    /// - Throws: The error of the matcher.
    init(
        rules: GuidedDecisionRules, tokenizer: any Tokenizer, diagnosticLog: Bool,
        bufferPoolClearing: GenerationBufferPoolClearing,
        logitProcessor: (any LogitProcessor)? = nil, logitSampler: (any LogitSampler)? = nil,
        prompt: MLXArray? = nil, emit: @escaping (String) -> Bool
    ) throws {
        self.logitProcessor = logitProcessor
        self.logitSampler = logitSampler
        if let prompt { self.logitProcessor?.prompt(prompt) }
        self.rules = rules
        self.position = try rules.startPosition()
        self.whitespace = position.whitespace
        self.stringState = position.stringState
        self.detokenizer = tokenizer.makeStreamingDetokenizer()
        self.emit = emit
        self.bufferPoolClearing = bufferPoolClearing
        self.diagnosticLog = diagnosticLog
        self.diagnosticSink = GuidedGenerationDiagnosticSink.current.flatMap {
            $0.recordsDecoding ? $0 : nil
        }
        self.startInstant = clock.now
    }

    /// Whether the token budget allows another decision.
    var hasBudget: Bool { tokenCount < rules.maxTokens }

    /// Decides the token at ``position`` from the last row of `logits`, commits it to the
    /// matcher, and emits it with the tokens the grammar fast-forwarded after it.
    ///
    /// - Parameter logits: Target logits, shape `[B, positions, vocabulary]`.
    /// - Returns: The tokens to feed the target next, or `nil` when the generation stops.
    /// - Throws: `CancellationError` when the task is cancelled, the MLX error of the evaluation of
    ///   `logits`, or the error of the matcher.
    mutating func decide(from logits: MLXArray) throws -> [Int32]? {
        try Task.checkCancellation()
        guard !stopsBeforeDeciding() else { return nil }
        return try settle(choose(from: logits, at: position), from: logits)
    }

    /// Whether every decision is the argmax of its constrained logits, which many positions can
    /// take in one readback. A caller's processor or sampler decides one position after another.
    var decidesByArgmax: Bool { logitProcessor == nil && logitSampler == nil }

    /// Chooses the token at `position` from the last row of `logits`, and tells the caller's
    /// processor of it. The matcher does not learn of it.
    ///
    /// - Parameters:
    ///   - logits: Target logits, shape `[B, positions, vocabulary]`.
    ///   - position: The position the token follows.
    /// - Returns: The token.
    /// - Throws: ``GrammarError/commitFailed(_:)`` when the caller's sampler chose a token the
    ///   grammar excludes.
    mutating func choose(from logits: MLXArray, at position: GuidedPosition) throws -> Int {
        let token = Int(
            GuidedGenerationLoop.applyMaskAndSample(
                logits: logits, maskArray: position.maskArray,
                closingBias: rules.bias(at: position), logitProcessor: logitProcessor,
                logitSampler: logitSampler))
        // The sampled token has no meaning when its evaluation failed.
        try MLXFailureScope.check()
        // A caller's sampler must not pick a token the grammar excludes.
        if position.mask.needsApply
            && !GuidedGenerationLoop.maskAllows(
                position.mask, tokenId: token, vocabSize: rules.vocabSize)
        {
            throw GrammarError.commitFailed(
                "the sampler chose token \(token), which the grammar does not allow")
        }
        logitProcessor?.didSample(token: MLXArray([Int32(token)]))
        return token
    }

    /// Commits `token`, chosen at ``position``, to the matcher, and emits it with the tokens the
    /// grammar fast-forwarded after it.
    ///
    /// - Parameters:
    ///   - token: The token ``choose(from:at:)`` gave.
    ///   - logits: The logits it was chosen from.
    /// - Returns: The tokens to feed the target next, or `nil` when the generation stops.
    /// - Throws: The error of the matcher.
    mutating func settle(_ token: Int, from logits: MLXArray) throws -> [Int32]? {
        note(position)
        guard !rules.endsGeneration(token, at: position) else {
            logStop("EOS/unk tokenId=\(token) at token \(tokenCount)")
            grammarStopped = true
            return nil
        }
        diagnosticSink?.recordDecisionMargin(topTwoMargin(of: logits))
        let commit = try rules.constraint.commitToken(Int32(token))
        let after = rules.after(token: token, forced: commit.tokens, from: position)
        return emit(
            token, commit: commit, whitespaceAfter: after.whitespace,
            stringStateAfter: after.stringState)
    }

    /// The gap between the two best logits of the last row of `logits` under the mask and the
    /// bias of ``position``.
    private func topTwoMargin(of logits: MLXArray) -> Float {
        let best = sorted(rules.constrainedLogits(logits[0..., -1, 0...], at: position), axis: -1)
        return (best[0..., -1] - best[0..., Self.runnerUpLogitIndex]).item(Float.self)
    }

    /// Emits a draft the target accepted. The matcher took the draft when it was drafted.
    ///
    /// - Parameter draft: The accepted draft, decided at ``position``.
    /// - Returns: The tokens to feed the target for the draft, or `nil` when the generation stops.
    mutating func accept(_ draft: GuidedDraft) -> [Int32]? {
        note(draft.position)
        return emit(
            draft.token, commit: draft.commit, whitespaceAfter: draft.whitespaceAfter,
            stringStateAfter: draft.stringStateAfter)
    }

    /// Stops the generation when the grammar already terminated at ``position``, which is then
    /// the last decision.
    ///
    /// - Returns: `true` when the generation stopped.
    mutating func stopsBeforeDeciding() -> Bool {
        guard position.mask.isTerminated else { return false }
        note(position)
        logStop("mask.isTerminated at token \(tokenCount)")
        grammarStopped = true
        return true
    }

    /// Moves to the position after the last decision, which the matcher stands at.
    ///
    /// - Parameter computed: The position after the last decision when a draft chain computed
    ///   it already, or `nil` to compute it from the matcher.
    /// - Throws: The error of the matcher.
    mutating func advance(reusing computed: GuidedPosition? = nil) throws {
        position =
            try computed
            ?? rules.position(
                tokenCount: tokenCount, whitespace: whitespace, stringState: stringState)
    }

    /// Moves back to `recorded`, the position of a rejected draft, after the matcher rolled back
    /// to it. The matcher's own mask decides the position, and the recorded mask array serves
    /// when the masks agree.
    ///
    /// - Parameter recorded: The position the draft chain recorded for the rejected draft.
    /// - Throws: The error of the matcher.
    mutating func restore(to recorded: GuidedPosition) throws {
        whitespace = recorded.whitespace
        stringState = recorded.stringState
        let mask = try rules.constraint.computeMask()
        position =
            recorded.hasMask(mask)
            ? recorded
            : try rules.position(
                tokenCount: recorded.tokenCount, whitespace: recorded.whitespace,
                stringState: recorded.stringState)
    }

    /// Tells the caller's processor that the generation emitted its last token.
    mutating func finalizeProcessor() {
        logitProcessor?.finalizeGeneration()
    }

    /// Emits the rest of the text, and reports how the generation ended.
    ///
    /// - Returns: The tokens the generation counted.
    /// - Throws: ``GuidedGenerationError/incompleteOutput`` when the budget ran out before the
    ///   grammar stopped.
    mutating func finish() throws -> Int {
        if !consumerStopped, let text = detokenizer.finish(), !text.isEmpty {
            emittedText += text
            _ = emit(text)
        }
        if diagnosticLog {
            Self.logger.info(
                "[GuidedGen] done tokens=\(tokenCount) elapsed=\(milliseconds(since: startInstant))ms"
            )
            if let logs = rules.constraint.flushLogs() {
                Self.logger.warning("[GuidedGen] xgrammar logs:\n\(logs)")
            }
        }
        diagnosticSink?.recordTermination(
            grammarTerminated: grammarStopped, generatedTokenCount: tokenCount)
        if !grammarStopped && tokenCount >= rules.maxTokens {
            throw GuidedGenerationError.incompleteOutput
        }
        return tokenCount
    }

    /// Emits a decided token and the tokens the grammar fast-forwarded after it, as far as the
    /// budget and the consumer allow.
    ///
    /// A commit that terminates the grammar stops before its fast-forwarded tokens.
    private mutating func emit(
        _ token: Int, commit: CommitResult, whitespaceAfter: WhitespaceRunTracker,
        stringStateAfter: JSONStringState
    ) -> [Int32]? {
        whitespace = whitespaceAfter
        stringState = stringStateAfter
        diagnosticSink?.recordSampledToken(token)
        guard append(token) else { return nil }
        logProgress()
        guard !commit.isTerminated else {
            logStop("commitResult.isTerminated at token \(tokenCount)")
            grammarStopped = true
            return nil
        }
        for forced in commit.tokens {
            guard hasBudget else { return nil }
            logitProcessor?.didSample(token: MLXArray([forced]))
            diagnosticSink?.recordFastForwardToken(Int(forced))
            guard append(Int(forced)) else { return nil }
        }
        return GuidedGenerationLoop.modelFeed(sampled: Int32(token), fastForward: commit.tokens)
    }

    /// Emits one token: its text, when the detokenizer has some, then counts it.
    ///
    /// Every token of both decode paths comes here, decided, accepted or forced, thus the pool
    /// clears on the cadence of the emitted tokens, as it does in ``TokenIterator``.
    ///
    /// - Returns: `false` when the consumer stopped the generation, before the token counted.
    private mutating func append(_ token: Int) -> Bool {
        bufferPoolClearing.clearPoolIfDue(tokenCount: tokenCount)
        detokenizer.append(token: token)
        logitProcessor?.didEmit(token: token)
        if let text = detokenizer.next() {
            emittedText += text
            guard emit(text) else {
                consumerStopped = true
                return false
            }
        }
        tokenCount += 1
        countedTokens.append(token)
        return true
    }

    /// Records the decision at `position` for the diagnostic log and the test sink.
    private func note(_ position: GuidedPosition) {
        if diagnosticLog {
            Self.logger.info("\(snapshot(of: position).summary())")
        }
        diagnosticSink?.recordDecision(
            GuidedDecisionRecord(
                tokenCount: position.tokenCount, mask: position.mask.mask,
                needsApply: position.mask.needsApply, isTerminated: position.mask.isTerminated,
                bias: rules.bias(at: position)?.asArray(Float.self)))
    }

    /// The mask snapshot of `position` for the diagnostic log.
    private func snapshot(of position: GuidedPosition) -> MaskSnapshot {
        position.mask.mask.withUnsafeBufferPointer { buffer in
            MaskSnapshot.capture(
                sampleMask: position.mask.needsApply
                    ? buffer.baseAddress.map {
                        UnsafeRawPointer($0).assumingMemoryBound(to: UInt32.self)
                    } : nil,
                vocabSize: rules.vocabSize, tokenIndex: position.tokenCount,
                isStop: position.mask.isTerminated)
        }
    }

    /// Writes why the generation stopped to the diagnostic log.
    private func logStop(_ reason: String) {
        guard diagnosticLog else { return }
        Self.logger.info("[GuidedGen] Stop reason: \(reason)")
    }

    /// Writes a progress line to the diagnostic log every ``progressLogInterval`` tokens.
    private func logProgress() {
        guard diagnosticLog, tokenCount % Self.progressLogInterval == 0 else { return }
        let prefix = String(emittedText.prefix(Self.progressLogPrefixLength))
        Self.logger.info(
            "[GuidedGen] token=\(tokenCount) elapsed=\(milliseconds(since: startInstant))ms text=\(prefix)"
        )
    }

    /// The whole milliseconds from `instant` to now.
    private func milliseconds(since instant: ContinuousClock.Instant) -> Int64 {
        let elapsed = (clock.now - instant).components
        return elapsed.seconds * Self.millisecondsPerSecond
            + elapsed.attoseconds / Self.attosecondsPerMillisecond
    }
}
