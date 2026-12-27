// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// Errors raised while configuring a reasoning-token budget.
public enum ThinkingBudgetError: Equatable, LocalizedError, Sendable {
    /// A token budget cannot be negative. Zero means close reasoning immediately.
    case invalidMaximumTokenCount(Int)

    /// The answer reserve cannot be negative.
    case invalidMinimumAnswerTokenCount(Int)

    /// The model declares reasoning, but neither it nor the caller supplied a
    /// safe budget transition.
    case unsupportedReasoningProtocol

    /// A protocol boundary could not be represented by the tokenizer.
    case unencodableBoundary(String)

    /// The tokenizer could not represent the model's forced transition.
    case unencodableTransition(String)

    /// The tokenizer produced an ID that cannot be represented by MLX token tensors.
    case invalidTokenID(Int)

    /// `maxTokens` cannot contain the budget, protocol headroom and answer reserve.
    case insufficientGenerationTokenLimit(required: Int, actual: Int)

    /// The configured budget and reserves cannot be represented by `Int`.
    case generationTokenRequirementOverflow

    public var errorDescription: String? {
        switch self {
        case .invalidMaximumTokenCount(let count):
            "Thinking budget maximumTokenCount must be non-negative; received \(count)."
        case .invalidMinimumAnswerTokenCount(let count):
            "Thinking budget minimumAnswerTokenCount must be non-negative; received \(count)."
        case .unsupportedReasoningProtocol:
            """
            This model's reasoning protocol does not declare a safe budget transition. \
            Supply ThinkingBudgetConfiguration.transitionOverride to opt in explicitly.
            """
        case .unencodableBoundary(let boundary):
            "The tokenizer could not encode reasoning boundary \(boundary.debugDescription)."
        case .unencodableTransition(let transition):
            "The tokenizer could not encode thinking-budget transition \(transition.debugDescription)."
        case .invalidTokenID(let tokenID):
            "The tokenizer produced invalid thinking-budget token ID \(tokenID)."
        case .insufficientGenerationTokenLimit(let required, let actual):
            """
            Thinking budget requires maxTokens >= \(required) to leave room for the budget, \
            Unicode/protocol headroom and answer reserve; received \(actual).
            """
        case .generationTokenRequirementOverflow:
            "Thinking budget, protocol headroom and answer reserve exceed the supported token count."
        }
    }
}

/// A model-protocol transition used when a reasoning budget is exhausted.
///
/// The value is model-agnostic: model-family adapters provide the actual text.
/// Models without a validated transition leave
/// ``ReasoningConfig/budgetTransition`` unset, while applications can opt in
/// through ``ThinkingBudgetConfiguration/transitionOverride``.
public struct ReasoningBudgetTransition: Sendable, Equatable {
    /// Text forced immediately before ``ReasoningConfig/endDelimiter``.
    public var beforeEndDelimiter: String

    /// Text forced immediately after ``ReasoningConfig/endDelimiter``.
    public var afterEndDelimiter: String

    public init(
        beforeEndDelimiter: String = "",
        afterEndDelimiter: String = ""
    ) {
        self.beforeEndDelimiter = beforeEndDelimiter
        self.afterEndDelimiter = afterEndDelimiter
    }

    /// Close the reasoning span with no additional model-specific text.
    public static let immediate = ReasoningBudgetTransition()
}

/// Diagnostics emitted when a hard reasoning budget cannot remain authoritative.
public enum ThinkingBudgetDiagnostic: Sendable, Equatable {
    /// Another processor or a tokenizer/model mismatch produced a token outside
    /// the constraint. Enforcement was disabled to avoid corrupting generation.
    case enforcementDisabled(expectedTokenIDs: [Int], sampledTokenID: Int)

    /// The tokenizer still produced incomplete Unicode after the maximum
    /// possible UTF-8 continuation length. Enforcement was disabled rather
    /// than injecting a protocol transition into malformed text.
    case unicodeBoundaryCompletionFailed(sampledTokenCount: Int)
}

/// A hard upper bound for model-selected reasoning tokens.
///
/// Protocol tokens used to enter or leave reasoning are not charged to the
/// budget. If a byte-fallback token ends mid-scalar, generation may consume the
/// minimum additional tokens needed to complete valid Unicode before forcing
/// the transition. Forced transition tokens still count toward
/// ``GenerateParameters/maxTokens``; callers must leave room for the transition
/// and the final answer in their overall generation limit.
public struct ThinkingBudgetConfiguration: Sendable, Equatable {
    /// Maximum number of model-selected tokens allowed inside a reasoning span,
    /// or inside all of them together with ``coversLaterSpans``.
    /// Zero closes a prompt-primed reasoning span before it generates content.
    public let maximumTokenCount: Int

    /// Tokens reserved for the final answer after the worst-case transition.
    ///
    /// Parameter-driven generation rejects a finite `maxTokens` that cannot fit
    /// the reasoning budget, transition and this reserve. The default guarantees
    /// at least one answer token; applications should choose a larger product-
    /// appropriate reserve.
    public let minimumAnswerTokenCount: Int

    /// Replaces the model's ``ReasoningConfig/budgetTransition``.
    ///
    /// Most reasoning protocols ship with no declared transition, because
    /// sharing `<think>`/`</think>` with Qwen3 does not mean a family was
    /// trained to answer from a truncated reasoning span. Supplying a
    /// transition here is how an application opts a model in anyway, after
    /// validating the behavior for its exact weights and tokenizer.
    ///
    /// ``ReasoningBudgetTransition/immediate`` is the conservative choice: it
    /// closes the span with the model's own end delimiter and adds nothing else.
    public let transitionOverride: ReasoningBudgetTransition?

    /// Whether the budget covers every reasoning span of a generation together.
    ///
    /// A model whose messages are frames can open a second reasoning span after
    /// the first one closed. With `true`, that span gets only what the spans
    /// before it left of the budget, and closes at once when nothing is left.
    /// With `false`, the default, the budget ends with the first span.
    public let coversLaterSpans: Bool

    public init(
        maximumTokenCount: Int,
        minimumAnswerTokenCount: Int = 1,
        transitionOverride: ReasoningBudgetTransition? = nil,
        coversLaterSpans: Bool = false
    ) throws {
        guard maximumTokenCount >= 0 else {
            throw ThinkingBudgetError.invalidMaximumTokenCount(maximumTokenCount)
        }
        guard minimumAnswerTokenCount >= 0 else {
            throw ThinkingBudgetError.invalidMinimumAnswerTokenCount(minimumAnswerTokenCount)
        }
        self.maximumTokenCount = maximumTokenCount
        self.minimumAnswerTokenCount = minimumAnswerTokenCount
        self.transitionOverride = transitionOverride
        self.coversLaterSpans = coversLaterSpans
    }
}

/// A token-level, protocol-aware reasoning budget.
///
/// The processor observes compiled start and end token sequences instead of
/// repeatedly decoding generated text. At the budget boundary it either lets a
/// partially sampled natural end finish, or forces the model-specific
/// ``ReasoningBudgetTransition``. Every forced token passes through the normal
/// generation loop and therefore remains coherent with KV cache, history,
/// speculative verification, and the emitted stream.
///
/// ### Pipelining
///
/// `TokenIterator` samples a token, hands it to the processor, and only then
/// calls `asyncEval`, so that the *previous* token is what gets read back on
/// the CPU. Reading the newest token instead would block on the in-flight
/// forward pass and collapse that one-step lookahead — the same hazard
/// `TokenRing` avoids for the penalty processors. A speculative round has a whole
/// block of tokens in flight. This processor therefore reads a token some steps
/// after it was sampled, and reads the newest ones only when a budget decision
/// inside a reasoning span is within reach. See ``didSample(token:)``.
public struct ThinkingBudgetProcessor: LogitProcessor {
    /// Once the budget token has supplied the first byte, a valid UTF-8 scalar
    /// needs at most three more one-byte fallback tokens.
    static let maximumUnicodeCompletionTokenCount = 3

    /// The most sampled tokens the processor holds back before it reads the
    /// oldest one: more than one speculative round has in flight, thus the
    /// tokens it reads are on the CPU already.
    static let maximumDeferredTokenCount = 16

    private let plan: ThinkingBudgetPlan

    private var boundaries: ReasoningBoundaryTracker
    private var emittedBoundaries: ReasoningBoundaryTracker
    private var detokenizer: NaiveStreamingDetokenizer
    private var reasoningTokenCount = 0
    private var emittedReasoningTokenCount = 0
    private var finalizedEmittedTokens = false
    private var state: State = .observing
    private let diagnosticHandler: (@Sendable (ThinkingBudgetDiagnostic) -> Void)?

    /// Sampled tokens whose IDs have not been read back from the GPU yet, the
    /// oldest first.
    private var deferredTokens: [MLXArray] = []

    /// Whether the processor stood down because a sampled token did not match
    /// the constraint it had applied.
    ///
    /// That happens when another component overrides this one, or when the
    /// tokenizer disagrees with the model vocabulary. Standing down is the
    /// correct conservative response — the budget stops interfering and the
    /// model finishes under its own control — so this is a diagnostic, not an
    /// error. It is deliberately not a trap: a `precondition` here would crash a
    /// shipping generation loop, and an `assertionFailure` would crash debug
    /// builds of client apps.
    public private(set) var didStandDown = false

    /// Sampled tokens still in flight on the GPU. Pins the pipelining contract
    /// in tests; see ``didSample(token:)``.
    var deferredTokenCount: Int { deferredTokens.count }

    private enum State {
        case observing
        case completingUnicode(additionalTokenCount: Int)
        case forcing(index: Int)
        case finished
    }

    /// Creates a processor for direct use with a token iterator.
    ///
    /// Prefer
    /// ``GenerationComponents/applyingThinkingBudget(_:reasoning:tokenizer:diagnosticHandler:)``
    /// for `ChatSession` and the parameter-driven generation APIs. That path
    /// also validates that `maxTokens` leaves transition and answer headroom.
    public init(
        configuration: ThinkingBudgetConfiguration,
        reasoning: ReasoningConfig,
        tokenizer: any Tokenizer,
        diagnosticHandler: (@Sendable (ThinkingBudgetDiagnostic) -> Void)? = nil
    ) throws {
        self.init(
            plan: try ThinkingBudgetPlan(
                configuration: configuration, reasoning: reasoning, tokenizer: tokenizer),
            diagnosticHandler: diagnosticHandler)
    }

    init(
        plan: ThinkingBudgetPlan,
        diagnosticHandler: (@Sendable (ThinkingBudgetDiagnostic) -> Void)? = nil
    ) {
        self.plan = plan
        self.diagnosticHandler = diagnosticHandler
        self.boundaries = plan.makeBoundaryTracker()
        self.emittedBoundaries = plan.makeBoundaryTracker()
        self.detokenizer = NaiveStreamingDetokenizer(tokenizer: plan.tokenizer)
    }

    public mutating func prompt(_ prompt: MLXArray) {
        let promptTokens = prompt.asArray(Int.self)
        boundaries.reset(with: promptTokens)
        emittedBoundaries.reset(with: promptTokens)
        detokenizer = NaiveStreamingDetokenizer(tokenizer: plan.tokenizer)
        deferredTokens.removeAll(keepingCapacity: true)
        reasoningTokenCount = 0
        emittedReasoningTokenCount = 0
        finalizedEmittedTokens = false
        state =
            boundaries.isInsideReasoning && remainingTokenCount == 0
            ? .forcing(index: 0)
            : .observing
    }

    public func process(logits: MLXArray) -> MLXArray {
        switch state {
        case .forcing(let index):
            return constrain(logits, to: [plan.forcedTransitionTokenIDs[index]])

        case .observing:
            guard boundaries.isInsideReasoning else {
                return remainingTokenCount > 0 ? logits : closingNewSpan(logits)
            }
            guard
                let continuation = boundaries.requiredEndContinuation(
                    remainingReasoningTokens: remainingTokenCount)
            else { return logits }
            return constrain(logits, to: continuation, preservingAllowedLogits: true)

        case .completingUnicode, .finished:
            return logits
        }
    }

    /// Records a sampled token, deferring the CPU←GPU read when it is safe.
    ///
    /// The newest `MLXArray` has not been evaluated yet: `item(_:)` on it blocks
    /// until the current forward pass finishes, which idles the GPU for every
    /// subsequent graph build. Holding tokens back makes boundary detection lag,
    /// which nothing can observe while no decision depends on the tokens held
    /// back (``deferrableTokenCount``). Close to the budget inside a reasoning
    /// span the processor reads every token at once, accepting one stall per
    /// token, and stays exact through the forced transition. After the last
    /// reasoning span of the budget closes it stops reading tokens altogether.
    public mutating func didSample(token: MLXArray) {
        if case .finished = state { return }

        deferredTokens.append(token)

        while deferredTokens.count > deferrableTokenCount {
            consume(deferredTokens.removeFirst().item(Int.self))
            if case .finished = state {
                // Nothing will ever be observed again, so release whatever is
                // still in flight rather than pinning its buffers for the rest
                // of the generation.
                deferredTokens.removeAll(keepingCapacity: true)
                return
            }
        }
    }

    public mutating func didEmit(token: Int) {
        guard !finalizedEmittedTokens else { return }
        emittedReasoningTokenCount += emittedBoundaries.observe(token).committedReasoningTokenCount
    }

    public mutating func finalizeGeneration() {
        guard !finalizedEmittedTokens else { return }
        emittedReasoningTokenCount += emittedBoundaries.finish()
        finalizedEmittedTokens = true
    }

    /// The reasoning tokens the model can still write.
    private var remainingTokenCount: Int {
        plan.configuration.maximumTokenCount - reasoningTokenCount
    }

    /// The state after a reasoning span closed.
    private var stateAfterSpan: State {
        plan.configuration.coversLaterSpans ? .observing : .finished
    }

    /// The most sampled tokens the state machine can lag behind.
    ///
    /// Zero whenever a transition is in progress. Inside a reasoning span no
    /// decision may fall among the deferred tokens. Outside of one, a decision
    /// needs a new span first: with some budget left, the token that opens it and
    /// then the rest of the budget. With no budget left the new span closes at
    /// once, and ``closingNewSpan(_:)`` takes that decision on the GPU.
    private var deferrableTokenCount: Int {
        guard case .observing = state, !boundaries.awaitsPayload else { return 0 }
        let limit =
            if boundaries.isInsideReasoning {
                max(0, remainingTokenCount - plan.exactTrackingWindow - 1)
            } else {
                remainingTokenCount > 0 ? remainingTokenCount : Self.maximumDeferredTokenCount
            }
        return min(limit, Self.maximumDeferredTokenCount)
    }

    /// Whether the boundary detokenizer is being fed.
    ///
    /// Only the transition decision needs to know whether a token completed a
    /// Unicode scalar, and `NaiveStreamingDetokenizer` re-decodes its whole
    /// current line on every token. Warming it up
    /// `ThinkingBudgetPlan.exactTrackingWindow` tokens before the budget
    /// gives it far more than the four bytes a scalar can span, so at the
    /// boundary it answers exactly as a stream-long detokenizer would.
    private var tracksTextBoundaries: Bool {
        guard case .observing = state else { return true }
        return remainingTokenCount <= plan.exactTrackingWindow
    }

    private mutating func consume(_ tokenID: Int) {
        switch state {
        case .finished:
            return

        case .forcing(let index):
            guard tokenID == plan.forcedTransitionTokenIDs[index] else {
                standDown(
                    expectedTokenIDs: [plan.forcedTransitionTokenIDs[index]],
                    sampledTokenID: tokenID)
                return
            }

            let nextIndex = index + 1
            guard nextIndex == plan.forcedTransitionTokenIDs.count else {
                state = .forcing(index: nextIndex)
                return
            }
            // The tracker did not see the forced tokens, which closed the span.
            boundaries.reset(with: [])
            state = stateAfterSpan

        case .observing:
            if let required = boundaries.requiredEndContinuation(
                remainingReasoningTokens: remainingTokenCount),
                !required.contains(tokenID)
            {
                standDown(expectedTokenIDs: required, sampledTokenID: tokenID)
                return
            }

            let wasInsideReasoning = boundaries.isInsideReasoning
            let observation = boundaries.observe(tokenID)
            guard !observation.startedReasoning else {
                openTextBoundaries()
                if remainingTokenCount <= 0 { state = .forcing(index: 0) }
                return
            }

            guard wasInsideReasoning else { return }
            let completesText = trackTextBoundary(tokenID)
            reasoningTokenCount += observation.committedReasoningTokenCount

            guard !observation.endedReasoning else {
                state = stateAfterSpan
                return
            }

            guard remainingTokenCount <= 0 else { return }

            // A proper prefix of a natural end has reached the boundary. Leave
            // the processor observing: process(logits:) now constrains sampling
            // to valid continuations, avoiding malformed double-closes.
            guard !boundaries.hasPendingEndPrefix else { return }
            state =
                completesText
                ? .forcing(index: 0)
                : .completingUnicode(additionalTokenCount: 0)

        case .completingUnicode(let additionalTokenCount):
            let observation = boundaries.observe(tokenID)
            let completesText = trackTextBoundary(tokenID)
            guard !observation.endedReasoning else {
                state = stateAfterSpan
                return
            }
            if completesText {
                state = boundaries.hasPendingEndPrefix ? .observing : .forcing(index: 0)
                return
            }

            let nextCount = additionalTokenCount + 1
            guard nextCount < Self.maximumUnicodeCompletionTokenCount else {
                standDown(.unicodeBoundaryCompletionFailed(sampledTokenCount: nextCount))
                return
            }
            state = .completingUnicode(additionalTokenCount: nextCount)
        }
    }

    /// Stop enforcing and stop observing, leaving generation untouched.
    ///
    /// The fail-safe: if the processor loses sync with the sampler, getting out
    /// of the way preserves valid model output, whereas trapping would take the
    /// host application down mid-generation. See ``didStandDown``.
    private mutating func standDown(expectedTokenIDs: [Int], sampledTokenID: Int) {
        standDown(
            .enforcementDisabled(
                expectedTokenIDs: expectedTokenIDs, sampledTokenID: sampledTokenID))
    }

    private mutating func standDown(_ diagnostic: ThinkingBudgetDiagnostic) {
        didStandDown = true
        state = .finished
        deferredTokens.removeAll(keepingCapacity: true)
        diagnosticHandler?(diagnostic)
    }

    /// Starts the text of a new reasoning span with its start delimiter.
    ///
    /// The text between two spans can be a long answer, and no budget decision
    /// reads it.
    private mutating func openTextBoundaries() {
        detokenizer = NaiveStreamingDetokenizer(tokenizer: plan.tokenizer)
        for tokenID in plan.startTokenIDs {
            _ = trackTextBoundary(tokenID)
        }
    }

    private mutating func trackTextBoundary(_ tokenID: Int) -> Bool {
        guard tracksTextBoundaries else { return false }
        detokenizer.append(token: tokenID)
        return detokenizer.next() != nil
    }

    /// The logits of the next token outside of reasoning with no budget left:
    /// those of the model, or the next token of the forced transition when a
    /// deferred token opened a new span.
    ///
    /// The choice stays on the GPU, thus no token is read for it. The tokens
    /// after the one that opened the span are the start of the transition, as
    /// this method forced them too.
    private func closingNewSpan(_ logits: MLXArray) -> MLXArray {
        var closes: MLXArray?
        var forcedToken = MLXArray(Int32(0))
        for (forcedCount, tokenID) in plan.forcedTransitionTokenIDs.prefix(deferredTokens.count)
            .enumerated()
        where tokenID < logits.dim(-1) {
            guard let opens = opensSpan(at: deferredTokens.count - 1 - forcedCount) else {
                continue
            }
            forcedToken = MLX.where(opens, Int32(tokenID), forcedToken)
            closes = closes.map { $0 .|| opens } ?? opens
        }
        guard let closes else { return logits }
        return MLX.where(closes, constrain(logits, to: forcedToken.reshaped(1)), logits)
    }

    /// Whether the deferred token at `index` completes the start delimiter, as a
    /// scalar on the GPU, or `nil` when the tokens read before it rule that out.
    private func opensSpan(at index: Int) -> MLXArray? {
        let start = plan.startTokenIDs
        let readCount = max(0, start.count - 1 - index)
        guard boundaries.endsOutsideReasoning(with: start.prefix(readCount)) else { return nil }
        let tokens = deferredTokens[...index].suffix(start.count).map { $0.reshaped(-1) }
        let expected = MLXArray(start.dropFirst(readCount).map(Int32.init))
        return (concatenated(tokens) .== expected).all()
    }

    private func constrain(
        _ logits: MLXArray,
        to tokenIDs: [Int],
        preservingAllowedLogits: Bool = false
    ) -> MLXArray {
        let vocabularySize = logits.dim(-1)
        guard !tokenIDs.isEmpty,
            tokenIDs.allSatisfy({ $0 >= 0 && $0 < vocabularySize })
        else {
            // The compiled boundary is not in this model's vocabulary, so the
            // tokenizer and the weights disagree. Masking to a token the model
            // cannot emit would leave the sampler nothing to pick, so leave the
            // logits alone; `consume(_:)` then stands the processor down when
            // the resulting token does not match the intended constraint.
            return logits
        }

        // Scatter rather than compare against a full vocabulary range: this is
        // O(vocabulary) once plus O(constraint), and matches how the penalty
        // processors address logits (`takeAlong` / `putAlong`).
        return constrain(
            logits, to: MLXArray(tokenIDs.map(Int32.init)),
            preservingAllowedLogits: preservingAllowedLogits)
    }

    /// The logits that allow only the tokens of `tokenIDs`, a one-dimensional array of tokens
    /// of the vocabulary.
    private func constrain(
        _ logits: MLXArray, to tokenIDs: MLXArray, preservingAllowedLogits: Bool = false
    ) -> MLXArray {
        let indices = tokenIDs.reshaped(Array(repeating: 1, count: logits.ndim - 1) + [-1])
        let masked = MLXArray.full(
            logits.shape, values: MLXArray.maskFill(for: logits.dtype), dtype: logits.dtype)

        // Forced transition tokens intentionally override preceding processors.
        // When more than one natural boundary continuation is possible, retain
        // the model's relative preference (for example `</think>` versus
        // `<tool_call>`) while masking every non-protocol token.
        let allowedValues =
            preservingAllowedLogits
            ? takeAlong(logits, indices, axis: -1)
            : MLXArray.zeros(indices.shape, dtype: logits.dtype)

        return putAlong(masked, indices, values: allowedValues, axis: -1)
    }
}

extension ThinkingBudgetProcessor: GenerationReasoningTokenCounting {
    package var generationReasoningTokenCount: Int? { emittedReasoningTokenCount }
}

/// A budget counts and forces reasoning tokens one at a time.
extension ThinkingBudgetProcessor: SequentialLogitProcessor {}

extension GenerationComponents {
    /// Return a copy that enforces a reasoning-token budget for every generation.
    ///
    /// The reasoning protocol must declare a ``ReasoningBudgetTransition``, or
    /// the caller must supply one via
    /// ``ThinkingBudgetConfiguration/transitionOverride``. Unknown protocols
    /// fail during setup rather than receiving a guessed `</think>` sequence.
    /// The configured generation limit must include enough headroom for a
    /// Unicode boundary completion, the longest possible protocol transition,
    /// and the answer.
    public func applyingThinkingBudget(
        _ configuration: ThinkingBudgetConfiguration,
        reasoning: ReasoningConfig,
        tokenizer: any Tokenizer,
        diagnosticHandler: (@Sendable (ThinkingBudgetDiagnostic) -> Void)? = nil
    ) throws -> Self {
        let plan = try ThinkingBudgetPlan(
            configuration: configuration, reasoning: reasoning, tokenizer: tokenizer)
        let protocolHeadroom = max(
            plan.forcedTransitionTokenIDs.count,
            (plan.endTokenSequences.map(\.count).max() ?? 1) - 1)
        let (budgetAndUnicode, unicodeOverflow) =
            configuration.maximumTokenCount.addingReportingOverflow(
                ThinkingBudgetProcessor.maximumUnicodeCompletionTokenCount)
        let (budgetAndProtocol, protocolOverflow) =
            budgetAndUnicode.addingReportingOverflow(protocolHeadroom)
        let (requiredTokenCount, answerOverflow) =
            budgetAndProtocol.addingReportingOverflow(configuration.minimumAnswerTokenCount)
        guard !unicodeOverflow, !protocolOverflow, !answerOverflow else {
            throw ThinkingBudgetError.generationTokenRequirementOverflow
        }

        return appendingParameterValidator { parameters in
            guard let maxTokens = parameters.maxTokens else { return }
            guard maxTokens >= requiredTokenCount else {
                throw ThinkingBudgetError.insufficientGenerationTokenLimit(
                    required: requiredTokenCount, actual: maxTokens)
            }
        }.appendingLogitProcessor {
            ThinkingBudgetProcessor(plan: plan, diagnosticHandler: diagnosticHandler)
        }
    }
}

struct ThinkingBudgetPlan: Sendable {
    let configuration: ThinkingBudgetConfiguration
    let tokenizer: any Tokenizer
    let startTokenIDs: [Int]
    let endTokenSequences: [[Int]]

    /// The sequences of `endTokenSequences` that end the reasoning only with the payload
    /// of a call after them (``ReasoningConfig/implicitEndNeedsPayload``).
    let payloadEndTokenSequences: [[Int]]
    let forcedTransitionTokenIDs: [Int]

    /// Tokens of slack before the budget within which tracking becomes exact.
    ///
    /// Covers the longest end delimiter — a partial natural close may straddle
    /// the boundary — plus the four bytes a UTF-8 scalar can span.
    let exactTrackingWindow: Int

    init(
        configuration: ThinkingBudgetConfiguration,
        reasoning: ReasoningConfig,
        tokenizer: any Tokenizer
    ) throws {
        guard let transition = configuration.transitionOverride ?? reasoning.budgetTransition
        else {
            throw ThinkingBudgetError.unsupportedReasoningProtocol
        }

        let startTokenIDs = try Self.encodeBoundary(reasoning.startDelimiter, tokenizer: tokenizer)
        let endDelimiters = [reasoning.endDelimiter] + reasoning.implicitEndDelimiters
        var endTokenSequences: [[Int]] = []
        for delimiter in endDelimiters {
            let sequence = try Self.encodeBoundary(delimiter, tokenizer: tokenizer)
            if !endTokenSequences.contains(sequence) {
                endTokenSequences.append(sequence)
            }
        }

        let payloadEndTokenSequences =
            reasoning.implicitEndNeedsPayload
            ? try reasoning.implicitEndDelimiters.map {
                try Self.encodeBoundary($0, tokenizer: tokenizer)
            } : []

        let forcedTransition =
            transition.beforeEndDelimiter + reasoning.endDelimiter
            + transition.afterEndDelimiter
        let forcedTransitionTokenIDs = tokenizer.encode(
            text: forcedTransition, addSpecialTokens: false)
        guard !forcedTransitionTokenIDs.isEmpty else {
            throw ThinkingBudgetError.unencodableTransition(forcedTransition)
        }
        try Self.validate(forcedTransitionTokenIDs)

        self.configuration = configuration
        self.tokenizer = tokenizer
        self.startTokenIDs = startTokenIDs
        self.endTokenSequences = endTokenSequences
        self.payloadEndTokenSequences = payloadEndTokenSequences
        self.forcedTransitionTokenIDs = forcedTransitionTokenIDs
        self.exactTrackingWindow = (endTokenSequences.map(\.count).max() ?? 1) + 4
    }

    /// A tracker of the reasoning boundaries of this plan, outside of reasoning.
    fileprivate func makeBoundaryTracker() -> ReasoningBoundaryTracker {
        ReasoningBoundaryTracker(
            start: startTokenIDs, ends: endTokenSequences, payloadEnds: payloadEndTokenSequences,
            tokenizer: tokenizer)
    }

    private static func encodeBoundary(
        _ boundary: String, tokenizer: any Tokenizer
    ) throws -> [Int] {
        let tokenIDs = tokenizer.encode(text: boundary, addSpecialTokens: false)
        guard !tokenIDs.isEmpty else {
            throw ThinkingBudgetError.unencodableBoundary(boundary)
        }
        try validate(tokenIDs)
        return tokenIDs
    }

    private static func validate(_ tokenIDs: [Int]) throws {
        if let invalidTokenID = tokenIDs.first(where: { $0 < 0 || $0 > Int(Int32.max) }) {
            throw ThinkingBudgetError.invalidTokenID(invalidTokenID)
        }
    }
}

private struct ReasoningBoundaryTracker: Sendable {
    struct Observation {
        var startedReasoning = false
        var endedReasoning = false
        var committedReasoningTokenCount = 0
    }

    private let start: [Int]
    private let ends: [[Int]]
    private let payloadEnds: [[Int]]
    private let tokenizer: any Tokenizer
    private var pending: [Int] = []

    /// An end that waits for the tokens after it to show whether a call starts there.
    private struct HeldEnd {
        /// The number of tokens of the end sequence.
        let tokenCount: Int
        /// The tokens after the end sequence.
        var following: [Int] = []
    }

    private var heldEnd: HeldEnd?

    private(set) var isInsideReasoning = false

    init(start: [Int], ends: [[Int]], payloadEnds: [[Int]], tokenizer: any Tokenizer) {
        precondition(!start.isEmpty && !ends.isEmpty)
        self.start = start
        self.ends = ends
        self.payloadEnds = payloadEnds
        self.tokenizer = tokenizer
    }

    /// Whether an end sequence waits for the text after it to decide. The budget does not
    /// cut in here: a call that starts must not be corrupted, and a mention is decided by
    /// its first token that is not white space.
    var awaitsPayload: Bool { heldEnd != nil }

    var hasPendingEndPrefix: Bool {
        isInsideReasoning && (!pending.isEmpty || awaitsPayload)
    }

    /// Whether the last tokens are `prefix`, a proper prefix of the start sequence that can
    /// still open a span.
    func endsOutsideReasoning(with prefix: ArraySlice<Int>) -> Bool {
        !isInsideReasoning && pending.suffix(prefix.count) == prefix
    }

    mutating func reset(with tokens: [Int]) {
        pending.removeAll(keepingCapacity: true)
        heldEnd = nil
        isInsideReasoning = false
        for token in tokens {
            _ = observe(token)
        }
    }

    mutating func observe(_ token: Int) -> Observation {
        if let heldEnd { return observe(token, after: heldEnd) }

        var observation = Observation()
        pending.append(token)

        if isInsideReasoning {
            if payloadEnds.contains(pending) {
                heldEnd = HeldEnd(tokenCount: pending.count)
                pending.removeAll(keepingCapacity: true)
                return observation
            }

            if ends.contains(pending) {
                pending.removeAll(keepingCapacity: true)
                isInsideReasoning = false
                observation.endedReasoning = true
                return observation
            }

            let held = longestSuffixThatIsProperPrefix(of: ends)
            observation.committedReasoningTokenCount = pending.count - held.count
            pending = held
        } else {
            if pending == start {
                pending.removeAll(keepingCapacity: true)
                isInsideReasoning = true
                observation.startedReasoning = true
                return observation
            }
            pending = longestSuffixThatIsProperPrefix(of: [start])
        }

        return observation
    }

    /// Observes the next token after an end sequence that waits for a call.
    ///
    /// A call ends the reasoning. A mention commits the end sequence as reasoning, and the
    /// tokens after it are observed again, because they can hold an end of their own.
    private mutating func observe(_ token: Int, after held: HeldEnd) -> Observation {
        var held = held
        held.following.append(token)
        let text = tokenizer.decode(tokenIds: held.following, skipSpecialTokens: false)

        var observation = Observation()
        switch ToolCallFrameScanner.payloadStart(in: text[...]) {
        case .needMore:
            heldEnd = held
        case .opens:
            heldEnd = nil
            isInsideReasoning = false
            observation.endedReasoning = true
        case .none:
            heldEnd = nil
            observation.committedReasoningTokenCount = held.tokenCount
            for token in held.following {
                let next = observe(token)
                observation.committedReasoningTokenCount += next.committedReasoningTokenCount
                observation.endedReasoning = next.endedReasoning
            }
        }
        return observation
    }

    mutating func finish() -> Int {
        defer {
            pending.removeAll(keepingCapacity: true)
            heldEnd = nil
        }
        let heldCount = heldEnd.map { $0.tokenCount + $0.following.count } ?? 0
        return isInsideReasoning ? pending.count + heldCount : 0
    }

    /// When a possible natural end consumes the remaining budget, constrain
    /// the next sample to a valid continuation instead of letting the prefix
    /// become reasoning text and then injecting a second closing sequence.
    func requiredEndContinuation(remainingReasoningTokens: Int) -> [Int]? {
        guard isInsideReasoning, !pending.isEmpty,
            pending.count >= max(0, remainingReasoningTokens)
        else { return nil }

        let next = ends.compactMap { sequence -> Int? in
            guard sequence.count > pending.count,
                sequence.starts(with: pending)
            else { return nil }
            return sequence[pending.count]
        }
        let unique = Array(Set(next)).sorted()
        return unique.isEmpty ? nil : unique
    }

    private func longestSuffixThatIsProperPrefix(of sequences: [[Int]]) -> [Int] {
        let maximumLength = sequences.map(\.count).max() ?? 0
        let upperBound = min(pending.count, max(0, maximumLength - 1))
        guard upperBound > 0 else { return [] }

        for length in stride(from: upperBound, through: 1, by: -1) {
            let suffix = Array(pending.suffix(length))
            if sequences.contains(where: { $0.count > length && $0.starts(with: suffix) }) {
                return suffix
            }
        }
        return []
    }
}
