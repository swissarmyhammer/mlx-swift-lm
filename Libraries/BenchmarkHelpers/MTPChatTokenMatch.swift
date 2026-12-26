// Copyright © 2026 Apple Inc.

import MLXLMCommon

/// One token a chat turn generated, with the candidates the sampler chose among
/// when the session reported them.
public struct MTPChatToken: Sendable, Equatable {
    /// The vocabulary token ID.
    public let token: Int
    /// The most likely tokens at this step in descending order, or empty when
    /// the session did not report them: a speculative session does not ask for
    /// them, because asking makes it decode without speculation, and no session
    /// reports them for its stop token.
    public let candidates: [GenerateTokenLogProbability]

    /// Creates a token with the candidates of its step.
    public init(token: Int, candidates: [GenerateTokenLogProbability] = []) {
        self.token = token
        self.candidates = candidates
    }
}

/// How the tokens of an MTP turn compare with the tokens of the plain turn.
///
/// A greedy MTP turn cannot always reproduce the plain turn bit for bit. Its
/// verify pass runs several tokens through the target in one forward, whose
/// kernels round differently from a one-token step, so where two tokens of
/// plain decoding lie close the argmax can flip. Plain decoding flips the same
/// way between a warm and a cold prompt cache.
///
/// One parting proves little: it says that rounding or an error moved the
/// logits, not which. So a match asks only that both tokens are among the
/// ``candidateCount`` best of plain's own row, which finds an MTP turn that
/// writes another text, and sets no limit on the gap between them. How near
/// the logits of a verify are to those of one-token steps is measured over many
/// positions, by `Qwen4DecodeAccuracyTests`.
public enum MTPChatTokenMatch: Sendable, Equatable {
    /// The MTP turn generated exactly the tokens of the plain turn.
    case exact
    /// The turns part where both tokens are among the candidates of plain's
    /// row. `gap` is how far below the best logit the lower of the two lies.
    case rounded(step: Int, gap: Float)
    /// The turns part anywhere else: a token is not among the candidates of
    /// plain's row, plain reported none, or a turn ended at `step`.
    case diverged(step: Int)

    /// The best tokens of a row of plain decoding that a decode which rounds
    /// otherwise may write.
    ///
    /// Measured on Qwen4-35B-A3B-oQ4e over 2,304 positions of 12 texts, with
    /// MTP and plain decoding made to write the same tokens: the best token of
    /// an MTP row was the best of plain's row at 2,256, the second at 42, the
    /// third at 5 and the fourth at 1, and as much as 2.1 logits below the best.
    public static let candidateCount = 4

    /// Compares the tokens of an MTP turn with the tokens of the plain turn of
    /// the same prompt.
    public init(mtp: [MTPChatToken], plain: [MTPChatToken]) {
        guard
            let step = zip(mtp, plain).enumerated().first(where: { $1.0.token != $1.1.token })?
                .offset
                ?? (mtp.count == plain.count ? nil : Swift.min(mtp.count, plain.count))
        else {
            self = .exact
            return
        }
        guard mtp.indices.contains(step), plain.indices.contains(step) else {
            self = .diverged(step: step)
            return
        }
        self.init(
            partingAt: step, mtpToken: mtp[step].token, plainToken: plain[step].token,
            candidates: plain[step].candidates)
    }

    /// The match of two turns that part at `step`.
    ///
    /// - Parameters:
    ///   - step: The first token where the turns part.
    ///   - mtpToken: The token MTP wrote there.
    ///   - plainToken: The token plain decoding wrote there.
    ///   - candidates: The best tokens of plain's row there.
    public init(
        partingAt step: Int, mtpToken: Int, plainToken: Int,
        candidates: [GenerateTokenLogProbability]
    ) {
        let logProbabilities = [mtpToken, plainToken].compactMap { token in
            candidates.first { $0.token == token }?.logProbability
        }
        guard logProbabilities.count == 2, let lowest = logProbabilities.min(),
            let best = candidates.map(\.logProbability).max()
        else {
            self = .diverged(step: step)
            return
        }
        self = .rounded(step: step, gap: best - lowest)
    }

    /// Whether the MTP turn wrote what plain decoding writes, up to rounding.
    public var holds: Bool {
        if case .diverged = self { return false }
        return true
    }

    /// The match in a result line.
    public var summary: String {
        switch self {
        case .exact:
            return "exact"
        case .rounded(let step, let gap):
            return "rounded apart at token \(step), gap \(gap)"
        case .diverged(let step):
            return "diverged at token \(step)"
        }
    }
}

/// An event of a chat turn whose tokens are recorded: a token, or an event of
/// the session's own handler.
enum MTPChatTokenEvent: Sendable, GenerationProviding {
    case token(MTPChatToken)
    case generation(Generation)

    var generation: Generation? {
        if case .generation(let generation) = self { return generation }
        return nil
    }

    init(generation: Generation) {
        self = .generation(generation)
    }
}

/// Records each token of a chat turn, and the most likely candidates of its
/// step when the session reports them.
///
/// Reading the candidates does not change decoding: a greedy iterator samples
/// from the logits either way and only reads the log probabilities beside them.
struct MTPChatTokenRecorder: GenerationTransformer {
    /// The candidates to report for each step, or `nil` to report none. A
    /// speculative session must report none: asking for them turns its MTP off.
    let candidateCount: Int?

    func configure(_ parameters: inout GenerateParameters) {
        if let candidateCount {
            parameters.logProbabilities = candidateCount
        }
    }

    func makeHandler(wrapping base: TextToolTokenLoopHandler) -> Handler {
        Handler(base: base)
    }

    /// Emits each token before the events the session's handler makes of it.
    struct Handler: TokenLoopHandler {
        var base: TextToolTokenLoopHandler

        var additionalStopTokenIDs: Set<Int> { base.additionalStopTokenIDs }
        var receivesStopTokens: Bool { base.receivesStopTokens }

        mutating func onToken(
            _ token: Int, logProbabilities: DeferredTokenLogProbabilities?,
            emit: (sending MTPChatTokenEvent) -> Bool
        ) -> TokenLoopDisposition {
            guard emit(.token(Self.record(token, logProbabilities))) else { return .cancelled }
            return base.onToken(token, logProbabilities: logProbabilities) {
                emit(.generation($0))
            }
        }

        mutating func onStopToken(
            _ token: Int, logProbabilities: DeferredTokenLogProbabilities?,
            emit: (sending MTPChatTokenEvent) -> Bool
        ) -> TokenLoopDisposition {
            guard emit(.token(Self.record(token, logProbabilities))) else { return .cancelled }
            return base.onStopToken(token, logProbabilities: logProbabilities) {
                emit(.generation($0))
            }
        }

        mutating func onGenerationEnd(
            emit: (sending MTPChatTokenEvent) -> Bool
        ) -> TokenLoopDisposition {
            base.onGenerationEnd { emit(.generation($0)) }
        }

        func infoEvent(_ info: GenerateCompletionInfo) -> MTPChatTokenEvent {
            .generation(base.infoEvent(info))
        }

        private static func record(
            _ token: Int, _ logProbabilities: DeferredTokenLogProbabilities?
        ) -> MTPChatToken {
            MTPChatToken(
                token: token,
                candidates: logProbabilities?.materialize().topLogProbabilities ?? [])
        }
    }
}
