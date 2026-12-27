// Copyright © 2026 Apple Inc.

/// An event of a generation that ends where the reasoning of the model closes.
package enum ReasoningGeneration: Sendable {
    /// Text of the reasoning, or text the model wrote before it.
    case segment(ReasoningEventEmitter.Segment)

    /// The reasoning closed, and the generation ends. The tokens are the whole reasoning, up to
    /// the token that closed it (``ReasoningTokenCollector/reasoningTokenIDs``).
    case closed(tokenIDs: [Int])

    /// The generation ended before the reasoning closed. The tokens are what the model wrote.
    case cut(tokenIDs: [Int])

    /// The completion information, last.
    case info(GenerateCompletionInfo)
}

/// Streams the reasoning of a model, and ends the generation at the token that closes it.
///
/// The handler runs in the generation loop, thus the loop feeds no token past the close, as it
/// would when the consumer of the stream stopped it.
package struct ReasoningTokenLoopHandler: TokenLoopHandler {
    package typealias Output = ReasoningGeneration

    /// Routes the text and finds the close.
    private var collector: ReasoningTokenCollector

    /// Creates the handler.
    ///
    /// - Parameter collector: The collector of the reasoning, which has read no token.
    package init(collector: ReasoningTokenCollector) {
        self.collector = collector
    }

    package mutating func onToken(
        _ token: Int, logProbabilities _: DeferredTokenLogProbabilities?,
        emit: (sending ReasoningGeneration) -> Bool
    ) -> TokenLoopDisposition {
        let segments = collector.ingest(token)
        guard collector.shouldStopAfterReasoning else {
            return Self.send(segments, emit: emit)
        }
        // Text after the close starts the call, which the next generation writes whole.
        let reasoning = segments.filter { segment in
            if case .reasoning = segment { true } else { false }
        }
        guard Self.send(reasoning, emit: emit).shouldContinue,
            emit(.closed(tokenIDs: collector.reasoningTokenIDs))
        else { return .cancelled }
        return .stop
    }

    package mutating func onStopToken(
        _: Int, logProbabilities _: DeferredTokenLogProbabilities?,
        emit _: (sending ReasoningGeneration) -> Bool
    ) -> TokenLoopDisposition { .more }

    /// Sends the text the collector still holds, and the tokens of a reasoning that did not close.
    package mutating func onGenerationEnd(
        emit: (sending ReasoningGeneration) -> Bool
    ) -> TokenLoopDisposition {
        let hasClosed = collector.shouldStopAfterReasoning
        let sent = Self.send(collector.finalize(), emit: emit)
        guard sent.shouldContinue, !hasClosed else { return sent }
        return emit(.cut(tokenIDs: collector.reasoningTokenIDs)) ? .more : .cancelled
    }

    package func infoEvent(_ info: GenerateCompletionInfo) -> ReasoningGeneration { .info(info) }

    /// Emits `segments` in order, up to the first the consumer does not take.
    private static func send(
        _ segments: [ReasoningEventEmitter.Segment], emit: (sending ReasoningGeneration) -> Bool
    ) -> TokenLoopDisposition {
        segments.allSatisfy { emit(.segment($0)) } ? .more : .cancelled
    }
}
