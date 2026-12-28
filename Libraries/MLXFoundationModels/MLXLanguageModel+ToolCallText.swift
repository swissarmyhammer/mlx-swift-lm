// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import Foundation
import MLXLMCommon

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
extension MLXLanguageModel {

    /// Receives the text of a tool call while the model writes it.
    ///
    /// The framework gets a tool call only when it is complete. A host that must read it
    /// earlier, such as one that stops a model that repeats itself inside the arguments, binds
    /// an observer around the call to the executor:
    ///
    /// ```swift
    /// try await MLXLanguageModel.$toolCallTextObserver.withValue({ watch.read($0) }) {
    ///     try await executor.respond(to: request, model: model, streamingInto: channel)
    /// }
    /// ```
    ///
    /// The pieces are the raw text of the model in its order, with the escapes of the call and
    /// with those of its markers that the parser takes for a part of it. Answer text and
    /// reasoning are not in them, because the pass gives those to the framework. The call can
    /// still turn out to be malformed.
    ///
    /// The pass waits for each call of the observer, so the observer must return at once.
    /// Without an observer the pass does no work for it.
    ///
    /// The binding is guaranteed to reach the executor only when the host calls
    /// `Executor.respond` directly, on the same task that binds it.
    @TaskLocal public static var toolCallTextObserver: (@Sendable (String) -> Void)?
}

/// Decodes the tokens of the tool calls of one pass for
/// ``MLXLanguageModel/toolCallTextObserver``.
///
/// It decodes a few tokens at a time, each of them once, so its cost does not grow with the
/// length of a line.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
struct ToolCallTextRelay {
    /// The tokens of one piece. A piece grows past it until it ends in a whole character, and
    /// the end of a call makes it shorter.
    static let tokensPerPiece = 16

    private let observer: @Sendable (String) -> Void
    private var detokenizer: NaiveStreamingDetokenizer
    private var waitingTokenCount = 0
    private var isInsideCall = false

    /// Makes the relay of one pass, or nil when nobody observes the pass.
    ///
    /// - Parameter tokenizer: The tokenizer of the model
    init?(tokenizer: any MLXLMCommon.Tokenizer) {
        guard let observer = MLXLanguageModel.toolCallTextObserver else { return nil }
        self.observer = observer
        detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
    }

    /// Takes the next token of the pass, and keeps it when it is part of a call: the token that
    /// opens the call, the one that closes it, and each token between them.
    ///
    /// - Parameters:
    ///   - token: The token
    ///   - endsInsideCall: Whether the decoder of the pass is inside a call after the token
    mutating func read(_ token: Int, endsInsideCall: Bool) {
        guard isInsideCall || endsInsideCall else { return }
        isInsideCall = endsInsideCall
        detokenizer.append(token: token)
        waitingTokenCount += 1
        guard isInsideCall else { return finish() }
        guard waitingTokenCount >= Self.tokensPerPiece, let text = detokenizer.next() else {
            return
        }
        detokenizer.startNewSegment()
        waitingTokenCount = 0
        if !text.isEmpty { observer(text) }
    }

    /// Gives the observer the rest of a call. Call it after the last token of the pass too,
    /// because the output can end inside a call.
    mutating func finish() {
        waitingTokenCount = 0
        if let text = detokenizer.finish() { observer(text) }
    }
}

#endif  // canImport(FoundationModels, _version: 2)
#endif  // FoundationModelsIntegration
