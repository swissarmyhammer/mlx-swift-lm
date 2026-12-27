// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXLMCommon

/// Marker protocol for LLMModels
public protocol LLMModel: LanguageModel, LoRAModel {

    /// Models can implement this is they need a custom `MessageGenerator`.
    ///
    /// The default implementation returns `DefaultMessageGenerator`.
    func messageGenerator(tokenizer: Tokenizer) -> MessageGenerator

    /// The message the prompt path throws when the tokenizer has no chat
    /// template and this model forbids the plain-text prompt fallback.
    ///
    /// The default is `nil`: the model permits the fallback. A model family
    /// that ships no chat template, and whose prompts a dedicated encoder
    /// must build, returns a message that names that encoder. The prompt
    /// path then throws
    /// ``PromptPreparationError/plainTextFallbackForbidden(_:)`` with this
    /// message instead of a silent, wrong plain-text prompt.
    var missingChatTemplateRefusal: String? { get }

    /// The tokenizer that the prompt path must use for this model.
    ///
    /// The default returns `tokenizer` unchanged. A model family whose
    /// prompts a dedicated encoder must build wraps the loaded tokenizer
    /// here — DeepSeek-V4 returns a `DeepSeekV4EncodingTokenizer`, because
    /// its checkpoint ships no chat template. `LLMModelFactory._load` calls
    /// this once, thus every consumer of the loaded context speaks through
    /// the returned tokenizer.
    ///
    /// - Parameter tokenizer: the tokenizer loaded from the checkpoint.
    /// - Returns: the tokenizer for the prompt path.
    func promptTokenizer(wrapping tokenizer: any Tokenizer) -> any Tokenizer
}

extension LLMModel {

    /// Default prepare step for ``LLMModel``.
    ///
    /// Evaluates the prompt into the cache in chunks of at most
    /// `PrefillParameters.stepSize`, or of the model's
    /// `defaultPrefillStepSize` when the caller sets none, and never above the
    /// model's `maximumPrefillStepSize`, leaving one token for the
    /// `TokenIterator`'s first forward. With `PrefillParameters.Chunking.balanced`
    /// (the default) the chunks are equal-sized, so no forward is a small
    /// remainder paying full attention cost against the whole prompt.
    ///
    /// When `state` asks for MTP drafter state and carries an
    /// `MLXLMCommon/mtpPrefillChunkHandlerKey` handler, each chunk's hidden
    /// rows go to the handler right after the chunk's forward.
    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws
        -> PrepareResult
    {
        try prepareInChunks(
            input, cache: cache, state: state, prefill: prefill,
            defaultStepSize: defaultPrefillStepSize, maximumStepSize: maximumPrefillStepSize)
    }

    /// The prepare step of ``prepare(_:cache:state:prefill:)``, in chunks of at
    /// most `defaultStepSize` tokens when `prefill` sets no step size, and of at
    /// most `maximumStepSize` tokens in any case.
    ///
    /// A model with a prefill step of its own calls this from its own
    /// `prepare`, because a conforming type cannot call the default of the
    /// protocol extension.
    ///
    /// - Parameters:
    ///   - input: The prompt.
    ///   - cache: The cache of each layer, which the prefill fills.
    ///   - state: The model state of the first chunk; its MTP keys ask for the
    ///     drafter state of each chunk.
    ///   - prefill: The step size, the chunking and the progress observer.
    ///   - defaultStepSize: The step size when `prefill` sets none.
    ///   - maximumStepSize: The cap on every step, or nil for none.
    /// - Returns: The tokens the iterator still has to read: the whole prompt
    ///   when it fits in one step, else the tokens after the last chunk.
    /// - Throws: `CancellationError` when the task is cancelled between two
    ///   chunks.
    func prepareInChunks(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters,
        defaultStepSize: Int, maximumStepSize: Int? = nil
    ) throws -> PrepareResult {
        let stepSize = prefill.resolvedStepSize(
            defaultStepSize: defaultStepSize, maximumStepSize: maximumStepSize)
        let y = try input.text.promptRow()
        let total = y.tokens.size

        // A prompt that fits in one chunk is handed to the iterator whole,
        // keeping short prompts bitwise-identical to the pre-chunking path.
        // `.unchunked` (forEachChunk processes nothing) takes the same route
        // at any prompt length.
        guard total > stepSize else { return .tokens(y) }

        var processed = 0
        try withPreparedCache(cache, lengths: y.sequenceLengths) {
            // asyncEval lets the CPU build chunk N+1's graph while the GPU evaluates
            // chunk N. Under .remainder the reserved tail is the legacy leftover
            // (up to a full step) rather than a single token.
            var chunkState: LMOutput.State? = state
            processed = try prefill.forEachChunk(
                total: total, reserving: prefill.chunking == .remainder ? stepSize : 1,
                defaultStepSize: defaultStepSize, maximumStepSize: maximumStepSize
            ) { range in
                // The CPU cuts the chunk out of the prompt. The GPU would do so only after the
                // chunk before, and a model that reads rows by token on the CPU would wait.
                let input = Device.withDefaultDevice(.cpu) { y[.newAxis, range] }
                let output = self(input, cache: cache.isEmpty ? nil : cache, state: chunkState)
                chunkState = output.state
                state?.feedMTPPrefillChunk(tokens: input.tokens, output: output)
                asyncEval(cache)
            }

            // Single sync after the loop to flush any remaining async work.
            if processed > 0 {
                eval(cache)
            }
        }

        return .tokens(y[processed...])
    }

    public func messageGenerator(tokenizer: Tokenizer) -> MessageGenerator {
        DefaultMessageGenerator()
    }

    /// The default refusal: `nil`, which permits the plain-text prompt
    /// fallback for models whose tokenizer has no chat template.
    public var missingChatTemplateRefusal: String? {
        nil
    }

    /// The default prompt tokenizer: the loaded tokenizer itself, unchanged.
    ///
    /// - Parameter tokenizer: the tokenizer loaded from the checkpoint.
    /// - Returns: the same tokenizer.
    public func promptTokenizer(wrapping tokenizer: any Tokenizer) -> any Tokenizer {
        tokenizer
    }
}
