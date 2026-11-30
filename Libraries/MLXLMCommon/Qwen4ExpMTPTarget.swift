// Copyright © 2026 Apple Inc.

import MLXNN

/// The shape of the hyper-connection streams of a `qwen4_exp` target, which its MTP drafter
/// reads as target hidden rows.
public struct Qwen4ExpHyperStreamShape: Sendable, Equatable {
    /// The width of one stream, `hidden_size`.
    public let hiddenSize: Int

    /// The number of streams, `hc_count`.
    public let streamCount: Int

    /// The vocabulary of the LM head.
    public let vocabularySize: Int

    /// Creates the stream shape of a target.
    ///
    /// - Parameters:
    ///   - hiddenSize: The width of one stream, `hidden_size`.
    ///   - streamCount: The number of streams, `hc_count`.
    ///   - vocabularySize: The vocabulary of the LM head.
    public init(hiddenSize: Int, streamCount: Int, vocabularySize: Int) {
        self.hiddenSize = hiddenSize
        self.streamCount = streamCount
        self.vocabularySize = vocabularySize
    }

    /// The width of one target hidden row: every stream side by side.
    public var rowWidth: Int { hiddenSize * streamCount }
}

/// A `qwen4_exp` target that the MTP drafter of its checkpoint drafts for.
///
/// The drafter reads the target's token embedding and LM head. It also reads, through
/// ``mtpLastHiddenStatesKey``, the target's hidden rows, and these are not the final hidden
/// states: a target that conforms writes the hyper-connection streams before its final
/// `hyper_connection_mixer`, shape `[B, T, streamCount * hiddenSize]`, when the state it is
/// handed sets ``mtpEmitFlagKey``. A chunked `prepare` hands the same rows of each chunk to
/// `LMOutput.State.feedMTPPrefillChunk(tokens:output:positionDeltas:)`. The drafter keeps a cache
/// of its own, so the target shares no K/V: it writes an empty ``mtpSharedKVSourceIndicesKey``.
///
/// The MTP iterator verifies the drafts of a round in place, so the target also conforms to
/// ``SpeculativeCacheRewindModel`` and keeps the state of its recurrent layers after each verify
/// token when the state sets ``mtpVerifyKeepsSnapshotsKey``.
///
/// The protocol lives here, beside the MTP state keys, so that a target in MLXLLM and a target
/// in MLXVLM can both conform.
public protocol Qwen4ExpMTPTarget: LanguageModel {
    /// The token embedding, which embeds the drafter's input tokens.
    var mtpTokenEmbedding: Embedding { get }

    /// The LM head, or `nil` when the embedding is tied and projects the logits.
    var mtpLMHead: Linear? { get }

    /// The shape of the streams the target emits.
    var mtpHyperStreams: Qwen4ExpHyperStreamShape { get }
}
