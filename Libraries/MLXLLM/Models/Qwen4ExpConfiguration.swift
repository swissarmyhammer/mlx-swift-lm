// Copyright © 2026 Apple Inc.

// Port of the `qwen4_exp` configuration of mlx-lm bf0446b
// (`mlx_lm/models/qwen4_exp/config.py`: `TextArgs`, `ModelArgs`).

import Foundation
import MLXLMCommon

/// The text configuration of a `qwen4_exp` checkpoint (`text_config`, model type
/// `qwen4_exp_text`): Qwen3-Next with QSA sparse attention, hyper connections and n-gram
/// per-layer embeddings (PLE).
public struct Qwen4ExpTextConfiguration: Codable, Sendable {
    /// `hidden_size`: the width of one hyper-connection stream.
    public var hiddenSize: Int
    /// `num_hidden_layers`.
    public var hiddenLayers: Int
    /// `num_attention_heads`: the query heads of a full-attention layer.
    public var attentionHeads: Int
    /// `num_key_value_heads`: the key and value heads of a full-attention layer.
    public var kvHeads: Int
    /// `head_dim`: the width of one attention head.
    public var headDim: Int
    /// `vocab_size`.
    public var vocabularySize: Int
    /// `rms_norm_eps`.
    public var rmsNormEps: Float
    /// `rope_parameters`: `rope_theta` and `partial_rotary_factor` among them.
    public var ropeParameters: [String: StringOrNumber]
    /// `eos_token_id`: the first one ends the n-gram context of the PLE.
    public var eosTokenId: IntOrIntArray
    /// `num_experts`.
    public var expertCount: Int
    /// `num_experts_per_tok`.
    public var expertsPerToken: Int
    /// `moe_intermediate_size`: the inner width of each routed expert.
    public var moeIntermediateSize: Int
    /// `shared_expert_intermediate_size`.
    public var sharedExpertIntermediateSize: Int
    /// `linear_num_key_heads`: the key heads of a gated delta layer.
    public var linearKeyHeads: Int
    /// `linear_num_value_heads`: the value heads of a gated delta layer.
    public var linearValueHeads: Int
    /// `linear_key_head_dim`.
    public var linearKeyHeadDim: Int
    /// `linear_value_head_dim`.
    public var linearValueHeadDim: Int
    /// `linear_conv_kernel_dim`.
    public var linearConvKernelSize: Int
    /// `hc_count`: the number of hyper-connection streams.
    public var hyperConnectionCount: Int
    /// `hc_lowrank`: the rank of the stream mix.
    public var hyperConnectionLowRank: Int
    /// `indexer_n_heads`: the query heads of the QSA indexer.
    public var indexerHeads: Int
    /// `indexer_kv_heads`: the key heads of the QSA indexer.
    public var indexerKVHeads: Int
    /// `indexer_head_dim`.
    public var indexerHeadDim: Int
    /// `indexer_budget`: the most past tokens a query attends to.
    public var indexerBudget: Int
    /// `indexer_compress_ratio`: the tokens of one compressed key block.
    public var indexerCompressRatio: Int
    /// `ngram_size`: the length of the longest n-gram.
    public var ngramSize: Int
    /// `heads_per_ngram`: the hash heads of each n-gram length.
    public var headsPerNgram: Int
    /// `ngram_vocab_size_base`: the head tables have the primes after this many rows.
    public var ngramVocabularySizeBase: Int
    /// `ple_embed_dim`: the width of the concatenated n-gram head embeddings.
    public var pleEmbeddingDimensions: Int
    /// `ple_layer_ids`: the decoder layers with a PLE, counted from 1.
    public var pleLayerIds: [Int]
    /// `ple_conv_kernel_size` (4 when the config has none).
    public var pleConvKernelSize: Int
    /// `split_ngram_parts`: the equal row shards (`ngram_embedding.shards.K`) of each n-gram
    /// table in the checkpoint, or `nil` when the config does not state them. The reference
    /// does not read it; a tensor-parallel split keeps the rows of whole shards on each process.
    public var ngramShardCount: Int?
    /// `make_ngram_vocab_size_divisible_by`: the multiple the rows of all head tables of a PLE
    /// layer round up to before they split into ``ngramShardCount`` shards (1 when the config
    /// has none). Qwen3.8-Flash-Next states 128, Qwen4-35B-A3B 512.
    public var ngramVocabularyPaddingMultiple: Int
    /// `seed`: the seed of the n-gram hash (1234 when the config has none).
    public var seed: Int
    /// The attention kind of each layer, `"linear_attention"` or `"full_attention"`, from
    /// `layer_types`, else every `full_attention_interval`-th layer.
    public var layerTypes: [String]
    /// `output_gate_type`: the activation of the gated delta output gate (`hidden_act` when the
    /// config has none).
    public var outputGateType: String
    /// `tie_word_embeddings`.
    public var tieWordEmbeddings: Bool

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabularySize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeParameters = "rope_parameters"
        case eosTokenId = "eos_token_id"
        case expertCount = "num_experts"
        case expertsPerToken = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case linearKeyHeads = "linear_num_key_heads"
        case linearValueHeads = "linear_num_value_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelSize = "linear_conv_kernel_dim"
        case hyperConnectionCount = "hc_count"
        case hyperConnectionLowRank = "hc_lowrank"
        case indexerHeads = "indexer_n_heads"
        case indexerKVHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim"
        case indexerBudget = "indexer_budget"
        case indexerCompressRatio = "indexer_compress_ratio"
        case ngramSize = "ngram_size"
        case headsPerNgram = "heads_per_ngram"
        case ngramVocabularySizeBase = "ngram_vocab_size_base"
        case pleEmbeddingDimensions = "ple_embed_dim"
        case pleLayerIds = "ple_layer_ids"
        case pleConvKernelSize = "ple_conv_kernel_size"
        case ngramShardCount = "split_ngram_parts"
        case ngramVocabularyPaddingMultiple = "make_ngram_vocab_size_divisible_by"
        case seed
        case layerTypes = "layer_types"
        case outputGateType = "output_gate_type"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    /// The keys that only the decoder reads.
    private enum DecodingOnlyKeys: String, CodingKey {
        case fullAttentionInterval = "full_attention_interval"
        case hiddenAct = "hidden_act"
    }

    /// The defaults of the reference for the optional fields.
    private enum Defaults {
        static let pleConvKernelSize = 4
        static let seed = 1234
        static let fullAttentionInterval = 4
        static let hiddenAct = "silu"
        static let partialRotaryFactor: Float = 1
    }

    /// Decodes the `text_config` of a `qwen4_exp` checkpoint; a key the config may omit takes
    /// its default from `Defaults`.
    ///
    /// - Parameter decoder: the decoder of the `text_config` object.
    /// - Throws: `DecodingError` when a required key is missing or has the wrong type.
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let extra = try decoder.container(keyedBy: DecodingOnlyKeys.self)
        hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try container.decode(Int.self, forKey: .kvHeads)
        headDim = try container.decode(Int.self, forKey: .headDim)
        vocabularySize = try container.decode(Int.self, forKey: .vocabularySize)
        rmsNormEps = try container.decode(Float.self, forKey: .rmsNormEps)
        ropeParameters = try container.decode(
            [String: StringOrNumber].self, forKey: .ropeParameters)
        eosTokenId = try container.decode(IntOrIntArray.self, forKey: .eosTokenId)
        expertCount = try container.decode(Int.self, forKey: .expertCount)
        expertsPerToken = try container.decode(Int.self, forKey: .expertsPerToken)
        moeIntermediateSize = try container.decode(Int.self, forKey: .moeIntermediateSize)
        sharedExpertIntermediateSize = try container.decode(
            Int.self, forKey: .sharedExpertIntermediateSize)
        linearKeyHeads = try container.decode(Int.self, forKey: .linearKeyHeads)
        linearValueHeads = try container.decode(Int.self, forKey: .linearValueHeads)
        linearKeyHeadDim = try container.decode(Int.self, forKey: .linearKeyHeadDim)
        linearValueHeadDim = try container.decode(Int.self, forKey: .linearValueHeadDim)
        linearConvKernelSize = try container.decode(Int.self, forKey: .linearConvKernelSize)
        hyperConnectionCount = try container.decode(Int.self, forKey: .hyperConnectionCount)
        hyperConnectionLowRank = try container.decode(Int.self, forKey: .hyperConnectionLowRank)
        indexerHeads = try container.decode(Int.self, forKey: .indexerHeads)
        indexerKVHeads = try container.decode(Int.self, forKey: .indexerKVHeads)
        indexerHeadDim = try container.decode(Int.self, forKey: .indexerHeadDim)
        indexerBudget = try container.decode(Int.self, forKey: .indexerBudget)
        indexerCompressRatio = try container.decode(Int.self, forKey: .indexerCompressRatio)
        ngramSize = try container.decode(Int.self, forKey: .ngramSize)
        headsPerNgram = try container.decode(Int.self, forKey: .headsPerNgram)
        ngramVocabularySizeBase = try container.decode(Int.self, forKey: .ngramVocabularySizeBase)
        pleEmbeddingDimensions = try container.decode(Int.self, forKey: .pleEmbeddingDimensions)
        pleLayerIds = try container.decode([Int].self, forKey: .pleLayerIds)
        pleConvKernelSize =
            try container.decodeIfPresent(Int.self, forKey: .pleConvKernelSize)
            ?? Defaults.pleConvKernelSize
        ngramShardCount = try container.decodeIfPresent(Int.self, forKey: .ngramShardCount)
        ngramVocabularyPaddingMultiple = max(
            try container.decodeIfPresent(Int.self, forKey: .ngramVocabularyPaddingMultiple) ?? 1,
            1)
        seed = try container.decodeIfPresent(Int.self, forKey: .seed) ?? Defaults.seed
        layerTypes = try HybridAttentionSchedule(
            hiddenLayerCount: hiddenLayers,
            fullAttentionInterval: try extra.decodeIfPresent(
                Int.self, forKey: .fullAttentionInterval) ?? Defaults.fullAttentionInterval,
            explicitLayerTypes: try container.decodeIfPresent([String].self, forKey: .layerTypes)
                .flatMap { $0.isEmpty ? nil : $0 }
        ).layerTypes
        outputGateType =
            try container.decodeIfPresent(String.self, forKey: .outputGateType)
            ?? extra.decodeIfPresent(String.self, forKey: .hiddenAct) ?? Defaults.hiddenAct
        tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
    }

    /// `rope_theta` of `rope_parameters`.
    public var ropeTheta: Float {
        ropeParameter("rope_theta") ?? 0
    }

    /// `partial_rotary_factor` of `rope_parameters` (1 when it has none).
    public var partialRotaryFactor: Float {
        ropeParameter("partial_rotary_factor") ?? Defaults.partialRotaryFactor
    }

    /// The value of `key` in `rope_parameters` as a float, or `nil` when it has none.
    private func ropeParameter(_ key: String) -> Float? {
        ropeParameters[key]?.asFloat()
    }

    /// Whether layer `index` is a gated delta (linear-attention) layer.
    public func isLinearLayer(_ index: Int) -> Bool {
        layerTypes[index] == HybridAttentionSchedule.linearAttention
    }

    /// The index among the PLE layers of decoder layer `index`, or `nil` when the layer has no
    /// PLE. `ple_layer_ids` counts layers from 1.
    public func pleLayerIndex(ofLayer index: Int) -> Int? {
        pleLayerIds.firstIndex(of: index + 1)
    }

    /// The sizes of a full-attention layer and of its QSA indexer.
    var attentionConfiguration: Qwen4ExpAttentionConfiguration {
        Qwen4ExpAttentionConfiguration(
            hiddenSize: hiddenSize, attentionHeads: attentionHeads, kvHeads: kvHeads,
            headDim: headDim, rmsNormEps: rmsNormEps, ropeTheta: ropeTheta,
            partialRotaryFactor: partialRotaryFactor, indexerHeads: indexerHeads,
            indexerKVHeads: indexerKVHeads, indexerHeadDim: indexerHeadDim,
            indexerBudget: indexerBudget, indexerCompressRatio: indexerCompressRatio)
    }

    /// The parameters of a PLE layer.
    public var pleConfiguration: Qwen4ExpPLEConfiguration {
        Qwen4ExpPLEConfiguration(
            ngram: Qwen4ExpNGramConfiguration(
                vocabularySize: vocabularySize, eosTokenId: eosTokenId.values[0],
                ngramSize: ngramSize, headsPerNgram: headsPerNgram,
                embeddingDimensions: pleEmbeddingDimensions,
                vocabularySizeBase: ngramVocabularySizeBase, seed: seed),
            hiddenSize: hiddenSize, streamCount: hyperConnectionCount,
            convKernelSize: pleConvKernelSize, rmsNormEps: rmsNormEps)
    }
}

extension Qwen4ExpTextConfiguration: ModelConfigurationValidating {
    /// Checks that `rope_parameters` has a `rope_theta`, that each PLE layer exists and is a
    /// linear layer, whose `ArraysCache` holds the PLE slots, and that the n-gram heads split
    /// the PLE width evenly.
    ///
    /// - Throws: `ModelFactoryError.invalidConfiguration` naming the field.
    public func validateModelConfiguration() throws {
        guard ropeParameter("rope_theta") != nil else {
            throw ModelFactoryError.invalidConfiguration("rope_parameters has no rope_theta")
        }
        for id in pleLayerIds {
            guard (1 ... hiddenLayers).contains(id), isLinearLayer(id - 1) else {
                throw ModelFactoryError.invalidConfiguration(
                    "ple_layer_ids names layer \(id), which is not a linear_attention layer")
            }
        }
        let headCount = pleConfiguration.ngram.headCount
        guard headCount > 0, pleEmbeddingDimensions.isMultiple(of: headCount) else {
            throw ModelFactoryError.invalidConfiguration(
                "ple_embed_dim \(pleEmbeddingDimensions) does not split into \(headCount) heads")
        }
    }
}

/// The configuration of a `qwen4_exp` checkpoint: the model type and the text configuration.
///
/// The checkpoint also carries a vision configuration, which this text model does not read.
public struct Qwen4ExpConfiguration: Codable, Sendable, ModelConfigurationValidating {
    /// `model_type`: `qwen4_exp`.
    public var modelType: String
    /// `text_config`.
    public var textConfiguration: Qwen4ExpTextConfiguration

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfiguration = "text_config"
    }

    /// Checks the text configuration; see
    /// ``Qwen4ExpTextConfiguration/validateModelConfiguration()``.
    public func validateModelConfiguration() throws {
        try textConfiguration.validateModelConfiguration()
    }
}
