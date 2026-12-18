// Copyright © 2026 Apple Inc.

// Port of the `mistral_large5` configuration of oMLX 0.8.6
// (`omlx/patches/mistral_large5/config.py`: `TextConfig`, `ModelConfig`).

import Foundation
import MLXLMCommon

/// The mixer of one Mistral Large 5 decoder block.
public enum MistralLarge5MixerKind: String, Codable, Sendable {
    /// A gated DeltaProduct (GDP) linear-attention mixer, `M` in `hybrid_layer_pattern`.
    case linearAttention = "linear_attention"
    /// A NoPE multi-query attention mixer, `*` in `hybrid_layer_pattern`.
    case fullAttention = "full_attention"
}

/// The feed-forward network of one Mistral Large 5 decoder block.
public enum MistralLarge5FeedForwardKind: String, Codable, Sendable {
    /// No feed-forward network: the block has only its mixer.
    case none
    /// A dense clamped squared-ReLU network, `-` in `hybrid_layer_pattern`.
    case dense
    /// A latent shortcut mixture of experts, `E` in `hybrid_layer_pattern`.
    case moe
}

/// An error in the layer pattern of a Mistral Large 5 configuration.
public enum MistralLarge5ConfigurationError: Error, Equatable, CustomStringConvertible {
    /// A symbol of `hybrid_layer_pattern` that is not a mixer (`M`, `*`) or the first FFN
    /// (`-`, `E`) after a mixer.
    case unexpectedPatternSymbol(Character, position: Int)
    /// The configuration has neither `hybrid_layer_pattern` nor `layer_types` with
    /// `ffn_layer_types`.
    case missingLayerPattern
    /// The lists of the layer pattern do not have the same length.
    case layerCountMismatch(mixers: Int, feedForwards: Int)

    public var description: String {
        switch self {
        case .unexpectedPatternSymbol(let symbol, let position):
            "Unexpected \"\(symbol)\" at position \(position) of hybrid_layer_pattern: a block "
                + "is a mixer (M or *) and at most one FFN (- or E)."
        case .missingLayerPattern:
            "A mistral_large5 text_config needs hybrid_layer_pattern, or layer_types and "
                + "ffn_layer_types."
        case .layerCountMismatch(let mixers, let feedForwards):
            "layer_types has \(mixers) entries and ffn_layer_types has \(feedForwards)."
        }
    }
}

/// The layer kinds of a Mistral Large 5 `hybrid_layer_pattern`.
public enum MistralLarge5LayerPattern {
    /// Splits `pattern` into the mixer and the FFN of each block.
    ///
    /// A block is a mixer (`M` GDP, `*` attention), followed by at most one FFN (`-` dense,
    /// `E` MoE).
    ///
    /// - Parameter pattern: The `hybrid_layer_pattern` of the configuration.
    /// - Returns: The mixer and the FFN of each block.
    /// - Throws: ``MistralLarge5ConfigurationError/unexpectedPatternSymbol(_:position:)``.
    public static func parse(_ pattern: String) throws -> (
        mixers: [MistralLarge5MixerKind], feedForwards: [MistralLarge5FeedForwardKind]
    ) {
        var mixers: [MistralLarge5MixerKind] = []
        var feedForwards: [MistralLarge5FeedForwardKind] = []
        for (position, symbol) in pattern.enumerated() {
            switch symbol {
            case "M":
                mixers.append(.linearAttention)
                feedForwards.append(.none)
            case "*":
                mixers.append(.fullAttention)
                feedForwards.append(.none)
            case "-" where feedForwards.last == MistralLarge5FeedForwardKind.none:
                feedForwards[feedForwards.count - 1] = .dense
            case "E" where feedForwards.last == MistralLarge5FeedForwardKind.none:
                feedForwards[feedForwards.count - 1] = .moe
            default:
                throw MistralLarge5ConfigurationError.unexpectedPatternSymbol(
                    symbol, position: position)
            }
        }
        return (mixers, feedForwards)
    }
}

/// The DSA indexer settings of the MTP head (`mtp_config.dsa`).
public struct MistralLarge5MTPIndexerConfiguration: Codable, Sendable, Hashable {
    /// `topk`: the most keys one query attends to, or `nil` for dense attention.
    public var topK: Int?
    /// `n_heads`.
    public var heads: Int?
    /// `head_dim`.
    public var headDim: Int?
    /// `norm_eps`.
    public var normEps: Float?

    enum CodingKeys: String, CodingKey {
        case topK = "topk"
        case heads = "n_heads"
        case headDim = "head_dim"
        case normEps = "norm_eps"
    }
}

/// The bundled MTP head settings (`mtp_config`).
public struct MistralLarge5MTPConfiguration: Codable, Sendable, Hashable {
    /// `n_layers`: the decoder layers of the head.
    public var layerCount: Int
    /// `depth`: the most draft tokens of one round that the head was trained for.
    public var depth: Int
    /// `norm_strategy`: `"megatron"` normalizes the embedding and the hidden row before the
    /// EAGLE projection.
    public var normStrategy: String
    /// `is_moe`: the layers have a latent MoE, else a dense FFN.
    public var isMoE: Bool
    /// `shortcut_moe`: the MoE routes from the residual before attention.
    public var shortcutMoE: Bool
    /// `dsa`: the indexer of the head attention.
    public var indexer: MistralLarge5MTPIndexerConfiguration?

    enum CodingKeys: String, CodingKey {
        case layerCount = "n_layers"
        case depth
        case normStrategy = "norm_strategy"
        case isMoE = "is_moe"
        case shortcutMoE = "shortcut_moe"
        case indexer = "dsa"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        layerCount = try container.decodeIfPresent(Int.self, forKey: .layerCount) ?? 1
        depth = try container.decodeIfPresent(Int.self, forKey: .depth) ?? 3
        normStrategy =
            try container.decodeIfPresent(String.self, forKey: .normStrategy) ?? "megatron"
        isMoE = try container.decodeIfPresent(Bool.self, forKey: .isMoE) ?? true
        shortcutMoE = try container.decodeIfPresent(Bool.self, forKey: .shortcutMoE) ?? false
        indexer = try container.decodeIfPresent(
            MistralLarge5MTPIndexerConfiguration.self, forKey: .indexer)
    }
}

/// The text configuration of a `mistral_large5` checkpoint (`text_config`): NemoChonk, a
/// hybrid of gated DeltaProduct linear attention and NoPE sparse multi-query attention, with
/// three wide residual streams and a latent shortcut mixture of experts.
public struct MistralLarge5TextConfiguration: Codable, Sendable, Hashable {
    /// `vocab_size`.
    public var vocabularySize: Int
    /// `hidden_size`.
    public var hiddenSize: Int
    /// `num_attention_heads`: the query heads of an attention layer.
    public var attentionHeads: Int
    /// `num_key_value_heads`: the key and value heads of an attention layer.
    public var kvHeads: Int
    /// `head_dim`: the width of a query and a key head.
    public var headDim: Int
    /// `v_head_dim`: the width of a value head (`head_dim` when the config has none).
    public var valueHeadDim: Int
    /// `intermediate_size`: the inner width of a dense FFN.
    public var intermediateSize: Int
    /// `rms_norm_eps`.
    public var rmsNormEps: Float
    /// `tie_word_embeddings`.
    public var tieWordEmbeddings: Bool
    /// The mixer of each block.
    public var mixers: [MistralLarge5MixerKind]
    /// The FFN of each block.
    public var feedForwards: [MistralLarge5FeedForwardKind]
    /// `index_topk_pattern`: `F` for an attention layer with its own indexer, `S` for one that
    /// shares the selection of the layer before it, `D` for dense attention.
    public var indexTopKPattern: [String]
    /// `activation_tanh_clamp_scale`: the bound of the tanh clamp before the squared ReLU.
    public var activationClampScale: Float
    /// `num_residual_streams`.
    public var residualStreams: Int
    /// `wide_residual_max_forget`: the most a write lowers a stream.
    public var wideResidualMaxForget: Float
    /// `linear_num_key_heads`.
    public var linearKeyHeads: Int
    /// `linear_num_value_heads`.
    public var linearValueHeads: Int
    /// `linear_key_head_dim`.
    public var linearKeyHeadDim: Int
    /// `linear_value_head_dim`.
    public var linearValueHeadDim: Int
    /// `linear_conv_kernel_dim`.
    public var linearConvKernelSize: Int
    /// `linear_num_householder`: the rank-1 delta updates of each token.
    public var householderSteps: Int
    /// `linear_decay_lower_bound`: the floor of the log decay, or `nil` for none.
    public var linearDecayLowerBound: Float?
    /// `n_routed_experts`.
    public var expertCount: Int
    /// `num_experts_per_tok`.
    public var expertsPerToken: Int
    /// `moe_intermediate_size`: the inner width of each routed and shared expert.
    public var moeIntermediateSize: Int
    /// `moe_latent_size`: the width the routed experts work in.
    public var moeLatentSize: Int
    /// `n_shared_experts`.
    public var sharedExperts: Int
    /// `routed_scaling_factor`.
    public var routedScalingFactor: Float
    /// `use_load_balancing_bias`: the router adds `router_biases` before it selects.
    public var useLoadBalancingBias: Bool
    /// `router_bias_space`: `"score"` adds the bias to the sigmoid scores, `"logit"` to the
    /// logits.
    public var routerBiasSpace: String
    /// `scoring_func`: `"sigmoid"` or `"softmax"`.
    public var scoringFunction: String
    /// `norm_topk_prob`: the selected weights sum to one before the scale.
    public var normTopKProbability: Bool
    /// `index_topk`: the most keys one query attends to, or `nil` for dense attention.
    public var indexTopK: Int?
    /// `index_n_heads`.
    public var indexHeads: Int
    /// `index_head_dim`.
    public var indexHeadDim: Int
    /// `indexer_norm_eps`.
    public var indexerNormEps: Float
    /// `unemb_logits_in_fp32`: the LM head reads float32 hidden rows.
    public var logitsInFloat32: Bool
    /// `mtp_config`: the bundled MTP head, or `nil` for none.
    public var mtp: MistralLarge5MTPConfiguration?

    enum CodingKeys: String, CodingKey {
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case valueHeadDim = "v_head_dim"
        case intermediateSize = "intermediate_size"
        case rmsNormEps = "rms_norm_eps"
        case tieWordEmbeddings = "tie_word_embeddings"
        case mixers = "layer_types"
        case feedForwards = "ffn_layer_types"
        case indexTopKPattern = "index_topk_pattern"
        case activationClampScale = "activation_tanh_clamp_scale"
        case residualStreams = "num_residual_streams"
        case wideResidualMaxForget = "wide_residual_max_forget"
        case linearKeyHeads = "linear_num_key_heads"
        case linearValueHeads = "linear_num_value_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelSize = "linear_conv_kernel_dim"
        case householderSteps = "linear_num_householder"
        case linearDecayLowerBound = "linear_decay_lower_bound"
        case expertCount = "n_routed_experts"
        case expertsPerToken = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case moeLatentSize = "moe_latent_size"
        case sharedExperts = "n_shared_experts"
        case routedScalingFactor = "routed_scaling_factor"
        case useLoadBalancingBias = "use_load_balancing_bias"
        case routerBiasSpace = "router_bias_space"
        case scoringFunction = "scoring_func"
        case normTopKProbability = "norm_topk_prob"
        case indexTopK = "index_topk"
        case indexHeads = "index_n_heads"
        case indexHeadDim = "index_head_dim"
        case indexerNormEps = "indexer_norm_eps"
        case logitsInFloat32 = "unemb_logits_in_fp32"
        case mtp = "mtp_config"
    }

    /// The keys that only the decoder reads.
    private enum DecodingOnlyKeys: String, CodingKey {
        case hybridLayerPattern = "hybrid_layer_pattern"
    }

    /// Decodes a `text_config`; a key the config may omit takes the default of the reference.
    ///
    /// - Parameter decoder: The decoder of the `text_config` object.
    /// - Throws: `DecodingError`, or ``MistralLarge5ConfigurationError`` for a bad layer
    ///   pattern.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let extra = try decoder.container(keyedBy: DecodingOnlyKeys.self)
        vocabularySize = try c.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 262_144
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 3072
        attentionHeads = try c.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 16
        kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads) ?? 1
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? 256
        valueHeadDim = try c.decodeIfPresent(Int.self, forKey: .valueHeadDim) ?? headDim
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 12288
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false

        let explicitMixers = try c.decodeIfPresent([MistralLarge5MixerKind].self, forKey: .mixers)
        let explicitFeedForwards = try c.decodeIfPresent(
            [MistralLarge5FeedForwardKind].self, forKey: .feedForwards)
        if let explicitMixers, let explicitFeedForwards, !explicitMixers.isEmpty,
            !explicitFeedForwards.isEmpty
        {
            mixers = explicitMixers
            feedForwards = explicitFeedForwards
        } else if let pattern = try extra.decodeIfPresent(
            String.self, forKey: .hybridLayerPattern), !pattern.isEmpty
        {
            (mixers, feedForwards) = try MistralLarge5LayerPattern.parse(pattern)
        } else {
            throw MistralLarge5ConfigurationError.missingLayerPattern
        }
        guard mixers.count == feedForwards.count else {
            throw MistralLarge5ConfigurationError.layerCountMismatch(
                mixers: mixers.count, feedForwards: feedForwards.count)
        }

        activationClampScale =
            try c.decodeIfPresent(Float.self, forKey: .activationClampScale) ?? 16
        residualStreams = try c.decodeIfPresent(Int.self, forKey: .residualStreams) ?? 3
        wideResidualMaxForget =
            try c.decodeIfPresent(Float.self, forKey: .wideResidualMaxForget) ?? 0.1
        linearKeyHeads = try c.decodeIfPresent(Int.self, forKey: .linearKeyHeads) ?? 24
        linearValueHeads = try c.decodeIfPresent(Int.self, forKey: .linearValueHeads) ?? 24
        linearKeyHeadDim = try c.decodeIfPresent(Int.self, forKey: .linearKeyHeadDim) ?? 128
        linearValueHeadDim = try c.decodeIfPresent(Int.self, forKey: .linearValueHeadDim) ?? 64
        linearConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .linearConvKernelSize) ?? 4
        householderSteps = try c.decodeIfPresent(Int.self, forKey: .householderSteps) ?? 3
        linearDecayLowerBound = try c.decodeIfPresent(Float.self, forKey: .linearDecayLowerBound)
        expertCount = try c.decodeIfPresent(Int.self, forKey: .expertCount) ?? 512
        expertsPerToken = try c.decodeIfPresent(Int.self, forKey: .expertsPerToken) ?? 10
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 4096
        moeLatentSize = try c.decodeIfPresent(Int.self, forKey: .moeLatentSize) ?? 768
        sharedExperts = try c.decodeIfPresent(Int.self, forKey: .sharedExperts) ?? 1
        routedScalingFactor =
            try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 3.16
        useLoadBalancingBias =
            try c.decodeIfPresent(Bool.self, forKey: .useLoadBalancingBias) ?? true
        routerBiasSpace = try c.decodeIfPresent(String.self, forKey: .routerBiasSpace) ?? "score"
        scoringFunction = try c.decodeIfPresent(String.self, forKey: .scoringFunction) ?? "sigmoid"
        normTopKProbability = try c.decodeIfPresent(Bool.self, forKey: .normTopKProbability) ?? true
        // `index_topk` may be an explicit null (dense attention), thus no default for it
        // when the key is present.
        if c.contains(.indexTopK) {
            indexTopK = try c.decodeIfPresent(Int.self, forKey: .indexTopK)
        } else {
            indexTopK = 2048
        }
        indexHeads = try c.decodeIfPresent(Int.self, forKey: .indexHeads) ?? 4
        indexHeadDim = try c.decodeIfPresent(Int.self, forKey: .indexHeadDim) ?? 128
        indexerNormEps = try c.decodeIfPresent(Float.self, forKey: .indexerNormEps) ?? 1e-6
        logitsInFloat32 = try c.decodeIfPresent(Bool.self, forKey: .logitsInFloat32) ?? true
        mtp = try c.decodeIfPresent(MistralLarge5MTPConfiguration.self, forKey: .mtp)

        let pattern = try c.decodeIfPresent([String].self, forKey: .indexTopKPattern) ?? []
        if pattern.isEmpty, indexTopK != nil {
            indexTopKPattern = mixers.map { $0 == .fullAttention ? "F" : "D" }
        } else {
            indexTopKPattern = pattern
        }
    }

    /// The number of decoder blocks.
    public var hiddenLayers: Int { mixers.count }

    /// Whether attention block `index` selects its keys with an indexer: `use_sparse` of the
    /// reference.
    public func usesSparseAttention(layer index: Int) -> Bool {
        guard indexTopK != nil, mixers[index] == .fullAttention else { return false }
        guard index < indexTopKPattern.count else { return true }
        return indexTopKPattern[index] == "F" || indexTopKPattern[index] == "S"
    }

    /// Whether attention block `index` has its own indexer: `has_indexer` of the reference.
    public func hasIndexer(layer index: Int) -> Bool {
        guard indexTopK != nil, mixers[index] == .fullAttention else { return false }
        guard index < indexTopKPattern.count else { return true }
        return indexTopKPattern[index] == "F"
    }
}

/// The configuration of a `mistral_large5` checkpoint. The text model reads only
/// `text_config`; the Pixtral vision encoder of the checkpoint is not loaded.
public struct MistralLarge5Configuration: Codable, Sendable {
    /// `model_type`.
    public var modelType: String
    /// `text_config`.
    public var textConfig: MistralLarge5TextConfiguration

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "mistral_large5"
        // A text-only checkpoint keeps its text fields at the top level.
        if container.contains(.textConfig) {
            textConfig = try container.decode(
                MistralLarge5TextConfiguration.self, forKey: .textConfig)
        } else {
            textConfig = try MistralLarge5TextConfiguration(from: decoder)
        }
    }
}
