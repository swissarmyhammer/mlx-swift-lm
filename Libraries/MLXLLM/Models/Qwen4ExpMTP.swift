// Copyright © 2026 Apple Inc.

// Port of the `qwen4_exp` MTP drafter of mlx-vlm 0.7.12
// (`mlx_vlm/speculative/drafters/qwen4_exp_mtp/qwen4_exp_mtp.py`, on the autoregressive
// lifecycle of `mtp_base.py`), onto the shifted MTP drafter of this fork (`QwenMTP.swift`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

/// The `config.json` of a `qwen4_exp` checkpoint, as its MTP drafter reads it: the model type and
/// the sizes of the `text_config` that the MTP head shares with the target.
public struct Qwen4ExpMTPConfiguration: Codable, Sendable {
    /// The `model_type` of the checkpoint, `qwen4_exp`.
    public let modelType: String

    /// The `text_config` of the checkpoint.
    public let text: Qwen4ExpMTPTextConfiguration

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case text = "text_config"
    }
}

/// The sizes of a `qwen4_exp` `text_config` that its MTP head reads.
public struct Qwen4ExpMTPTextConfiguration: Codable, Sendable {
    /// `hidden_size`: the width of one hyper-connection stream.
    public let hiddenSize: Int
    /// `num_attention_heads`.
    public let attentionHeads: Int
    /// `num_key_value_heads`.
    public let kvHeads: Int
    /// `head_dim`.
    public let headDim: Int
    /// `rms_norm_eps`.
    public let rmsNormEps: Float
    /// `vocab_size`.
    public let vocabularySize: Int
    /// `num_experts`.
    public let expertCount: Int
    /// `num_experts_per_tok`.
    public let expertsPerToken: Int
    /// `moe_intermediate_size`.
    public let moeIntermediateSize: Int
    /// `shared_expert_intermediate_size`.
    public let sharedExpertIntermediateSize: Int
    /// `hc_count`: the number of hyper-connection streams.
    public let streamCount: Int
    /// `hc_lowrank`: the rank of the stream mix.
    public let mixRank: Int
    /// `indexer_n_heads`.
    public let indexerHeads: Int
    /// `indexer_kv_heads`.
    public let indexerKVHeads: Int
    /// `indexer_head_dim`.
    public let indexerHeadDim: Int
    /// `indexer_budget`.
    public let indexerBudget: Int
    /// `indexer_compress_ratio`.
    public let indexerCompressRatio: Int
    /// `mtp_num_hidden_layers`: the decoder layers of the MTP head.
    public let mtpLayerCount: Int
    /// `rope_parameters`: the RoPE base and the rotated part of each head.
    public let ropeParameters: RopeParameters

    /// The RoPE parameters of a `qwen4_exp` `text_config`.
    public struct RopeParameters: Codable, Sendable {
        /// `rope_theta`.
        public let ropeTheta: Float
        /// `partial_rotary_factor`.
        public let partialRotaryFactor: Float

        enum CodingKeys: String, CodingKey {
            case ropeTheta = "rope_theta"
            case partialRotaryFactor = "partial_rotary_factor"
        }
    }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case expertCount = "num_experts"
        case expertsPerToken = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case streamCount = "hc_count"
        case mixRank = "hc_lowrank"
        case indexerHeads = "indexer_n_heads"
        case indexerKVHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim"
        case indexerBudget = "indexer_budget"
        case indexerCompressRatio = "indexer_compress_ratio"
        case mtpLayerCount = "mtp_num_hidden_layers"
        case ropeParameters = "rope_parameters"
    }

    /// The width of one target hidden row and of one predictor row: every stream side by side.
    public var streamsWidth: Int { hiddenSize * streamCount }

    /// The stream shape a compatible target emits.
    public var hyperStreams: Qwen4ExpHyperStreamShape {
        Qwen4ExpHyperStreamShape(
            hiddenSize: hiddenSize, streamCount: streamCount, vocabularySize: vocabularySize)
    }

    /// The sizes of the QSA attention of an MTP layer.
    var attention: Qwen4ExpAttentionConfiguration {
        Qwen4ExpAttentionConfiguration(
            hiddenSize: hiddenSize, attentionHeads: attentionHeads, kvHeads: kvHeads,
            headDim: headDim, rmsNormEps: rmsNormEps, ropeTheta: ropeParameters.ropeTheta,
            partialRotaryFactor: ropeParameters.partialRotaryFactor, indexerHeads: indexerHeads,
            indexerKVHeads: indexerKVHeads, indexerHeadDim: indexerHeadDim,
            indexerBudget: indexerBudget, indexerCompressRatio: indexerCompressRatio)
    }

    /// A hyper connection of the MTP head: with the combine inside a layer, without it as the
    /// final mixer.
    func hyperConnection(combinesBlock: Bool) -> Qwen4ExpGatedResidual {
        Qwen4ExpGatedResidual(
            hiddenSize: hiddenSize, streamCount: streamCount, lowRank: mixRank, eps: rmsNormEps,
            combinesBlock: combinesBlock)
    }
}

// MARK: - Predictor

/// The decoder layer of the MTP head: QSA attention and the routed experts, each between two
/// hyper connections, without a PLE.
final class Qwen4ExpMTPDecoderLayer: Module {
    @ModuleInfo(key: "attn_hyper_connection") var attentionHyperConnection: Qwen4ExpGatedResidual
    @ModuleInfo(key: "self_attn") var selfAttention: Qwen4ExpAttention
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4ExpGatedResidual
    @ModuleInfo(key: "mlp") var mlp: Qwen35SparseMoeBlock

    init(_ text: Qwen4ExpMTPTextConfiguration) {
        _attentionHyperConnection.wrappedValue = text.hyperConnection(combinesBlock: true)
        _selfAttention.wrappedValue = Qwen4ExpAttention(text.attention)
        _mlpHyperConnection.wrappedValue = text.hyperConnection(combinesBlock: true)
        _mlp.wrappedValue = Qwen35SparseMoeBlock(
            hiddenSize: text.hiddenSize, expertCount: text.expertCount,
            expertsPerToken: text.expertsPerToken, intermediateSize: text.moeIntermediateSize,
            sharedIntermediateSize: text.sharedExpertIntermediateSize, normalizesTopK: true)
        super.init()
    }

    /// The streams after the attention and the experts.
    ///
    /// - Parameters:
    ///   - streams: The hyper-connection streams, `[B, T, streams * hidden]`.
    ///   - cache: The cache of ``Qwen4ExpAttention/makeCache()``, which the call extends.
    /// - Returns: The updated streams, of the shape of `streams`.
    func callAsFunction(_ streams: MLXArray, cache: CacheList?) -> MLXArray {
        let attentionInput = attentionHyperConnection.mixedWithInject(streams)
        let mask = createAttentionMask(
            h: attentionInput.mixed, cache: cache?[Qwen4ExpAttentionCacheChild.attention])
        let attended = Qwen4ExpGatedResidual.inject(
            selfAttention(attentionInput.mixed, mask: mask, cache: cache), into: streams,
            scales: attentionInput.inject)
        let mlpInput = mlpHyperConnection.mixedWithInject(attended)
        return Qwen4ExpGatedResidual.inject(
            mlp(mlpInput.mixed), into: attended, scales: mlpInput.inject)
    }
}

/// The MTP head of `qwen4_exp` (`Qwen4ExpMTPDraftModel` of mlx-vlm): it fuses the embedding of a
/// token with the hyper-connection streams of the position before, runs its decoder layer over
/// the fused streams, and gives the streams after the layer.
///
/// The embedding is normalized and projected once and added to each stream; the streams are
/// normalized together (one RMSNorm over every stream), then projected each on its own. The
/// streams the head gives are its next input; ``hyperConnectionMixer`` mixes them into the
/// input of the target's LM head.
final class Qwen4ExpMTPPredictor: Module {
    @ModuleInfo(key: "pre_fc_norm_embedding") var preFCNormEmbedding: RMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var preFCNormHidden: RMSNorm
    @ModuleInfo(key: "fc_embedding") var fcEmbedding: Linear
    @ModuleInfo(key: "fc_hidden") var fcHidden: Linear
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpMTPDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4ExpGatedResidual

    /// The number of streams.
    let streamCount: Int

    init(_ text: Qwen4ExpMTPTextConfiguration) {
        streamCount = text.streamCount
        _preFCNormEmbedding.wrappedValue = RMSNorm(
            dimensions: text.hiddenSize, eps: text.rmsNormEps)
        _preFCNormHidden.wrappedValue = RMSNorm(dimensions: text.streamsWidth, eps: text.rmsNormEps)
        _fcEmbedding.wrappedValue = Linear(text.hiddenSize, text.hiddenSize, bias: false)
        _fcHidden.wrappedValue = Linear(text.hiddenSize, text.hiddenSize, bias: false)
        _layers.wrappedValue = (0 ..< max(text.mtpLayerCount, 1)).map { _ in
            Qwen4ExpMTPDecoderLayer(text)
        }
        _hyperConnectionMixer.wrappedValue = text.hyperConnection(combinesBlock: false)
        super.init()
    }

    /// A new cache for each layer: the attention keys and values, then the indexer keys.
    ///
    /// The cache does not rotate: the target's full-attention caches do not either, and the
    /// indexer pools blocks of every past key.
    func newCache() -> [KVCache] {
        layers.map { _ in Qwen4ExpAttention.makeCache() }
    }

    /// The fused input streams of a token embedding and the streams of the position before
    /// (`fuse_inputs`).
    ///
    /// - Parameters:
    ///   - inputsEmbeds: The token embeddings, `[B, T, hidden]`.
    ///   - hiddenStates: The streams of the position before each token, `[B, T, streams * hidden]`.
    /// - Returns: The fused streams, `[B, T, streams * hidden]`.
    func fused(inputsEmbeds: MLXArray, hiddenStates: MLXArray) -> MLXArray {
        let embedding = fcEmbedding(preFCNormEmbedding(inputsEmbeds))
        let streams = fcHidden(preFCNormHidden(hiddenStates).splitStreams(streamCount))
        return (embedding[.ellipsis, .newAxis, 0...] + streams).reshaped(hiddenStates.shape)
    }

    /// One predictor forward: the streams after the decoder layers.
    ///
    /// The attention reads each position from its cache, so a cache that starts at a later
    /// absolute position shifts every query and key alike; RoPE scores depend on the distance
    /// only, so `positionOffset` does not enter.
    ///
    /// - Parameters:
    ///   - inputsEmbeds: The token embeddings, `[B, T, hidden]`.
    ///   - hiddenStates: The streams of the position before each token, `[B, T, streams * hidden]`.
    ///   - cache: One cache of ``newCache()`` per layer, which the call extends.
    ///   - positionOffset: The absolute position of the first token.
    /// - Returns: The streams, `[B, T, streams * hidden]`.
    func callAsFunction(
        inputsEmbeds: MLXArray, hiddenStates: MLXArray, cache: [KVCache], positionOffset _: Int
    ) -> MLXArray {
        precondition(cache.count == layers.count, "qwen4_exp MTP cache/layer count mismatch")
        var streams = fused(inputsEmbeds: inputsEmbeds, hiddenStates: hiddenStates)
        for (layer, layerCache) in zip(layers, cache) {
            streams = layer(streams, cache: layerCache as? CacheList)
        }
        return streams
    }
}

// MARK: - Drafter

/// The MTP drafter of a `qwen4_exp` checkpoint, from the checkpoint's own MTP file.
///
/// It drafts as a shifted MTP drafter (Qwen NextN): each predictor input pairs a token with the
/// target's hyper-connection streams of the position before (see ``Qwen4ExpMTPTarget``), and a
/// chained draft pairs it with the predictor's own streams. The logits of a row are the target's
/// LM head over the predictor's ``Qwen4ExpMTPPredictor/hyperConnectionMixer``.
///
/// The drafter reads `model-mtp-00001-of-00001.safetensors` alone
/// (``ExclusiveWeightFilesProviding``): the checkpoint's `model.safetensors.index.json` maps the
/// MTP tensors and the 105 GiB of target shards together.
public final class Qwen4ExpMTPDraftModel: Module, ResumableMTPDrafterModel,
    StatefulMTPDistributionDrafterModel, ExclusiveWeightFilesProviding
{
    /// The configuration the drafter was built from.
    public let configuration: Qwen4ExpMTPConfiguration

    /// The type name and a hash of ``configuration``, which decides the drafter cache layers.
    public let drafterID: MTPDrafterID

    /// Qwen owns a private cache and reads the target hidden rows only.
    public let requiresSharedTargetKV = false

    /// The drafter cache is prefilled over the shifted prompt.
    public let requiresPromptPrefill = true

    /// The drafter drafts sampled streams as well as greedy ones.
    public let requiresGreedySampling = false

    @ModuleInfo(key: "mtp") var mtp: Qwen4ExpMTPPredictor

    /// The checkpoint names of the MTP tensors, before the drafter's `mtp.` namespace.
    private static let checkpointPrefixes = ["language_model.mtp.", "model.mtp.", "mtp."]

    /// The namespace of the drafter's parameters, which the per-layer quantization of the
    /// checkpoint's `config.json` names too.
    private static let namespace = "mtp."

    /// The norms the checkpoint stores as the centered `w` of a `1 + w` scale.
    private static let centeredNormSuffixes = [
        "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "hc_norm.weight",
        "q_norm.weight", "k_norm.weight", "q_layernorm.weight", "k_layernorm.weight",
    ]

    /// The parts of a linear layer, quantized or not.
    private static let linearParts = ["weight", "scales", "biases"]

    /// The fused gate and up projections of the experts hold the gate, then the up rows.
    private static let gateUpParts = 2

    /// Creates the drafter of a checkpoint's configuration, with random weights.
    ///
    /// - Parameter configuration: The checkpoint's `config.json`.
    public init(_ configuration: Qwen4ExpMTPConfiguration) {
        self.configuration = configuration
        self.drafterID = MTPDrafterID(
            drafterType: Qwen4ExpMTPDraftModel.self, configuration: configuration)
        _mtp.wrappedValue = Qwen4ExpMTPPredictor(configuration.text)
        super.init()
    }

    /// The width of the target hidden rows the drafter reads and of its seed hidden row: every
    /// stream side by side.
    public var hiddenSize: Int? { configuration.text.streamsWidth }

    /// The MTP file of the checkpoint, the only file the drafter reads.
    public var exclusiveWeightFiles: [String] { [Qwen4ExpMTPRegistration.weightFile] }

    /// Throws unless `target` is a ``Qwen4ExpMTPTarget`` whose streams and vocabulary match the
    /// drafter's configuration.
    public func validateCompatibility(with target: any LanguageModel) throws {
        let expected = configuration.text.hyperStreams
        guard let target = target as? any Qwen4ExpMTPTarget else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Qwen4ExpMTPDraftModel", expected: "a qwen4_exp target",
                actual: String(describing: type(of: target)))
        }
        guard target.mtpHyperStreams == expected else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Qwen4ExpMTPDraftModel",
                expected: "a qwen4_exp target with streams \(expected)",
                actual: "\(type(of: target)) with streams \(target.mtpHyperStreams)")
        }
    }

    /// A drafter state whose cache is one QSA cache per predictor layer.
    public func makeState(parameters _: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: mtp.newCache())
    }

    /// Appends one entry per token at the state's next position and seeds the next proposal.
    public func appendDrafterState(
        target: any LanguageModel,
        tokens: MLXArray,
        targetHidden: MLXArray,
        positionDeltas _: MLXArray?,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> Bool {
        let tokens = normalizedMTPTokenBatch(tokens)
        let count = tokens.dim(-1)
        guard count > 0, targetHidden.dim(1) >= count, state.proposalAppended == 0,
            state.isAligned
        else { return false }

        let target = Self.qwen4ExpTarget(target)
        let streams = mtp(
            inputsEmbeds: target.mtpTokenEmbedding(tokens),
            hiddenStates: targetHidden.dim(1) == count
                ? targetHidden : targetHidden[0..., ..<count, 0...],
            cache: state.cache, positionOffset: state.nextPosition)
        state.nextPosition += count
        state.drawSeed(
            hidden: streams[0..., (-1)..., 0...], head: head(of: target), sampler: sampler)
        return state.isAligned
    }

    /// Drafts a round with a state of its own.
    public func draftBlock(
        target: any LanguageModel,
        lastToken: MLXArray,
        lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)],
        positionDeltas: MLXArray?,
        queryOffset: Int,
        blockSize: Int,
        sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        return draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: sharedKV,
            positionDeltas: positionDeltas, queryOffset: queryOffset, blockSize: blockSize,
            state: &state, sampler: sampler)
    }

    /// Drafts the seed the last commit left, then chains the predictor on its own streams for
    /// the rest of the round; with no seed, chains every draft from `lastToken`.
    public func draftBlock(
        target: any LanguageModel,
        lastToken: MLXArray,
        lastHidden: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)],
        positionDeltas _: MLXArray?,
        queryOffset: Int,
        blockSize: Int,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> MLXArray {
        shiftedDrafter(target).draftTokens(
            lastToken: lastToken, lastHidden: lastHidden, queryOffset: queryOffset,
            blockSize: blockSize, sampler: sampler, state: &state)
    }

    /// Draws the drafts of a round with their processed logits.
    public func draftBlockWithLogits(
        target: any LanguageModel,
        lastToken: MLXArray,
        lastHidden: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)],
        positionDeltas _: MLXArray?,
        queryOffset: Int,
        blockSize: Int,
        state: inout MTPDrafterState,
        processor: (any LogitProcessor)?,
        sampler: any LogitSampler
    ) -> MTPDraftBlockOutput {
        shiftedDrafter(target).draftsWithLogits(
            lastToken: lastToken, lastHidden: lastHidden, queryOffset: queryOffset,
            blockSize: blockSize, processor: processor, sampler: sampler, state: &state)
    }

    /// Normalizes the checkpoint's MTP tensors to the drafter: every MTP prefix becomes the
    /// `mtp.` namespace and every other tensor is dropped, the centered norms fold to `1 + w`,
    /// a fused expert `gate_up_proj` splits into the switch MLP, and each block inject merges
    /// into its hyper connection's mix down.
    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        for (key, value) in weights {
            guard let name = Self.drafterName(of: key) else { continue }
            sanitized[name] = Self.foldsNorm(name) ? 1 + value : value
        }
        Self.splitExperts(&sanitized)
        Qwen4ExpCheckpoint.mergeBlockInject(&sanitized)
        return sanitized
    }

    /// The drafter's name of a checkpoint key, or `nil` for a tensor that is not the MTP head's.
    private static func drafterName(of key: String) -> String? {
        checkpointPrefixes.first { key.hasPrefix($0) }.map {
            namespace + key.dropFirst($0.count)
        }
    }

    /// Whether `name` is a norm the checkpoint stores centered.
    private static func foldsNorm(_ name: String) -> Bool {
        centeredNormSuffixes.contains { name.hasSuffix($0) }
    }

    /// Splits each stacked `experts.gate_up_proj` into the gate and up projections of the switch
    /// MLP, and moves each stacked `experts.down_proj` beside them, with their scales and biases.
    ///
    /// A bare stacked tensor (`experts.gate_up_proj`, the HF layout) becomes the `weight` of the
    /// switch MLP projection; a quantized one keeps its `weight`, `scales` and `biases` parts.
    private static func splitExperts(_ weights: inout [String: MLXArray]) {
        for key in Array(weights.keys) {
            guard let tensor = StackedExpertTensor(key: key),
                let value = weights.removeValue(forKey: key)
            else { continue }
            switch tensor.projection {
            case .gateUp:
                let halves = value.split(parts: gateUpParts, axis: -2)
                weights[tensor.switchName("gate_proj")] = halves[0]
                weights[tensor.switchName("up_proj")] = halves[1]
            case .down:
                weights[tensor.switchName("down_proj")] = value
            }
        }
    }

    /// A stacked expert tensor of a checkpoint: `<layer>.mlp.experts.<projection>[.<part>]`.
    private struct StackedExpertTensor {
        /// The stacked projections of the experts.
        enum Projection: String {
            /// The gate rows, then the up rows.
            case gateUp = "gate_up_proj"
            /// The down projection.
            case down = "down_proj"
        }

        /// The key up to the experts, `<layer>.mlp.`.
        let mlpPrefix: Substring
        /// The stacked projection.
        let projection: Projection
        /// The part of a linear layer, `weight` for a bare tensor.
        let part: Substring

        /// The infix of a stacked expert tensor.
        private static let infix = ".mlp.experts."

        /// The default part of a bare stacked tensor.
        private static let bareTensorPart: Substring = "weight"

        /// Parses `key`, or `nil` when it is no stacked expert tensor.
        init?(key: String) {
            guard let range = key.range(of: Self.infix) else { return nil }
            let tail = key[range.upperBound...].split(separator: ".", maxSplits: 1)
            guard let first = tail.first, let projection = Projection(rawValue: String(first))
            else { return nil }
            let part = tail.count > 1 ? tail[1] : Self.bareTensorPart
            guard Qwen4ExpMTPDraftModel.linearParts.contains(String(part)) else { return nil }
            mlpPrefix = key[..<range.lowerBound] + ".mlp."
            self.projection = projection
            self.part = part
        }

        /// The name of this part of the switch MLP projection `projection`.
        func switchName(_ projection: String) -> String {
            "\(mlpPrefix)switch_mlp.\(projection).\(part)"
        }
    }

    /// The projection of the predictor's streams to logits: the target's LM head, or its tied
    /// embedding, over the predictor's final mixer.
    private func head(of target: any Qwen4ExpMTPTarget) -> MTPVocabularyHead {
        let vocabulary = MTPVocabularyHead(
            targetEmbedTokens: target.mtpTokenEmbedding, lmHead: target.mtpLMHead)
        return MTPVocabularyHead { [mtp] streams in
            vocabulary.logits(mtp.hyperConnectionMixer.mixed(streams))
        }
    }

    /// The predictor of this drafter over the embedding and the LM head of `target`.
    private func shiftedDrafter(_ target: any LanguageModel) -> ShiftedMTPDrafter {
        let target = Self.qwen4ExpTarget(target)
        return ShiftedMTPDrafter(head: head(of: target), inputEmbedding: target.mtpTokenEmbedding) {
            [mtp] inputsEmbeds, hiddenStates, cache, positionOffset in
            mtp(
                inputsEmbeds: inputsEmbeds, hiddenStates: hiddenStates, cache: cache,
                positionOffset: positionOffset)
        }
    }

    /// `target` as a ``Qwen4ExpMTPTarget``; the iterator validates the pairing before drafting.
    private static func qwen4ExpTarget(_ target: any LanguageModel) -> any Qwen4ExpMTPTarget {
        guard let target = target as? any Qwen4ExpMTPTarget else {
            preconditionFailure(
                "Qwen4ExpMTPDraftModel requires a qwen4_exp target, got \(type(of: target))")
        }
        return target
    }
}
