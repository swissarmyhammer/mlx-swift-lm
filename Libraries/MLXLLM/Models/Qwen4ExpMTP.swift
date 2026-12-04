// Copyright © 2026 Apple Inc.

// Port of the `qwen4_exp` MTP drafter of mlx-vlm 0.7.12
// (`mlx_vlm/speculative/drafters/qwen4_exp_mtp/qwen4_exp_mtp.py`, on the autoregressive
// lifecycle of `mtp_base.py`), onto the shifted MTP drafter of this fork (`QwenMTP.swift`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Predictor

/// The MTP head of `qwen4_exp` (`Qwen4ExpMTPDraftModel` of mlx-vlm): it fuses the embedding of a
/// token with the hyper-connection streams of the position before, runs its decoder layer over
/// the fused streams, and gives the streams after the layer.
///
/// The embedding is normalized and projected once and added to each stream; the streams are
/// normalized together (one RMSNorm over every stream), then projected each on its own. The
/// decoder layer is a full-attention ``Qwen4ExpDecoderLayer`` of the target's configuration,
/// without a PLE. The streams the head gives are its next input; ``hyperConnectionMixer`` mixes
/// them into the input of the target's LM head.
final class Qwen4ExpMTPPredictor: Module {
    @ModuleInfo(key: "pre_fc_norm_embedding") var preFCNormEmbedding: RMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var preFCNormHidden: RMSNorm
    @ModuleInfo(key: "fc_embedding") var fcEmbedding: Linear
    @ModuleInfo(key: "fc_hidden") var fcHidden: Linear
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4ExpGatedResidual

    /// The number of streams.
    let streamCount: Int

    /// The token ids a layer without a PLE is handed: only a PLE reads them.
    private static var unreadTokenIds: MLXArray { MLXArray.zeros([1, 0], dtype: .int32) }

    /// The decoder layers of the head. The checkpoint ships one, and mlx-vlm builds one whatever
    /// `mtp_num_hidden_layers` states.
    private static let layerCount = 1

    init(_ text: Qwen4ExpTextConfiguration) {
        let streamsWidth = text.hiddenSize * text.hyperConnectionCount
        streamCount = text.hyperConnectionCount
        _preFCNormEmbedding.wrappedValue = RMSNorm(
            dimensions: text.hiddenSize, eps: text.rmsNormEps)
        _preFCNormHidden.wrappedValue = RMSNorm(dimensions: streamsWidth, eps: text.rmsNormEps)
        _fcEmbedding.wrappedValue = Linear(text.hiddenSize, text.hiddenSize, bias: false)
        _fcHidden.wrappedValue = Linear(text.hiddenSize, text.hiddenSize, bias: false)
        _layers.wrappedValue = (0 ..< Self.layerCount).map { _ in
            Qwen4ExpDecoderLayer(text, kind: .fullAttention, pleLayerIndex: nil)
        }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(
            hiddenSize: text.hiddenSize, streamCount: text.hyperConnectionCount,
            lowRank: text.hyperConnectionLowRank, epsilon: text.rmsNormEps, combinesBlock: false)
        super.init()
    }

    /// A new cache for each layer: the attention keys and values, then the indexer keys.
    ///
    /// The cache does not rotate: the target's full-attention caches do not either, and the
    /// indexer pools blocks of every past key.
    func newCache() -> [KVCache] {
        layers.map { $0.makeCache() }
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
            let mask = createAttentionMask(
                h: streams,
                cache: (layerCache as? CacheList)?[Qwen4ExpAttentionCacheChild.attention])
            streams = layer(
                streams, mask: mask, convMask: nil, cache: layerCache, ids: Self.unreadTokenIds)
        }
        return streams
    }
}

// MARK: - Drafter

/// The MTP drafter of a `qwen4_exp` or `qwen4_moe` checkpoint, from the checkpoint's MTP tensors.
///
/// It drafts as a shifted MTP drafter (Qwen NextN): each predictor input pairs a token with the
/// target's hyper-connection streams of the position before (see ``Qwen4ExpMTPTarget``), and a
/// chained draft pairs it with the predictor's own streams. The logits of a row are the target's
/// LM head over the predictor's ``Qwen4ExpMTPPredictor/hyperConnectionMixer``.
///
/// The drafter reads only the files that the checkpoint's `model.safetensors.index.json` maps
/// its MTP tensors to (``IndexedWeightKeyPrefixesProviding``): `model-mtp-00001-of-00001.safetensors`
/// alone in Qwen3.8-Flash-Next, beside 105 GiB of target shards, and the 3 target shards that
/// hold them in Qwen4-35B-A3B-oQ4e-mtp. Without an index it reads the conventional files, such
/// as the MTP file of a head-only download.
public final class Qwen4ExpMTPDraftModel: Module, ResumableMTPDrafterModel,
    StatefulMTPDistributionDrafterModel, IndexedWeightKeyPrefixesProviding
{
    /// The configuration the drafter was built from.
    public let configuration: Qwen4ExpConfiguration

    /// The type name and a hash of ``configuration``, which decides the drafter cache layers.
    public let drafterID: MTPDrafterID

    /// The longest verify the hybrid target rewinds in place: the drafts its
    /// `maximumNativeTargetCacheRewind` holds and the bonus token. A longer round would need a
    /// staged round, which the target's recurrent caches cannot take.
    public let maximumBlockSize: Int? = GatedDeltaDecodeKernel.mostTokens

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

    /// The output-row axis of a stacked expert tensor `(E, out, in)` and of its scales and
    /// biases.
    private static let expertOutputAxis = -2

    /// Creates the drafter of a checkpoint's configuration, with random weights.
    ///
    /// - Parameter configuration: The checkpoint's `config.json`.
    public init(_ configuration: Qwen4ExpConfiguration) {
        self.configuration = configuration
        self.drafterID = MTPDrafterID(
            drafterType: Qwen4ExpMTPDraftModel.self, configuration: configuration)
        _mtp.wrappedValue = Qwen4ExpMTPPredictor(configuration.textConfiguration)
        super.init()
    }

    /// The width of the target hidden rows the drafter reads and of its seed hidden row: every
    /// stream side by side.
    public var hiddenSize: Int? { expectedStreams.rowWidth }

    /// The stream shape a compatible target emits.
    private var expectedStreams: Qwen4ExpHyperStreamShape {
        let text = configuration.textConfiguration
        return Qwen4ExpHyperStreamShape(
            hiddenSize: text.hiddenSize, streamCount: text.hyperConnectionCount,
            vocabularySize: text.vocabularySize)
    }

    /// The checkpoint names of the MTP tensors: the drafter reads the files that hold them.
    public var indexedWeightKeyPrefixes: [String] { Self.checkpointPrefixes }

    /// Throws unless `target` is a ``Qwen4ExpMTPTarget`` whose streams and vocabulary match the
    /// drafter's configuration.
    public func validateCompatibility(with target: any LanguageModel) throws {
        let expected = expectedStreams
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
        try Qwen4ExpCheckpoint.mergeBlockInject(&sanitized)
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
                let halves = value.split(parts: gateUpParts, axis: expertOutputAxis)
                for (name, half) in zip(["gate_proj", "up_proj"], halves) {
                    weights[tensor.switchName(name)] = half
                }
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
