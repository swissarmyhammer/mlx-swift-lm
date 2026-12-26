// Copyright © 2026 Apple Inc.

// Port of the sequential MTP head of oMLX 0.8.6 (`omlx/patches/mistral_large5/mtp.py`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// One layer of the MTP head: a single residual stream, sparse MQA, then a latent MoE whose
/// router reads the residual before attention (the shortcut).
final class MistralLarge5MTPDecoderLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: MistralLarge5Attention
    @ModuleInfo(key: "mlp") var mlp: Module

    let hasShortcut: Bool

    init(_ c: MistralLarge5TextConfiguration, mtp: MistralLarge5MTPConfiguration) {
        let indexer = mtp.indexer
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _selfAttn.wrappedValue = MistralLarge5Attention(
            c, indexerTopK: indexer?.topK, indexerHeads: indexer?.heads ?? c.indexHeads,
            indexerHeadDim: indexer?.headDim ?? c.indexHeadDim,
            indexerNormEps: indexer?.normEps ?? c.indexerNormEps)
        hasShortcut = mtp.shortcutMoE
        if mtp.isMoE {
            _mlp.wrappedValue = MistralLarge5MoE(
                c, hasShortcut: mtp.shortcutMoE, usesWideResidual: false)
        } else {
            _mlp.wrappedValue = MistralLarge5FeedForward(
                hiddenSize: c.hiddenSize, intermediateSize: c.intermediateSize,
                clampScale: c.activationClampScale)
        }
        super.init()
    }

    /// - Parameters:
    ///   - x: The output of the layer before (or the EAGLE projection), `[B, L, hidden]`.
    ///   - residual: The residual of the layer before, or `nil` for the first layer.
    ///   - mask: The attention mask.
    ///   - cache: The attention cache of the layer, or `nil`.
    /// - Returns: The FFN output and the residual after attention.
    func callAsFunction(
        _ x: MLXArray, residual: MLXArray?, mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> (MLXArray, MLXArray) {
        var residual = residual.map { $0 + x } ?? x
        let shortcut = residual
        residual = residual + selfAttn(inputLayerNorm(residual), mask: mask, cache: cache)
        let ffnInput = postAttentionLayerNorm(residual)
        let output: MLXArray
        switch mlp {
        case let moe as MistralLarge5MoE:
            let routerInput =
                hasShortcut ? moe.shortcutNorm.map { $0(shortcut) } ?? shortcut : ffnInput
            output = moe(ffnInput, shortcutInput: routerInput)
        case let dense as MistralLarge5FeedForward:
            output = dense(ffnInput)
        default:
            fatalError("unexpected MTP FFN \(type(of: mlp))")
        }
        return (output, residual)
    }
}

/// The MTP predictor: the EAGLE projection of a token embedding and the hidden row of the
/// position before, then the MTP layers.
final class MistralLarge5MTPPredictor: Module {
    @ModuleInfo(key: "norm_e") var normE: RMSNorm?
    @ModuleInfo(key: "norm_h") var normH: RMSNorm?
    @ModuleInfo(key: "eagle_linear") var eagleLinear: Linear
    @ModuleInfo(key: "layers") var layers: [MistralLarge5MTPDecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ c: MistralLarge5TextConfiguration, mtp: MistralLarge5MTPConfiguration) {
        if mtp.normStrategy == "megatron" {
            _normE.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
            _normH.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        }
        _eagleLinear.wrappedValue = Linear(2 * c.hiddenSize, c.hiddenSize, bias: false)
        _layers.wrappedValue = (0 ..< mtp.layerCount).map { _ in
            MistralLarge5MTPDecoderLayer(c, mtp: mtp)
        }
        _norm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        super.init()
    }

    /// One attention cache per layer.
    func newCache() -> [KVCache] {
        layers.map { $0.selfAttn.makeCache() }
    }

    /// The normalized hidden rows of the predictor.
    ///
    /// - Parameters:
    ///   - inputsEmbeds: The embeddings of the tokens, `[B, L, hidden]`.
    ///   - hiddenStates: The hidden rows of the positions before the tokens, `[B, L, hidden]`.
    ///   - cache: The caches of ``newCache()``.
    /// - Returns: `[B, L, hidden]`.
    func callAsFunction(inputsEmbeds: MLXArray, hiddenStates: MLXArray, cache: [KVCache])
        -> MLXArray
    {
        let embeds = normE.map { $0(inputsEmbeds) } ?? inputsEmbeds
        let hidden = normH.map { $0(hiddenStates) } ?? hiddenStates
        var x = eagleLinear(concatenated([embeds, hidden.asType(embeds.dtype)], axis: -1))
        var maskCache = cache.first
        if let list = maskCache as? CacheList { maskCache = list[0] }
        let mask = createAttentionMask(h: x, cache: maskCache)
        var residual: MLXArray?
        for (layer, layerCache) in zip(layers, cache) {
            let (output, after) = layer(x, residual: residual, mask: mask, cache: layerCache)
            x = output
            residual = after
        }
        return norm(residual.map { $0 + x } ?? x)
    }
}

/// The MTP drafter of a `mistral_large5` checkpoint, from the checkpoint's MTP tensors
/// (`language_model.mtp.*`).
///
/// It drafts as a shifted MTP drafter: each predictor input pairs a token with the target's
/// normalized hidden row of the position before, and a chained draft pairs it with the
/// predictor's own row. The logits of a row are the target's LM head, over float32 rows.
public final class MistralLarge5MTPDraftModel: Module, ResumableMTPDrafterModel,
    StatefulMTPDistributionDrafterModel, IndexedWeightKeyPrefixesProviding
{
    /// The configuration the drafter was built from.
    public let configuration: MistralLarge5Configuration

    /// The type name and a hash of ``configuration``, which decides the drafter cache layers.
    public let drafterID: MTPDrafterID

    /// The longest verify the hybrid target rewinds in place: the drafts its
    /// `maximumNativeTargetCacheRewind` holds and the bonus token.
    public let maximumBlockSize: Int? = GatedDeltaDecodeKernel.mostTokens

    /// One draft for each round. On an M5 Max (oQ4e, 256 tokens), a verify costs approximately
    /// 2 ms more for each token it adds: the routed experts of each token are new weights to
    /// read, and the quantized projections slow down from 4 rows. Block 2 gave 105-107 tok/s,
    /// and blocks 3 to 5 gave 96-110 tok/s, with more spread between runs.
    public var preferredBlockSize: Int? { 2 }

    /// The drafter owns a private cache and reads the target hidden rows only.
    public let requiresSharedTargetKV = false

    /// The drafter cache is prefilled over the shifted prompt.
    public let requiresPromptPrefill = true

    /// The drafter drafts sampled streams as well as greedy ones.
    public let requiresGreedySampling = false

    @ModuleInfo(key: "mtp") var mtp: MistralLarge5MTPPredictor

    /// The checkpoint names of the MTP tensors, before the drafter's `mtp.` namespace.
    private static let checkpointPrefixes = ["language_model.mtp.", "mtp."]

    /// The namespace of the drafter's parameters.
    private static let namespace = "mtp."

    /// Creates the drafter of a checkpoint's configuration, with random weights.
    ///
    /// - Parameter configuration: The checkpoint's `config.json`; its `text_config` must have
    ///   an `mtp_config`.
    public init(_ configuration: MistralLarge5Configuration) {
        self.configuration = configuration
        drafterID = MTPDrafterID(
            drafterType: MistralLarge5MTPDraftModel.self, configuration: configuration.textConfig)
        let text = configuration.textConfig
        _mtp.wrappedValue = MistralLarge5MTPPredictor(
            text,
            mtp: text.mtp ?? MistralLarge5MTPConfiguration.single)
        super.init()
    }

    /// The width of the target hidden rows the drafter reads and of its seed hidden row.
    public var hiddenSize: Int? { configuration.textConfig.hiddenSize }

    /// The checkpoint names of the MTP tensors: the drafter reads the files that hold them.
    public var indexedWeightKeyPrefixes: [String] { Self.checkpointPrefixes }

    /// Throws unless `target` is a ``MistralLarge5Model`` with the drafter's hidden size and
    /// vocabulary.
    public func validateCompatibility(with target: any LanguageModel) throws {
        let text = configuration.textConfig
        guard let target = target as? MistralLarge5Model else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "MistralLarge5MTPDraftModel", expected: "a mistral_large5 target",
                actual: String(describing: type(of: target)))
        }
        let targetText = target.configuration.textConfig
        guard targetText.hiddenSize == text.hiddenSize,
            targetText.vocabularySize == text.vocabularySize
        else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "MistralLarge5MTPDraftModel",
                expected: "a mistral_large5 target with hidden size \(text.hiddenSize) and "
                    + "vocabulary size \(text.vocabularySize)",
                actual: "hidden size \(targetText.hiddenSize) and vocabulary size "
                    + "\(targetText.vocabularySize)")
        }
    }

    /// A drafter state whose cache is one attention cache per predictor layer.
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

        let target = Self.target(target)
        let hidden = mtp(
            inputsEmbeds: target.tokenEmbedding(tokens),
            hiddenStates: targetHidden.dim(1) == count
                ? targetHidden : targetHidden[0..., ..<count, 0...],
            cache: state.cache)
        state.nextPosition += count
        state.drawSeed(
            hidden: hidden[0..., (-1)..., 0...], head: head(of: target), sampler: sampler)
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

    /// Drafts the seed the last commit left, then chains the predictor on its own hidden rows
    /// for the rest of the round; with no seed, chains every draft from `lastToken`.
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

    /// Keeps the MTP tensors and their per-layer quantization, renamed to the `mtp.`
    /// namespace, and drops every other tensor.
    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        try checkpoint.mapNames(Self.drafterName)
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(ModelCheckpoint(weights: weights)).weights
    }

    /// The drafter's name of a checkpoint name, or `nil` for a name that is not the MTP head's.
    private static func drafterName(of key: String) -> String? {
        checkpointPrefixes.first { key.hasPrefix($0) }.map {
            namespace + key.dropFirst($0.count)
        }
    }

    /// The target as the drafter reads it.
    private static func target(_ target: any LanguageModel) -> MistralLarge5Model {
        guard let target = target as? MistralLarge5Model else {
            fatalError("MistralLarge5MTPDraftModel requires a mistral_large5 target")
        }
        return target
    }

    /// The projection of the predictor's rows to logits: the target's LM head.
    private func head(of target: MistralLarge5Model) -> MTPVocabularyHead {
        MTPVocabularyHead { hidden in target.logits(of: hidden) }
    }

    /// The predictor of this drafter over the embedding and the LM head of `target`.
    private func shiftedDrafter(_ target: any LanguageModel) -> ShiftedMTPDrafter {
        let target = Self.target(target)
        return ShiftedMTPDrafter(head: head(of: target), inputEmbedding: target.tokenEmbedding) {
            [mtp] inputsEmbeds, hiddenStates, cache, _ in
            mtp(inputsEmbeds: inputsEmbeds, hiddenStates: hiddenStates, cache: cache)
        }
    }
}

extension MistralLarge5MTPConfiguration {
    /// One MoE layer with the megatron norms: the head of NemoChonk, for a configuration that
    /// states none.
    static let single = try! JSONDecoder().decode(
        MistralLarge5MTPConfiguration.self, from: Data(#"{"shortcut_moe": true}"#.utf8))
}

extension MistralLarge5MTPDraftModel: CheckpointPlanProviding {
    /// The drafter keeps the tensors of the MTP head, and drops the target's in the same files.
    public static func checkpointPlan(for _: MistralLarge5Configuration) -> CheckpointPlan {
        var plan = CheckpointPlan()
        plan.requiredFiles = .indexedKeyPrefixes(checkpointPrefixes)
        plan.drops = { name in !checkpointPrefixes.contains(where: name.hasPrefix) }
        return plan
    }
}
