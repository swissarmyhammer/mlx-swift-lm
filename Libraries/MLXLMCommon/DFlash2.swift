// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

// From upstream ml-explore/mlx-swift-lm PR #909 (Libraries/MLXLLM/Models/DFlash2.swift). This
// fork keeps the file in MLXLMCommon, because MLXVLM targets (Muse Glimmer) do not depend on
// MLXLLM. The other changes from upstream are marked "Fork:".

/// Configuration of a DFlash 2 draft checkpoint.
public struct DFlash2Configuration: Decodable, Sendable {
    public struct DFlashConfiguration: Decodable, Sendable {
        /// Fork: Muse Glimmer 1.5 writes the block size here, and not at the top level.
        let blockSize: Int?
        let maskTokenID: Int
        let targetLayerIDs: [Int]
        let convolutionKernelSize: Int
        let convolutionGroupSize: Int
        let selectorRank: Int
        let selectorTopK: Int
        /// Fork: optional; a checkpoint without it (Muse Glimmer 1.5) uses GQA.
        let attentionMode: String?

        enum CodingKeys: String, CodingKey {
            case blockSize = "block_size"
            case maskTokenID = "mask_token_id"
            case targetLayerIDs = "target_layer_ids"
            case convolutionKernelSize = "conv_kernel_size"
            case convolutionGroupSize = "conv_group_size"
            case selectorRank = "selector_rank"
            case selectorTopK = "selector_top_k"
            case attentionMode = "attention_mode"
        }
    }

    let architectures: [String]
    let hiddenSize: Int
    let hiddenLayers: Int
    let attentionHeads: Int
    let kvHeads: Int
    let headDimensions: Int
    let intermediateSize: Int
    let hiddenActivation: String
    let rmsNormEps: Float
    let vocabularySize: Int
    let ropeTheta: Float
    let layerTypes: [String]
    /// The anchor and the masks after it, one draft per mask.
    let blockSize: Int
    /// Fork: the context rows each draft layer attends, the newest ones, when the layers are
    /// `sliding_attention` (Muse Glimmer 1.5); `nil` for full attention.
    let slidingWindow: Int?
    /// Fork: whether a block position sees only itself and the block positions before it, next to
    /// the context (Qwen4-35B-A3B), or the whole block (Muse Glimmer 1.5). A checkpoint that does
    /// not write `is_causal` gets what SGLang, the reference runtime, gives it: causal
    /// sliding-window layers, and full-attention layers that see the whole block.
    let isCausal: Bool
    /// The logical layers of the target that `target_layer_ids` index. Fork: `nil` for a
    /// checkpoint that does not state them (Qwen4-35B-A3B writes `null`); any target that has the
    /// tapped layers then fits.
    let targetLayerCount: Int?
    let dflash: DFlashConfiguration

    enum CodingKeys: String, CodingKey {
        case architectures
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDimensions = "head_dim"
        case intermediateSize = "intermediate_size"
        case hiddenActivation = "hidden_act"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case ropeTheta = "rope_theta"
        case layerTypes = "layer_types"
        case blockSize = "block_size"
        case targetLayerCount = "num_target_layers"
        case dflash = "dflash_config"
        case ropeParameters = "rope_parameters"
        case slidingWindow = "sliding_window"
        case isCausal = "is_causal"
    }

    private struct RopeParameters: Decodable {
        let ropeTheta: Float
        enum CodingKeys: String, CodingKey { case ropeTheta = "rope_theta" }
    }

    /// Fork: decodes the upstream layout and the layout of Muse Glimmer 1.5, which keeps the
    /// RoPE base in `rope_parameters` and the block size in `dflash_config`.
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        architectures = try container.decode([String].self, forKey: .architectures)
        hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try container.decode(Int.self, forKey: .kvHeads)
        headDimensions = try container.decode(Int.self, forKey: .headDimensions)
        intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        hiddenActivation = try container.decode(String.self, forKey: .hiddenActivation)
        rmsNormEps = try container.decode(Float.self, forKey: .rmsNormEps)
        vocabularySize = try container.decode(Int.self, forKey: .vocabularySize)
        ropeTheta =
            try container.decodeIfPresent(Float.self, forKey: .ropeTheta)
            ?? container.decode(RopeParameters.self, forKey: .ropeParameters).ropeTheta
        layerTypes = try container.decode([String].self, forKey: .layerTypes)
        targetLayerCount = try container.decodeIfPresent(Int.self, forKey: .targetLayerCount)
        dflash = try container.decode(DFlashConfiguration.self, forKey: .dflash)
        guard
            let blockSize = try container.decodeIfPresent(Int.self, forKey: .blockSize)
                ?? dflash.blockSize
        else {
            throw DecodingError.keyNotFound(
                CodingKeys.blockSize,
                .init(
                    codingPath: container.codingPath,
                    debugDescription: "DFlash 2 needs block_size, at the top or in dflash_config"))
        }
        self.blockSize = blockSize
        let slidingWindow = try container.decodeIfPresent(Int.self, forKey: .slidingWindow)
        self.slidingWindow =
            layerTypes.allSatisfy({ $0 == "sliding_attention" }) ? slidingWindow : nil
        isCausal =
            try container.decodeIfPresent(Bool.self, forKey: .isCausal)
            ?? layerTypes.contains("sliding_attention")
    }
}

extension DFlash2Configuration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        guard architectures.contains("DFlash2DraftModel") else {
            throw ModelFactoryError.invalidConfiguration(
                "DFlash 2 requires architecture 'DFlash2DraftModel'.")
        }
        guard hiddenSize > 0, hiddenLayers > 0, headDimensions > 0, kvHeads > 0,
            attentionHeads.isMultiple(of: kvHeads), intermediateSize > 0, rmsNormEps > 0,
            ropeTheta > 0, blockSize > 1,
            dflash.convolutionGroupSize > 0, hiddenSize.isMultiple(of: dflash.convolutionGroupSize),
            (1 ... blockSize).contains(dflash.convolutionKernelSize),
            dflash.selectorRank > 0, (1 ... vocabularySize).contains(dflash.selectorTopK),
            (0 ..< vocabularySize).contains(dflash.maskTokenID)
        else {
            throw ModelFactoryError.invalidConfiguration(
                "DFlash 2 dimensions, convolution, selector, and mask token must be consistent.")
        }
        // Fork: also sliding-window attention in every layer, with a window.
        let fullAttention = layerTypes.allSatisfy({ $0 == "full_attention" })
        let windowed =
            layerTypes.allSatisfy({ $0 == "sliding_attention" }) && (slidingWindow ?? 0) > 0
        guard hiddenActivation == "silu", (dflash.attentionMode ?? "gqa") == "gqa",
            layerTypes.count == hiddenLayers, fullAttention || windowed
        else {
            throw ModelFactoryError.invalidConfiguration(
                "DFlash 2 supports SiLU drafts with GQA attention, full or sliding-window, in "
                    + "every layer.")
        }
        guard !dflash.targetLayerIDs.isEmpty,
            dflash.targetLayerIDs == dflash.targetLayerIDs.sorted(),
            Set(dflash.targetLayerIDs).count == dflash.targetLayerIDs.count,
            dflash.targetLayerIDs.allSatisfy({ $0 >= 0 }),
            targetLayerCount.map(hasTappedLayers(ofTargetWith:)) ?? true
        else {
            throw ModelFactoryError.invalidConfiguration(
                "DFlash 2 target layers must be sorted, unique, and within num_target_layers.")
        }
    }

    /// Whether a target of `layerCount` logical layers has every layer that `target_layer_ids`
    /// names, which are sorted.
    func hasTappedLayers(ofTargetWith layerCount: Int) -> Bool {
        dflash.targetLayerIDs.last.map { $0 < layerCount } ?? false
    }

    /// Whether the draft reads a target of `layerCount` logical layers.
    func fitsTarget(ofLayers layerCount: Int) -> Bool {
        (targetLayerCount ?? layerCount) == layerCount && hasTappedLayers(ofTargetWith: layerCount)
    }

    /// Fork: the context cache of one draft layer. A sliding-window draft keeps only the context
    /// rows it attends.
    func makeContextCache() -> any KVCache {
        slidingWindow.map { DFlash2WindowCache(window: $0, blockRows: blockSize) }
            ?? KVCacheSimple()
    }
}

/// A target that a DFlash 2 draft reads: its token embeddings, its vocabulary head, and the
/// features of its logical layers.
package protocol DFlash2Target: HiddenStateLanguageModel {
    /// The logical layers that `target_layer_ids` index.
    var logicalLayerCount: Int { get }
    var hiddenSize: Int { get }
    var vocabularySize: Int { get }
    func embed(_ tokens: MLXArray) -> MLXArray

    /// Fork: the logits the draft scores its candidates with. A target whose own logits scale
    /// or cap the output head gives the plain head here, because DFlash 2 drafts are trained on
    /// it. The default is ``HiddenStateLanguageModel/projectLogits(_:)``.
    func draftLogits(_ hiddenStates: MLXArray) -> MLXArray
}

extension DFlash2Target {
    package func draftLogits(_ hiddenStates: MLXArray) -> MLXArray {
        projectLogits(hiddenStates)
    }
}

// MARK: - Draft layers

/// Grouped dynamic depthwise convolution over the positions of one draft block. One projection
/// of the sublayer input gives the kernels of both sides: the input and the output.
final class DFlash2Convolution: Module {
    private let taps: Int
    private let groupSize: Int

    /// `[side, tap, channel]`.
    @ParameterInfo(key: "base_kernel") var baseKernel: MLXArray
    @ModuleInfo(key: "kernel_projection") var kernelProjection: Linear

    init(_ configuration: DFlash2Configuration) {
        let d = configuration.hiddenSize
        self.taps = configuration.dflash.convolutionKernelSize
        self.groupSize = configuration.dflash.convolutionGroupSize
        _baseKernel.wrappedValue = MLXArray.zeros([2, taps, d])
        _kernelProjection.wrappedValue = Linear(d, 2 * taps * (d / groupSize), bias: false)
    }

    /// The convolved input and the output side's dynamic kernel.
    func prepare(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let kernels = kernelProjection(x).reshaped(x.dim(0), x.dim(1), 2, taps, -1)
        return (convolve(x, kernels[0..., 0..., 0], side: 0), kernels[0..., 0..., 1])
    }

    func finish(_ x: MLXArray, kernel: MLXArray) -> MLXArray {
        convolve(x, kernel, side: 1)
    }

    /// `y[t] = sum over k of (base[k] + delta[t, k]) * x[t - k]`, where a group of channels
    /// shares each delta and positions before the block are zero.
    private func convolve(_ x: MLXArray, _ delta: MLXArray, side: Int) -> MLXArray {
        let (b, l, d) = (x.dim(0), x.dim(1), x.dim(2))
        let groups = d / groupSize
        let blocks = x.reshaped(b, l, groups, groupSize)
        let coefficients =
            baseKernel[side].reshaped(1, 1, taps, groups, groupSize)
            + delta.expandedDimensions(axis: -1)
        var y = coefficients[0..., 0..., 0] * blocks
        for tap in 1 ..< taps {
            let shifted = padded(
                blocks[0..., ..<(l - tap)], widths: [0, [tap, 0], 0, 0])
            y = y + coefficients[0..., 0..., tap] * shifted
        }
        return y.reshaped(b, l, d)
    }
}

final class DFlash2Attention: Module {
    private let configuration: DFlash2Configuration
    private let scale: Float

    @ModuleInfo(key: "q_proj") var queryProjection: Linear
    @ModuleInfo(key: "k_proj") var keyProjection: Linear
    @ModuleInfo(key: "v_proj") var valueProjection: Linear
    @ModuleInfo(key: "o_proj") var outputProjection: Linear
    @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm

    private let rope: RoPE

    init(_ configuration: DFlash2Configuration) {
        self.configuration = configuration
        let d = configuration.hiddenSize
        let headDimensions = configuration.headDimensions
        self.scale = pow(Float(headDimensions), -0.5)
        _queryProjection.wrappedValue = Linear(
            d, configuration.attentionHeads * headDimensions, bias: false)
        _keyProjection.wrappedValue = Linear(d, configuration.kvHeads * headDimensions, bias: false)
        _valueProjection.wrappedValue = Linear(
            d, configuration.kvHeads * headDimensions, bias: false)
        _outputProjection.wrappedValue = Linear(
            configuration.attentionHeads * headDimensions, d, bias: false)
        _queryNorm.wrappedValue = RMSNorm(dimensions: headDimensions, eps: configuration.rmsNormEps)
        _keyNorm.wrappedValue = RMSNorm(dimensions: headDimensions, eps: configuration.rmsNormEps)
        self.rope = RoPE(
            dimensions: headDimensions, traditional: false, base: configuration.ropeTheta)
    }

    private func heads(_ x: MLXArray, _ count: Int) -> MLXArray {
        x.reshaped(x.dim(0), x.dim(1), count, -1)
    }

    /// Appends the K/V of the committed rows' projected target features.
    func appendContext(_ context: MLXArray, cache: KVCache) {
        let keys = rope(
            keyNorm(heads(keyProjection(context), configuration.kvHeads)).transposed(0, 2, 1, 3),
            offset: cache.offset)
        let values = heads(valueProjection(context), configuration.kvHeads).transposed(0, 2, 1, 3)
        _ = cache.update(keys: keys, values: values)
    }

    /// Every block position attends to the target context, and to the block positions that
    /// ``DFlash2Configuration/isCausal`` shows it.
    func callAsFunction(_ x: MLXArray, cache: KVCache) -> MLXArray {
        let offset = cache.offset
        let queries = rope(
            queryNorm(heads(queryProjection(x), configuration.attentionHeads))
                .transposed(0, 2, 1, 3),
            offset: offset)
        let keys = rope(
            keyNorm(heads(keyProjection(x), configuration.kvHeads)).transposed(0, 2, 1, 3),
            offset: offset)
        let values = heads(valueProjection(x), configuration.kvHeads).transposed(0, 2, 1, 3)
        let output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache, scale: scale,
            mask: configuration.isCausal ? .causal : .none)
        return outputProjection(output.transposed(0, 2, 1, 3).reshaped(x.dim(0), x.dim(1), -1))
    }
}

private final class DFlash2MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    init(_ configuration: DFlash2Configuration) {
        _gate.wrappedValue = Linear(
            configuration.hiddenSize, configuration.intermediateSize, bias: false)
        _up.wrappedValue = Linear(
            configuration.hiddenSize, configuration.intermediateSize, bias: false)
        _down.wrappedValue = Linear(
            configuration.intermediateSize, configuration.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(swiGLU(gate(x), up(x)))
    }
}

private final class DFlash2Layer: Module {
    @ModuleInfo(key: "self_attn") var attention: DFlash2Attention
    @ModuleInfo(key: "mlp") var mlp: DFlash2MLP
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "attention_conv") var attentionConvolution: DFlash2Convolution
    @ModuleInfo(key: "mlp_conv") var mlpConvolution: DFlash2Convolution

    init(_ configuration: DFlash2Configuration) {
        let d = configuration.hiddenSize
        _attention.wrappedValue = DFlash2Attention(configuration)
        _mlp.wrappedValue = DFlash2MLP(configuration)
        _inputNorm.wrappedValue = RMSNorm(dimensions: d, eps: configuration.rmsNormEps)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: d, eps: configuration.rmsNormEps)
        _attentionConvolution.wrappedValue = DFlash2Convolution(configuration)
        _mlpConvolution.wrappedValue = DFlash2Convolution(configuration)
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache) -> MLXArray {
        let (attentionInput, attentionKernel) = attentionConvolution.prepare(inputNorm(x))
        let h =
            x
            + attentionConvolution.finish(
                attention(attentionInput, cache: cache), kernel: attentionKernel)
        let (mlpInput, mlpKernel) = mlpConvolution.prepare(postAttentionNorm(h))
        return h + mlpConvolution.finish(mlp(mlpInput), kernel: mlpKernel)
    }
}

/// Scores each pair of candidates at adjacent draft slots with a low-rank transition.
final class DFlash2CandidateSelector: Module {
    @ParameterInfo(key: "predecessor_codebook") var predecessorCodebook: MLXArray
    @ParameterInfo(key: "successor_codebook") var successorCodebook: MLXArray
    @ModuleInfo(key: "hidden_projection") var hiddenProjection: Linear

    init(_ configuration: DFlash2Configuration) {
        let rank = configuration.dflash.selectorRank
        _predecessorCodebook.wrappedValue = MLXArray.zeros([configuration.vocabularySize, rank])
        _successorCodebook.wrappedValue = MLXArray.zeros([configuration.vocabularySize, rank])
        _hiddenProjection.wrappedValue = Linear(configuration.hiddenSize, rank, bias: false)
    }

    /// The scores of the candidates of each slot, given the token before the slot.
    ///
    /// - Parameters:
    ///   - candidates: The candidates `c` of each slot `e`, `[B, slots, K]`.
    ///   - unary: Their logits, `[B, slots, K]`.
    ///   - hidden: The hidden row `h` of each slot, `[B, slots, D]`.
    /// - Returns: For a slot and the token `t` before it, `[B, 1]`, the scores `[B, K]`:
    ///   `unary[e, c] + <A[t] * project(h[e]), B[c]>`.
    func scores(candidates: MLXArray, unary: MLXArray, hidden: MLXArray)
        -> (_ slot: Int, _ previous: MLXArray) -> MLXArray
    {
        let projected = hiddenProjection(hidden).asType(.float32)
        let successors = successorCodebook[candidates].asType(.float32)
        return { slot, previous in
            let context =
                self.predecessorCodebook[previous].asType(.float32)
                * projected[0..., slot ..< (slot + 1)]
            return unary[0..., slot]
                + matmul(context, successors[0..., slot].swappedAxes(-1, -2)).squeezed(axis: 1)
        }
    }
}

// MARK: - Draft model

/// DFlash 2 block-diffusion draft: an anchor and `block_size - 1` masks run once through dense
/// layers that attend to K/V projected from target features. Grouped convolutions exchange
/// information between nearby block positions, and a candidate selector walks one coherent path
/// through the top candidates of each slot. The token embeddings and the vocabulary head are the
/// target's.
public final class DFlash2DraftModel: Module, ResumableMTPDrafterModel,
    StatefulMTPDistributionDrafterModel
{
    public let configuration: DFlash2Configuration
    public var maximumBlockSize: Int? { configuration.blockSize }
    /// The block Muse Glimmer 1.5 oQ4e decodes fastest with on real agent turns (M5, 5k-28k
    /// tokens): 1.26x the tok/s of block 4. Block 12 ties; 8 discards fewer drafts.
    public var preferredBlockSize: Int? { min(Self.fastestBlockSize, configuration.blockSize) }
    /// See ``preferredBlockSize``.
    private static let fastestBlockSize = 8
    /// No floor: a caller sets one to end the verify of a round before its unlikely drafts.
    public var preferredMinimumDraftProbability: Float? { 0 }
    public let requiresSharedTargetKV = false
    public let requiresPromptPrefill = true
    public let requiresGreedySampling = false
    public var targetLayerIds: [Int]? { configuration.dflash.targetLayerIDs }

    @ModuleInfo fileprivate var layers: [DFlash2Layer]
    @ModuleInfo var norm: RMSNorm
    @ModuleInfo(key: "fc") var targetProjection: Linear
    @ModuleInfo(key: "hidden_norm") var targetNorm: RMSNorm
    @ModuleInfo(key: "candidate_selector") var selector: DFlash2CandidateSelector

    public init(_ configuration: DFlash2Configuration) {
        self.configuration = configuration
        let d = configuration.hiddenSize
        _layers.wrappedValue = (0 ..< configuration.hiddenLayers).map { _ in
            DFlash2Layer(configuration)
        }
        _norm.wrappedValue = RMSNorm(dimensions: d, eps: configuration.rmsNormEps)
        _targetProjection.wrappedValue = Linear(
            d * configuration.dflash.targetLayerIDs.count, d, bias: false)
        _targetNorm.wrappedValue = RMSNorm(dimensions: d, eps: configuration.rmsNormEps)
        _selector.wrappedValue = DFlash2CandidateSelector(configuration)
        super.init()
    }

    public func makeState(parameters _: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: layers.map { _ in configuration.makeContextCache() })
    }

    public func prepareDrafterState(
        target: any LanguageModel, promptTokens _: MLXArray, targetHidden: MLXArray,
        firstBonus _: MLXArray, positionDeltas _: MLXArray?, state: inout MTPDrafterState,
        sampler _: any LogitSampler
    ) {
        precondition(isCompatible(with: target), "DFlash 2 draft and target differ")
        appendContext(targetHidden, state: &state)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)], positionDeltas _: MLXArray?,
        queryOffset _: Int, blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        return draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: [:],
            positionDeltas: nil, queryOffset: 0, blockSize: blockSize, state: &state,
            sampler: sampler)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?,
        queryOffset: Int, blockSize: Int, state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> MLXArray {
        draftBlockWithLogits(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: sharedKV,
            positionDeltas: positionDeltas, queryOffset: queryOffset, blockSize: blockSize,
            state: &state, processor: nil, sampler: sampler
        ).tokens
    }

    /// Runs the whole trained block and keeps the first `blockSize - 1` drafts: the block positions
    /// attend to each other, so a shorter block would change every draft. Fork: in a causal draft
    /// no position reads a later one, so only the positions of the kept drafts run.
    ///
    /// With a ``MTPDrafterState/minimumDraftProbability`` it keeps the drafts before the first one
    /// below the floor, as a chain that stops there, and always the first draft. The block is
    /// drafted by then, so the floor shortens only the verify pass.
    public func draftBlockWithLogits(
        target: any LanguageModel, lastToken: MLXArray, lastHidden _: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)], positionDeltas _: MLXArray?,
        queryOffset _: Int, blockSize: Int, state: inout MTPDrafterState,
        processor: (any LogitProcessor)?, sampler: any LogitSampler
    ) -> MTPDraftBlockOutput {
        let target = dflashTarget(target)
        let drafts = blockSize - 1
        precondition(
            (1 ..< configuration.blockSize).contains(drafts),
            "DFlash 2 drafts 1 to \(configuration.blockSize - 1) tokens")
        let block = configuration.isCausal ? blockSize : configuration.blockSize

        let anchor = normalizedMTPColumn(lastToken).asType(.int32)
        let masks = MLXArray.full(
            [anchor.dim(0), block - 1], values: MLXArray(Int32(configuration.dflash.maskTokenID)))
        var x = target.embed(concatenated([anchor, masks], axis: 1))
        for (layer, cache) in zip(layers, state.cache) {
            x = layer(x, cache: cache)
        }
        // The block is transient: only the target features stay in the cache.
        for cache in state.cache { cache.trim(block) }

        let hidden = norm(x)[0..., 1 ... drafts]
        let logits = target.draftLogits(hidden).asType(.float32)
        let candidates = Self.topIndices(logits, count: configuration.dflash.selectorTopK)
        return Self.walk(
            anchor: anchor, logits: logits, candidates: candidates,
            scores: selector.scores(
                candidates: candidates, unary: takeAlong(logits, candidates, axis: -1),
                hidden: hidden),
            floor: state.minimumDraftProbability, processor: processor, sampler: sampler)
    }

    /// Walks one path through the candidates: each slot draws among its own, scored after the
    /// draw before it.
    ///
    /// Where `processor` refuses every candidate of a slot, as a grammar can, the slot draws from
    /// the other tokens by their plain logits.
    ///
    /// Without a processor the walk reads the GPU once, for all the slots, and drops the drafts
    /// after the floor. A processor sees no draft that the floor drops, thus the walk with one
    /// reads each slot before it goes on.
    ///
    /// - Parameters:
    ///   - anchor: The token before the first slot, `[B, 1]`.
    ///   - logits: The logits of each slot, `[B, slots, vocabulary]`.
    ///   - candidates: The candidates of each slot, `[B, slots, K]`.
    ///   - scores: The scores `[B, K]` of the candidates of a slot after a token.
    ///   - floor: The probability of its best token below which a slot ends the walk. Zero walks
    ///     every slot, and the first slot never ends it.
    ///   - processor: The processor that shapes the logits of each slot, or `nil`.
    ///   - sampler: The sampler that draws each draft.
    /// - Returns: The drafts and the logits each was drawn from.
    static func walk(
        anchor: MLXArray, logits: MLXArray, candidates: MLXArray,
        scores: (_ slot: Int, _ previous: MLXArray) -> MLXArray, floor: Float,
        processor: (any LogitProcessor)?, sampler: any LogitSampler
    ) -> MTPDraftBlockOutput {
        var processor = processor
        let nothing = MLXArray.full(logits[0..., 0].shape, values: MLXArray(-Float.infinity))
        var tokens = [MLXArray]()
        var drawnFrom = [MLXArray]()
        var confidences = [MLXArray]()
        for slot in 0 ..< candidates.dim(1) {
            let slotCandidates = candidates[0..., slot]
            let slotScores = scores(slot, tokens.last ?? anchor)
            var row = nothing
            if processor != nil {
                // The other tokens keep their order, and the best of them stands no higher than
                // the last candidate.
                let slotLogits = logits[0..., slot]
                let lowest = takeAlong(slotLogits, slotCandidates, axis: -1)
                    .min(axis: -1, keepDims: true)
                row = slotLogits - lowest + slotScores.min(axis: -1, keepDims: true)
            }
            row = putAlong(row, slotCandidates, values: slotScores, axis: -1)
            row = processor?.process(logits: row) ?? row
            if floor > 0, slot > 0 {
                if processor == nil {
                    confidences.append(MTPDraftBlockOutput.lowestTopProbability(of: slotScores))
                } else if MTPDraftBlockOutput.lowestTopProbability(of: row).item(Float.self) < floor
                {
                    break
                }
            }
            let token = normalizedMTPColumn(sampler.sample(logits: row)).asType(.int32)
            processor?.didSample(token: token)
            tokens.append(token)
            drawnFrom.append(row)
        }
        let drafts = concatenated(tokens, axis: 1)
        guard !confidences.isEmpty else {
            return MTPDraftBlockOutput(tokens: drafts, processedLogits: stacked(drawnFrom, axis: 1))
        }
        let confidence = stacked(confidences)
        eval(drafts, confidence)
        let kept = 1 + confidence.asArray(Float.self).prefix { $0 >= floor }.count
        return MTPDraftBlockOutput(
            tokens: drafts[0..., ..<kept], processedLogits: stacked(drawnFrom[..<kept], axis: 1))
    }

    public func commitDrafterState(
        target _: any LanguageModel, targetHidden: MLXArray, draftTokens _: MLXArray,
        acceptedCount: Int, finalToken _: MLXArray, positionDeltas _: MLXArray?,
        state: inout MTPDrafterState, sampler _: any LogitSampler
    ) {
        let committed = acceptedCount + 1
        preconditionOnResults(
            targetHidden.dim(1) >= committed, "the target did not emit every committed feature")
        appendContext(targetHidden[0..., ..<committed], state: &state)
    }

    // Fork: no `finalizeDrafterState` here. The default of this fork's
    // ``ResumableMTPDrafterModel`` removes the discarded rows and the row of the last processed
    // position, so that the continuation's boundary row gives it back in `resumeDrafterState`.

    /// Fork: this fork's prefill feed and continuations hold back the context row of the last
    /// processed position as the boundary row, thus the resume appends it before the suffix rows.
    public func resumeDrafterState(
        target: any LanguageModel, suffixTokens: MLXArray, suffixTargetHidden: MLXArray,
        targetBoundaryHidden: MLXArray, firstBonus _: MLXArray, positionDeltas _: MLXArray?,
        state: inout MTPDrafterState, sampler _: any LogitSampler
    ) -> Bool {
        let suffixLength = normalizedMTPTokenBatch(suffixTokens).dim(-1)
        guard isCompatible(with: target), suffixLength > 0,
            suffixTargetHidden.dim(1) >= suffixLength, targetBoundaryHidden.dim(1) == 1,
            state.isAligned, state.proposalAppended == 0
        else { return false }
        appendContext(
            concatenated(
                [targetBoundaryHidden, suffixTargetHidden[0..., ..<suffixLength]], axis: 1),
            state: &state)
        return true
    }

    /// Fork: this fork's ``ResumableMTPDrafterModel`` also appends committed entries. Each
    /// entry is the context of one target hidden row, as a commit appends it.
    public func appendDrafterState(
        target: any LanguageModel, tokens: MLXArray, targetHidden: MLXArray,
        positionDeltas _: MLXArray?, state: inout MTPDrafterState, sampler _: any LogitSampler
    ) -> Bool {
        let count = normalizedMTPTokenBatch(tokens).dim(-1)
        guard isCompatible(with: target), count > 0, targetHidden.dim(1) >= count,
            state.isAligned, state.proposalAppended == 0
        else { return false }
        appendContext(targetHidden[0..., ..<count], state: &state)
        return true
    }

    /// Each layer's K/V of the committed rows' features `[B, L, layers * D]`.
    private func appendContext(_ features: MLXArray, state: inout MTPDrafterState) {
        let context = targetNorm(targetProjection(features))
        for (layer, cache) in zip(layers, state.cache) {
            layer.attention.appendContext(context, cache: cache)
        }
        state.nextPosition += features.dim(1)
    }

    private func dflashTarget(_ target: any LanguageModel) -> any DFlash2Target {
        guard let target = target as? any DFlash2Target, isCompatible(with: target) else {
            preconditionFailure("DFlash 2 needs the target it was trained for")
        }
        return target
    }

    public func validateCompatibility(with target: any LanguageModel) throws {
        guard isCompatible(with: target) else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "DFlash2DraftModel",
                expected: "a target with \(expectedLayers) logical layers, "
                    + "hidden size \(configuration.hiddenSize), and "
                    + "\(configuration.vocabularySize) tokens",
                actual: String(describing: type(of: target)))
        }
    }

    /// The logical layers of a compatible target, in words.
    private var expectedLayers: String {
        configuration.targetLayerCount.map(String.init)
            ?? "more than \(configuration.dflash.targetLayerIDs.last ?? 0)"
    }

    public func isCompatible(with target: any LanguageModel) -> Bool {
        guard let target = target as? any DFlash2Target else { return false }
        return configuration.fitsTarget(ofLayers: target.logicalLayerCount)
            && target.hiddenSize == configuration.hiddenSize
            && target.vocabularySize == configuration.vocabularySize
    }

    /// Quantizes the dense layers and the target projection to 4 bits. Only drafting reads them
    /// and the target verifies every draft, so this changes acceptance, never the output.
    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint
        let quantization = Self.draftQuantization
        var perLayer = checkpoint.perLayerQuantization?.perLayerQuantization ?? [:]
        let paths = checkpoint.weights.compactMap { key, value -> String? in
            guard key.hasSuffix(".weight"), value.ndim == 2,
                key.hasPrefix("layers.") || key == "fc.weight",
                value.dim(1).isMultiple(of: quantization.groupSize)
            else { return nil }
            let path = String(key.dropLast(".weight".count))
            return checkpoint.weights["\(path).scales"] == nil ? path : nil
        }
        for path in paths {
            let (weight, scales, biases) = MLX.quantized(
                checkpoint.weights["\(path).weight"]!, groupSize: quantization.groupSize,
                bits: quantization.bits)
            checkpoint.weights["\(path).weight"] = weight
            checkpoint.weights["\(path).scales"] = scales
            checkpoint.weights["\(path).biases"] = biases
            perLayer[path] = .quantize(quantization)
        }
        checkpoint.perLayerQuantization = .init(
            quantization: checkpoint.perLayerQuantization?.quantization,
            perLayerQuantization: perLayer)
        return checkpoint
    }

    /// The indices of the `count` largest values of the last axis, unordered. The largest values
    /// lie in the `count` blocks of 128 with the largest maxima, so only those are partitioned.
    /// This is 5x faster than a partition of the whole vocabulary.
    static func topIndices(_ x: MLXArray, count: Int) -> MLXArray {
        let width = 128
        let length = x.dim(-1)
        let padding = (width - length % width) % width
        guard length / width > count else {
            return argPartition(-x, kth: count - 1, axis: -1)[.ellipsis, ..<count]
        }
        let blocks = padded(
            x, widths: Array(repeating: 0, count: x.ndim - 1) + [[0, padding]],
            value: MLXArray(-Float.infinity, dtype: x.dtype)
        ).reshaped(Array(x.shape.dropLast()) + [-1, width])
        let top = argPartition(-blocks.max(axis: -1), kth: count - 1, axis: -1)[.ellipsis, ..<count]
        let values = takeAlong(blocks, top.expandedDimensions(axis: -1), axis: -2)
            .reshaped(Array(x.shape.dropLast()) + [count * width])
        let inner = argPartition(-values, kth: count - 1, axis: -1)[.ellipsis, ..<count]
        return takeAlong(top, inner / width, axis: -1) * width + inner % width
    }

    /// Measured on Nanbeige 4.3 3B: 4 bits keep the acceptance of the bfloat16 draft, and
    /// draft in 6.7 ms where 8 bits take 9.0 ms.
    static let draftQuantization = BaseConfiguration.Quantization(groupSize: 64, bits: 4)
}

// Fork: registration with this fork's drafter registry, in place of upstream's
// `MTPDrafterArchitecture` conformance.
public enum DFlash2DraftRegistration {
    /// DFlash 2 checkpoints declare the `model_type` of Qwen3 language models.
    static let modelTypes = ["qwen3"]
    static let architecture = "DFlash2DraftModel"

    /// Registers the DFlash 2 draft for `qwen3` checkpoints that declare `DFlash2DraftModel`.
    public static func register() async {
        await MTPDrafterTypeRegistry.shared.registerDrafter(
            modelTypes: modelTypes, configuration: DFlash2Configuration.self,
            matches: { $0.architectures.contains(architecture) },
            create: { DFlash2DraftModel($0) })
    }
}

extension MTPDrafterRegistration {
    /// The DFlash 2 drafts, for a target that conforms to `DFlash2Target`.
    public static let dflash2 = MTPDrafterRegistration(
        registerDrafterTypes: DFlash2DraftRegistration.register,
        draftsForTarget: { $0 is any DFlash2Target })
}

// MARK: - Fork: window cache

/// Fork: the context cache of a sliding-window draft layer.
///
/// It holds the newest `window + blockRows` rows, so that a draft block appended and then trimmed
/// never removes a context row the window needs, and it gives attention the newest `window` rows.
/// ``offset`` counts every row ever appended, the RoPE position of the next row.
final class DFlash2WindowCache: BaseKVCache {
    let window: Int
    private let capacity: Int
    private var keys: MLXArray?
    private var values: MLXArray?

    init(window: Int, blockRows: Int) {
        self.window = window
        self.capacity = window + blockRows
        super.init()
    }

    private var heldRows: Int { keys?.dim(2) ?? 0 }

    override func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (
        MLXArray, MLXArray
    ) {
        var allKeys = keys.map { concatenated([$0, newKeys], axis: 2) } ?? newKeys
        var allValues = values.map { concatenated([$0, newValues], axis: 2) } ?? newValues
        let rows = allKeys.dim(2)
        if rows > capacity {
            allKeys = allKeys[.ellipsis, (rows - capacity)..., 0...]
            allValues = allValues[.ellipsis, (rows - capacity)..., 0...]
        }
        keys = allKeys
        values = allValues
        offset += newKeys.dim(2)
        let held = allKeys.dim(2)
        guard held > window else { return (allKeys, allValues) }
        return (
            allKeys[.ellipsis, (held - window)..., 0...],
            allValues[.ellipsis, (held - window)..., 0...]
        )
    }

    override func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? {
        guard let keys, let values else { return nil }
        return (keys, values)
    }

    override func innerState() -> [MLXArray] { [keys, values].compactMap { $0 } }

    override var isTrimmable: Bool { true }

    override var maxTrimCount: Int { heldRows }

    override func trim(_ n: Int) -> Int {
        let count = min(n, heldRows)
        guard count > 0, let keys, let values else { return 0 }
        let kept = keys.dim(2) - count
        self.keys = kept > 0 ? keys[.ellipsis, ..<kept, 0...] : nil
        self.values = kept > 0 ? values[.ellipsis, ..<kept, 0...] : nil
        offset -= count
        return count
    }

    override func copy() -> any KVCache {
        let copy = DFlash2WindowCache(window: window, blockRows: capacity - window)
        copy.keys = keys.map { $0[.ellipsis] }
        copy.values = values.map { $0[.ellipsis] }
        copy.offset = offset
        return copy
    }
}
