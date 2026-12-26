// Copyright © 2026 Apple Inc.

// Port of the `qwen4_exp` model of mlx-lm bf0446b (`mlx_lm/models/qwen4_exp/layers.py`:
// `RMSNormGated`, `GatedDeltaNet`, `SparseMoeBlock`, `DecoderLayer`; `model.py`:
// `Qwen4ExpModel`, `Model`). The attention is in `Qwen4ExpAttention.swift`, the PLE in
// `Qwen4ExpPLE.swift`, the hyper connections in `Qwen4ExpHyperConnection.swift` and the
// checkpoint rules in `Qwen4ExpCheckpoint.swift`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Gated delta net

/// The gated RMSNorm of the `qwen4_exp` gated delta net: the norm of the output, times the
/// activation of the gate, in float32. The checkpoint stores `weight` as is.
final class Qwen4ExpRMSNormGated: Module, GatedDeltaOutputNorm {
    @ParameterInfo(key: "weight") var weight: MLXArray

    /// The epsilon of the norm.
    let eps: Float

    /// The activation of the gate: `output_gate_type`.
    let outputGate: GatedDeltaDecodeKernel.OutputGate

    /// The `output_gate_type` of Qwen3.8-Flash-Next; the reference reads any other as SiLU.
    private static let sigmoidGateType = "sigmoid"

    init(dimensions: Int, outputGate: GatedDeltaDecodeKernel.OutputGate, eps: Float) {
        self.eps = eps
        self.outputGate = outputGate
        _weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    /// The gate activation `outputGateType` names, as the reference reads it.
    static func outputGate(ofType outputGateType: String) -> GatedDeltaDecodeKernel.OutputGate {
        outputGateType == sigmoidGateType ? .sigmoid : .silu
    }

    /// The normed `x` times the activated `gate`, rounded once to the dtype of `x`.
    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let normed = MLXFast.rmsNorm(x, weight: weight, eps: eps)
        let gate32 = gate.asType(.float32)
        let activated =
            switch outputGate {
            case .sigmoid: sigmoid(gate32)
            case .silu: silu(gate32)
            }
        return (normed * activated).asType(x.dtype)
    }
}

/// The gated delta net of a `qwen4_exp` linear-attention layer.
///
/// Unlike Qwen 3.5 it gates its output with `output_gate_type` (sigmoid in Qwen3.8-Flash-Next),
/// which ``GatedDeltaDecodeKernel`` reads through ``Qwen4ExpRMSNormGated/outputGate``, so a
/// decode token and the tokens of a verify run in one kernel. Its cache slots are
/// ``convStateSlot`` and ``recurrentStateSlot``; a PLE in the same layer adds the slots of
/// ``Qwen4ExpPLECacheSlot``. The net advances the cache once per call, after the PLE read the
/// lengths of the cache.
///
/// The head counts are stored properties, so that a tensor-parallel rank can take its share of
/// them along with its share of the projections.
final class Qwen4ExpGatedDeltaNet: Module, GatedDeltaDecodeLayer {
    /// The cache slot of the conv state: the last `convKernelSize - 1` conv inputs.
    static let convStateSlot = 0

    /// The cache slot of the recurrent state, float32 `[B, valueHeads, valueHeadDim,
    /// keyHeadDim]`.
    static let recurrentStateSlot = 1

    /// The slots of the `ArraysCache` of a linear layer without a PLE.
    static let cacheSlotCount = 2

    /// The query and the key each take `keyDim` channels of the conv, ahead of the `valueDim`
    /// channels of the value.
    static let queryKeyParts = 2

    /// The index of the query among the parts of the conv output.
    static let queryPart = 0

    /// The index of the key among the parts of the conv output.
    static let keyPart = 1

    /// The index of the value among the parts of the conv output.
    static let valuePart = 2

    /// The value heads.
    var valueHeads: Int
    /// The key heads.
    var keyHeads: Int
    /// The width of one key head.
    let keyHeadDim: Int
    /// The width of one value head.
    let valueHeadDim: Int
    /// The kernel size of the depthwise conv.
    let convKernelSize: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: Qwen4ExpRMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    /// The four input projections as one matmul for every call, once the loader prepares them;
    /// `MLX_QWEN_FOUR_GDN=0` keeps them separate.
    private let fusedInputProjection = Qwen35GatedDeltaInputProjection.makeGroup()

    init(_ configuration: Qwen4ExpTextConfiguration) {
        valueHeads = configuration.linearValueHeads
        keyHeads = configuration.linearKeyHeads
        keyHeadDim = configuration.linearKeyHeadDim
        valueHeadDim = configuration.linearValueHeadDim
        convKernelSize = configuration.linearConvKernelSize
        let keyDim = configuration.linearKeyHeads * configuration.linearKeyHeadDim
        let valueDim = configuration.linearValueHeads * configuration.linearValueHeadDim
        let convDim = keyDim * Self.queryKeyParts + valueDim
        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim,
            kernelSize: configuration.linearConvKernelSize,
            stride: 1, padding: 0, dilation: 1, groups: convDim, bias: false)
        _inProjQKV.wrappedValue = Linear(configuration.hiddenSize, convDim, bias: false)
        _inProjZ.wrappedValue = Linear(configuration.hiddenSize, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(
            configuration.hiddenSize, configuration.linearValueHeads, bias: false)
        _inProjA.wrappedValue = Linear(
            configuration.hiddenSize, configuration.linearValueHeads, bias: false)
        _dtBias.wrappedValue = MLXArray.ones([configuration.linearValueHeads])
        _aLog.wrappedValue = MLXArray.zeros([configuration.linearValueHeads])
        _norm.wrappedValue = Qwen4ExpRMSNormGated(
            dimensions: configuration.linearValueHeadDim,
            outputGate: Qwen4ExpRMSNormGated.outputGate(ofType: configuration.outputGateType),
            eps: configuration.rmsNormEps)
        _outProj.wrappedValue = Linear(valueDim, configuration.hiddenSize, bias: false)
        super.init()
    }

    /// The channels of the key part of the conv.
    var keyDim: Int { keyHeads * keyHeadDim }

    /// The channels of the value part of the conv.
    var valueDim: Int { valueHeads * valueHeadDim }

    /// The channels of the conv: the query, the key and the value.
    var convDim: Int { keyDim * Self.queryKeyParts + valueDim }

    /// The width of one key head, as ``GatedDeltaDecodeLayer`` names it.
    var headKDim: Int { keyHeadDim }

    /// The four input projections of `x`, with `z` split into value heads.
    ///
    /// - Parameters:
    ///   - x: The block input, `[B, S, hiddenSize]`.
    ///   - batch: The batch size of `x`.
    ///   - sequence: The tokens of `x`.
    /// - Returns: The conv input `[B, S, convDim]`, `z` `[B, S, valueHeads, valueHeadDim]`, and
    ///   the beta and decay inputs `[B, S, valueHeads]`.
    func projectInputs(_ x: MLXArray, batch: Int, sequence: Int) -> (
        qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray
    ) {
        Qwen35GatedDeltaInputProjection.project(
            x, by: fusedInputProjection, inputProjections, batch: batch, sequence: sequence,
            heads: valueHeads, headWidth: valueHeadDim)
    }

    /// The four input projections, in the order of the fused rows.
    private var inputProjections: [Linear] {
        Qwen35GatedDeltaInputProjection.ordered(
            qkv: inProjQKV, z: inProjZ, b: inProjB, a: inProjA)
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        try fusedInputProjection.invalidating(afterUpdating: parameters) {
            try super.update(
                parameters: parameters, verify: verify, path: path, modulePath: modulePath)
        }
    }

    override func updateModule(key: String, _ value: Any) throws {
        try fusedInputProjection.invalidating(afterReplacing: key) {
            try super.updateModule(key: key, value)
        }
    }

    /// Whether the four input projections run as one matmul; see
    /// ``FusedQuantizedProjectionGroup/isEnabled``.
    var fusedInputProjectionEnabled: Bool {
        get { fusedInputProjection.isEnabled }
        set { fusedInputProjection.isEnabled = newValue }
    }

    /// Whether one matmul computes the four input projections.
    var hasFusedInputProjection: Bool { fusedInputProjection.isPrepared }

    /// Fuses the four input projections; see ``FusedQuantizedProjectionGroup``. The model
    /// loader calls this before it publishes the model, after any tensor-parallel split; a
    /// forward never does.
    ///
    /// - Returns: Whether one matmul computes the four projections.
    @discardableResult
    func prepareFusedInputProjection() throws -> Bool {
        try fusedInputProjection.prepare(inputProjections, in: self)
    }

    /// The fused input projection as compile state of `trace`; see
    /// ``FusedQuantizedProjectionGroup/traceState(of:)``.
    func fusedProjectionTraceState(of trace: any CompiledTraceInvalidating) -> [Module] {
        fusedInputProjection.traceState(of: trace)
    }

    /// The gated delta net of `x` after the state in `cache`.
    ///
    /// - Parameters:
    ///   - x: the block input, `[B, S, hiddenSize]`.
    ///   - mask: `[B, S]`, true at real tokens, or `nil` when no row is padded.
    ///   - cache: the layer cache, which this call advances by `S`, or `nil`.
    ///   - keepsSnapshots: whether the call is a speculative verify that keeps the state after
    ///     each token, so that a rollback rewinds `cache` (a `MambaCache`) in place.
    /// - Returns: `[B, S, hiddenSize]`.
    func callAsFunction(
        _ x: MLXArray, mask: MLXArray?, cache: ArraysCache?, keepsSnapshots: Bool = false
    ) -> MLXArray {
        let convState =
            cache?[Self.convStateSlot]
            ?? MLXArray.zeros([x.dim(0), convKernelSize - 1, convDim], dtype: x.dtype)
        let step = forward(
            x, convState: convState, recState: cache?[Self.recurrentStateSlot], mask: mask,
            lengths: cache?.currentLengths, keepsSnapshots: keepsSnapshots)
        if let cache {
            cache[Self.convStateSlot] = step.convState
            cache[Self.recurrentStateSlot] = step.recurrentState
            if let snapshots = step.snapshots {
                guard let cache = cache as? MambaCache else {
                    preconditionFailure("a verify that keeps snapshots runs over a MambaCache")
                }
                cache.saveSpeculativeSnapshots(snapshots)
            }
            cache.advance(x.dim(1))
        }
        return step.output
    }

    /// The gated delta net with its states passed in and out, so that a compiled trace can run
    /// it.
    ///
    /// A call with no mask and no prepared lengths runs one ``GatedDeltaDecodeKernel`` run on
    /// a decode token, and on the tokens of a verify that keeps its snapshots; every other call
    /// takes the op path (``recurrentBody(qkv:z:b:a:convState:recState:mask:lengths:keepsSnapshots:)``).
    ///
    /// - Parameters:
    ///   - x: the block input, `[B, S, hiddenSize]`.
    ///   - convState: the conv state before the first token.
    ///   - recState: the float32 recurrent state before the first token, or `nil` for none.
    ///   - mask: `[B, S]`, true at real tokens, or `nil` when no row is padded.
    ///   - lengths: the real new tokens of each row of a right-padded batch, or `nil`.
    ///   - keepsSnapshots: whether the call keeps the states after each token for a rollback.
    /// - Returns: the output `[B, S, hiddenSize]`, the states after the last token, and the
    ///   snapshot slots of a verify.
    func forward(
        _ x: MLXArray, convState: MLXArray, recState: MLXArray?, mask: MLXArray?,
        lengths: MLXArray?, keepsSnapshots: Bool
    ) -> GatedDeltaLayerStep {
        var (qkv, z, b, a) = projectInputs(x, batch: x.dim(0), sequence: x.dim(1))
        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, MLXArray.zeros(like: qkv))
        } else if lengths == nil,
            let step = kernelStep(
                qkv: qkv, z: z, b: b, a: a, convState: convState, recState: recState,
                keepsSnapshots: keepsSnapshots)
        {
            return GatedDeltaLayerStep(
                output: projectOutput(step.output), convState: step.convState,
                recurrentState: step.recurrentState, snapshots: step.snapshots)
        }
        var step = recurrentBody(
            qkv: qkv, z: z, b: b, a: a, convState: convState, recState: recState, mask: mask,
            lengths: lengths, keepsSnapshots: keepsSnapshots)
        step.output = projectOutput(step.output)
        return step
    }

    /// The kernel run of a decode token, or of the tokens of a verify that keeps its
    /// snapshots, or `nil` when the kernel does not run them.
    private func kernelStep(
        qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray, convState: MLXArray,
        recState: MLXArray?, keepsSnapshots: Bool
    ) -> GatedDeltaDecodeKernel.Step? {
        if keepsSnapshots {
            return speculativeKernelStep(
                qkv: qkv, z: z, b: b, a: a, convState: convState, recState: recState)
        }
        return decodeKernelStep(
            qkv: qkv, z: z, b: b, a: a, convState: convState, recState: recState)
    }

    /// The output projection, through ``MultiRowQuantizedMatvec/projection(_:by:)``: inside a
    /// speculative verify each token row keeps the bits of a decode step.
    ///
    /// - Parameter x: the gated output, `[B, S, valueDim]`.
    /// - Returns: `[B, S, hiddenSize]`.
    func projectOutput(_ x: MLXArray) -> MLXArray {
        MultiRowQuantizedMatvec.projection(x, by: outProj)
    }

    /// The op path between the input and the output projections, for any number of tokens:
    /// the conv, the q and k norms, the gated delta rule and the gated RMSNorm.
    ///
    /// - Parameters:
    ///   - qkv: the conv input `[B, S, convDim]`, its padding already zeroed.
    ///   - z: the gate `[B, S, valueHeads, valueHeadDim]`.
    ///   - b: the beta input `[B, S, valueHeads]`.
    ///   - a: the decay input `[B, S, valueHeads]`.
    ///   - convState: the conv state before the first token.
    ///   - recState: the recurrent state before the first token, or `nil`.
    ///   - mask: `[B, S]`, true at real tokens, or `nil`.
    ///   - lengths: the real new tokens of each row of a right-padded batch, or `nil`.
    ///   - keepsSnapshots: whether the call keeps the states after each token.
    /// - Returns: the gated output `[B, S, valueDim]`, the input of the output projection, and
    ///   the states.
    func recurrentBody(
        qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray, convState: MLXArray,
        recState: MLXArray?, mask: MLXArray?, lengths: MLXArray?, keepsSnapshots: Bool
    ) -> GatedDeltaLayerStep {
        let batch = qkv.dim(0)
        let tokens = qkv.dim(1)
        let convInput = concatenated([convState, qkv], axis: 1)
        let newConvState = Qwen4ExpPLELayer.keepLast(
            convInput, count: convKernelSize - 1, lengths: lengths)
        let convOut = silu(conv1d(convInput))

        let parts = split(convOut, indices: [keyDim, Self.queryKeyParts * keyDim], axis: -1)
        let (q, k) = GatedDeltaQueryKeyNorm.normalized(
            query: parts[Self.queryPart].reshaped(batch, tokens, keyHeads, keyHeadDim),
            key: parts[Self.keyPart].reshaped(batch, tokens, keyHeads, keyHeadDim),
            dtype: qkv.dtype)
        let v = parts[Self.valuePart].reshaped(batch, tokens, valueHeads, valueHeadDim)

        let (out, state, snapshots) = deltaRule(
            q: q, k: k, v: v, a: a, b: b, state: recState, mask: mask,
            convWindow: keepsSnapshots ? convInput : nil)
        return GatedDeltaLayerStep(
            output: norm(out, gate: z).reshaped(batch, tokens, -1), convState: newConvState,
            recurrentState: state, snapshots: snapshots)
    }

    /// The gated delta rule over the tokens of a call: with a conv window, one token at a time
    /// with the snapshot slots of a speculative verify (the state after each token), else in
    /// one update.
    private func deltaRule(
        q: MLXArray, k: MLXArray, v: MLXArray, a: MLXArray, b: MLXArray, state: MLXArray?,
        mask: MLXArray?, convWindow: MLXArray?
    ) -> (output: MLXArray, state: MLXArray, snapshots: GatedDeltaDecodeKernel.Snapshots?) {
        guard let convWindow else {
            let (output, state) = gatedDeltaUpdate(
                q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, state: state,
                mask: mask, useKernel: !training)
            return (output, state, nil)
        }
        let verify = GatedDeltaDecodeKernel.Snapshots.gatedDeltaUpdate(
            q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, state: state, mask: mask,
            useKernel: !training, convWindow: convWindow)
        return (verify.output, verify.state, verify.snapshots)
    }
}

// MARK: - Sparse MoE

/// The sparse MoE block of `qwen4_exp`: float32 router logits, the softmax of the top-k logits,
/// the routed experts, and a shared expert behind a sigmoid gate.
final class Qwen4ExpSparseMoeBlock: Module, UnaryLayer {
    /// The experts each token uses.
    let topK: Int

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen3NextMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    /// The group whose all-sum adds the partial outputs of the processes that each hold a
    /// slice of every expert and of the shared expert, or `nil` for a whole block.
    private(set) var group: MLXDistributed.Group?

    init(_ configuration: Qwen4ExpTextConfiguration) {
        topK = configuration.expertsPerToken
        _gate.wrappedValue = Linear(
            configuration.hiddenSize, configuration.expertCount, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: configuration.hiddenSize, hiddenDims: configuration.moeIntermediateSize,
            numExperts: configuration.expertCount)
        _sharedExpert.wrappedValue = Qwen3NextMLP(
            dimensions: configuration.hiddenSize,
            hiddenDimensions: configuration.sharedExpertIntermediateSize)
        _sharedExpertGate.wrappedValue = Linear(configuration.hiddenSize, 1, bias: false)
        super.init()
    }

    /// The experts of each token and their weights, the precise softmax of their logits.
    ///
    /// One decode row selects through ``fusedRouterTopK(selection:values:k:normalize:order:)``
    /// in one dispatch, and any other call through the `argPartition` chain it replaces. So does
    /// every call in training: the kernel has no gradient. Both give the same experts in the
    /// same (ascending) order from the same logits. The logits of a decode step in
    /// ``SharedExpertMoEKernel`` and of a prefill are not the same bits.
    ///
    /// - Parameter logits: The float32 router logits, `[..., expertCount]`.
    /// - Returns: The `uint32` expert indices and their float32 weights, `[..., topK]` each.
    func route(_ logits: MLXArray) -> (indices: MLXArray, weights: MLXArray) {
        let selected =
            training
            ? chainRouterTopK(logits, k: topK, normalize: false)
            : moeRouterTopK(logits, k: topK, normalize: false)
        return (selected.indices, softmax(selected.scores, axis: -1, precise: true))
    }

    /// The MoE output of `x`, `[B, S, hiddenSize]`.
    ///
    /// The router weights stay float32, and the routed experts reduce through
    /// `SwitchGLU.callAndWeightedReduce`: a sorted prefill of quantized experts reads its
    /// sorted rows straight into the float32 weighted sum, without the unsorted
    /// `[tokens, topK, hidden]` tensor; any other call takes the established sum.
    ///
    /// The few rows of a decode step or of a speculative verify run in ``SharedExpertMoEKernel``
    /// when it can read the layers.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let output = kernel(for: x.dtype)?(x) ?? operations(x)
        return group.map { MLXDistributed.allSum(output, group: $0) } ?? output
    }

    /// The kernels of the block for an input of `dtype`, or `nil` when they cannot read the
    /// layers or in training: a Metal kernel has no gradient.
    func kernel(for dtype: DType) -> SharedExpertMoEKernel? {
        guard !training else { return nil }
        return SharedExpertMoEKernel(
            chosen: topK, dtype: dtype, router: gate, sharedGate: sharedExpertGate,
            experts: switchMLP,
            shared: (sharedExpert.gateProj, sharedExpert.upProj, sharedExpert.downProj))
    }

    /// The output from MLX operations.
    private func operations(_ x: MLXArray) -> MLXArray {
        let (indices, weights) = route(gate(x.asType(.float32)))
        let tokenCount = x.size / x.dim(-1)
        let routed = switchMLP.callAndWeightedReduce(
            x.reshaped(tokenCount, x.dim(-1)), indices.reshaped(tokenCount, topK),
            weights: weights.reshaped(tokenCount, topK), fuseSortedReduction: true
        ).reshaped(x.shape)
        return routed.asType(x.dtype) + sigmoid(sharedExpertGate(x)) * sharedExpert(x)
    }

    /// Sums the partial outputs of the experts across `group`, whose processes each hold a slice
    /// of the inner width of every expert and of the shared expert.
    ///
    /// The router weights and the shared expert gate scale each token by factors every process
    /// computes whole, so the sum of the partial outputs is the output, and one all-sum covers
    /// the routed and the shared experts.
    func adoptShardedExperts(group: MLXDistributed.Group) {
        self.group = group
    }
}

// MARK: - Decoder layer

/// The token mixer of a `qwen4_exp` decoder layer.
public enum Qwen4ExpLayerKind: Sendable, Equatable {
    /// A gated delta net, with an `ArraysCache`.
    case linearAttention
    /// QSA attention, with a `CacheList` of the attention and the indexer cache.
    case fullAttention
}

/// A `qwen4_exp` decoder layer: an optional PLE, then the token mixer and the MoE block, each
/// read from and written back into the hyper-connection streams by a ``Qwen4ExpGatedResidual``.
///
/// The layer has no input norm: the `hc_norm` of each hyper connection normalizes the streams.
final class Qwen4ExpDecoderLayer: Module {
    /// The token mixer of the layer.
    let kind: Qwen4ExpLayerKind

    // Exactly one of `linearAttn` and `selfAttn` is set, the one `kind` names. They stay two
    // optional modules, not one enum with an associated module: `Module` finds its children
    // and their checkpoint keys (`linear_attn`, `self_attn`) through `@ModuleInfo`
    // properties, and it does not look inside an enum, so an enum would hide the weights of
    // the token mixer from loading, quantization and sharding.
    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4ExpGatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4ExpAttention?
    @ModuleInfo(key: "mlp") var mlp: Qwen4ExpSparseMoeBlock
    @ModuleInfo(key: "ple") var ple: Qwen4ExpPLELayer?
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4ExpGatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4ExpGatedResidual

    /// Creates a layer of random weight.
    ///
    /// The MTP drafter builds its full-attention layer without a PLE through this initializer.
    ///
    /// - Parameters:
    ///   - configuration: the text configuration.
    ///   - kind: the token mixer.
    ///   - pleLayerIndex: the index of the layer among the PLE layers, or `nil` for no PLE. A
    ///     PLE needs a linear layer, whose `ArraysCache` holds its slots.
    init(
        _ configuration: Qwen4ExpTextConfiguration, kind: Qwen4ExpLayerKind, pleLayerIndex: Int?
    ) {
        precondition(
            pleLayerIndex == nil || kind == .linearAttention, "a PLE needs a linear layer")
        self.kind = kind
        switch kind {
        case .linearAttention: _linearAttn.wrappedValue = Qwen4ExpGatedDeltaNet(configuration)
        case .fullAttention:
            _selfAttn.wrappedValue = Qwen4ExpAttention(configuration.attentionConfiguration)
        }
        _mlp.wrappedValue = Qwen4ExpSparseMoeBlock(configuration)
        _ple.wrappedValue = pleLayerIndex.map {
            Qwen4ExpPLELayer(configuration.pleConfiguration, pleLayerIndex: $0)
        }
        _attnHyperConnection.wrappedValue = Self.makeHyperConnection(configuration)
        _mlpHyperConnection.wrappedValue = Self.makeHyperConnection(configuration)
        super.init()
    }

    /// Creates decoder layer `layerIndex` of `configuration`, with its kind and its PLE.
    convenience init(_ configuration: Qwen4ExpTextConfiguration, layerIndex: Int) {
        self.init(
            configuration,
            kind: configuration.isLinearLayer(layerIndex) ? .linearAttention : .fullAttention,
            pleLayerIndex: configuration.pleLayerIndex(ofLayer: layerIndex))
    }

    /// Makes a hyper connection with the block-inject combine.
    private static func makeHyperConnection(_ configuration: Qwen4ExpTextConfiguration)
        -> Qwen4ExpGatedResidual
    {
        Qwen4ExpGatedResidual(
            hiddenSize: configuration.hiddenSize,
            streamCount: configuration.hyperConnectionCount,
            lowRank: configuration.hyperConnectionLowRank, epsilon: configuration.rmsNormEps,
            combinesBlock: true)
    }

    /// Fuses the projections of this layer that read one input: the four input projections of
    /// the gated delta net, or the query, key, value and indexer projections of the attention,
    /// and the gate and up projections of the shared expert. The model loader calls this before
    /// it publishes the model.
    func prepareFusedProjections() throws {
        _ = try linearAttn?.prepareFusedInputProjection()
        _ = try selfAttn?.prepareFusedProjection()
        _ = try mlp.sharedExpert.prepareFusedProjection()
    }

    /// The fused projections of this layer as compile state of `trace`, which they drop when
    /// their fusion turns off.
    ///
    /// - Parameter trace: The trace that runs this layer.
    /// - Returns: The fused projections the layer holds.
    func fusedProjectionTraceState(of trace: any CompiledTraceInvalidating) -> [Module] {
        (linearAttn?.fusedProjectionTraceState(of: trace) ?? [])
            + (selfAttn?.fusedProjectionTraceState(of: trace) ?? [])
            + mlp.sharedExpert.fusedProjectionTraceState(of: trace)
    }

    /// A new cache for this layer.
    func makeCache() -> KVCache {
        switch kind {
        case .linearAttention: makeLinearCache()
        case .fullAttention: Qwen4ExpAttention.makeCache()
        }
    }

    /// A new cache for this layer under the parameters of a generation: a window or KV
    /// quantization applies to the attention cache of a full-attention layer only.
    ///
    /// - Parameters:
    ///   - parameters: The parameters of the generation, or `nil`.
    ///   - kvCacheStart: How the attention cache starts.
    /// - Throws: ``KVCacheConfigurationError`` when the request is invalid.
    func makeCache(parameters: GenerateParameters?, kvCacheStart: KVCacheStart) throws -> KVCache {
        switch kind {
        case .linearAttention: makeLinearCache()
        case .fullAttention:
            try Qwen4ExpAttention.makeCache(parameters: parameters, start: kvCacheStart)
        }
    }

    /// The `MambaCache` of a linear layer: the two gated delta slots, and the PLE slots.
    private func makeLinearCache() -> KVCache {
        MambaCache(slotCount: slotCount)
    }

    /// The streams after this layer.
    ///
    /// - Parameters:
    ///   - hyper: the hyper-connection streams, `[B, S, streamCount * hiddenSize]`.
    ///   - mask: the attention mask of a full-attention layer.
    ///   - convMask: `[B, S]`, true at real tokens, for the gated delta net and the PLE, or
    ///     `nil` when no row is padded.
    ///   - cache: the layer cache, or `nil`.
    ///   - ids: the token ids, `[B, S]`, for the PLE.
    ///   - keepsSnapshots: whether the call is a speculative verify whose rejected tokens a
    ///     rollback rewinds in place: a linear layer then keeps the state of its gated delta net
    ///     and of its PLE slots after each token.
    ///   - leftPadding: the left padding of each row, `[B]`, for the positions and the indexer
    ///     of a full-attention layer, or `nil` when no row is padded.
    /// - Returns: the streams, of the shape of `hyper`.
    func callAsFunction(
        _ hyper: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, convMask: MLXArray?,
        cache: KVCache?, ids: MLXArray, keepsSnapshots: Bool = false,
        leftPadding: MLXArray? = nil
    ) -> MLXArray {
        forward(
            Qwen4ExpHyperStreams(hyper), mask: mask, convMask: convMask, cache: cache, ids: ids,
            keepsSnapshots: keepsSnapshots, leftPadding: leftPadding
        ).hyper.streams
    }

    /// The streams after this layer, with the inject of the MoE output left to the norm that
    /// reads them; see ``callAsFunction(_:mask:convMask:cache:ids:keepsSnapshots:leftPadding:)``
    /// for the other parameters.
    ///
    /// - Parameter input: the hyper-connection streams before the layer, whose pending inject
    ///   the attention `hc_norm` runs, unless a PLE reads the streams first.
    /// - Returns: the streams after the layer, and the input of its token mixer,
    ///   `[B, S, hiddenSize]`, which a DFlash 2 draft reads.
    func forward(
        _ input: Qwen4ExpHyperStreams, mask: MLXFast.ScaledDotProductAttentionMaskMode,
        convMask: MLXArray?, cache: KVCache?, ids: MLXArray, keepsSnapshots: Bool = false,
        leftPadding: MLXArray? = nil
    ) -> (hyper: Qwen4ExpHyperStreams, mixerInput: MLXArray) {
        var input = input
        // One verify token keeps no slot: no rollback rejects the bonus token of a round.
        let keepsSnapshots =
            keepsSnapshots && cache != nil && input.tokenCount > GatedDeltaDecodeKernel.decodeTokens
        // The PLE reads the cache lengths before the gated delta net advances the cache.
        if let ple {
            let streams = input.streams
            input = Qwen4ExpHyperStreams(
                streams
                    + ple(
                        streams, ids: ids, cache: cache as? ArraysCache, mask: convMask,
                        keepsSnapshots: keepsSnapshots))
        }

        let (streams, attentionInput, attentionInject) = attentionPreMix(input)
        let mixed: MLXArray
        if let linearAttn {
            mixed = linearAttn(
                attentionInput, mask: convMask, cache: cache as? ArraysCache,
                keepsSnapshots: keepsSnapshots)
        } else if let selfAttn {
            mixed = selfAttn(
                attentionInput, mask: mask, cache: cache as? CacheList, leftPadding: leftPadding)
        } else {
            preconditionFailure("a qwen4_exp decoder layer has a token mixer")
        }
        let hyper = feedForward(
            Qwen4ExpHyperStreams(streams, injecting: mixed, scales: attentionInject))
        return (hyper, attentionInput)
    }

    /// The attention hyper connection over `input`: the streams with the pending inject
    /// applied, the input of the token mixer, and the inject scales of its output.
    ///
    /// - Parameter input: the streams before the token mixer.
    /// - Returns: the streams, `[B, S, streamCount * hiddenSize]`, the mixer input,
    ///   `[B, S, hiddenSize]`, and the inject scales, `[B, S, streamCount]`.
    private func attentionPreMix(_ input: Qwen4ExpHyperStreams) -> (
        streams: MLXArray, mixerInput: MLXArray, inject: MLXArray
    ) {
        let (streams, normed) = input.normed(by: attnHyperConnection.hcNorm)
        let (mixerInput, inject) = attnHyperConnection.mixedWithInject(normed: normed)
        return (streams, mixerInput, inject)
    }

    /// The MoE block read from and written back into the streams by the MLP hyper connection:
    /// the end of every layer.
    ///
    /// - Parameter input: the streams after the token mixer, with its output pending, which
    ///   the MLP `hc_norm` injects.
    /// - Returns: the streams after the layer, with the MoE output pending.
    func feedForward(_ input: Qwen4ExpHyperStreams) -> Qwen4ExpHyperStreams {
        let (hyper, normed) = input.normed(by: mlpHyperConnection.hcNorm)
        let (mlpInput, mlpInject) = mlpHyperConnection.mixedWithInject(normed: normed)
        return Qwen4ExpHyperStreams(hyper, injecting: mlp(mlpInput), scales: mlpInject)
    }

    // MARK: - Compiled decode pieces

    /// The whole linear layer over the tokens of a decode step or of a speculative verify with
    /// its cache slots passed in and out, the body a compiled decode trace runs.
    ///
    /// - Parameters:
    ///   - input: the streams, `[B, S, streamCount * hiddenSize]`, with the output of the
    ///     layer before pending.
    ///   - ids: the token ids, `[B, S]`, for the PLE.
    ///   - slots: the cache slots of the layer before the tokens, in slot order: the gated
    ///     delta net's two, then the PLE's two for a layer with a PLE.
    ///   - keepsSnapshots: whether the call is a speculative verify, which keeps what a rollback
    ///     of its rejected tokens restores.
    /// - Returns: the streams after the layer, with the MoE output pending, the slots after the
    ///   tokens, and for a verify the rollback arrays: the snapshot slots of
    ///   ``GatedDeltaDecodeKernel/Snapshots/traceArrays``, then the input window of each PLE
    ///   slot, in slot order; none for a decode step. `mixerInput` is the input of the gated
    ///   delta net, `[B, S, hiddenSize]`.
    func linearDecodeBody(
        _ input: Qwen4ExpHyperStreams, ids: MLXArray, slots: [MLXArray], keepsSnapshots: Bool
    ) -> (
        hyper: Qwen4ExpHyperStreams, mixerInput: MLXArray, slots: [MLXArray], rollback: [MLXArray]
    ) {
        var input = input
        var pleSlots: [MLXArray] = []
        var pleWindows: [MLXArray] = []
        if let ple {
            let streams = input.streams
            let step = ple.forward(
                streams, ids: ids, convState: slots[Qwen4ExpPLECacheSlot.convState],
                ngramContext: slots[Qwen4ExpPLECacheSlot.ngramContext], mask: nil,
                lengths: nil)
            input = Qwen4ExpHyperStreams(streams + step.update)
            pleSlots = [step.convState, step.ngramContext]
            pleWindows = [step.convWindow, step.ngramWindow]
        }
        guard let linearAttn else {
            preconditionFailure("only a linear layer has a gated delta net")
        }
        let (streams, mixerInput, inject) = attentionPreMix(input)
        let step = linearAttn.forward(
            mixerInput, convState: slots[Qwen4ExpGatedDeltaNet.convStateSlot],
            recState: slots[Qwen4ExpGatedDeltaNet.recurrentStateSlot], mask: nil, lengths: nil,
            keepsSnapshots: keepsSnapshots)
        let hyperAfter = feedForward(
            Qwen4ExpHyperStreams(streams, injecting: step.output, scales: inject))
        let slotsAfter = [step.convState, step.recurrentState] + pleSlots
        guard keepsSnapshots else { return (hyperAfter, mixerInput, slotsAfter, []) }
        guard let snapshots = step.snapshots else {
            preconditionFailure("a verify of two tokens or more keeps its snapshot slots")
        }
        return (hyperAfter, mixerInput, slotsAfter, snapshots.traceArrays + pleWindows)
    }

    /// The head of a full-attention layer over the tokens of a decode step or of a speculative
    /// verify: the attention hyper connection, and the projections with RoPE before the KV
    /// write.
    ///
    /// - Parameters:
    ///   - input: the streams, `[B, S, streamCount * hiddenSize]`, with the output of the layer
    ///     before pending.
    ///   - ropeOffset: the position of the first token of each row, `[B]` int32: an argument of
    ///     the trace, so the trace holds as the cache grows.
    /// - Returns: the streams before the layer, the input of the attention, the inject scales of
    ///   the attention output, and the projections with rotated queries and keys.
    func attentionHead(_ input: Qwen4ExpHyperStreams, ropeOffset: MLXArray) -> (
        hyper: MLXArray, mixerInput: MLXArray, inject: MLXArray,
        projections: Qwen4ExpAttentionProjections
    ) {
        guard let selfAttn else {
            preconditionFailure("only a full-attention layer has an attention")
        }
        let (hyper, mixerInput, inject) = attentionPreMix(input)
        let projections = selfAttn.rotated(
            selfAttn.project(mixerInput), offset: .batch(ropeOffset))
        return (hyper, mixerInput, inject, projections)
    }

    /// The tail of a full-attention layer after the attention over the cache: the gated merge
    /// of the heads, the output projection, the inject into the streams and the MoE block.
    ///
    /// - Parameters:
    ///   - hyper: the streams before the layer.
    ///   - inject: the inject scales of ``attentionHead(_:)``.
    ///   - attention: the output of the heads over the cache.
    ///   - gate: the output gate of ``attentionHead(_:)``.
    /// - Returns: the streams after the layer, with the MoE output pending.
    func attentionTail(_ hyper: MLXArray, inject: MLXArray, attention: MLXArray, gate: MLXArray)
        -> Qwen4ExpHyperStreams
    {
        guard let selfAttn else {
            preconditionFailure("only a full-attention layer has an attention")
        }
        let mixed = selfAttn.mergeHeadsAndProject(attention, gate: gate)
        return feedForward(Qwen4ExpHyperStreams(hyper, injecting: mixed, scales: inject))
    }

    /// The cache slots of this layer: two for a gated delta net, four with a PLE, none for a
    /// full-attention layer, whose cache grows at each token.
    var slotCount: Int {
        switch kind {
        case .linearAttention:
            ple == nil ? Qwen4ExpGatedDeltaNet.cacheSlotCount : Qwen4ExpPLECacheSlot.count
        case .fullAttention: 0
        }
    }
}

// MARK: - Model

/// The `qwen4_exp` backbone: the token embedding tiled into the hyper-connection streams, the
/// decoder layers, and the final `hyper_connection_mixer`, which merges the streams (there is
/// no final norm).
public final class Qwen4ExpModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    let layers: [Qwen4ExpDecoderLayer]

    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4ExpGatedResidual

    /// The number of hyper-connection streams.
    let streamCount: Int

    /// The first full-attention layer, whose cache makes the attention mask of every
    /// full-attention layer.
    let firstAttentionLayer: Int?

    /// The first linear layer, whose cache makes the padding mask of every linear layer.
    let firstLinearLayer: Int?

    /// The segments of a decode step; see ``Qwen4ExpDecodeSchedule``.
    let decodeSchedule: Qwen4ExpDecodeSchedule

    /// The compiled trace of each segment of a step, one schedule for each
    /// ``Qwen4ExpStepShape``: the segments of a speculative verify run every token of the verify,
    /// and each of their linear layers also gives back what a rollback restores.
    let compiledSegments: KeyedCompiledDecodeSegmentCaches<Qwen4ExpModelInner, Qwen4ExpStepShape>

    init(_ configuration: Qwen4ExpTextConfiguration) {
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: configuration.vocabularySize, dimensions: configuration.hiddenSize)
        layers = (0 ..< configuration.hiddenLayers).map {
            Qwen4ExpDecoderLayer(configuration, layerIndex: $0)
        }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(
            hiddenSize: configuration.hiddenSize, streamCount: configuration.hyperConnectionCount,
            lowRank: configuration.hyperConnectionLowRank, epsilon: configuration.rmsNormEps,
            combinesBlock: false)
        streamCount = configuration.hyperConnectionCount
        firstAttentionLayer = layers.firstIndex { $0.kind == .fullAttention }
        firstLinearLayer = layers.firstIndex { $0.kind == .linearAttention }
        decodeSchedule = Qwen4ExpDecodeSchedule(layers: layers)
        compiledSegments = KeyedCompiledDecodeSegmentCaches(
            count: decodeSchedule.segments.count,
            state: { inner, index in
                inner.decodeSegmentTraceState(at: index, of: inner.compiledSegments)
            },
            body: { inner, shape, index, arguments in
                inner.decodeSegmentBody(at: index, arguments, shape: shape)
            })
        super.init()
    }

    /// The hyper-connection streams after the last decoder layer, before the mixer.
    ///
    /// - Parameters:
    ///   - ids: the token ids, `[B, S]`.
    ///   - cache: the cache of each layer, or `nil`.
    ///   - keepsSnapshots: whether the call is a speculative verify whose rejected tokens a
    ///     rollback rewinds in place.
    ///   - compiledDecode: false to take the general path for every call, as a test of the
    ///     compiled schedule compares the two.
    /// - Returns: `[B, S, streamCount * hiddenSize]`.
    func hyperStreams(
        _ ids: MLXArray, cache: [KVCache]?, keepsSnapshots: Bool = false,
        compiledDecode: Bool = true
    ) -> MLXArray {
        forward(
            ids, cache: cache, keepsSnapshots: keepsSnapshots, compiledDecode: compiledDecode
        ).streams
    }

    /// The mix of the streams of `output`, which the LM head reads.
    func merged(_ output: Qwen4ExpStepOutput) -> MLXArray {
        output.merged ?? hyperConnectionMixer.mixed(output.streams)
    }

    /// The streams after the last decoder layer, the features of the tapped layers and, for a
    /// step through the compiled schedule, the mix of the streams.
    ///
    /// A decode step of one token, and a speculative verify of
    /// ``CompiledVerifyShape/tokenRange`` tokens that keeps its snapshots, over caches that hold
    /// their states and no left padding, run through the compiled segments of
    /// ``decodeSchedule``; every other call, a left-padded batch among them, takes the general
    /// path, which leaves the mix to the caller.
    ///
    /// - Parameters:
    ///   - ids: the token ids, `[B, S]`.
    ///   - cache: the cache of each layer, or `nil`.
    ///   - keepsSnapshots: whether the call is a speculative verify whose rejected tokens a
    ///     rollback rewinds in place.
    ///   - taps: the decoder layers whose features the call gives; see ``Qwen4ExpStepShape/taps``.
    ///   - compiledDecode: false to take the general path for every call.
    /// - Returns: what the call gives.
    func forward(
        _ ids: MLXArray, cache: [KVCache]?, keepsSnapshots: Bool = false, taps: [Int] = [],
        compiledDecode: Bool = true
    ) -> Qwen4ExpStepOutput {
        precondition(
            taps.allSatisfy(layers.indices.contains), "a drafter taps decoder layers of the model")
        if compiledDecode, let cache, batchLeftPadding(cache) == nil,
            let step = compiledStep(
                ids, cache: cache, keepsSnapshots: keepsSnapshots, taps: taps)
        {
            return step
        }
        return generalStep(ids, cache: cache, keepsSnapshots: keepsSnapshots, taps: taps)
    }

    /// The step of ``forward(_:cache:keepsSnapshots:taps:compiledDecode:)``, layer by layer.
    private func generalStep(
        _ ids: MLXArray, cache: [KVCache]?, keepsSnapshots: Bool, taps: [Int]
    ) -> Qwen4ExpStepOutput {
        let embedded = embedTokens(ids)
        let attentionCache = firstAttentionChild(cache, Qwen4ExpAttentionCacheChild.attention)
        let linearCache = firstLinearCache(cache)
        // Read before the first linear layer advances its cache.
        let leftPadding = cache.flatMap(batchLeftPadding)
        if let leftPadding {
            paddingCarrier(cache)?.leftPadding = leftPadding
        }
        let mask =
            leftPadding.map {
                Self.paddedCausalMask(
                    tokens: embedded.dim(1), cache: attentionCache, leftPadding: $0)
            } ?? createAttentionMask(h: embedded, cache: attentionCache)
        let convMask = linearCache?.makeMask(N: embedded.dim(1))
        var hyper = Qwen4ExpHyperStreams(tiled(embedded, repetitions: [1, 1, streamCount]))
        let tappedLayers = Qwen4ExpStepShape.mixerLayers(of: taps)
        var mixerInputs: [Int: MLXArray] = [:]
        for (index, layer) in layers.enumerated() {
            let step = layer.forward(
                hyper, mask: mask, convMask: convMask, cache: cache?[index], ids: ids,
                keepsSnapshots: keepsSnapshots, leftPadding: leftPadding)
            hyper = step.hyper
            if tappedLayers.contains(index) { mixerInputs[index] = step.mixerInput }
        }
        let streams = hyper.streams
        let merged =
            tappedLayers.contains(layers.count) ? hyperConnectionMixer.mixed(streams) : nil
        mixerInputs[layers.count] = merged
        return Qwen4ExpStepOutput(
            streams: streams, merged: merged, features: tappedLayers.compactMap { mixerInputs[$0] })
    }

    /// A child of the cache of the first full-attention layer.
    ///
    /// - Parameters:
    ///   - cache: The cache of each layer, or `nil`.
    ///   - child: The place of the child, a ``Qwen4ExpAttentionCacheChild`` constant.
    /// - Returns: The child, or `nil` for a model without a full-attention layer.
    private func firstAttentionChild(_ cache: [KVCache]?, _ child: Int) -> KVCache? {
        firstAttentionLayer.flatMap { (cache?[$0] as? CacheList)?[child] }
    }

    /// The cache of the first linear layer.
    ///
    /// - Parameter cache: The cache of each layer, or `nil`.
    /// - Returns: The cache, or `nil` for a model without a linear layer.
    private func firstLinearCache(_ cache: [KVCache]?) -> ArraysCache? {
        firstLinearLayer.flatMap { cache?[$0] as? ArraysCache }
    }

    /// The cache that carries the left padding of a batch for the attention side: the
    /// ``Qwen4ExpIndexerKeyCache`` of the first full-attention layer, or `nil` for a model
    /// without one.
    ///
    /// - Parameter cache: The cache of each layer, or `nil`.
    /// - Returns: The carrier, or `nil`.
    private func paddingCarrier(_ cache: [KVCache]?) -> Qwen4ExpIndexerKeyCache? {
        firstAttentionChild(cache, Qwen4ExpAttentionCacheChild.indexer)
            as? Qwen4ExpIndexerKeyCache
    }

    /// The left padding of each row of the batch, `[B]`, or `nil` for a batch without padding.
    ///
    /// The carrier on the attention side (``Qwen4ExpIndexerKeyCache/leftPadding``) keeps the
    /// padding from the first call of the batch on. Before that call, the padding comes from
    /// the first linear cache (``ArraysCache/sequenceLeftPadding``), which
    /// ``ArraysCache/finalize()`` clears after each prepared call; the general path then copies
    /// it to the carrier.
    ///
    /// - Parameter cache: The cache of each layer.
    /// - Returns: The left padding of each row, or `nil`.
    func batchLeftPadding(_ cache: [KVCache]) -> MLXArray? {
        paddingCarrier(cache)?.leftPadding
            ?? firstLinearCache(cache)?.sequenceLeftPadding
    }

    /// The attention mask of a left-padded batch: causal, and blind to the padding of each row,
    /// for every call, as the batch cache of the reference masks it.
    ///
    /// The fork has no batch attention cache, so the left padding comes from
    /// ``batchLeftPadding(_:)``, and the keys of the attention cache sit at their buffer
    /// positions from the first token. A rotating window presents its keys in ring order, so a
    /// padded batch needs an unbounded attention cache.
    ///
    /// - Parameters:
    ///   - tokens: The tokens of the call.
    ///   - cache: The attention cache of the first full-attention layer, or `nil`.
    ///   - leftPadding: The left padding of each row, `[B]`.
    /// - Returns: The boolean mask, `[B, 1, tokens, keys]`.
    static func paddedCausalMask(tokens: Int, cache: KVCache?, leftPadding: MLXArray)
        -> MLXFast.ScaledDotProductAttentionMaskMode
    {
        precondition(
            !(cache is RotatingKVCache), "a left-padded batch needs an unbounded attention cache")
        let offset = cache?.offset ?? 0
        let keyPositions = MLXArray.arange(0, offset + tokens, dtype: .int32)
        let realKeys = keyPositions .>= leftPadding.asType(.int32).reshaped(-1, 1, 1, 1)
        return .array(createCausalMask(n: tokens, offset: offset) .&& realKeys)
    }
}

/// A `qwen4_exp` text model (Qwen3.8-Flash-Next): ``Qwen4ExpModelInner`` and the LM head.
///
/// The checkpoint is a vision-language checkpoint; this model loads its text part only. When
/// the model state asks for the drafter state (`mtpEmitFlagKey`), a call writes the pre-mixer
/// hyper streams, `[B, T, hc_count * hidden_size]`, to `mtpLastHiddenStatesKey`, the input of
/// the `qwen4_exp` MTP head. When the state also names target layers (`mtpTargetLayerIdsKey`),
/// it writes the features of those layers there, side by side, the input of a DFlash 2 draft.
public final class Qwen4ExpModel: Module, LLMModel, KVCacheDimensionProvider {
    public var kvCacheStart: KVCacheStart {
        .compressed(headDim: configuration.textConfiguration.headDim)
    }
    /// The configuration of the checkpoint.
    public let configuration: Qwen4ExpConfiguration

    /// The vocabulary size.
    public let vocabularySize: Int

    /// The key and value heads of each layer, as ``Qwen35TextModel`` states them: the heads of
    /// a full-attention layer for every layer.
    public internal(set) var kvHeads: [Int]

    /// The backbone.
    public let model: Qwen4ExpModelInner

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    /// Creates a model of random weight.
    public init(_ configuration: Qwen4ExpConfiguration) {
        let text = configuration.textConfiguration
        self.configuration = configuration
        vocabularySize = text.vocabularySize
        kvHeads = Array(repeating: text.kvHeads, count: text.hiddenLayers)
        model = Qwen4ExpModelInner(text)
        if !text.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        }
        super.init()
    }

    /// The token embedding, which the MTP drafter shares.
    public var mtpTokenEmbedding: Embedding { model.embedTokens }

    /// The LM head, which the MTP drafter shares; `nil` with tied embeddings.
    public var mtpLMHead: Linear? { lmHead }

    /// The logits of the merged streams.
    func logits(ofStreams streams: MLXArray) -> MLXArray {
        logits(ofMerged: model.hyperConnectionMixer.mixed(streams))
    }

    /// The logits of a step of
    /// ``Qwen4ExpModelInner/forward(_:cache:keepsSnapshots:taps:compiledDecode:)``.
    ///
    /// - Parameters:
    ///   - output: What the step gave.
    ///   - lastTokenOnly: True to project only the rows of ``lastTokenProjectionInput(_:)``.
    private func logits(of output: Qwen4ExpStepOutput, lastTokenOnly: Bool = false) -> MLXArray {
        let merged = model.merged(output)
        return logits(ofMerged: lastTokenOnly ? lastTokenProjectionInput(merged) : merged)
    }

    /// The rows of the mix that a call for the last token's logits projects: the last
    /// 64-row-aligned tile of a quantized LM head (`quantizedVocabularyProjectionInput`), so the
    /// last row keeps the bits of the full projection, or every row.
    ///
    /// The trim follows the mixer, not the streams: MLX picks the kernel and the K split of the
    /// mixer's quantized projections by row count, and only the LM head's partitions are held
    /// equal here.
    ///
    /// - Parameter merged: The mix of the streams, `[B, S, hiddenSize]`.
    /// - Returns: The rows to project, `[B, S', hiddenSize]` with `S' <= S`.
    func lastTokenProjectionInput(_ merged: MLXArray) -> MLXArray {
        quantizedVocabularyProjectionInput(merged, projection: lmHead ?? model.embedTokens)
    }

    /// The LM head over the mix of the streams.
    private func logits(ofMerged merged: MLXArray) -> MLXArray {
        guard let lmHead else { return model.embedTokens.asLinear(merged) }
        return lmHead(merged)
    }

    /// The logits of `inputs`.
    ///
    /// - Parameters:
    ///   - inputs: the token ids, `[B, S]`.
    ///   - cache: one cache per layer, as from ``newCache(parameters:)``, or `nil`.
    /// - Returns: the logits, `[B, S, vocabularySize]`.
    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(of: model.forward(inputs, cache: cache))
    }

    /// The logits of `input` and, when `state` asks for the drafter state, the pre-mixer
    /// hyper streams under `mtpLastHiddenStatesKey`. A verify that asks for the snapshot slots
    /// (`mtpVerifyKeepsSnapshotsKey`) keeps the state of each linear layer after each token, so
    /// that `rewindSpeculativePromptCache(_:numTokens:)` rewinds its rejected drafts in place.
    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        forward(input, cache: cache, state: state, lastTokenOnly: false)
    }

    /// The logits of the last token of `input`: the LM head projects only the rows of
    /// ``lastTokenProjectionInput(_:)``, whose last row has the bits of the last row of
    /// ``callAsFunction(_:cache:state:)``. A call that asks for the drafter state projects
    /// every row, as the MTP prefill feed reads every row's streams.
    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        forward(input, cache: cache, state: state, lastTokenOnly: true)
    }

    /// The logits of `input` and, when `state` asks for it, the drafter state.
    ///
    /// - Parameters:
    ///   - input: The tokens, `[B, S]`.
    ///   - cache: The cache of each layer, or `nil`.
    ///   - state: The model state of the call; its MTP keys ask for the drafter state and for
    ///     the snapshot slots of a verify.
    ///   - lastTokenOnly: True to project only the rows the last token's logits need, when the
    ///     call emits no drafter state.
    /// - Returns: The logits, with the drafter state when `state` asks for it.
    private func forward(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?, lastTokenOnly: Bool
    ) -> LMOutput {
        let emitsDrafterState = state?[mtpEmitFlagKey] ?? false
        let taps = emitsDrafterState ? state?[mtpTargetLayerIdsKey] ?? [] : []
        let output = model.forward(
            input.tokens, cache: cache,
            keepsSnapshots: emitsDrafterState && (state?[mtpVerifyKeepsSnapshotsKey] ?? false),
            taps: taps)
        let logits = logits(of: output, lastTokenOnly: lastTokenOnly && !emitsDrafterState)
        guard emitsDrafterState else { return LMOutput(logits: logits) }
        var emitted = state ?? LMOutput.State()
        emitted[mtpLastHiddenStatesKey] =
            taps.isEmpty ? output.streams : concatenated(output.features, axis: -1)
        // The drafters keep a cache of their own and read no target K/V: the target shares none.
        emitted[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: logits, state: emitted)
    }

    /// The prefill step when the caller sets none: the 2048-token step of Qwen 3.5
    /// (`MLXLMCommon.Qwen35PrefillPolicy.defaultStepSize`). Past the indexer budget a step
    /// passes the indexer's boolean mask to the attention; once its block scores pass
    /// `Qwen4ExpIndexer.scoreBufferBudgetBytes` the indexer scores its rows in chunks of
    /// `Qwen4ExpIndexer.scoredRowsPerChunk`, so its score buffer stays that of a step of 512.
    public var defaultPrefillStepSize: Int { Qwen35PrefillPolicy.defaultStepSize }

    /// The largest prefill step, also when the caller sets a step:
    /// `MLXLMCommon.Qwen35PrefillPolicy.maximumStepSize(queryHeads:kvHeads:headDimension:)` of
    /// the attention shape. Qwen3.8-Flash-Next (24 query heads, 2 KV heads of 256) makes whole
    /// head groups, so it has none.
    public var maximumPrefillStepSize: Int? {
        let text = configuration.textConfiguration
        return Qwen35PrefillPolicy.maximumStepSize(
            queryHeads: text.attentionHeads, kvHeads: text.kvHeads, headDimension: text.headDim)
    }

    /// One cache per layer: an `ArraysCache` for a linear layer (four slots with a PLE), and a
    /// `CacheList` of the attention cache and the ``Qwen4ExpIndexerKeyCache`` for a
    /// full-attention layer.
    ///
    /// `maxKVSize` (or the capacity of `kvCache`) gives each attention cache a rotating window,
    /// and KV quantization applies to the attention caches from their first token on.
    /// Neither touches the indexer cache nor the recurrent state of a linear layer.
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.layers.map {
            try $0.makeCache(parameters: parameters, kvCacheStart: kvCacheStart)
        }
    }

    /// Fuses the projections of each decoder layer that read one input; see
    /// ``Qwen4ExpDecoderLayer/prepareFusedProjections()``. The loader calls this after the
    /// checkpoint and any tensor-parallel split, so the fusion holds the rows of this process.
    public func prepare() throws {
        for layer in model.layers {
            try layer.prepareFusedProjections()
        }
    }

    /// The `model_type` of Qwen4-35B-A3B, which renders with ``Qwen4ChatTemplate``.
    static let qwen4MoEModelType = "qwen4_moe"

    /// The prompt path of a `qwen4_moe` checkpoint: the loaded tokenizer, rendering with
    /// ``Qwen4ChatTemplate``, because the template of the checkpoint does not parse in
    /// swift-jinja or is missing. Every other checkpoint keeps its own template.
    ///
    /// - Parameter tokenizer: the tokenizer loaded from the checkpoint.
    /// - Returns: the tokenizer for the prompt path.
    public func promptTokenizer(wrapping tokenizer: any Tokenizer) -> any Tokenizer {
        guard configuration.modelType == Self.qwen4MoEModelType else { return tokenizer }
        return ChatTemplateOverrideTokenizer(
            wrapping: tokenizer, chatTemplate: Qwen4ChatTemplate.source)
    }

    /// The MTP head and the vision tower, which this text model never reads.
    public var excludedCheckpointNamespaces: [String] {
        Qwen4ExpCheckpoint.excludedNamespaces
    }

    /// Strips the wrapper prefixes from the tensors and from the per-layer quantization, then
    /// applies the rules of ``sanitize(weights:)``; the per-head n-gram tables take the
    /// quantization of their shards.
    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        try Qwen4ExpCheckpoint.prepare(checkpoint, for: self)
    }

    /// The reference `sanitize`: prefixes, the MTP and vision drops, the n-gram hash constants,
    /// the n-gram shards, the block inject, the conv layout, the `1 + w` norms and the expert
    /// `gate_up_proj`.
    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try Qwen4ExpCheckpoint.sanitize(weights, for: self)
    }

    /// The hash of each PLE layer, by decoder layer index.
    var ngramHashers: [Int: Qwen4ExpNGramHasher] {
        Dictionary(
            uniqueKeysWithValues: model.layers.enumerated().compactMap { index, layer in
                layer.ple.map { (index, $0.pleEmbedding.hasher) }
            })
    }
}

extension Qwen4ExpModel: Qwen4ExpMTPTarget {
    /// The shape of the pre-mixer streams that a call writes to `mtpLastHiddenStatesKey`.
    public var mtpHyperStreams: Qwen4ExpHyperStreamShape {
        let text = configuration.textConfiguration
        return Qwen4ExpHyperStreamShape(
            hiddenSize: text.hiddenSize, streamCount: text.hyperConnectionCount,
            vocabularySize: text.vocabularySize)
    }
}

extension Qwen4ExpModel: DFlash2Target {
    package var logicalLayerCount: Int { model.layers.count }

    package var hiddenSize: Int { configuration.textConfiguration.hiddenSize }

    package func embed(_ tokens: MLXArray) -> MLXArray { model.embedTokens(tokens) }

    /// The mix of the streams, which the LM head reads: the model has no final norm.
    package func hiddenStates(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        model.merged(model.forward(inputs, cache: cache))
    }

    package func projectLogits(_ hiddenStates: MLXArray) -> MLXArray {
        logits(ofMerged: hiddenStates)
    }
}

extension Qwen4ExpModel: SpeculativeCacheRewindModel {
    /// The drafts of the longest verify whose rejected tokens the model rewinds in place: the
    /// rewind depth of the Qwen 3.5 hybrid targets, which the MTP drafter's block size follows.
    public var maximumNativeTargetCacheRewind: Int { GatedDeltaDecodeKernel.mostRewoundTokens }
}

extension Qwen4ExpModel: LoRAModel {
    /// The decoder layers.
    public var loraLayers: [Module] {
        model.layers
    }
}

extension Qwen4ExpModel {
    /// The XML tool-call format of the Qwen 3.5 chat template, which Qwen3.8 keeps.
    public var toolCallFormat: ToolCallFormat? { .qwen35 }

    /// The Qwen4 reasoning protocol, which replays the reasoning of a past turn into the
    /// history render, thus the prompt cache extends across tool rounds, and ends a prompt with
    /// thinking off with the closed think block of the Qwen4 template.
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.qwen4 }
}
