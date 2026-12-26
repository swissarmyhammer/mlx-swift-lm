//
//  Qwen35.swift
//  mlx-swift-lm
//
//  Created by John Mai on 2026/2/9.
//
//  Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_5.py
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

private enum RopeParametersCodingKey: String, CodingKey {
    case ropeParameters = "rope_parameters"
}

public struct Qwen35TextConfiguration: Codable, Sendable {
    var modelType: String = ""
    public internal(set) var hiddenSize: Int = 4096
    public internal(set) var hiddenLayers: Int = 32
    public internal(set) var intermediateSize: Int = 14336
    public internal(set) var attentionHeads: Int = 32
    public internal(set) var kvHeads: Int = 8
    public internal(set) var linearNumValueHeads: Int = 64
    public internal(set) var linearNumKeyHeads: Int = 16
    public internal(set) var linearKeyHeadDim: Int = 192
    public internal(set) var linearValueHeadDim: Int = 128
    public internal(set) var linearConvKernelDim: Int = 4
    var rmsNormEps: Float = 1e-6
    public internal(set) var vocabularySize: Int = 151_936
    var ropeTheta: Float = 100000.0
    var partialRotaryFactor: Float = 0.25
    var maxPositionEmbeddings: Int = 131072
    var tieWordEmbeddings: Bool = false
    var attentionBias: Bool = false
    public internal(set) var headDim: Int?
    var ropeScaling: [String: StringOrNumber]?
    var fullAttentionInterval: Int = 4
    var layerTypes: [String]?
    /// The attention kind of each layer, `"linear_attention"` or `"full_attention"`.
    public internal(set) var resolvedLayerTypes: [String] = []
    public internal(set) var mtpNumHiddenLayers: Int = 0
    var mtpUseDedicatedEmbeddings: Bool = false

    // MoE fields
    public internal(set) var numExperts: Int = 0
    public internal(set) var numExpertsPerTok: Int = 0
    var decoderSparseStep: Int = 1
    public internal(set) var sharedExpertIntermediateSize: Int = 0
    public internal(set) var moeIntermediateSize: Int = 0
    var normTopkProb: Bool = true

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case maxPositionEmbeddings = "max_position_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case headDim = "head_dim"
        case ropeScaling = "rope_scaling"
        case fullAttentionInterval = "full_attention_interval"
        case layerTypes = "layer_types"
        case mtpNumHiddenLayers = "mtp_num_hidden_layers"
        case mtpUseDedicatedEmbeddings = "mtp_use_dedicated_embeddings"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case decoderSparseStep = "decoder_sparse_step"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case normTopkProb = "norm_topk_prob"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let defaultRopeParameters: [String: StringOrNumber] = [
            "type": .string("default"),
            "mrope_section": .ints([11, 11, 10]),
            "rope_theta": .float(100000.0),
            "partial_rotary_factor": .float(0.25),
        ]

        self.modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? ""
        self.hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 4096
        self.hiddenLayers = try container.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? 32
        self.intermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 14336
        self.attentionHeads = try container.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 32
        self.kvHeads = try container.decodeIfPresent(Int.self, forKey: .kvHeads) ?? 8
        self.linearNumValueHeads =
            try container.decodeIfPresent(Int.self, forKey: .linearNumValueHeads) ?? 64
        self.linearNumKeyHeads =
            try container.decodeIfPresent(Int.self, forKey: .linearNumKeyHeads) ?? 16
        self.linearKeyHeadDim =
            try container.decodeIfPresent(Int.self, forKey: .linearKeyHeadDim) ?? 192
        self.linearValueHeadDim =
            try container.decodeIfPresent(Int.self, forKey: .linearValueHeadDim) ?? 128
        self.linearConvKernelDim =
            try container.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
        self.rmsNormEps = try container.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        self.vocabularySize =
            try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 151_936
        self.maxPositionEmbeddings =
            try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 131072
        self.tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        self.attentionBias =
            try container.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        self.headDim = try container.decodeIfPresent(Int.self, forKey: .headDim)
        self.fullAttentionInterval =
            try container.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        self.layerTypes = try container.decodeIfPresent([String].self, forKey: .layerTypes)
        let layerSchedule = try HybridAttentionSchedule(
            hiddenLayerCount: hiddenLayers,
            fullAttentionInterval: fullAttentionInterval,
            explicitLayerTypes: layerTypes
        )
        self.resolvedLayerTypes = layerSchedule.layerTypes
        self.mtpNumHiddenLayers =
            try container.decodeIfPresent(Int.self, forKey: .mtpNumHiddenLayers) ?? 0
        self.mtpUseDedicatedEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .mtpUseDedicatedEmbeddings) ?? false

        // MoE fields
        self.numExperts = try container.decodeIfPresent(Int.self, forKey: .numExperts) ?? 0
        self.numExpertsPerTok =
            try container.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 0
        self.decoderSparseStep =
            try container.decodeIfPresent(Int.self, forKey: .decoderSparseStep) ?? 1
        self.sharedExpertIntermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize) ?? 0
        self.moeIntermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 0
        self.normTopkProb = try container.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true

        let ropeContainer = try decoder.container(keyedBy: RopeParametersCodingKey.self)
        let ropeParameters = try ropeContainer.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeParameters)

        if var ropeParameters {
            if ropeParameters["type"] == nil, let ropeType = ropeParameters["rope_type"] {
                ropeParameters["type"] = ropeType
            }
            self.ropeTheta = ropeParameters["rope_theta"]?.asFloat() ?? 100000.0
            self.partialRotaryFactor =
                ropeParameters["partial_rotary_factor"]?.asFloat() ?? 0.25
            self.ropeScaling = ropeParameters
        } else {
            self.ropeTheta =
                try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 100000.0
            self.partialRotaryFactor =
                try container.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 0.25
            self.ropeScaling =
                try container.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
                ?? defaultRopeParameters
        }

        if self.headDim == nil {
            self.headDim = self.hiddenSize / self.attentionHeads
        }
    }
}

// MARK: - GatedDeltaNet

final class Qwen35GatedDeltaNet: Module, GatedDeltaDecodeLayer {
    /// The query and the key each take `keyDim` channels of the fused input projection and of
    /// the conv, ahead of the `valueDim` channels of the value.
    static let queryKeyParts = 2

    let hiddenSize: Int
    private(set) var numVHeads: Int
    private(set) var numKHeads: Int
    let headKDim: Int
    let headVDim: Int
    private(set) var keyDim: Int
    private(set) var valueDim: Int
    let convKernelSize: Int
    private(set) var convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear

    /// The four input projections as one matmul for every call, once the
    /// loader prepares them; `MLX_QWEN_FOUR_GDN=0` keeps them separate.
    private let fusedInputProjection = Qwen35GatedDeltaInputProjection.makeGroup()

    /// Whether the four input projections run as one matmul; see
    /// ``FusedQuantizedProjectionGroup/isEnabled``.
    var fusedInputProjectionEnabled: Bool {
        get { fusedInputProjection.isEnabled }
        set { fusedInputProjection.isEnabled = newValue }
    }

    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray

    @ModuleInfo(key: "norm") var norm: Qwen3NextRMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: Qwen35TextConfiguration) {
        self.hiddenSize = args.hiddenSize
        self.numVHeads = args.linearNumValueHeads
        self.numKHeads = args.linearNumKeyHeads
        self.headKDim = args.linearKeyHeadDim
        self.headVDim = args.linearValueHeadDim
        self.keyDim = headKDim * numKHeads
        self.valueDim = headVDim * numVHeads
        self.convKernelSize = args.linearConvKernelDim
        self.convDim = keyDim * Self.queryKeyParts + valueDim

        precondition(
            numVHeads % numKHeads == 0,
            "num_v_heads (\(numVHeads)) must be divisible by num_k_heads (\(numKHeads))"
        )

        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim,
            outputChannels: convDim,
            kernelSize: convKernelSize,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: convDim,
            bias: false
        )

        _inProjQKV.wrappedValue = Linear(
            hiddenSize, keyDim * Self.queryKeyParts + valueDim, bias: false)
        _inProjZ.wrappedValue = Linear(hiddenSize, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        _inProjA.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)

        _dtBias.wrappedValue = MLXArray.ones([numVHeads])
        let a = MLXRandom.uniform(low: 0, high: 16, [numVHeads])
        _aLog.wrappedValue = log(a)

        _norm.wrappedValue = Qwen3NextRMSNormGated(dimensions: headVDim, eps: args.rmsNormEps)
        _outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)

        super.init()
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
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

    /// Whether one matmul computes the four input projections.
    var hasFusedInputProjection: Bool { fusedInputProjection.isPrepared }

    /// Whether the ops fallback of the gated delta rule recomputes each chunk in the backward;
    /// see `recomputeChunks` of `gatedDeltaUpdate` in MLXLMCommon.
    /// A layer of a tensor parallel group turns it off, because the recompute makes a second
    /// GPU stream, and the group's process uses one.
    private(set) var recomputesChunks = true

    /// Takes the head counts of one process of a tensor parallel group, and turns the chunk
    /// recompute of the ops fallback off; see ``recomputesChunks``.
    func adoptShardedHeads(from plan: Qwen35TensorParallelPlan) {
        recomputesChunks = false
        numKHeads = plan.linearKeyHeads
        numVHeads = plan.linearValueHeads
        keyDim = headKDim * numKHeads
        valueDim = headVDim * numVHeads
        convDim = keyDim * Self.queryKeyParts + valueDim
    }

    /// The fused input projection as compile state of `trace`; see
    /// ``FusedQuantizedProjectionGroup/traceState(of:)``.
    func fusedProjectionTraceState(of trace: any CompiledTraceInvalidating) -> [Module] {
        fusedInputProjection.traceState(of: trace)
    }

    /// Fuses the four input projections; see
    /// ``FusedQuantizedProjectionGroup``. The model loader calls this before
    /// it publishes the model; a forward never does.
    ///
    /// - Returns: Whether one matmul computes the four projections.
    @discardableResult
    func prepareFusedInputProjection() throws -> Bool {
        try fusedInputProjection.prepare(inputProjections, in: self)
    }

    /// The four input projections, in the order of the fused rows.
    private var inputProjections: [Linear] {
        Qwen35GatedDeltaInputProjection.ordered(
            qkv: inProjQKV, z: inProjZ, b: inProjB, a: inProjA)
    }

    /// The four input projections of `inputs`, with `z` split into heads.
    ///
    /// - Parameters:
    ///   - inputs: The layer input, shape `(batch, sequence, hiddenSize)`.
    ///   - batch: The batch size of `inputs`.
    ///   - sequence: The tokens of `inputs`.
    /// - Returns: The mixed qkv, `z` of shape `(batch, sequence, heads,
    ///   headVDim)`, `b` and `a`.
    func projectInputs(_ inputs: MLXArray, batch: Int, sequence: Int) -> (
        qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray
    ) {
        Qwen35GatedDeltaInputProjection.project(
            inputs, by: fusedInputProjection, inputProjections, batch: batch,
            sequence: sequence, heads: numVHeads, headWidth: headVDim)
    }

    func callAsFunction(
        _ inputs: MLXArray,
        mask: MLXArray? = nil,
        cache: MambaCache? = nil,
        keepsSnapshots: Bool = false
    ) -> MLXArray {
        let convState =
            cache?[0] ?? zeroStates(batch: inputs.dim(0), dtype: inputs.dtype).conv
        let (out, newConvState, newRecState, snapshots) = forward(
            inputs, convState: convState, recState: cache?[1], mask: mask,
            keepsSnapshots: keepsSnapshots)
        if let cache {
            cache[0] = newConvState
            cache[1] = newRecState
            if let snapshots {
                cache.saveSpeculativeSnapshots(snapshots)
            }
            cache.advance(inputs.dim(1))
        }
        return out
    }

    /// Zero conv/recurrent state — the shapes `callAsFunction` and
    /// `gatedDeltaUpdate` otherwise build implicitly, made explicit for the
    /// traced decode path.
    func zeroStates(batch: Int, dtype: DType) -> (conv: MLXArray, rec: MLXArray) {
        (
            MLXArray.zeros([batch, convKernelSize - 1, convDim], dtype: dtype),
            MLXArray.zeros([batch, numVHeads, headVDim, headKDim], dtype: .float32)
        )
    }

    /// The GDN body with state passed explicitly in and out so it can be
    /// traced.
    ///
    /// A verify pass (`keepsSnapshots` over two tokens or more) keeps the
    /// states after each token: one kernel runs a verify of up to
    /// ``GatedDeltaDecodeKernel/mostTokens`` tokens, and the op path runs any
    /// other verify one token at a time.
    func forward(
        _ x: MLXArray,
        convState: MLXArray,
        recState: MLXArray?,
        mask: MLXArray?,
        keepsSnapshots: Bool = false
    ) -> (
        output: MLXArray,
        convState: MLXArray,
        recurrentState: MLXArray,
        snapshots: GatedDeltaDecodeKernel.Snapshots?
    ) {
        let B = x.dim(0)
        let S = x.dim(1)

        var (qkv, z, b, a) = projectInputs(x, batch: B, sequence: S)
        let keepsSnapshots = keepsSnapshots && S > GatedDeltaDecodeKernel.decodeTokens

        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0)
        } else if let step = decodeKernelStep(
            qkv: qkv, z: z, b: b, a: a, convState: convState, recState: recState)
        {
            return (projectOutput(step.output), step.convState, step.recurrentState, nil)
        } else if keepsSnapshots,
            let step = speculativeKernelStep(
                qkv: qkv, z: z, b: b, a: a, convState: convState, recState: recState),
            let snapshots = step.snapshots
        {
            return (projectOutput(step.output), step.convState, step.recurrentState, snapshots)
        }

        let body = recurrentBody(
            qkv: qkv, z: z, b: b, a: a, convState: convState, recState: recState, mask: mask,
            keepsSnapshots: keepsSnapshots)
        return (projectOutput(body.output), body.convState, body.recurrentState, body.snapshots)
    }

    /// The output projection of the gated delta net, through
    /// ``MultiRowQuantizedMatvec/projection(_:by:)``: inside a speculative
    /// verify each token row keeps the bits of a decode step.
    ///
    /// - Parameter x: The gated output, shape `(batch, tokens, valueDim)`.
    /// - Returns: The layer output, shape `(batch, tokens, hiddenSize)`.
    func projectOutput(_ x: MLXArray) -> MLXArray {
        MultiRowQuantizedMatvec.projection(x, by: outProj)
    }

    /// The op path of the body, for any number of tokens: the conv, the q
    /// and k norms, the gated delta rule and the gated RMSNorm. The output,
    /// shape `(batch, tokens, valueDim)`, is the input of the output
    /// projection.
    func recurrentBody(
        qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray, convState: MLXArray,
        recState: MLXArray?, mask: MLXArray?, keepsSnapshots: Bool = false
    ) -> (
        output: MLXArray,
        convState: MLXArray,
        recurrentState: MLXArray,
        snapshots: GatedDeltaDecodeKernel.Snapshots?
    ) {
        let B = qkv.dim(0)
        let S = qkv.dim(1)

        let fusedDecode =
            S == 1 && mask == nil && (qkv.dtype == .float16 || qkv.dtype == .bfloat16)
        let (convPre, newConvState) =
            fusedDecode
            ? decodeConv(convState: convState, qkv: qkv)
            : generalConv(convState: convState, qkv: qkv)
        let convOut = silu(convPre)

        let convSplit = MLX.split(
            convOut, indices: [keyDim, Self.queryKeyParts * keyDim], axis: -1)
        let q = convSplit[0].reshaped(B, S, numKHeads, headKDim)
        let k = convSplit[1].reshaped(B, S, numKHeads, headKDim)
        let v = convSplit[2].reshaped(B, S, numVHeads, headVDim)

        let (qNormed, kNormed) = GatedDeltaQueryKeyNorm.normalized(
            query: q, key: k, dtype: q.dtype)

        let out: MLXArray
        let newRecState: MLXArray
        let snapshots: GatedDeltaDecodeKernel.Snapshots?
        if keepsSnapshots {
            (out, newRecState, snapshots) = GatedDeltaDecodeKernel.Snapshots.gatedDeltaUpdate(
                q: qNormed, k: kNormed, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias,
                state: recState, mask: mask, useKernel: !training,
                recomputeChunks: recomputesChunks,
                convWindow: concatenated([convState, qkv], axis: 1))
        } else {
            (out, newRecState) = gatedDeltaUpdate(
                q: qNormed,
                k: kNormed,
                v: v,
                a: a,
                b: b,
                aLog: aLog,
                dtBias: dtBias,
                state: recState,
                mask: mask,
                useKernel: !training,
                recomputeChunks: recomputesChunks)
            snapshots = nil
        }

        let gated = norm(out, gate: z)
        return (gated.reshaped(B, S, -1), newConvState, newRecState, snapshots)
    }

    /// The S == 1 depthwise conv as elementwise multiply-adds, so `compile`
    /// folds it into the surrounding segment. f32 accumulation with a single
    /// final round matches `generalConv`'s `Convolution` kernel bit-for-bit
    /// for f16/bf16 (pinned by `Qwen35GDNDecodeBitwiseTests`); the kernel's
    /// own f32 accumulation orders differently, so f32 input stays on
    /// `generalConv`.
    func decodeConv(
        convState: MLXArray, qkv: MLXArray
    ) -> (conv: MLXArray, state: MLXArray) {
        var acc =
            convState[0..., 0, 0...].asType(.float32)
            * conv1d.weight[0..., 0, 0].asType(.float32)
        for tap in 1 ..< convKernelSize {
            let row =
                tap < convKernelSize - 1
                ? convState[0..., tap, 0...] : qkv[0..., 0, 0...]
            acc = acc + row.asType(.float32) * conv1d.weight[0..., tap, 0].asType(.float32)
        }
        return (
            acc.asType(qkv.dtype).reshaped(convState.dim(0), 1, convDim),
            concatenated([convState[0..., 1..., 0...], qkv], axis: 1)
        )
    }

    /// The sliding-window conv via MLX's `Convolution` kernel — the reference
    /// `decodeConv` is pinned against.
    func generalConv(
        convState: MLXArray, qkv: MLXArray
    ) -> (conv: MLXArray, state: MLXArray) {
        let convInput = concatenated([convState, qkv], axis: 1)
        return (
            conv1d(convInput),
            contiguous(convInput[0..., (-(convKernelSize - 1))..., 0...])
        )
    }
}

// MARK: - Attention

final class Qwen35Attention: Module {
    private(set) var attentionHeads: Int
    private(set) var kvHeads: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: RoPELayer

    /// The query, key and value projections as one matmul, once the loader
    /// prepares them.
    private let fusedQKV = FusedQuantizedProjectionGroup(keys: ["q_proj", "k_proj", "v_proj"])

    /// The place of the query projection among the q/k/v outputs.
    private static let queriesPart = 0
    /// The place of the key projection among the q/k/v outputs.
    private static let keysPart = 1
    /// The place of the value projection among the q/k/v outputs.
    private static let valuesPart = 2

    init(_ args: Qwen35TextConfiguration) {
        let headDim = args.headDim ?? (args.hiddenSize / args.attentionHeads)
        self.attentionHeads = args.attentionHeads
        self.kvHeads = args.kvHeads
        self.scale = pow(Float(headDim), -0.5)

        _qProj.wrappedValue = Linear(
            args.hiddenSize, args.attentionHeads * headDim * 2, bias: args.attentionBias)
        _kProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * headDim, bias: args.attentionBias)
        _vProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * headDim, bias: args.attentionBias)
        _oProj.wrappedValue = Linear(
            args.attentionHeads * headDim, args.hiddenSize, bias: args.attentionBias)

        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)

        let ropeDims = Int(Float(headDim) * args.partialRotaryFactor)
        self.rope = initializeRope(
            dims: max(1, ropeDims),
            base: args.ropeTheta,
            traditional: false,
            scalingConfig: args.ropeScaling,
            maxPositionEmbeddings: args.maxPositionEmbeddings
        )

        super.init()
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        try fusedQKV.invalidating(afterUpdating: parameters) {
            try super.update(
                parameters: parameters, verify: verify, path: path, modulePath: modulePath)
        }
    }

    override func updateModule(key: String, _ value: Any) throws {
        try fusedQKV.invalidating(afterReplacing: key) {
            try super.updateModule(key: key, value)
        }
    }

    /// Whether one matmul computes the query, key and value projections.
    var hasFusedProjection: Bool { fusedQKV.isPrepared }

    /// Takes the head counts of one process of a tensor parallel group.
    func adoptShardedHeads(from plan: Qwen35TensorParallelPlan) {
        attentionHeads = plan.attentionHeads
        kvHeads = plan.kvHeads
    }

    /// Fuses the query, key and value projections; see
    /// ``FusedQuantizedProjectionGroup``. The model loader calls this before
    /// it publishes the model; a forward never does.
    ///
    /// - Returns: Whether one matmul computes the three projections.
    @discardableResult
    func prepareFusedProjection() throws -> Bool {
        try fusedQKV.prepare([qProj, kProj, vProj], in: self)
    }

    /// The fused projection as compile state of `trace`; see
    /// ``FusedQuantizedProjectionGroup/traceState(of:)``.
    func fusedProjectionTraceState(of trace: any CompiledTraceInvalidating) -> [Module] {
        fusedQKV.traceState(of: trace)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
        positionOffset: Int? = nil
    ) -> MLXArray {
        let (q, gate, k, values) = projectPreRope(x)

        let offset = positionOffset.map(RoPEOffset.scalar) ?? cache?.ropeOffset
        let queries = applyRotaryPosition(rope, to: q, offset: offset)
        let keys = applyRotaryPosition(rope, to: k, offset: offset)

        let output = attend(queries: queries, keys: keys, values: values, cache: cache, mask: mask)

        return mergeHeadsAndProject(attention: output, gate: gate)
    }

    /// The attention of the rotated queries over the cache, after the cache
    /// takes the new keys and values, through
    /// ``PrefillAttentionKernel/attentionWithCacheUpdate(queries:keys:values:cache:scale:mask:)``:
    /// a plain key cache gives its keys to ``PrefillAttentionKernel``, which
    /// reads a prefill block without the full score tensor, and to
    /// ``DecodeAttentionKernel``, which reads one query over a long cache
    /// faster than the SDPA of MLX. Every other call keeps that SDPA.
    /// An 8-bit quantized cache gives a decode step and a verify to
    /// ``QuantizedKVAttentionKernel``, which reads the packed keys without
    /// the unfused quantized path. A TurboQuant or cache-native cache keeps
    /// its own route.
    ///
    /// - Parameters:
    ///   - queries: The rotated queries, shape `(batch, heads, tokens, headDim)`.
    ///   - keys: The rotated new keys, shape `(batch, kvHeads, tokens, headDim)`.
    ///   - values: The new values, of the shape of `keys`.
    ///   - cache: The cache of this layer, or `nil`.
    ///   - mask: The attention mask of the call.
    /// - Returns: The attention output, of the shape of `queries`.
    func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, cache: KVCache?,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        PrefillAttentionKernel.attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask)
    }

    /// Projections up to (not including) rope: `x` → (queries, gate, keys,
    /// values). Rope stays outside the traced decode path on purpose: its
    /// offset moves every token, and a trace would bake it in as a constant.
    func projectPreRope(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        let B = x.dim(0)
        let L = x.dim(1)

        let projected = fusedQKV(x, [qProj, kProj, vProj])
        let qProjOutput = projected[Self.queriesPart]
        let qSplit = qProjOutput.reshaped(B, L, attentionHeads, -1).split(parts: 2, axis: -1)
        var queries = qSplit[0]
        let gate = qSplit[1].reshaped(B, L, -1)

        var keys = projected[Self.keysPart]
        var values = projected[Self.valuesPart]

        queries = qNorm(queries).transposed(0, 2, 1, 3)
        keys = kNorm(keys.reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        return (queries, gate, keys, values)
    }

    /// Attention tail: head merge → output gate → output projection.
    func mergeHeadsAndProject(attention: MLXArray, gate: MLXArray) -> MLXArray {
        let merged =
            attention
            .transposed(0, 2, 1, 3)
            .reshaped(attention.dim(0), attention.dim(2), -1)
        return MultiRowQuantizedMatvec.projection(
            Qwen3NextElementwise.sigmoidMultiply(merged, gate), by: oProj)
    }
}

// MARK: - SparseMoeBlock

final class Qwen35SparseMoeBlock: Module, UnaryLayer {
    let normTopkProb: Bool
    let numExperts: Int
    let topK: Int

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU

    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen3NextMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    /// The group whose processes each hold a slice of every expert and of the shared expert,
    /// or nil for whole experts.
    private(set) var group: MLXDistributed.Group?

    init(_ args: Qwen35TextConfiguration) {
        self.normTopkProb = args.normTopkProb
        self.numExperts = args.numExperts
        self.topK = args.numExpertsPerTok

        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize,
            hiddenDims: args.moeIntermediateSize,
            numExperts: args.numExperts
        )

        _sharedExpert.wrappedValue = Qwen3NextMLP(
            dimensions: args.hiddenSize,
            hiddenDimensions: args.sharedExpertIntermediateSize
        )
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // Decode (S == 1) runs through a compiled trace: fusion merges the
        // elementwise chains into fewer kernels, bit-identically. Prefill
        // stays unfused — it is GEMM-bound and would pay a trace per shape.
        if x.dim(1) != 1 {
            return forward(x)
        }
        return compiledForward(self, x)
    }

    /// The body stays inside this block, so the trace's default state (the
    /// block's own weights) is complete.
    private let compiledForward = CompiledTrace<Qwen35SparseMoeBlock> { block, arguments in
        [block.forward(arguments[0])]
    }

    /// The uncompiled body; an enclosing layer trace inlines it rather than
    /// nesting this block's own compiled wrapper.
    func forward(_ x: MLXArray) -> MLXArray {
        var gates = gate(x)
        gates = MLX.softmax(gates, axis: -1, precise: true)

        let (inds, scores) = moeRouterTopK(
            gates, k: topK, normalize: normTopkProb)

        let tokenCount = x.size / x.dim(-1)
        let flatX = x.reshaped(tokenCount, x.dim(-1))
        let flatIndices = inds.reshaped(tokenCount, topK)
        let flatScores = scores.reshaped(tokenCount, topK)
        let combined = switchMLP.callAndWeightedReduce(
            flatX, flatIndices, weights: flatScores, fuseSortedReduction: true
        ).reshaped(x.shape)

        var sharedY = sharedExpert(x)
        sharedY = sigmoid(sharedExpertGate(x)) * sharedY

        let sum = combined + sharedY
        return group.map { MLXDistributed.allSum(sum, group: $0) } ?? sum
    }

    /// Sums the partial outputs of the experts across `group`, whose processes each hold a slice
    /// of every expert and of the shared expert.
    ///
    /// The down projection of the shared expert is an input shard that does not sum on its own.
    /// The shared expert gate scales each token by one factor, so the sum of the gated partial
    /// outputs is the gated sum, and one all-sum covers the routed and the shared experts.
    func adoptShardedExperts(group: MLXDistributed.Group) {
        self.group = group
    }
}

// MARK: - Decoder Layer

final class Qwen35DecoderLayer: Module, FusedProjectionDecodeLayer {
    let isLinear: Bool

    @ModuleInfo(key: "self_attn") var selfAttn: Qwen35Attention?
    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen35GatedDeltaNet?

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    @ModuleInfo(key: "mlp") var mlp: Module & UnaryLayer

    init(_ args: Qwen35TextConfiguration, layerIdx: Int, forceFullAttention: Bool = false) {
        self.isLinear =
            forceFullAttention
            ? false : args.resolvedLayerTypes[layerIdx] == HybridAttentionSchedule.linearAttention

        if isLinear {
            _linearAttn.wrappedValue = Qwen35GatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen35Attention(args)
        }

        if args.numExperts > 0 {
            _mlp.wrappedValue = Qwen35SparseMoeBlock(args)
        } else {
            _mlp.wrappedValue = Qwen3NextMLP(
                dimensions: args.hiddenSize,
                hiddenDimensions: args.intermediateSize
            )
        }

        _inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize,
            eps: args.rmsNormEps
        )
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize,
            eps: args.rmsNormEps
        )

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?,
        positionOffset: Int? = nil,
        keepsSnapshots: Bool = false
    ) -> MLXArray {
        // Single-token unmasked decode runs the layer as one traced function
        // (two for full attention, split at the KV write). Everything else
        // takes the general body below.
        if x.dim(1) == 1, ssmMask == nil {
            if isLinear, let mambaCache = cache as? MambaCache {
                return decodeLinearLayer(x, cache: mambaCache)
            }
            if !isLinear, let cache, usesPlainAttentionCacheRoute(cache) {
                return decodeAttentionLayer(x, mask: attentionMask, cache: cache)
            }
        }

        let r: MLXArray
        if isLinear {
            r = gatedDeltaNet(
                inputLayerNorm(x), mask: ssmMask, cache: cache as? MambaCache,
                keepsSnapshots: keepsSnapshots)
        } else {
            r = fullAttention(
                inputLayerNorm(x), mask: attentionMask, cache: cache,
                positionOffset: positionOffset)
        }

        let h = x + r
        return h + mlp(postAttentionLayerNorm(h))
    }

    // MARK: - Compiled decode blocks

    // Every body stays inside this layer, so each trace's state is the layer
    // and its fused projections (`layerTrace:`).
    private let compiledLinearLayer: CompiledTrace<Qwen35DecoderLayer> = CompiledTrace(
        layerTrace: \.compiledLinearLayer,
        body: { layer, arguments in
            let step = layer.linearLayerBody(
                x: arguments[LinearTraceSlot.hidden],
                convState: arguments[LinearTraceSlot.convState],
                recState: arguments[LinearTraceSlot.recurrentState])
            return [step.output, step.convState, step.recurrentState]
        })

    private let compiledAttentionPre: CompiledTrace<Qwen35DecoderLayer> = CompiledTrace(
        layerTrace: \.compiledAttentionPre,
        body: { layer, arguments in
            let (queries, gate, keys, values) = layer.attentionPreBody(
                x: arguments[AttentionPreTraceSlot.hidden])
            return [queries, gate, keys, values]
        })

    private let compiledAttentionPost: CompiledTrace<Qwen35DecoderLayer> = CompiledTrace(
        layerTrace: \.compiledAttentionPost,
        body: { layer, arguments in
            [
                layer.attentionPostBody(
                    x: arguments[AttentionPostTraceSlot.hidden],
                    attention: arguments[AttentionPostTraceSlot.attention],
                    gate: arguments[AttentionPostTraceSlot.gate])
            ]
        })

    /// Fuses the projections of this layer that read one input: the four
    /// input projections of the gated delta net, the query, key and value
    /// projections of the attention, and the gate and up projections of a
    /// dense MLP. The model loader calls this before it publishes the model.
    func prepareFusedProjections() throws {
        _ = try linearAttn?.prepareFusedInputProjection()
        _ = try selfAttn?.prepareFusedProjection()
        _ = try (mlp as? Qwen3NextMLP)?.prepareFusedProjection()
    }

    /// The fused projections of this layer as compile state of `trace`. The
    /// attention and the MLP drop `trace` when their fusion turns off.
    ///
    /// - Parameter trace: The trace that runs this layer.
    /// - Returns: The fused projections the layer holds.
    func fusedProjectionTraceState(of trace: any CompiledTraceInvalidating) -> [Module] {
        (linearAttn?.fusedProjectionTraceState(of: trace) ?? [])
            + (selfAttn?.fusedProjectionTraceState(of: trace) ?? [])
            + ((mlp as? Qwen3NextMLP)?.fusedProjectionTraceState(of: trace) ?? [])
    }

    /// GDN decode layer as one traced function. A compiled function must be
    /// pure, so conv/recurrent state crosses the boundary explicitly.
    private func decodeLinearLayer(_ x: MLXArray, cache: MambaCache) -> MLXArray {
        let zero = gatedDeltaNet.zeroStates(batch: x.dim(0), dtype: x.dtype)
        let convState = cache[0] ?? zero.conv
        let recState = cache[1] ?? zero.rec

        let out = compiledLinearLayer(self, [x, convState, recState])
        cache[0] = out[LinearTraceSlot.convState]
        cache[1] = out[LinearTraceSlot.recurrentState]
        cache.advance(1)
        return out[LinearTraceSlot.hidden]
    }

    /// Full-attention decode layer: two traced functions around the KV write,
    /// which cannot live inside a trace because the cache grows every token.
    private func decodeAttentionLayer(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache
    ) -> MLXArray {
        let projected = compiledAttentionPre(self, [x])
        let attention = attentionCacheStep(
            queries: projected[AttentionPreTraceSlot.queries],
            keys: projected[AttentionPreTraceSlot.keys],
            values: projected[AttentionPreTraceSlot.values],
            cache: cache, mask: mask)
        let gate = projected[AttentionPreTraceSlot.gate]
        return compiledAttentionPost(self, [x, attention, gate])[AttentionPostTraceSlot.hidden]
    }

    /// The part of a full-attention decode step that cannot be traced: rope
    /// (its offset moves every token), the KV write, and the SDPA over the
    /// grown cache.
    func attentionCacheStep(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        cache: KVCache, mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let attn = fullAttention
        let offset = cache.ropeOffset
        return attn.attend(
            queries: applyRotaryPosition(attn.rope, to: queries, offset: offset),
            keys: applyRotaryPosition(attn.rope, to: keys, offset: offset),
            values: values,
            cache: cache,
            mask: mask
        )
    }

    // MARK: - Layer blocks

    /// The gated delta net with its states passed in and out; the shared
    /// ``HybridDecodeLayer/linearLayerBody(x:convState:recState:keepsSnapshots:)``
    /// wraps it in the layer's norms and residuals.
    func gatedDeltaMixer(
        _ x: MLXArray, convState: MLXArray, recState: MLXArray, keepsSnapshots: Bool
    ) -> GatedDeltaLayerStep {
        let step = gatedDeltaNet.forward(
            x, convState: convState, recState: recState, mask: nil,
            keepsSnapshots: keepsSnapshots)
        return GatedDeltaLayerStep(
            output: step.output, convState: step.convState, recurrentState: step.recurrentState,
            snapshots: step.snapshots)
    }

    func projectAttention(_ x: MLXArray) -> (
        queries: MLXArray, gate: MLXArray, keys: MLXArray, values: MLXArray
    ) {
        fullAttention.projectPreRope(x)
    }

    func mergeAttention(_ attention: MLXArray, gate: MLXArray) -> MLXArray {
        fullAttention.mergeHeadsAndProject(attention: attention, gate: gate)
    }

    /// The MLP, or the MoE block in its form without its own compiled trace,
    /// so it can live inside a decode trace.
    func feedForward(_ x: MLXArray) -> MLXArray {
        if let moe = mlp as? Qwen35SparseMoeBlock {
            return moe.forward(x)
        }
        return mlp(x)
    }
}

// MARK: - Text Model

public class Qwen35TextModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    let layers: [Qwen35DecoderLayer]
    let norm: RMSNorm

    let ssmIdx: Int?
    let faIdx: Int?

    init(_ args: Qwen35TextConfiguration) {
        precondition(args.vocabularySize > 0)

        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize,
            dimensions: args.hiddenSize
        )

        let layers = (0 ..< args.hiddenLayers).map { layerIdx in
            Qwen35DecoderLayer(args, layerIdx: layerIdx)
        }
        self.layers = layers

        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)

        self.decodeSchedule = CompiledDecodeSchedule(layers: layers)
        self.ssmIdx = decodeSchedule.firstLinearLayer
        self.faIdx = decodeSchedule.firstAttentionLayer

        let segments = decodeSchedule.segments
        self.compiledSegments = CompiledDecodeSegmentCache(
            count: segments.count,
            state: Self.segmentTraceState(of: { $0.compiledSegments }),
            body: { model, index, arguments in
                model.segmentBody(at: index, arguments, verify: nil)
            })
        self.compiledVerifySegments = KeyedCompiledDecodeSegmentCaches(
            count: segments.count,
            state: Self.segmentTraceState(of: { $0.compiledVerifySegments }),
            body: { model, shape, index, arguments in
                model.segmentBody(at: index, arguments, verify: shape)
            })

        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache?]? = nil) -> MLXArray {
        forward(inputs, cache: cache, applyFinalNorm: true)
    }

    /// Backbone hidden states with optional final normalization.
    ///
    /// MTP state emission needs access to both the residual and the final
    /// normalized representation. The paired Qwen MTP head consumes the same
    /// post-final-norm hidden representation used by the target LM head.
    ///
    /// A decode step with the final norm, and a speculative verify of
    /// ``CompiledVerifyShape/tokenRange`` tokens that keeps its snapshots, run
    /// through the compiled schedule; every other call takes the general path.
    ///
    /// - Parameters:
    ///   - inputs: The token ids, shape `(batch, tokens)`.
    ///   - cache: The cache of each layer, or nil.
    ///   - applyFinalNorm: True to apply the final norm to the hidden states.
    ///   - keepsSnapshots: For a verify, true to have the GDN layers keep the
    ///     states after each token for a rollback.
    ///   - useCompiledDecode: False to take the general path for every call,
    ///     as a test of the compiled schedule compares the two.
    /// - Returns: The hidden states, shape `(batch, tokens, hiddenSize)`.
    func forward(
        _ inputs: MLXArray,
        cache: [KVCache?]? = nil,
        applyFinalNorm: Bool,
        keepsSnapshots: Bool = false,
        useCompiledDecode: Bool = true
    ) -> MLXArray {
        if useCompiledDecode, let caches = cache,
            let hiddenStates = compiledStep(
                inputs, caches, applyFinalNorm: applyFinalNorm, keepsSnapshots: keepsSnapshots)
        {
            return hiddenStates
        }

        var hiddenStates = embedTokens(inputs)

        var cacheArray = cache
        if cacheArray == nil {
            cacheArray = Array(repeating: nil as KVCache?, count: layers.count)
        }

        let faMask =
            faIdx.map {
                createAttentionMask(h: hiddenStates, cache: cacheArray?[$0])
            } ?? .none
        let ssmMask = ssmIdx.flatMap {
            createSSMMask(h: hiddenStates, cache: cacheArray?[$0] as? MambaCache)
        }

        for (i, layer) in layers.enumerated() {
            let mask = layer.isLinear ? ssmMask : nil
            let attnMask =
                layer.isLinear
                ? MLXFast.ScaledDotProductAttentionMaskMode.none : faMask
            hiddenStates = layer(
                hiddenStates, attentionMask: attnMask, ssmMask: mask, cache: cacheArray?[i],
                keepsSnapshots: keepsSnapshots)
        }

        return applyFinalNorm ? norm(hiddenStates) : hiddenStates
    }

    // MARK: - Whole-step decode schedule

    /// The traced pieces of a decode step and the runner over them: each
    /// segment is the tail of the previous full-attention layer, a run of GDN
    /// layers, then the head of the next one (whose SDPA runs between this
    /// segment and the next).
    private let decodeSchedule: CompiledDecodeSchedule
    private let compiledSegments: CompiledDecodeSegmentCache<Qwen35TextModelInner>

    /// The same segments for a speculative verify, one schedule for each
    /// ``CompiledVerifyShape``: the segments run every token of the verify,
    /// and each GDN layer also gives back the states it keeps for a rollback.
    private let compiledVerifySegments:
        KeyedCompiledDecodeSegmentCaches<Qwen35TextModelInner, CompiledVerifyShape>

    var compiledDecodeSegmentCount: Int { compiledSegments.compiledCount }

    /// The compiled segment traces of every verify shape a step has run.
    var compiledVerifySegmentCount: Int { compiledVerifySegments.compiledCount }

    /// Runs segment `index` through the shared
    /// ``CompiledDecodeSegment/body(_:arguments:layers:finalNorm:verify:)``.
    /// Segment 0 takes the token ids as its first argument and embeds them
    /// inside the trace.
    ///
    /// A decode step ends with the final norm. A verify leaves it to
    /// ``forward(_:cache:applyFinalNorm:keepsSnapshots:useCompiledDecode:)``,
    /// whose MTP caller emits the rows before the norm.
    private func segmentBody(
        at index: Int, _ arguments: [MLXArray], verify: CompiledVerifyShape?
    ) -> [MLXArray] {
        decodeSchedule.segments[index].body(
            index == 0 ? embedTokens(arguments[0]) : arguments[0], arguments: arguments,
            layers: layers, finalNorm: norm, verify: verify)
    }

    /// The compile state provider of the segment traces `traces` gives:
    /// ``segmentTraceState(at:of:)`` for each segment, with those traces.
    ///
    /// - Parameter traces: The traces of a model that read the state.
    /// - Returns: The state provider of those traces.
    private static func segmentTraceState(
        of traces: @escaping @Sendable (Qwen35TextModelInner) -> any CompiledTraceInvalidating
    ) -> CompiledDecodeSegmentCache<Qwen35TextModelInner>.StateProvider {
        { model, index in model.segmentTraceState(at: index, of: traces(model)) }
    }

    /// The compile state of segment `index`: everything `segmentBody` reads,
    /// the layers it runs (with the fused projections of each layer), the
    /// embedding it starts from and the final norm it ends with.
    ///
    /// - Parameters:
    ///   - index: The segment.
    ///   - trace: The traces that read this state.
    /// - Returns: The modules whose weights the segment reads.
    private func segmentTraceState(
        at index: Int, of trace: any CompiledTraceInvalidating
    ) -> [Module] {
        let segments = decodeSchedule.segments
        var modules = traceState(forLayers: segments[index].layerIndices, of: trace)
        if index == segments.indices.first {
            modules.append(embedTokens)
        }
        if index == segments.indices.last {
            modules.append(norm)
        }
        return modules
    }

    /// The compile state of `trace`, which runs `indices`: each layer and its
    /// fused projections.
    func traceState(
        forLayers indices: [Int], of trace: any CompiledTraceInvalidating
    ) -> [Module] {
        indices.flatMap { layers[$0].layerTraceState(of: trace) }
    }

    /// One step through a compiled schedule, or nil when the step takes the
    /// general path: a decode step with the final norm, or a speculative
    /// verify of ``CompiledVerifyShape/tokenRange`` tokens that keeps its
    /// snapshots.
    private func compiledStep(
        _ inputs: MLXArray, _ cache: [KVCache?], applyFinalNorm: Bool, keepsSnapshots: Bool
    ) -> MLXArray? {
        if inputs.dim(1) == 1 {
            return applyFinalNorm ? decodeStep(inputs, cache) : nil
        }
        guard keepsSnapshots,
            let shape = CompiledVerifyShape(tokens: inputs.dim(1)),
            let hiddenStates = verifyStep(inputs, cache, shape: shape)
        else { return nil }
        return applyFinalNorm ? norm(hiddenStates) : hiddenStates
    }

    /// One decode step through the compiled segments, or nil when this is not
    /// the plain single-token case the schedule assumes — the caller then
    /// takes the general path. Segments split at each KV write: the cache
    /// update's in-place slice_update cannot live inside a trace, and
    /// everything else on a decode step is static-shaped, so the segments
    /// compile concretely.
    private func decodeStep(_ inputs: MLXArray, _ cache: [KVCache?]) -> MLXArray? {
        decodeSchedule.decode(
            inputs, cache: cache, segments: compiledSegments, of: self,
            attention: { attend($0, mask: .none) })
    }

    /// One speculative verify through the compiled segments of its shape, or
    /// nil when the caches do not suit the schedule. The hidden rows come
    /// back before the final norm.
    ///
    /// Each attention layer runs its queries over the cache through
    /// ``Qwen35Attention/attend(queries:keys:values:cache:mask:)``, the route
    /// of the general path: ``PrefillAttentionKernel`` and
    /// ``DecodeAttentionKernel`` where they read the call, else the SDPA of MLX.
    private func verifyStep(
        _ inputs: MLXArray, _ cache: [KVCache?], shape: CompiledVerifyShape
    ) -> MLXArray? {
        guard let caches = decodeSchedule.caches(cache, over: inputs) else { return nil }
        let mask = decodeSchedule.attentionMask(inputs, cache)
        return decodeSchedule.run(
            inputs, caches: caches, verify: shape,
            segment: { index, arguments in
                compiledVerifySegments(self, key: shape, at: index, arguments)
            },
            attention: { attend($0, mask: mask) })
    }

    /// The attention of a full-attention layer between two segments, through
    /// ``Qwen35DecoderLayer/attentionCacheStep(queries:keys:values:cache:mask:)``.
    private func attend(
        _ step: CompiledDecodeSchedule.AttentionStep,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        layers[step.layer].attentionCacheStep(
            queries: step.queries, keys: step.keys, values: step.values, cache: step.cache,
            mask: mask)
    }
}

public class Qwen35TextModel: Module, LLMModel, KVCacheDimensionProvider,
    InputOnlyEmbeddingsProviding
{
    public var inputOnlyEmbeddings: [Embedding] { lmHead == nil ? [] : [model.embedTokens] }

    public let vocabularySize: Int
    /// The key and value heads of each layer: after ``shardLayers(group:hooks:)``, the share of
    /// this process.
    public private(set) var kvHeads: [Int]
    public var kvCacheStart: KVCacheStart {
        .compressed(
            headDim: configuration.headDim ?? configuration.hiddenSize
                / configuration.attentionHeads)
    }

    public let model: Qwen35TextModelInner
    /// The text model's geometry.
    public let configuration: Qwen35TextConfiguration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: Qwen35TextConfiguration) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
        self.model = Qwen35TextModelInner(args)

        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        projectVocabulary(model(inputs, cache: cache))
    }

    /// The vocabulary projection: the LM head, through
    /// ``MultiRowQuantizedMatvec/projection(_:by:)``, or the tied embedding.
    ///
    /// - Parameter hidden: The normed hidden states.
    /// - Returns: The logits.
    private func projectVocabulary(_ hidden: MLXArray) -> MLXArray {
        guard let lmHead else { return model.embedTokens.asLinear(hidden) }
        return MultiRowQuantizedMatvec.projection(hidden, by: lmHead)
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        forward(input, cache: cache, state: state, lastTokenOnly: false)
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        forward(input, cache: cache, state: state, lastTokenOnly: true)
    }

    /// The prefill step when the caller sets none:
    /// `MLXLMCommon.Qwen35PrefillPolicy.defaultStepSize`.
    public var defaultPrefillStepSize: Int { Qwen35PrefillPolicy.defaultStepSize }

    /// The largest prefill step, also when the caller sets a step:
    /// `MLXLMCommon.Qwen35PrefillPolicy.maximumStepSize(queryHeads:kvHeads:headDimension:)`.
    public var maximumPrefillStepSize: Int? {
        Qwen35PrefillPolicy.maximumStepSize(
            queryHeads: configuration.attentionHeads, kvHeads: configuration.kvHeads,
            headDimension: configuration.headDim
                ?? configuration.hiddenSize / configuration.attentionHeads)
    }

    /// Prefills the prompt in steps of at most ``defaultPrefillStepSize``
    /// tokens unless `prefill` sets its own, never above
    /// ``maximumPrefillStepSize``, and leaves the rest for the iterator.
    ///
    /// - Parameters:
    ///   - input: The prompt.
    ///   - cache: The cache of each layer, which the prefill fills.
    ///   - state: The model state of the first chunk; its MTP keys ask for the
    ///     drafter state of each chunk.
    ///   - prefill: The step size, the chunking and the progress observer.
    /// - Returns: The tokens the iterator still has to read.
    /// - Throws: `CancellationError` when the task is cancelled between two
    ///   chunks.
    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        try prepareInChunks(
            input, cache: cache, state: state, prefill: prefill,
            defaultStepSize: defaultPrefillStepSize, maximumStepSize: maximumPrefillStepSize)
    }

    /// The logits of the tokens and, when `state` asks for it, the drafter
    /// state of an MTP round.
    ///
    /// - Parameters:
    ///   - input: The tokens, shape `(batch, tokens)`.
    ///   - cache: The cache of each layer, or nil.
    ///   - state: The model state of the call; its MTP keys ask for the
    ///     drafter state and for the snapshot slots of a verify.
    ///   - lastTokenOnly: True to project the last token only, when the call
    ///     emits no drafter state.
    ///   - useCompiledDecode: False to take the general path, as a test of the
    ///     compiled schedule compares the two.
    /// - Returns: The logits, with the drafter state when `state` asks for it.
    func forward(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?, lastTokenOnly: Bool,
        useCompiledDecode: Bool = true
    ) -> LMOutput {
        let emitDrafterState = state?[mtpEmitFlagKey] ?? false
        let isVerify = emitDrafterState && (state?[mtpVerifyKeepsSnapshotsKey] ?? false)
        let (logits, hiddenStates) = MultiRowQuantizedMatvec.run(asSpeculativeVerify: isVerify) {
            logitsAndHiddenStates(
                input, cache: cache, emitDrafterState: emitDrafterState,
                keepsSnapshots: isVerify, lastTokenOnly: lastTokenOnly,
                useCompiledDecode: useCompiledDecode)
        }

        guard emitDrafterState else {
            return LMOutput(logits: logits)
        }

        var outState = state ?? LMOutput.State()
        outState[mtpLastHiddenStatesKey] = hiddenStates
        outState[mtpSharedKVStatesKey] = qwen35SharedKVState(
            cache: cache, fullAttentionIndex: model.faIdx)
        outState[mtpSharedKVOffsetsKey] = qwen35SharedKVOffsets(
            cache: cache, fullAttentionIndex: model.faIdx)
        outState[mtpSharedKVSourceIndicesKey] =
            model.faIdx.map {
                ["full_attention": $0]
            } ?? [:]
        return LMOutput(logits: logits, state: outState)
    }

    /// The logits of the tokens and the normed hidden states they project.
    ///
    /// - Parameters:
    ///   - input: The tokens, shape `(batch, tokens)`.
    ///   - cache: The cache of each layer, or nil.
    ///   - emitDrafterState: True when the call emits the drafter state, so
    ///     the final norm runs after the backbone and every token projects.
    ///   - keepsSnapshots: True for a speculative verify, whose GDN layers
    ///     keep the states after each token for a rollback.
    ///   - lastTokenOnly: True to project the last token only, when the call
    ///     emits no drafter state.
    ///   - useCompiledDecode: False to take the general path.
    /// - Returns: The logits and the normed hidden states.
    private func logitsAndHiddenStates(
        _ input: LMInput.Text, cache: [KVCache]?, emitDrafterState: Bool, keepsSnapshots: Bool,
        lastTokenOnly: Bool, useCompiledDecode: Bool
    ) -> (logits: MLXArray, hiddenStates: MLXArray) {
        let hiddenStates: MLXArray
        if emitDrafterState {
            let hidden = model.forward(
                input.tokens, cache: cache, applyFinalNorm: false,
                keepsSnapshots: keepsSnapshots, useCompiledDecode: useCompiledDecode)
            hiddenStates = model.norm(hidden)
        } else {
            hiddenStates = model.forward(
                input.tokens, cache: cache, applyFinalNorm: true,
                useCompiledDecode: useCompiledDecode)
        }

        let projection: Module = lmHead ?? model.embedTokens
        let projectionInput =
            lastTokenOnly && !emitDrafterState
            ? quantizedVocabularyProjectionInput(hiddenStates, projection: projection)
            : hiddenStates
        return (projectVocabulary(projectionInput), hiddenStates)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.layers.map { layer in
            if layer.isLinear {
                return MambaCache()
            }
            // Full-attention layers honor maxKVSize; GDN / linear layers keep
            // a fixed recurrent state that cannot be token-windowed.
            return try makeAttentionKVCache(parameters: parameters, start: kvCacheStart)
        }
    }

    public func prepare() throws {
        for layer in model.layers {
            try layer.prepareFusedProjections()
        }
    }

    public var excludedCheckpointNamespaces: [String] {
        Qwen35CheckpointPolicy.excludedTargetNamespaces
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try Qwen35CheckpointPolicy.prepareTarget(
            checkpoint, layout: .text, tiedWordEmbeddings: configuration.tieWordEmbeddings)
        checkpoint.weights = try sanitize(
            weights: checkpoint.weights, metadata: checkpoint.metadata)
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let hasUnsanitizedConv1d = weights.contains { key, value in
            key.contains("conv1d.weight") && value.dim(-1) != 1
        }
        // MTP tensors are not proof of a raw checkpoint: a converted checkpoint can
        // keep them (the framework uses them for speculative decoding), and shifting
        // its already-shifted norms a second time produces garbage tokens. The conv1d
        // layout is the reliable signal on its own.
        let shouldShiftNormWeights = hasUnsanitizedConv1d

        var weights = Qwen35CheckpointPolicy.targetWeights(weights)

        weights = filterLMHeadWeights(
            from: weights, tiedWordEmbeddings: configuration.tieWordEmbeddings)

        let normKeys = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        ]

        for k in Array(weights.keys) {
            guard let v = weights[k] else { continue }
            if k.contains("conv1d.weight") && v.dim(-1) != 1 {
                weights[k] = v.movedAxis(source: 2, destination: 1)
                continue
            }
            if shouldShiftNormWeights
                && normKeys.contains(where: { k.hasSuffix($0) })
                && v.ndim == 1
            {
                weights[k] = v + MLXArray(1, dtype: v.dtype)
            }
        }

        return weights
    }
}

private func qwen35SharedKVState(
    cache: [KVCache]?,
    fullAttentionIndex: Int?
) -> [String: (MLXArray, MLXArray)] {
    guard let cache, let fullAttentionIndex, fullAttentionIndex < cache.count else {
        return [:]
    }
    let state = cache[fullAttentionIndex].state
    guard state.count == 2 else {
        return [:]
    }
    return ["full_attention": (state[0], state[1])]
}

private func qwen35SharedKVOffsets(
    cache: [KVCache]?,
    fullAttentionIndex: Int?
) -> [String: Int]? {
    guard let cache, let fullAttentionIndex, fullAttentionIndex < cache.count else {
        return nil
    }
    return ["full_attention": cache[fullAttentionIndex].offset]
}

extension Qwen35TextModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

extension Qwen35TextModel: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        Qwen35CheckpointPolicy.components
    }
}

extension Qwen35TextModel: SpeculativeCacheRewindModel {
    /// The drafts of the longest verify whose snapshot slots a GDN layer keeps.
    public var maximumNativeTargetCacheRewind: Int { GatedDeltaDecodeKernel.mostRewoundTokens }
}

extension Qwen35TextModel: TensorParallelShardable {
    /// Splits the attention, gated delta and MLP layers by head across `group`. The embedding
    /// and the LM head stay whole. The projections fuse again over the shards, and every
    /// compiled trace drops.
    ///
    /// - Parameters:
    ///   - group: The group to split across.
    ///   - hooks: The calls around the split of each decoder layer.
    public func shardLayers(group: MLXDistributed.Group, hooks: TensorParallelLayerHooks) throws {
        let plan = try Qwen35TensorParallelPlan(
            configuration: configuration, groupSize: try group.size)
        guard plan.groupSize > 1 else { return }
        try TensorParallel.shardLayers(
            model.layers, hooks: hooks, makeShards: { try $0.makeShards(plan, group: group) },
            shard: { try $0.shard(plan, with: $1, group: group) })
        kvHeads = kvHeads.map { _ in plan.kvHeads }
        try prepare()
        invalidateCompiledTraces()
    }
}

// MARK: - Top-level Model

public class Qwen35Model: Module, LLMModel, KVCacheDimensionProvider, InputOnlyEmbeddingsProviding {
    public var inputOnlyEmbeddings: [Embedding] { languageModel.inputOnlyEmbeddings }

    public let vocabularySize: Int
    /// The key and value heads of each layer: after ``shardLayers(group:hooks:)``, the share of
    /// this process.
    public private(set) var kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { languageModel.kvCacheStart }

    @ModuleInfo(key: "language_model") var languageModel: Qwen35TextModel

    /// The text backbone's geometry.
    public var configuration: Qwen35TextConfiguration { languageModel.configuration }

    public init(_ args: Qwen35Configuration) {
        let textModel = Qwen35TextModel(args.textConfig)
        self.vocabularySize = textModel.vocabularySize
        self.kvHeads = textModel.kvHeads
        _languageModel.wrappedValue = textModel
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        languageModel(input, cache: cache, state: state)
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        languageModel.nextTokenLogits(input, cache: cache, state: state)
    }

    /// The prefill step of the text model when the caller sets none.
    public var defaultPrefillStepSize: Int { languageModel.defaultPrefillStepSize }

    /// The largest prefill step of the text model.
    public var maximumPrefillStepSize: Int? { languageModel.maximumPrefillStepSize }

    /// Prefills the prompt through the prepare of the text model, thus in its
    /// prefill step unless `prefill` sets its own.
    ///
    /// - Parameters:
    ///   - input: The prompt.
    ///   - cache: The cache of each layer, which the prefill fills.
    ///   - state: The model state of the first chunk.
    ///   - prefill: The step size, the chunking and the progress observer.
    /// - Returns: The tokens the iterator still has to read.
    /// - Throws: `CancellationError` when the task is cancelled between two
    ///   chunks.
    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        try languageModel.prepare(input, cache: cache, state: state, prefill: prefill)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

    public func prepare() throws {
        try languageModel.prepare()
    }

    public var excludedCheckpointNamespaces: [String] {
        Qwen35CheckpointPolicy.excludedTargetNamespaces
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try Qwen35CheckpointPolicy.prepareTarget(
            checkpoint, layout: .wrappedText,
            tiedWordEmbeddings: languageModel.configuration.tieWordEmbeddings)
        checkpoint.weights = try sanitize(
            weights: checkpoint.weights, metadata: checkpoint.metadata)
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        let checkpoint = try Qwen35CheckpointPolicy.prepareTarget(
            .init(weights: weights), layout: .wrappedText,
            tiedWordEmbeddings: languageModel.configuration.tieWordEmbeddings)
        return languageModel.sanitize(weights: checkpoint.weights)
    }
}

extension Qwen35Model: LoRAModel {
    public var loraLayers: [Module] {
        languageModel.model.layers
    }
}

extension Qwen35Model: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        Qwen35CheckpointPolicy.components
    }
}

extension Qwen35Model: SpeculativeCacheRewindModel {
    /// The drafts of the longest verify whose snapshot slots a GDN layer keeps.
    public var maximumNativeTargetCacheRewind: Int { GatedDeltaDecodeKernel.mostRewoundTokens }
}

extension Qwen35Model: TensorParallelShardable {
    /// Splits the text model across `group`; see ``Qwen35TextModel/shardLayers(group:hooks:)``.
    ///
    /// - Parameters:
    ///   - group: The group to split across.
    ///   - hooks: The calls around the split of each decoder layer.
    public func shardLayers(group: MLXDistributed.Group, hooks: TensorParallelLayerHooks) throws {
        try languageModel.shardLayers(group: group, hooks: hooks)
        kvHeads = languageModel.kvHeads
    }
}

// MARK: - Chat conventions

// `Qwen35MoEModel` subclasses `Qwen35Model` and inherits both declarations.
extension Qwen35Model {
    /// The XML tool-call format of the Qwen 3.5 chat template.
    public var toolCallFormat: ToolCallFormat? { .qwen35 }

    /// The Qwen 3.5 reasoning protocol, which replays the reasoning of a past
    /// turn into the history render, thus the prompt cache extends across
    /// tool rounds.
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.qwen35 }
}

extension Qwen35TextModel {
    /// The XML tool-call format of the Qwen 3.5 chat template.
    public var toolCallFormat: ToolCallFormat? { .qwen35 }

    /// The Qwen 3.5 reasoning protocol, which replays the reasoning of a past
    /// turn into the history render, thus the prompt cache extends across
    /// tool rounds.
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.qwen35 }
}

extension Qwen35TextModel: CheckpointPlanProviding {
    public static func checkpointPlan(for configuration: Qwen35TextConfiguration) -> CheckpointPlan
    {
        Qwen35CheckpointPolicy.targetPlan(tiedWordEmbeddings: configuration.tieWordEmbeddings)
    }
}

extension Qwen35Model: CheckpointPlanProviding {
    public static func checkpointPlan(for configuration: Qwen35Configuration) -> CheckpointPlan {
        Qwen35TextModel.checkpointPlan(for: configuration.textConfig)
    }
}
