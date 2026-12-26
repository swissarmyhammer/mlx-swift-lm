//
//  Qwen3Next.swift
//  mlx-swift-lm
//
//  Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_next.py
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Helpers

/// The elementwise steps of Qwen3-Next and Qwen3.5 as shapeless compiled
/// functions. Without `compile`, each op of a step is one kernel that writes
/// its full tensor to memory; in a prefill block these tensors are large.
/// `compile` fuses each step into one kernel. MLX `compile` keeps the rounding
/// of each node, thus the bits are the same as those of the plain ops (pinned
/// by `Qwen3NextElementwiseTests`). The compiled decode traces inline them.
enum Qwen3NextElementwise {
    /// `x * sigmoid(gate)`: the output gate of the attention.
    static let sigmoidMultiply: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
        shapeless: true
    ) { x, gate in
        x * sigmoid(gate)
    }

    /// The SwiGLU of the gated RMSNorm, in float32: `silu(gate) * normed`,
    /// rounded one time to the dtype of `hiddenStates`. `hiddenStates` is an
    /// input only for its dtype: a trace keys on the dtypes of its inputs, thus
    /// each dtype of `hiddenStates` gets its own trace.
    static let preciseSwiGLU: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
        shapeless: true
    ) { hiddenStates, gate, normed in
        (silu(gate.asType(.float32)) * normed.asType(.float32)).asType(hiddenStates.dtype)
    }
}

// MARK: - Model Components

package final class Qwen3NextRMSNormGated: Module, GatedDeltaOutputNorm {
    @ParameterInfo(key: "weight") package var weight: MLXArray
    package let eps: Float

    init(dimensions: Int, eps: Float) {
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    func callAsFunction(_ hiddenStates: MLXArray, gate: MLXArray? = nil) -> MLXArray {
        var x = MLXFast.rmsNorm(hiddenStates, weight: weight, eps: eps)
        if let gate {
            x = Qwen3NextElementwise.preciseSwiGLU(hiddenStates, gate, x)
        }
        return x
    }
}

public final class Qwen3NextAttention: Module {
    let args: Qwen3NextConfiguration
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: RoPELayer

    init(_ args: Qwen3NextConfiguration) {
        self.args = args

        let headDim = args.headDim ?? (args.hiddenSize / args.attentionHeads)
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

    public func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (queriesPreRope, gate, keysPreRope, values) = projectPreRope(x)

        let offset = cache?.ropeOffset
        let queries = applyRotaryPosition(rope, to: queriesPreRope, offset: offset)
        let keys = applyRotaryPosition(rope, to: keysPreRope, offset: offset)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )

        return mergeHeadsAndProject(attention: output, gate: gate)
    }

    /// Projections before RoPE, which stays outside compiled decode segments
    /// because its offset changes for every generated token.
    func projectPreRope(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        let B = x.dim(0)
        let L = x.dim(1)

        let qProjOutput = qProj(x)
        let qSplit = qProjOutput.reshaped(B, L, args.attentionHeads, -1).split(parts: 2, axis: -1)
        let queries = qNorm(qSplit[0]).transposed(0, 2, 1, 3)
        let gate = qSplit[1].reshaped(B, L, -1)
        let keys = kNorm(kProj(x).reshaped(B, L, args.kvHeads, -1)).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)
        return (queries, gate, keys, values)
    }

    /// Head merge, output gate, and output projection after attention.
    func mergeHeadsAndProject(attention: MLXArray, gate: MLXArray) -> MLXArray {
        let merged =
            attention
            .transposed(0, 2, 1, 3)
            .reshaped(attention.dim(0), attention.dim(2), -1)
        return oProj(Qwen3NextElementwise.sigmoidMultiply(merged, gate))
    }
}

final class Qwen3NextMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear

    /// The gate and up projections as one matmul, once the loader of a
    /// Qwen3.5 model, or of a `qwen4_exp` model for its shared experts,
    /// prepares them.
    private let fusedGateUp = FusedQuantizedProjectionGroup(keys: ["gate_proj", "up_proj"])

    /// The place of the gate projection among the gate/up outputs.
    private static let gatePart = 0
    /// The place of the up projection among the gate/up outputs.
    private static let upPart = 1

    init(dimensions: Int, hiddenDimensions: Int) {
        _gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        _upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        try fusedGateUp.invalidating(afterUpdating: parameters) {
            try super.update(
                parameters: parameters, verify: verify, path: path, modulePath: modulePath)
        }
    }

    override func updateModule(key: String, _ value: Any) throws {
        try fusedGateUp.invalidating(afterReplacing: key) {
            try super.updateModule(key: key, value)
        }
    }

    /// Whether the fused projection runs the call of a decode step; see
    /// ``FusedQuantizedProjectionGroup/isEnabled``.
    var fusedProjectionEnabled: Bool {
        get { fusedGateUp.isEnabled }
        set { fusedGateUp.isEnabled = newValue }
    }

    /// Whether one matmul computes the gate and up projections.
    var hasFusedProjection: Bool { fusedGateUp.isPrepared }

    /// Fuses the gate and up projections; see
    /// ``FusedQuantizedProjectionGroup``. The model loader calls this before
    /// it publishes the model; a forward never does.
    ///
    /// - Returns: Whether one matmul computes the two projections.
    @discardableResult
    func prepareFusedProjection() throws -> Bool {
        try fusedGateUp.prepare([gateProj, upProj], in: self)
    }

    /// The fused projection as compile state of `trace`; see
    /// ``FusedQuantizedProjectionGroup/traceState(of:)``.
    func fusedProjectionTraceState(of trace: any CompiledTraceInvalidating) -> [Module] {
        fusedGateUp.traceState(of: trace)
    }

    /// The MLP of `x`. Each projection runs through
    /// ``MultiRowQuantizedMatvec/projection(_:by:)``, so inside the
    /// speculative verify of a Qwen3.5 model each token row keeps the bits of
    /// a decode step.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let projected = fusedGateUp(x, [gateProj, upProj])
        return MultiRowQuantizedMatvec.projection(
            compiledSiluProduct(projected[Self.gatePart], projected[Self.upPart]), by: downProj)
    }
}

public final class Qwen3NextGatedDeltaNet: Module, GatedDeltaDecodeLayer {
    let hiddenSize: Int
    let numVHeads: Int
    let numKHeads: Int
    package let headKDim: Int
    let headVDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") package var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkvz") var inProjQKVZ: Linear
    @ModuleInfo(key: "in_proj_ba") var inProjBA: Linear

    @ParameterInfo(key: "dt_bias") package var dtBias: MLXArray
    @ParameterInfo(key: "A_log") package var aLog: MLXArray

    @ModuleInfo(key: "norm") package var norm: Qwen3NextRMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: Qwen3NextConfiguration) {
        self.hiddenSize = args.hiddenSize
        self.numVHeads = args.linearNumValueHeads
        self.numKHeads = args.linearNumKeyHeads
        self.headKDim = args.linearKeyHeadDim
        self.headVDim = args.linearValueHeadDim
        self.keyDim = headKDim * numKHeads
        self.valueDim = headVDim * numVHeads
        self.convKernelSize = args.linearConvKernelDim
        self.convDim = keyDim * 2 + valueDim

        precondition(numVHeads % numKHeads == 0, "num_v_heads must be divisible by num_k_heads")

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

        _inProjQKVZ.wrappedValue = Linear(
            hiddenSize, keyDim * 2 + valueDim * 2, bias: false)
        _inProjBA.wrappedValue = Linear(hiddenSize, numVHeads * 2, bias: false)

        _dtBias.wrappedValue = MLXArray.ones([numVHeads])
        let a = MLXRandom.uniform(low: 0, high: 16, [numVHeads])
        _aLog.wrappedValue = log(a)

        _norm.wrappedValue = Qwen3NextRMSNormGated(dimensions: headVDim, eps: args.rmsNormEps)
        _outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)

        super.init()
    }

    private func fixQueryKeyValueOrdering(
        mixedQKVZ: MLXArray,
        mixedBA: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray) {
        let B = mixedQKVZ.dim(0)
        let S = mixedQKVZ.dim(1)
        let nk = numKHeads
        let dn = headKDim
        let nv = numVHeads
        let dv = headVDim
        let vHeadsPerK = nv / nk

        let qkvz = mixedQKVZ.reshaped(B, S, nk, -1)
        let ba = mixedBA.reshaped(B, S, nk, -1)

        let qkvzSplit = MLX.split(
            qkvz,
            indices: [dn, 2 * dn, 2 * dn + vHeadsPerK * dv],
            axis: -1
        )
        let q = qkvzSplit[0]
        let k = qkvzSplit[1]
        let v = qkvzSplit[2].reshaped(B, S, -1, dv)
        let z = qkvzSplit[3].reshaped(B, S, -1, dv)

        let baSplit = MLX.split(ba, indices: [vHeadsPerK], axis: -1)
        let b = baSplit[0].reshaped(B, S, nv)
        let a = baSplit[1].reshaped(B, S, nv)

        return (q, k, v, z, b, a)
    }

    /// The slices of the input projections of `inputs`, in the order the
    /// conv and ``GatedDeltaDecodeKernel`` read them.
    ///
    /// - Parameters:
    ///   - inputs: The hidden states, shape `(batch, sequence, hiddenSize)`.
    ///   - batch: The number of sequences.
    ///   - sequence: The number of tokens of each sequence.
    /// - Returns: The conv input (the q heads, the k heads, then the value
    ///   heads), the gate of the output, the beta input and the decay input.
    func projectInputs(_ inputs: MLXArray, batch: Int, sequence: Int) -> (
        qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray
    ) {
        let (q, k, v, z, b, a) = fixQueryKeyValueOrdering(
            mixedQKVZ: inProjQKVZ(inputs),
            mixedBA: inProjBA(inputs)
        )
        let qkv = concatenated(
            [
                q.reshaped(batch, sequence, -1), k.reshaped(batch, sequence, -1),
                v.reshaped(batch, sequence, -1),
            ],
            axis: -1
        )
        return (qkv, z, b, a)
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        mask: MLXArray? = nil,
        cache: MambaCache? = nil
    ) -> MLXArray {
        let zero = zeroStates(batch: inputs.dim(0), dtype: inputs.dtype)
        let (output, newConvState, newRecState) = forward(
            inputs,
            convState: cache?[0] ?? zero.conv,
            recState: cache?[1],
            mask: mask)
        if let cache {
            cache[0] = newConvState
            cache[1] = newRecState
            cache.advance(inputs.dim(1))
        }
        return output
    }

    /// Explicit zero state used by both the general and compiled paths.
    func zeroStates(batch: Int, dtype: DType) -> (conv: MLXArray, rec: MLXArray) {
        (
            MLXArray.zeros([batch, convKernelSize - 1, convDim], dtype: dtype),
            MLXArray.zeros([batch, numVHeads, headVDim, headKDim], dtype: .float32)
        )
    }

    /// Pure GDN body with state passed explicitly across the compiled graph.
    func forward(
        _ inputs: MLXArray,
        convState: MLXArray,
        recState: MLXArray?,
        mask: MLXArray?
    ) -> (output: MLXArray, convState: MLXArray, recurrentState: MLXArray) {
        let B = inputs.dim(0)
        let S = inputs.dim(1)

        var (mixedQKV, z, b, a) = projectInputs(inputs, batch: B, sequence: S)

        let dtype = inputs.dtype

        if let mask {
            mixedQKV = MLX.where(
                expandedDimensions(mask, axis: -1), mixedQKV, MLXArray.zeros(like: mixedQKV))
        } else if let step = decodeKernelStep(
            qkv: mixedQKV, z: z, b: b, a: a, convState: convState, recState: recState)
        {
            return (outProj(step.output), step.convState, step.recurrentState)
        }

        let fusedDecode =
            S == 1 && mask == nil
            && (mixedQKV.dtype == .float16 || mixedQKV.dtype == .bfloat16)
        let (convPre, newConvState) =
            fusedDecode
            ? decodeConv(convState: convState, qkv: mixedQKV)
            : generalConv(convState: convState, qkv: mixedQKV)
        let convOut = silu(convPre)
        let convSplit = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)

        let (qOut, kOut) = GatedDeltaQueryKeyNorm.normalized(
            query: convSplit[0].reshaped(B, S, numKHeads, headKDim),
            key: convSplit[1].reshaped(B, S, numKHeads, headKDim),
            dtype: dtype)
        let vOut = convSplit[2].reshaped(B, S, numVHeads, headVDim)

        let (out, newState) = gatedDeltaUpdate(
            q: qOut,
            k: kOut,
            v: vOut,
            a: a,
            b: b,
            aLog: aLog,
            dtBias: dtBias,
            state: recState,
            mask: mask,
            useKernel: !training
        )

        let normalized = norm(out, gate: z)
        return (outProj(normalized.reshaped(B, S, -1)), newConvState, newState)
    }

    /// Single-token depthwise convolution expressed as multiply-adds so it
    /// can fuse into a compiled decode segment. Float32 accumulation with one
    /// final cast matches MLX's convolution kernel for fp16 and bfloat16.
    func decodeConv(
        convState: MLXArray, qkv: MLXArray
    ) -> (conv: MLXArray, state: MLXArray) {
        var accumulator =
            convState[0..., 0, 0...].asType(.float32)
            * conv1d.weight[0..., 0, 0].asType(.float32)
        for tap in 1 ..< convKernelSize {
            let row =
                tap < convKernelSize - 1
                ? convState[0..., tap, 0...] : qkv[0..., 0, 0...]
            accumulator =
                accumulator
                + row.asType(.float32) * conv1d.weight[0..., tap, 0].asType(.float32)
        }
        return (
            accumulator.asType(qkv.dtype).reshaped(convState.dim(0), 1, convDim),
            concatenated([convState[0..., 1..., 0...], qkv], axis: 1)
        )
    }

    /// Reference convolution used for prefill, masks, and float32 decode.
    func generalConv(
        convState: MLXArray, qkv: MLXArray
    ) -> (conv: MLXArray, state: MLXArray) {
        let convInput = concatenated([convState, qkv], axis: 1)
        return (
            conv1d(convInput),
            contiguous(convInput[0..., (1 - convKernelSize)..., 0...])
        )
    }
}

final class Qwen3NextSparseMoeBlock: Module, UnaryLayer {
    let normTopkProb: Bool
    let numExperts: Int
    let topK: Int

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU

    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen3NextMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    init(_ args: Qwen3NextConfiguration) {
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
        var gates = gate(x)
        gates = MLX.softmax(gates, axis: -1, precise: true)

        let k = topK
        let kth = gates.dim(-1) - k
        let inds = MLX.argPartition(gates, kth: kth, axis: -1)[.ellipsis, (kth)...]
        var scores = MLX.takeAlong(gates, inds, axis: -1)
        if normTopkProb {
            scores = scores / scores.sum(axis: -1, keepDims: true)
        }

        let y = switchMLP(x, inds)
        let combined = weightedExpertSum(y, scores)

        var sharedY = sharedExpert(x)
        sharedY = sigmoid(sharedExpertGate(x)) * sharedY

        return combined + sharedY
    }
}

final class Qwen3NextDecoderLayer: Module, HybridDecodeLayer {
    let isLinear: Bool

    @ModuleInfo(key: "self_attn") var selfAttn: Qwen3NextAttention?
    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen3NextGatedDeltaNet?

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    @ModuleInfo(key: "mlp") var mlp: Module & UnaryLayer

    init(_ args: Qwen3NextConfiguration, layerIdx: Int) {
        self.isLinear = (layerIdx + 1) % args.fullAttentionInterval != 0

        if isLinear {
            _linearAttn.wrappedValue = Qwen3NextGatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen3NextAttention(args)
        }

        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)

        let useMoE =
            !args.mlpOnlyLayers.contains(layerIdx)
            && args.numExperts > 0
            && (layerIdx + 1) % args.decoderSparseStep == 0

        if useMoE {
            _mlp.wrappedValue = Qwen3NextSparseMoeBlock(args)
        } else {
            _mlp.wrappedValue = Qwen3NextMLP(
                dimensions: args.hiddenSize,
                hiddenDimensions: args.intermediateSize
            )
        }

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?
    ) -> MLXArray {
        let h: MLXArray
        if isLinear {
            h = gatedDeltaNet(inputLayerNorm(x), mask: ssmMask, cache: cache as? MambaCache)
        } else {
            h = fullAttention(inputLayerNorm(x), mask: attentionMask, cache: cache)
        }

        let r = x + h
        return r + mlp(postAttentionLayerNorm(r))
    }

    // MARK: - Layer blocks

    /// The gated delta net with its states passed in and out; the shared
    /// ``HybridDecodeLayer/linearLayerBody(x:convState:recState:keepsSnapshots:)``
    /// wraps it in the layer's norms and residuals.
    ///
    /// Qwen3-Next runs no speculative verify, so its gated delta net keeps no
    /// snapshot slots: a decode step is the only caller.
    func gatedDeltaMixer(
        _ x: MLXArray, convState: MLXArray, recState: MLXArray, keepsSnapshots: Bool
    ) -> GatedDeltaLayerStep {
        precondition(!keepsSnapshots, "a Qwen3-Next gated delta net keeps no snapshot slots")
        let step = gatedDeltaNet.forward(x, convState: convState, recState: recState, mask: nil)
        return GatedDeltaLayerStep(
            output: step.output, convState: step.convState, recurrentState: step.recurrentState)
    }

    func projectAttention(_ x: MLXArray) -> (
        queries: MLXArray, gate: MLXArray, keys: MLXArray, values: MLXArray
    ) {
        fullAttention.projectPreRope(x)
    }

    func mergeAttention(_ attention: MLXArray, gate: MLXArray) -> MLXArray {
        fullAttention.mergeHeadsAndProject(attention: attention, gate: gate)
    }

    /// The MLP or the MoE block; neither holds a compiled trace of its own, so
    /// either can live inside a decode trace.
    func feedForward(_ x: MLXArray) -> MLXArray {
        mlp(x)
    }
}

public class Qwen3NextModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    let layers: [Qwen3NextDecoderLayer]
    let norm: RMSNorm

    let ssmIdx: Int
    let faIdx: Int

    /// The traced pieces of a decode step and the runner over them.
    private let decodeSchedule: CompiledDecodeSchedule
    private let compiledSegments: CompiledDecodeSegmentCache<Qwen3NextModelInner>

    var compiledDecodeSegmentCount: Int { compiledSegments.compiledCount }

    init(_ args: Qwen3NextConfiguration) {
        precondition(args.vocabularySize > 0)

        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize,
            dimensions: args.hiddenSize
        )

        let layers = (0 ..< args.hiddenLayers).map { layerIdx in
            Qwen3NextDecoderLayer(args, layerIdx: layerIdx)
        }
        self.layers = layers

        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)

        self.ssmIdx = 0
        self.faIdx = args.fullAttentionInterval - 1

        self.decodeSchedule = CompiledDecodeSchedule(layers: layers)
        let segments = decodeSchedule.segments
        self.compiledSegments = CompiledDecodeSegmentCache(
            count: segments.count,
            state: { model, index in
                // Everything `segmentBody` reads: the layers it runs, plus the
                // final norm the last segment ends with. The embedding runs
                // outside the trace.
                var modules: [Module] = segments[index].layerIndices.map { model.layers[$0] }
                if index == segments.count - 1 {
                    modules.append(model.norm)
                }
                return modules
            },
            body: { model, index, arguments in
                model.segmentBody(at: index, arguments)
            })

        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache?]? = nil) -> MLXArray {
        forward(inputs, cache: cache, useCompiledDecode: true)
    }

    /// Internal opt-out lets correctness tests compare both paths with the
    /// same model instance and weights.
    func forward(
        _ inputs: MLXArray,
        cache: [KVCache?]?,
        useCompiledDecode: Bool
    ) -> MLXArray {
        if useCompiledDecode, inputs.dim(1) == 1, let cache,
            let output = decodeStep(inputs, cache)
        {
            return output
        }

        var hiddenStates = embedTokens(inputs)

        var cacheArray = cache
        if cacheArray == nil {
            cacheArray = Array(repeating: nil as KVCache?, count: layers.count)
        }

        let faMask = createAttentionMask(h: hiddenStates, cache: cacheArray?[faIdx])
        let ssmMask = createSSMMask(h: hiddenStates, cache: cacheArray?[ssmIdx] as? MambaCache)

        for (i, layer) in layers.enumerated() {
            let mask = layer.isLinear ? ssmMask : nil
            let attnMask = layer.isLinear ? MLXFast.ScaledDotProductAttentionMaskMode.none : faMask
            hiddenStates = layer(
                hiddenStates, attentionMask: attnMask, ssmMask: mask, cache: cacheArray?[i])
        }

        return norm(hiddenStates)
    }

    // MARK: - Compiled decode segments

    /// Runs segment `index` of a decode step through the shared
    /// ``CompiledDecodeSegment/body(_:arguments:layers:finalNorm:verify:)``.
    /// Flat segment arguments keep mutable cache state outside MLX's compiled
    /// graphs while allowing the static work between cache writes to fuse.
    /// The embedding runs outside the trace, so every segment starts from its
    /// first argument.
    private func segmentBody(at index: Int, _ arguments: [MLXArray]) -> [MLXArray] {
        decodeSchedule.segments[index].body(
            arguments[0], arguments: arguments, layers: layers, finalNorm: norm, verify: nil)
    }

    /// Execute one eligible single-token step through the shared compiled
    /// segment scheduler. Returns nil for a dtype the traces do not hold
    /// exactly, or for masks or cache implementations that require the general
    /// model path (``CompiledDecodeSchedule/decode(_:cache:segments:of:attention:)``).
    private func decodeStep(_ inputs: MLXArray, _ cache: [KVCache?]) -> MLXArray? {
        // MLX fusion currently changes low-order bfloat16/float32 results for
        // this model. fp16 is pinned byte-identical against the general path.
        let embedded = embedTokens(inputs)
        guard embedded.dtype == .float16 else { return nil }
        return decodeSchedule.decode(
            embedded, cache: cache, segments: compiledSegments, of: self,
            attention: { attentionCacheStep($0) })
    }

    /// RoPE, KV growth, and SDPA are the dynamic boundary between two static
    /// compiled segments.
    private func attentionCacheStep(_ step: CompiledDecodeSchedule.AttentionStep) -> MLXArray {
        let attention = layers[step.layer].fullAttention
        let offset = step.cache.ropeOffset
        return attentionWithCacheUpdate(
            queries: applyRotaryPosition(attention.rope, to: step.queries, offset: offset),
            keys: applyRotaryPosition(attention.rope, to: step.keys, offset: offset),
            values: step.values,
            cache: step.cache,
            scale: attention.scale,
            mask: .none)
    }
}

public class Qwen3NextModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    public let model: Qwen3NextModelInner
    let configuration: Qwen3NextConfiguration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: Qwen3NextConfiguration) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
        self.model = Qwen3NextModelInner(args)

        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forward(inputs, cache: cache, useCompiledDecode: true)
    }

    /// Internal opt-out used by the exact compiled/general oracle.
    func forward(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        useCompiledDecode: Bool
    ) -> MLXArray {
        var out = model.forward(
            inputs, cache: cache, useCompiledDecode: useCompiledDecode)
        if let lmHead {
            out = lmHead(out)
        } else {
            out = model.embedTokens.asLinear(out)
        }
        return out
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.layers.map { layer in
            if layer.isLinear {
                return MambaCache()
            }
            return try makeAttentionKVCache(parameters: parameters, start: .deferred)
        }
    }

    public func makeCache() -> [KVCache] {
        model.layers.map { layer in
            layer.isLinear ? MambaCache() : KVCacheSimple()
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitizedWeights = weights

        sanitizedWeights = filterLMHeadWeights(
            from: sanitizedWeights, tiedWordEmbeddings: configuration.tieWordEmbeddings)

        let mtpKeys = sanitizedWeights.keys.filter { $0.contains("mtp.") }
        for key in mtpKeys {
            sanitizedWeights[key] = nil
        }

        if sanitizedWeights["model.layers.0.mlp.experts.0.up_proj.weight"] == nil {
            return sanitizedWeights
        }

        for l in 0 ..< configuration.hiddenLayers {
            let prefix = "model.layers.\(l).mlp"
            for n in ["up_proj", "down_proj", "gate_proj"] {
                let key = "\(prefix).experts.0.\(n).weight"
                if sanitizedWeights[key] != nil {
                    let toJoin = (0 ..< configuration.numExperts).map { e in
                        sanitizedWeights.removeValue(
                            forKey: "\(prefix).experts.\(e).\(n).weight")!
                    }
                    sanitizedWeights["\(prefix).switch_mlp.\(n).weight"] = MLX.stacked(toJoin)
                }
            }
        }

        let normSuffixes = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        ]

        for key in Array(sanitizedWeights.keys) {
            guard let value = sanitizedWeights[key] else { continue }
            if key.contains("conv1d.weight") && value.dim(-1) != 1 {
                sanitizedWeights[key] = value.movedAxis(source: 2, destination: 1)
                continue
            }
            if normSuffixes.contains(where: { key.hasSuffix($0) }) && value.ndim == 1 {
                sanitizedWeights[key] = value + MLXArray(1, dtype: value.dtype)
            }
        }

        return sanitizedWeights
    }
}

public struct Qwen3NextConfiguration: Codable, Sendable {
    var modelType: String = "qwen3_next"
    var hiddenSize: Int
    var hiddenLayers: Int
    var intermediateSize: Int
    var attentionHeads: Int
    var linearNumValueHeads: Int
    var linearNumKeyHeads: Int
    var linearKeyHeadDim: Int
    var linearValueHeadDim: Int
    var linearConvKernelDim: Int
    var numExperts: Int
    var numExpertsPerTok: Int
    var decoderSparseStep: Int
    var sharedExpertIntermediateSize: Int
    var mlpOnlyLayers: [Int]
    var moeIntermediateSize: Int
    var rmsNormEps: Float
    var vocabularySize: Int
    var kvHeads: Int
    var ropeTheta: Float
    var partialRotaryFactor: Float
    var maxPositionEmbeddings: Int
    var normTopkProb: Bool
    var tieWordEmbeddings: Bool
    var attentionBias: Bool
    var headDim: Int?
    var ropeScaling: [String: StringOrNumber]?
    var fullAttentionInterval: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case decoderSparseStep = "decoder_sparse_step"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case mlpOnlyLayers = "mlp_only_layers"
        case moeIntermediateSize = "moe_intermediate_size"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case kvHeads = "num_key_value_heads"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case maxPositionEmbeddings = "max_position_embeddings"
        case normTopkProb = "norm_topk_prob"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case headDim = "head_dim"
        case ropeScaling = "rope_scaling"
        case fullAttentionInterval = "full_attention_interval"
    }

    public init(from decoder: Decoder) throws {
        let container: KeyedDecodingContainer<Qwen3NextConfiguration.CodingKeys> =
            try decoder.container(keyedBy: Qwen3NextConfiguration.CodingKeys.self)

        self.modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen3_next"
        self.hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        self.hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        self.intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        self.attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        self.linearNumValueHeads = try container.decode(Int.self, forKey: .linearNumValueHeads)
        self.linearNumKeyHeads = try container.decode(Int.self, forKey: .linearNumKeyHeads)
        self.linearKeyHeadDim = try container.decode(Int.self, forKey: .linearKeyHeadDim)
        self.linearValueHeadDim = try container.decode(Int.self, forKey: .linearValueHeadDim)
        self.linearConvKernelDim = try container.decode(Int.self, forKey: .linearConvKernelDim)
        self.numExperts = try container.decode(Int.self, forKey: .numExperts)
        self.numExpertsPerTok = try container.decode(Int.self, forKey: .numExpertsPerTok)
        self.decoderSparseStep = try container.decode(Int.self, forKey: .decoderSparseStep)
        self.sharedExpertIntermediateSize = try container.decode(
            Int.self, forKey: .sharedExpertIntermediateSize)
        self.mlpOnlyLayers = try container.decodeIfPresent([Int].self, forKey: .mlpOnlyLayers) ?? []
        self.moeIntermediateSize = try container.decode(Int.self, forKey: .moeIntermediateSize)
        self.rmsNormEps = try container.decode(Float.self, forKey: .rmsNormEps)
        self.vocabularySize = try container.decode(Int.self, forKey: .vocabularySize)
        self.kvHeads = try container.decode(Int.self, forKey: .kvHeads)
        self.ropeTheta = try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 1_000_000
        self.partialRotaryFactor =
            try container.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 1.0
        self.maxPositionEmbeddings =
            try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32768
        self.normTopkProb = try container.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? false
        self.tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        self.attentionBias =
            try container.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        self.headDim = try container.decodeIfPresent(Int.self, forKey: .headDim)
        self.ropeScaling = try container.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeScaling)
        self.fullAttentionInterval =
            try container.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
    }
}

extension Qwen3NextConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        try validateRoPEConfiguration(ropeScaling, context: "Qwen3NextConfiguration.rope_scaling")
    }
}

// MARK: - LoRA

extension Qwen3NextModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

// MARK: - Chat conventions

extension Qwen3NextModel {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}

extension Qwen3NextModel: CheckpointPlanProviding {
    /// The multi-token prediction head, which generation does not use.
    private static let predictionNamespaces = ["mtp"]

    public var excludedCheckpointNamespaces: [String] { Self.predictionNamespaces }

    public static func checkpointPlan(for _: Qwen3NextConfiguration) -> CheckpointPlan {
        var plan = CheckpointPlan()
        plan.unreadNamespaces = predictionNamespaces
        return plan
    }
}
