// Copyright © 2026 Apple Inc.

// Port of the `mistral_large5` text model of oMLX 0.8.6 (`omlx/patches/mistral_large5`:
// `language.py`, `gdp.py`, `sparse_mqa.py`, `moe.py`), the language model of
// mistralai/NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano Preview).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Fused elementwise chains

/// The elementwise chains of a block, each fused into one kernel. MLX `compile` keeps the dtype
/// rounding of each node, thus a fused chain gives the bits of the unfused one. The scalars of
/// the configuration are inputs, so that one trace serves every layer. The traces are
/// shapeless: they use `expandedDimensions`, because `.newAxis` indexing records a reshape to
/// the shape of the first trace.
private enum MistralLarge5Fused {
    /// The tanh-clamped squared ReLU `relu(c tanh(x / c))^2` of `(x, c)`. The clamp rounds to
    /// the dtype of `x` before the square, as the reference does.
    static let clampedReLU2: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
        shapeless: true
    ) { x, clampScale in
        let clamped = (clampScale * tanh(x.asType(.float32) / clampScale)).asType(x.dtype)
        let relu = maximum(clamped, MLXArray(0, dtype: x.dtype))
        return relu * relu
    }

    /// The mix of the wide residual streams `(streams, readLogit)`: the streams weighted by
    /// `sigmoid(readLogit)` (rounded to the stream dtype) and summed in float32.
    static let wideReadMix: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
        shapeless: true
    ) { streams, readLogit in
        let factors = sigmoid(readLogit.asType(.float32)).asType(streams.dtype).asType(.float32)
        return (streams.asType(.float32) * expandedDimensions(factors, axis: -1))
            .sum(axis: -2).asType(streams.dtype)
    }

    /// The write of the wide residual streams
    /// `[streams, update, writeLogit, retentionLogit, maxForget]`.
    static let wideWrite: @Sendable ([MLXArray]) -> [MLXArray] = compile(shapeless: true) {
        let (streams, update, writeLogit, retentionLogit, maxForget) = (
            $0[0], $0[1], $0[2], $0[3], $0[4]
        )
        let writeWeight = 2 * sigmoid(writeLogit.asType(.float32))
        let retention = 1 - maxForget * sigmoid(-retentionLogit.asType(.float32))
        let out =
            streams.asType(.float32) * expandedDimensions(retention, axis: -1)
            + expandedDimensions(update.asType(.float32), axis: -2)
            * expandedDimensions(writeWeight, axis: -1)
        return [out.asType(streams.dtype)]
    }

    /// The decay and the update strengths of a GDP layer
    /// `[decay, betaLogits, aLog, dtBias]`: `exp(-exp(aLog) softplus(decay + dtBias))` (the log
    /// decay first, so that a lower bound can apply to it) and `sigmoid(betaLogits)`.
    static let gdpGates: @Sendable ([MLXArray]) -> [MLXArray] = compile(shapeless: true) {
        let (decay, betaLogits, aLog, dtBias) = ($0[0], $0[1], $0[2], $0[3])
        let logDecay =
            -exp(aLog.asType(.float32))
            * softplus(decay.asType(.float32) + dtBias.asType(.float32))
        return [logDecay, sigmoid(betaLogits.asType(.float32))]
    }

    /// `silu` of the conv output.
    static let silu: @Sendable (MLXArray) -> MLXArray = compile(shapeless: true) {
        MLXNN.silu($0)
    }

    /// The gated input of the GDP output norm `(x, gate)`: `x * silu(gate)` in float32.
    static let gatedInput: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
        shapeless: true
    ) { x, gate in
        x.asType(.float32) * MLXNN.silu(gate.asType(.float32))
    }

    /// The scale of the normalized rows `(normed, weight, like)`, in the dtype of `like`.
    static let scaleRows: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
        shapeless: true
    ) { normed, weight, like in
        (normed * weight.asType(.float32)).asType(like.dtype)
    }

    /// The router scores and selection keys `[logits, bias]` of sigmoid scoring with the bias
    /// in score space.
    static let sigmoidScoresAndKeys: @Sendable ([MLXArray]) -> [MLXArray] = compile(
        shapeless: true
    ) {
        let scores = sigmoid($0[0].asType(.float32))
        return [scores, -(scores + $0[1].asType(.float32))]
    }

    /// The route weights `(weights, scale)`, normalized to sum to one, then scaled.
    static let normalizedRouteWeights: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
        shapeless: true
    ) { weights, scale in
        weights / maximum(weights.sum(axis: -1, keepDims: true), 1e-20) * scale
    }

    /// The weighted sum of the expert outputs `(outputs, weights)`.
    static let combineExperts: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
        shapeless: true
    ) { outputs, weights in
        (outputs * expandedDimensions(weights, axis: -1).asType(outputs.dtype)).sum(axis: -2)
    }
}

/// The tanh-clamped squared ReLU: `relu(c tanh(x / c))^2`.
private func mistralLarge5ClampedReLU2(_ x: MLXArray, clampScale: Float) -> MLXArray {
    MistralLarge5Fused.clampedReLU2(x, MLXArray(clampScale))
}

// MARK: - Wide residuals

/// The reader of the wide residual streams: a sigmoid-weighted sum of the streams.
class MistralLarge5WideResidualReadout: Module {
    /// The logit of the read weight of each stream.
    @ParameterInfo(key: "read_logit") var readLogit: MLXArray

    init(streamCount: Int) {
        _readLogit.wrappedValue = MLXArray.zeros([streamCount], dtype: .float32)
        super.init()
    }

    /// The streams mixed into one row and RMS-normalized.
    ///
    /// - Parameters:
    ///   - streams: The streams, `[B, L, streams, hidden]`.
    ///   - norm: The RMSNorm of the mix.
    /// - Returns: `[B, L, hidden]` in the dtype of `streams`.
    /// The read factors of the stream kernel, and the dtype they were rounded to.
    private var _readFactors = MistralLarge5DerivedValue<MLXArray>()

    /// `sigmoid(readLogit)` rounded to `dtype`, in float32, kept until the logits change.
    func readFactors(_ dtype: DType) -> MLXArray {
        _readFactors.value(sources: [readLogit], dtype: dtype) {
            sigmoid(readLogit.asType(.float32)).asType(dtype).asType(.float32)
        }
    }

    func read(_ streams: MLXArray, norm: RMSNorm) -> MLXArray {
        MLXFast.rmsNorm(
            MistralLarge5Fused.wideReadMix(streams, readLogit), weight: norm.weight,
            eps: norm.eps)
    }
}

/// The reader and the retention-discounted writer of the wide residual streams.
final class MistralLarge5WideResidual: MistralLarge5WideResidualReadout {
    /// The logit of the write weight of each stream.
    @ParameterInfo(key: "write_logit") var writeLogit: MLXArray
    /// The logit of the retention of each stream.
    @ParameterInfo(key: "retention_logit") var retentionLogit: MLXArray

    /// The most a write lowers a stream.
    let maxForget: Float

    init(streamCount: Int, maxForget: Float) {
        self.maxForget = maxForget
        _writeLogit.wrappedValue = MLXArray.zeros([streamCount], dtype: .float32)
        _retentionLogit.wrappedValue = MLXArray.zeros([streamCount], dtype: .float32)
        super.init(streamCount: streamCount)
    }

    /// The streams after a write of `update`:
    /// `streams * (1 - maxForget * sigmoid(-retention)) + update * 2 sigmoid(write)`.
    ///
    /// - Parameters:
    ///   - streams: `[B, L, streams, hidden]`.
    ///   - update: `[B, L, hidden]`.
    /// - Returns: `[B, L, streams, hidden]` in the dtype of `streams`.
    /// The write factors of the stream kernel, kept until the logits change.
    private var _writeFactors = MistralLarge5DerivedValue<MistralLarge5StreamKernel.Write>()

    /// The factors of a write for ``MistralLarge5StreamKernel``.
    var writeFactors: MistralLarge5StreamKernel.Write {
        _writeFactors.value(sources: [writeLogit, retentionLogit]) {
            MistralLarge5StreamKernel.Write(
                retention: 1 - maxForget * sigmoid(-retentionLogit.asType(.float32)),
                weight: 2 * sigmoid(writeLogit.asType(.float32)))
        }
    }

    func write(_ streams: MLXArray, _ update: MLXArray) -> MLXArray {
        MistralLarge5Fused.wideWrite([
            streams, update, writeLogit, retentionLogit, MLXArray(maxForget),
        ])[0]
    }
}

// MARK: - Feed-forward networks

/// The dense FFN: `w2(relu2_clamped(w1(x)))`, with no gate.
final class MistralLarge5FeedForward: Module, UnaryLayer {
    @ModuleInfo(key: "w1") var w1: Linear
    @ModuleInfo(key: "w2") var w2: Linear
    let clampScale: Float
    /// `clampScale` as a float32 `[1]` array for ``MistralLarge5MatvecKernel``.
    let _clampScaleArray: MLXArray

    init(hiddenSize: Int, intermediateSize: Int, clampScale: Float) {
        self.clampScale = clampScale
        _clampScaleArray = MLXArray([clampScale])
        _w1.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        _w2.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(
            MistralLarge5MatvecKernel.activated(x, w1, clampScale: _clampScaleArray)
                ?? mistralLarge5ClampedReLU2(w1(x), clampScale: clampScale))
    }
}

/// The routed experts: one non-gated clamped squared-ReLU MLP per expert.
final class MistralLarge5SwitchMLP: Module {
    @ModuleInfo(key: "w1") var w1: SwitchLinear
    @ModuleInfo(key: "w2") var w2: SwitchLinear
    let clampScale: Float
    /// `clampScale` as a float32 `[1]` array for ``MistralLarge5ExpertKernel``.
    let _clampScaleArray: MLXArray
    /// The packed projections of ``MistralLarge5ExpertKernel``, kept until the weights change.
    /// The value is `nil` when the projections are not MXFP4 in the kernel's shapes.
    private var _expertKernelProjections = MistralLarge5DerivedValue<
        (MistralLarge5ExpertKernel.Projection, MistralLarge5ExpertKernel.Projection)?
    >()

    /// The packed `w1` and `w2` of ``MistralLarge5ExpertKernel``, or `nil` when the kernel does
    /// not take them.
    var expertKernelProjections:
        (MistralLarge5ExpertKernel.Projection, MistralLarge5ExpertKernel.Projection)?
    {
        let sources = [w1, w2].compactMap { $0 as? QuantizedSwitchLinear }.flatMap {
            [$0.packedWeight, $0.packedScales]
        }
        return _expertKernelProjections.value(sources: sources) {
            guard let up = MistralLarge5ExpertKernel.Projection(w1),
                let down = MistralLarge5ExpertKernel.Projection(w2),
                up.outputs == down.inputs, down.outputs == up.inputs
            else { return nil }
            return (up, down)
        }
    }

    init(inputDims: Int, hiddenDims: Int, expertCount: Int, clampScale: Float) {
        self.clampScale = clampScale
        _clampScaleArray = MLXArray([clampScale])
        _w1.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: expertCount, bias: false)
        _w2.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: expertCount, bias: false)
        super.init()
    }

    /// The output of each selected expert.
    ///
    /// - Parameters:
    ///   - x: `[B, L, inputDims]`.
    ///   - indices: The selected experts, `[B, L, k]`.
    /// - Returns: `[B, L, k, inputDims]`.
    func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var x = expandedDimensions(x, axes: [-2, -3])
        let sorts = indices.size >= 64
        var idx = indices
        var inverseOrder = MLXArray()
        if sorts {
            (x, idx, inverseOrder) = gatherSort(x: x, indices: indices)
        }
        var y = w1(x, idx, sortedIndices: sorts)
        y = mistralLarge5ClampedReLU2(y, clampScale: clampScale)
        y = w2(y, idx, sortedIndices: sorts)
        if sorts {
            y = scatterUnsort(x: y, invOrder: inverseOrder, shape: indices.shape)
        }
        return y.squeezed(axis: -2)
    }
}

/// The latent shortcut MoE: the router and the routed experts read the shortcut input (the
/// streams before the mixer), and the routed experts work in the latent width between a down
/// and an up projection; the shared expert reads the FFN input.
final class MistralLarge5MoE: Module {
    @ModuleInfo(key: "shortcut_wide_residual") var shortcutWideResidual:
        MistralLarge5WideResidualReadout?
    @ModuleInfo(key: "shortcut_norm") var shortcutNorm: RMSNorm?
    @ModuleInfo(key: "gate") var gate: Linear
    @ParameterInfo(key: "router_biases") var routerBiases: MLXArray?
    @ModuleInfo(key: "routed_expert_down_proj") var routedExpertDownProj: Linear
    @ModuleInfo(key: "routed_expert_norm") var routedExpertNorm: RMSNorm
    @ModuleInfo(key: "routed_expert_up_proj") var routedExpertUpProj: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: MistralLarge5SwitchMLP
    @ModuleInfo(key: "shared_experts") var sharedExperts: MistralLarge5FeedForward

    let expertsPerToken: Int
    let routedScalingFactor: Float
    /// `routedScalingFactor` as a float32 `[1]` array for the router kernel.
    let _routedScale: MLXArray
    let sigmoidScores: Bool
    let biasOnLogits: Bool
    let normalizesWeights: Bool

    /// - Parameters:
    ///   - configuration: The text configuration.
    ///   - hasShortcut: The MoE has a `shortcut_norm` (the trunk MoE and the MTP shortcut MoE).
    ///   - usesWideResidual: The MoE reads its shortcut input from the wide residual streams.
    init(_ configuration: MistralLarge5TextConfiguration, hasShortcut: Bool, usesWideResidual: Bool)
    {
        let c = configuration
        expertsPerToken = c.expertsPerToken
        routedScalingFactor = c.routedScalingFactor
        _routedScale = MLXArray([c.routedScalingFactor])
        sigmoidScores = c.scoringFunction == "sigmoid"
        biasOnLogits = c.routerBiasSpace == "logit"
        normalizesWeights = c.normTopKProbability
        if usesWideResidual {
            _shortcutWideResidual.wrappedValue = MistralLarge5WideResidualReadout(
                streamCount: c.residualStreams)
        }
        if hasShortcut {
            _shortcutNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        }
        _gate.wrappedValue = Linear(c.hiddenSize, c.expertCount, bias: false)
        if c.useLoadBalancingBias {
            _routerBiases.wrappedValue = MLXArray.zeros([c.expertCount], dtype: .float32)
        }
        _routedExpertDownProj.wrappedValue = Linear(c.hiddenSize, c.moeLatentSize, bias: false)
        _routedExpertNorm.wrappedValue = RMSNorm(dimensions: c.moeLatentSize, eps: c.rmsNormEps)
        _routedExpertUpProj.wrappedValue = Linear(c.moeLatentSize, c.hiddenSize, bias: false)
        _switchMLP.wrappedValue = MistralLarge5SwitchMLP(
            inputDims: c.moeLatentSize, hiddenDims: c.moeIntermediateSize,
            expertCount: c.expertCount, clampScale: c.activationClampScale)
        _sharedExperts.wrappedValue = MistralLarge5FeedForward(
            hiddenSize: c.hiddenSize, intermediateSize: c.moeIntermediateSize * c.sharedExperts,
            clampScale: c.activationClampScale)
        super.init()
    }

    /// The selected experts and their weights.
    ///
    /// - Parameter routerInput: `[B, L, hidden]`.
    /// - Returns: The experts `[B, L, k]` and their weights `[B, L, k]`, float32.
    func route(_ routerInput: MLXArray) -> (MLXArray, MLXArray) {
        let logits = MistralLarge5MatvecKernel.run(routerInput, gate) ?? gate(routerInput)
        if sigmoidScores, !biasOnLogits, let routerBiases,
            MistralLarge5RouterKernel.canRun(experts: logits.dim(-1), k: expertsPerToken)
        {
            return MistralLarge5RouterKernel.run(
                logits: logits, bias: routerBiases, k: expertsPerToken,
                normalizes: normalizesWeights, scale: _routedScale)
        }
        let scores: MLXArray
        let negatedKeys: MLXArray
        if sigmoidScores, !biasOnLogits, let routerBiases {
            let fused = MistralLarge5Fused.sigmoidScoresAndKeys([logits, routerBiases])
            (scores, negatedKeys) = (fused[0], fused[1])
        } else {
            let logits = logits.asType(.float32)
            scores = sigmoidScores ? sigmoid(logits) : softmax(logits, axis: -1)
            var keys = scores
            if let routerBiases {
                keys = (biasOnLogits ? logits : scores) + routerBiases.asType(.float32)
            }
            negatedKeys = -keys
        }
        let k = expertsPerToken
        let indices = argPartition(negatedKeys, kth: k - 1, axis: -1)[.ellipsis, ..<k]
        let weights = takeAlong(scores, indices, axis: -1)
        if normalizesWeights {
            return (
                indices,
                MistralLarge5Fused.normalizedRouteWeights(weights, MLXArray(routedScalingFactor))
            )
        }
        return (indices, weights * routedScalingFactor)
    }

    /// The output of the MoE: the sum of ``addends(_:shortcutInput:)``.
    func callAsFunction(_ ffnInput: MLXArray, shortcutInput: MLXArray) -> MLXArray {
        let (routed, shared) = addends(ffnInput, shortcutInput: shortcutInput)
        return routed + shared
    }

    /// The two parts of the output of the MoE, which the stream kernel adds in its write.
    ///
    /// - Parameters:
    ///   - ffnInput: The normalized FFN input, which the shared expert reads.
    ///   - shortcutInput: The normalized shortcut input, which the router and the routed
    ///     experts read.
    /// - Returns: The output of the routed experts and the output of the shared expert.
    func addends(
        _ ffnInput: MLXArray, shortcutInput: MLXArray
    ) -> (routed: MLXArray, shared: MLXArray) {
        let (indices, weights) = route(shortcutInput)
        let latent =
            MistralLarge5MatvecKernel.run(shortcutInput, routedExpertDownProj)
            ?? routedExpertDownProj(shortcutInput)
        var routed: MLXArray
        if let (up, down) = switchMLP.expertKernelProjections,
            MistralLarge5ExpertKernel.canRun(
                routes: indices.size, k: indices.dim(-1), dtype: latent.dtype)
        {
            routed = MistralLarge5ExpertKernel.run(
                x: latent, indices: indices, weights: weights, up: up, down: down,
                clampScale: switchMLP._clampScaleArray)
        } else {
            routed = MistralLarge5Fused.combineExperts(switchMLP(latent, indices), weights)
        }
        routed = routedExpertUpProj(routedExpertNorm(routed))
        return (routed, sharedExperts(ffnInput))
    }
}

// MARK: - Gated DeltaProduct linear attention

/// The Mamba2-order grouped RMSNorm of the GDP output: `rms_norm(x * silu(gate)) * w` over
/// groups of one value head.
final class MistralLarge5GatedNorm: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let groupSize: Int
    let eps: Float
    /// The unit weight of the RMSNorm of one group. The `_` keeps it out of the parameters.
    let _unitWeight: MLXArray

    init(dimensions: Int, groupSize: Int, eps: Float) {
        self.groupSize = groupSize
        self.eps = eps
        _unitWeight = MLXArray.ones([groupSize], dtype: .float32)
        _weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let xf = MistralLarge5Fused.gatedInput(x, gate)
        let shape = xf.shape
        let grouped = xf.reshaped(Array(shape.dropLast()) + [-1, groupSize])
        let normed = MLXFast.rmsNorm(grouped, weight: _unitWeight, eps: eps).reshaped(shape)
        return MistralLarge5Fused.scaleRows(normed, weight, x)
    }
}

/// The gated DeltaProduct (GDP) linear-attention mixer.
final class MistralLarge5GDPAttention: Module {
    @ModuleInfo(key: "wqkv_gate") var wqkvGate: Linear
    @ModuleInfo(key: "w_decay_beta") var wDecayBeta: Linear
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ModuleInfo(key: "o_norm") var oNorm: MistralLarge5GatedNorm
    @ModuleInfo(key: "o_proj") var oProj: Linear

    let keyHeads: Int
    let valueHeads: Int
    let keyHeadDim: Int
    let valueHeadDim: Int
    let convKernelSize: Int
    let householderSteps: Int
    let decayLowerBound: Float?
    let queryDim: Int
    let keyDim: Int
    let convDim: Int
    let outputDim: Int

    /// Run ``MistralLarge5GDPKernel`` and the output norm in the pass of the recurrence when the
    /// block has no padding mask. Tests turn it off to compare the kernels with the op path.
    var usesKernels = true
    /// `rmsNormEps` of the output norm as a float32 `[1]` array.
    let _normEps: MLXArray

    /// The slot of the conv state in the layer cache.
    static let convStateSlot = 0
    /// The slot of the recurrent state in the layer cache.
    static let recurrentStateSlot = 1

    init(_ c: MistralLarge5TextConfiguration) {
        keyHeads = c.linearKeyHeads
        valueHeads = c.linearValueHeads
        keyHeadDim = c.linearKeyHeadDim
        valueHeadDim = c.linearValueHeadDim
        convKernelSize = c.linearConvKernelSize
        householderSteps = c.householderSteps
        decayLowerBound = c.linearDecayLowerBound
        queryDim = keyHeads * keyHeadDim
        keyDim = keyHeads * householderSteps * keyHeadDim
        let valueDim = valueHeads * householderSteps * valueHeadDim
        convDim = queryDim + keyDim + valueDim
        outputDim = valueHeads * valueHeadDim
        _wqkvGate.wrappedValue = Linear(c.hiddenSize, convDim + outputDim, bias: false)
        _wDecayBeta.wrappedValue = Linear(
            c.hiddenSize, valueHeads * (1 + householderSteps), bias: false)
        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim, kernelSize: convKernelSize,
            groups: convDim, bias: false)
        _aLog.wrappedValue = MLXArray.zeros([valueHeads], dtype: .float32)
        _dtBias.wrappedValue = MLXArray.zeros([valueHeads], dtype: .float32)
        _oNorm.wrappedValue = MistralLarge5GatedNorm(
            dimensions: outputDim, groupSize: valueHeadDim, eps: c.rmsNormEps)
        _oProj.wrappedValue = Linear(outputDim, c.hiddenSize, bias: false)
        _normEps = MLXArray([c.rmsNormEps])
        super.init()
    }

    /// The mixer output through ``MistralLarge5GDPKernel``, for a block without a padding mask.
    private func fused(
        qkvGate: MLXArray, decayBeta: MLXArray, convState: MLXArray, cache: ArraysCache?,
        keepsSnapshots: Bool
    ) -> MLXArray {
        let batch = qkvGate.dim(0)
        let steps = qkvGate.dim(1)
        let prepared = MistralLarge5GDPKernel.prepare(
            qkvGate: qkvGate, convState: convState, convWeight: conv1d.weight,
            decayBeta: decayBeta, aLog: aLog, dtBias: dtBias, lowerBound: decayLowerBound,
            heads: valueHeads, householderSteps: householderSteps)
        let mixed = prepared.mixed
        let q = mixed[.ellipsis, ..<queryDim].reshaped(batch, steps, keyHeads, keyHeadDim)
        let k = mixed[.ellipsis, queryDim ..< (queryDim + keyDim)].reshaped(
            batch, steps, keyHeads, householderSteps, keyHeadDim)
        let v = mixed[.ellipsis, (queryDim + keyDim)...].reshaped(
            batch, steps, valueHeads, householderSteps, valueHeadDim)

        let (normed, states) = MistralLarge5GDPRecurrence.normalized(
            q: q, k: k, v: v, g: prepared.g, beta: prepared.beta,
            state: cache?[Self.recurrentStateSlot], qkvGate: qkvGate, normWeight: oNorm.weight,
            normEps: _normEps, keepsAllStates: keepsSnapshots)

        if let cache {
            storeStates(
                cache: cache, window: prepared.window, states: states, steps: steps,
                keepsSnapshots: keepsSnapshots)
        }
        return oProj(normed.reshaped(batch, steps, outputDim))
    }

    /// Keeps the conv window and the recurrent state of a block in `cache`, with the
    /// snapshots of a verify, and advances the cache.
    private func storeStates(
        cache: ArraysCache, window: MLXArray, states: MLXArray, steps: Int, keepsSnapshots: Bool
    ) {
        cache[Self.convStateSlot] = window[0..., steps...]
        if keepsSnapshots {
            cache[Self.recurrentStateSlot] = states[0..., steps - 1]
            guard let mamba = cache as? MambaCache else {
                preconditionFailure("a verify that keeps snapshots runs over a MambaCache")
            }
            mamba.saveSpeculativeSnapshots(
                GatedDeltaDecodeKernel.Snapshots(
                    recurrent: states[0..., ..<(steps - 1)].transposed(1, 0, 2, 3, 4),
                    convWindow: window))
        } else {
            cache[Self.recurrentStateSlot] = states
        }
        cache.advance(steps)
    }

    /// The mixer output of `x` after the states in `cache`, which this call advances.
    ///
    /// - Parameters:
    ///   - x: The mixer input, `[B, T, hidden]`.
    ///   - mask: `[B, T]`, true at real tokens, or `nil` when no token is padding.
    ///   - cache: The layer cache, or `nil`.
    ///   - keepsSnapshots: The call is a speculative verify that keeps the states after each
    ///     token, so that a rollback rewinds `cache` (a `MambaCache`) in place.
    /// - Returns: `[B, T, hidden]`.
    func callAsFunction(
        _ x: MLXArray, mask: MLXArray?, cache: ArraysCache?, keepsSnapshots: Bool
    ) -> MLXArray {
        let batch = x.dim(0)
        let steps = x.dim(1)
        let qkvGate = wqkvGate(x)
        var mixed = qkvGate[.ellipsis, ..<convDim]
        let gate = qkvGate[.ellipsis, convDim...]
        let decayBeta = wDecayBeta(x)
        let decay = decayBeta[.ellipsis, ..<valueHeads]
        let betaLogits = decayBeta[.ellipsis, valueHeads...].reshaped(
            batch, steps, valueHeads, householderSteps)

        let convState =
            cache?[Self.convStateSlot]
            ?? MLXArray.zeros([batch, convKernelSize - 1, convDim], dtype: x.dtype)
        if mask == nil, usesKernels,
            MistralLarge5GDPKernel.canRun(dtype: qkvGate.dtype, convWeight: conv1d.weight),
            MistralLarge5GDPRecurrence.canNormalize(keyDim: keyHeadDim, valueDim: valueHeadDim),
            conv1d.bias == nil
        {
            return fused(
                qkvGate: qkvGate, decayBeta: decayBeta, convState: convState, cache: cache,
                keepsSnapshots: keepsSnapshots)
        }
        if let mask {
            mixed = MLX.where(mask[.ellipsis, .newAxis], mixed, MLXArray(0, dtype: mixed.dtype))
        }
        let convInput = concatenated([convState, mixed], axis: 1)
        mixed = MistralLarge5Fused.silu(conv1d(convInput))

        let q = mixed[.ellipsis, ..<queryDim].reshaped(batch, steps, keyHeads, keyHeadDim)
        let k = mixed[.ellipsis, queryDim ..< (queryDim + keyDim)].reshaped(
            batch, steps, keyHeads, householderSteps, keyHeadDim)
        let v = mixed[.ellipsis, (queryDim + keyDim)...].reshaped(
            batch, steps, valueHeads, householderSteps, valueHeadDim)

        let gates = MistralLarge5Fused.gdpGates([decay, betaLogits, aLog, dtBias])
        var logDecay = gates[0]
        if let decayLowerBound {
            logDecay = maximum(logDecay, MLXArray(decayLowerBound))
        }
        let g = exp(logDecay)
        let beta = gates[1]

        let (output, states) = MistralLarge5GDPRecurrence.callAsFunction(
            q: q, k: k, v: v, g: g, beta: beta,
            state: cache?[Self.recurrentStateSlot], mask: mask, keepsAllStates: keepsSnapshots)

        if let cache {
            storeStates(
                cache: cache, window: convInput, states: states, steps: steps,
                keepsSnapshots: keepsSnapshots)
        }

        let normed = oNorm(output.reshaped(batch, steps, outputDim), gate: gate)
        return oProj(normed)
    }
}

// MARK: - Sparse multi-query attention

/// The cached keys or values of an attention or indexer cache, in float or packed by a
/// quantized cache (`kvBits`).
///
/// A quantized cache refuses `update(keys:values:)`, and the sparse attention and the indexer
/// read the keys themselves, so neither can hand the cache to the shared attention. Each read
/// here works on the packed rows: the indexer scores through a quantized matmul, and the sparse
/// attention dequantizes only the `topK` rows it gathers.
struct MistralLarge5CachedRows {
    /// The packing of a quantized cache.
    struct Packing {
        let groupSize: Int
        let bits: Int
        let mode: QuantizationMode
    }

    enum Storage {
        /// `[B, heads, rows, D]`.
        case dense(MLXArray)
        /// The packed weights, the scales and the biases of `[B, heads, rows, D]`.
        case quantized((MLXArray, MLXArray, MLXArray?), Packing)
        /// The first rows, `[B, heads, M, D]`, then the first `tailCount` rows of a tail buffer,
        /// `[B, heads, capacity, D]`, of a ``MistralLarge5KVCache``.
        case split(main: MLXArray, tail: MLXArray, tailCount: Int)
    }

    let storage: Storage

    /// The cached keys and values of one update.
    struct Pair {
        let keys: MistralLarge5CachedRows
        let values: MistralLarge5CachedRows

        /// Dense attention of `queries` over every cached row, through the quantized path
        /// for a quantized cache.
        ///
        /// - Parameters:
        ///   - queries: `[B, heads, L, D]`.
        ///   - scale: The query scale.
        ///   - mask: The attention mask.
        /// - Returns: `[B, heads, L, Dv]`.
        func attention(
            queries: MLXArray, scale: Float, mask: MLXFast.ScaledDotProductAttentionMaskMode
        ) -> MLXArray {
            switch (keys.storage, values.storage) {
            case (.quantized(let k, let packing), .quantized(let v, _)):
                return quantizedCacheAttention(
                    queries: queries, quantizedKeys: k, quantizedValues: v, scale: scale,
                    mask: mask, groupSize: packing.groupSize, bits: packing.bits,
                    mode: packing.mode)
            default:
                return MLXFast.scaledDotProductAttention(
                    queries: queries, keys: keys.dense(dtype: queries.dtype),
                    values: values.dense(dtype: queries.dtype), scale: scale, mask: mask)
            }
        }
    }

    /// Appends `keys` and `values` to `cache` and returns every cached row; with no cache, the
    /// new rows alone.
    ///
    /// A cache the `kvBits` plan has not quantized yet (before `quantizedKVStart`) keeps its
    /// rows in float, so each call checks the kind of the cache again.
    static func update(_ cache: KVCache?, keys: MLXArray, values: MLXArray) -> Pair {
        switch cache {
        case let split as MistralLarge5KVCache:
            let parts = split.append(keys: keys, values: values)
            guard parts.tailCount > 0, let tailKeys = parts.tailKeys,
                let tailValues = parts.tailValues
            else {
                return Pair(
                    keys: .init(storage: .dense(parts.keys)),
                    values: .init(storage: .dense(parts.values)))
            }
            return Pair(
                keys: .init(
                    storage: .split(main: parts.keys, tail: tailKeys, tailCount: parts.tailCount)),
                values: .init(
                    storage: .split(
                        main: parts.values, tail: tailValues, tailCount: parts.tailCount)))
        case let quantized as QuantizedKVCacheProtocol:
            let (k, v) = quantized.updateQuantized(keys: keys, values: values)
            let packing = Packing(
                groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode)
            return Pair(
                keys: .init(storage: .quantized(k, packing)),
                values: .init(storage: .quantized(v, packing)))
        case let cache?:
            let (k, v) = cache.update(keys: keys, values: values)
            return Pair(keys: .init(storage: .dense(k)), values: .init(storage: .dense(v)))
        case nil:
            return Pair(keys: .init(storage: .dense(keys)), values: .init(storage: .dense(values)))
        }
    }

    /// The count of cached rows.
    var count: Int {
        switch storage {
        case .dense(let rows): rows.dim(2)
        case .quantized(let packed, _): packed.0.dim(2)
        case .split(let main, _, let tailCount): main.dim(2) + tailCount
        }
    }

    /// The float rows as the sparse kernels read them: the first rows, and a buffer whose
    /// first rows follow them, or `nil` for a quantized cache.
    var kernelParts: (main: MLXArray, tail: MLXArray?)? {
        switch storage {
        case .dense(let rows): (rows, nil)
        case .quantized: nil
        case .split(let main, let tail, _): (main, tail)
        }
    }

    /// The float rows of a dense or a split storage as one array; joining a split storage
    /// copies every row.
    private var joinedFloatRows: MLXArray? {
        switch storage {
        case .dense(let rows): rows
        case .quantized: nil
        case .split(let main, let tail, let tailCount):
            concatenated([main, tail[.ellipsis, ..<tailCount, 0...]], axis: 2)
        }
    }

    /// The rows in float.
    func dense(dtype: DType) -> MLXArray {
        switch storage {
        case .dense, .split:
            return joinedFloatRows!
        case .quantized(let packed, let packing):
            return dequantized(
                packed.0, scales: packed.1, biases: packed.2, groupSize: packing.groupSize,
                bits: packing.bits, mode: packing.mode, dtype: dtype)
        }
    }

    /// The dot product of each query with each cached row.
    ///
    /// - Parameter queries: `[B, heads, L, D]`; the cache has one head, which broadcasts.
    /// - Returns: `[B, heads, L, rows]`.
    func dotProducts(_ queries: MLXArray) -> MLXArray {
        switch storage {
        case .dense, .split:
            return matmul(queries, joinedFloatRows!.swappedAxes(-1, -2))
        case .quantized(let packed, let packing):
            return quantizedMM(
                queries, packed.0, scales: packed.1, biases: packed.2, transpose: true,
                groupSize: packing.groupSize, bits: packing.bits, mode: packing.mode)
        }
    }

    /// The rows at `positions` of the first head of batch `batch`, in float.
    ///
    /// - Parameters:
    ///   - positions: The row positions, any shape.
    ///   - batch: The batch index.
    ///   - dtype: The float type of a dequantized row.
    /// - Returns: `positions.shape + [D]`.
    func rows(_ positions: MLXArray, batch: Int, dtype: DType) -> MLXArray {
        switch storage {
        case .dense, .split:
            return take(joinedFloatRows![batch, 0], positions, axis: 0)
        case .quantized(let packed, let packing):
            return dequantized(
                take(packed.0[batch, 0], positions, axis: 0),
                scales: take(packed.1[batch, 0], positions, axis: 0),
                biases: packed.2.map { take($0[batch, 0], positions, axis: 0) },
                groupSize: packing.groupSize, bits: packing.bits, mode: packing.mode,
                dtype: dtype)
        }
    }
}

/// The NoPE DSA lightning indexer: it selects the keys each query of a sparse attention layer
/// attends to.
final class MistralLarge5Indexer: Module {
    @ModuleInfo(key: "q_input_norm") var qInputNorm: LayerNorm
    @ModuleInfo(key: "wq_b") var wqB: Linear
    @ModuleInfo(key: "wk") var wk: Linear
    @ModuleInfo(key: "weights_proj") var weightsProj: Linear
    @ModuleInfo(key: "k_norm") var kNorm: LayerNorm

    let heads: Int
    let headDim: Int
    let topK: Int
    let weightsScale: Float

    /// The query rows the indexer scores at once, so that the score buffer of a long prefill
    /// step stays small.
    static let scoredRowsPerChunk = 256

    /// Whether a step of few rows scores the keys with ``MistralLarge5SparseKernel``.
    var usesKernels = true

    init(hiddenSize: Int, heads: Int, headDim: Int, topK: Int, normEps: Float) {
        self.heads = heads
        self.headDim = headDim
        self.topK = topK
        weightsScale = 1 / (Float(headDim).squareRoot() * Float(heads).squareRoot())
        _qInputNorm.wrappedValue = LayerNorm(dimensions: hiddenSize, eps: normEps)
        _wqB.wrappedValue = Linear(hiddenSize, heads * headDim, bias: false)
        _wk.wrappedValue = Linear(hiddenSize, headDim, bias: false)
        _weightsProj.wrappedValue = Linear(hiddenSize, heads, bias: false)
        _kNorm.wrappedValue = LayerNorm(dimensions: headDim, eps: normEps)
        super.init()
    }

    /// The keys each query attends to, or `nil` when every query may attend to every key (the
    /// keys fit in `topK`).
    ///
    /// - Parameters:
    ///   - x: The layer input, `[B, L, hidden]`.
    ///   - cache: The indexer key cache, which this call extends, or `nil`.
    /// - Returns: The key positions, `[B, L, topK]`, int32, or `nil`.
    func callAsFunction(_ x: MLXArray, cache: KVCache?) -> MLXArray? {
        let batch = x.dim(0)
        let length = x.dim(1)
        let q = wqB(qInputNorm(x)).reshaped(batch, length, heads, headDim)
        let newKeys = kNorm(wk(x)).reshaped(batch, 1, length, headDim)
        let weights = weightsProj(x).asType(.float32) * weightsScale
        // The cache keeps no values: it stores the keys twice, a few hundred bytes a token.
        let keys = MistralLarge5CachedRows.update(cache, keys: newKeys, values: newKeys).keys
        let keyCount = keys.count
        guard topK < keyCount else { return nil }

        let offset = keyCount - length
        if usesKernels, length <= MistralLarge5SparseKernel.mostRows,
            let parts = keys.kernelParts,
            MistralLarge5SparseKernel.canScore(q: q, keys: parts.main)
        {
            let scores = MistralLarge5SparseKernel.scores(
                q: q, weights: weights, keys: parts.main, tailKeys: parts.tail, offset: offset)
            return argPartition(-scores, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
                .asType(.int32)
        }
        // `arange` makes the positions on the GPU. An `MLXArray` of a Swift range fills them on
        // the CPU one at a time, approximately 4 ms for 80k keys in each layer and token.
        let keyPositions = MLXArray.arange(0, keyCount, dtype: .int32)[.newAxis, .newAxis, 0...]
        var picks: [MLXArray] = []
        var start = 0
        while start < length {
            let end = min(length, start + Self.scoredRowsPerChunk)
            let qChunk = q[0..., start ..< end].transposed(0, 2, 1, 3)
            let dots = keys.dotProducts(qChunk).asType(.float32)
            let wChunk = weights[0..., start ..< end].transposed(0, 2, 1)[.ellipsis, .newAxis]
            var scores = (maximum(dots, 0) * wChunk).sum(axis: 1)
            // A chunk whose first query sees every key (a decode step) needs no causal mask.
            if offset + start < keyCount - 1 {
                let queryPositions = MLXArray.arange(
                    offset + start, offset + end, dtype: .int32)[.newAxis, 0..., .newAxis]
                scores = MLX.where(
                    keyPositions .<= queryPositions, scores, MLXArray(-Float.infinity))
            }
            picks.append(
                argPartition(-scores, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
                    .asType(.int32))
            start = end
        }
        return picks.count == 1 ? picks[0] : concatenated(picks, axis: 1)
    }
}

/// The NoPE multi-query attention, with an optional DSA indexer that selects the keys of each
/// query once there are more than `topK` of them.
final class MistralLarge5Attention: Module {
    @ModuleInfo(key: "qkv_proj") var qkvProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "indexer") var indexer: MistralLarge5Indexer?

    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let valueHeadDim: Int
    let scale: Float
    let querySize: Int
    let keySize: Int

    /// The query rows of one gather of the selected keys.
    static let sparseRowsPerChunk = 16

    /// Whether a step of few rows attends with ``MistralLarge5SparseKernel``.
    var usesKernels = true

    init(
        _ c: MistralLarge5TextConfiguration, indexerTopK: Int?, indexerHeads: Int,
        indexerHeadDim: Int, indexerNormEps: Float
    ) {
        heads = c.attentionHeads
        kvHeads = c.kvHeads
        headDim = c.headDim
        valueHeadDim = c.valueHeadDim
        scale = 1 / Float(headDim).squareRoot()
        querySize = heads * headDim
        keySize = kvHeads * headDim
        _qkvProj.wrappedValue = Linear(
            c.hiddenSize, querySize + keySize + kvHeads * valueHeadDim, bias: false)
        _oProj.wrappedValue = Linear(heads * valueHeadDim, c.hiddenSize, bias: false)
        if let indexerTopK {
            _indexer.wrappedValue = MistralLarge5Indexer(
                hiddenSize: c.hiddenSize, heads: indexerHeads, headDim: indexerHeadDim,
                topK: indexerTopK, normEps: indexerNormEps)
        }
        super.init()
    }

    /// The attention cache of a layer: a `CacheList` of the K/V cache and the indexer key
    /// cache when the layer has an indexer, else the K/V cache alone.
    ///
    /// A sparse layer keeps its keys in ``MistralLarge5KVCache``s, whose short writes do not copy
    /// the full cache. A dense layer reads its keys as one array at each step, thus it keeps a
    /// `KVCacheSimple`. So does a sparse layer under a KV cache plan (`kvBits`, a KV scheme or a
    /// capacity): the plan converts only `KVCacheSimple`s.
    ///
    /// - Parameter usesPlan: Whether a KV cache plan converts the cache.
    func makeCache(usesPlan: Bool = false) -> KVCache {
        if indexer == nil || usesPlan {
            return indexer == nil ? KVCacheSimple() : CacheList(KVCacheSimple(), KVCacheSimple())
        }
        return CacheList(MistralLarge5KVCache(), MistralLarge5KVCache())
    }

    /// - Parameters:
    ///   - x: The normalized layer input, `[B, L, hidden]`.
    ///   - mask: The attention mask of the dense path.
    ///   - cache: The cache of ``makeCache()``, or `nil`.
    /// - Returns: `[B, L, hidden]`.
    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let qkv = qkvProj(x)
        let queries = qkv[.ellipsis, ..<querySize].reshaped(batch, length, heads, headDim)
            .transposed(0, 2, 1, 3)
        let keys = qkv[.ellipsis, querySize ..< (querySize + keySize)].reshaped(
            batch, length, kvHeads, headDim
        ).transposed(0, 2, 1, 3)
        let values = qkv[.ellipsis, (querySize + keySize)...].reshaped(
            batch, length, kvHeads, valueHeadDim
        ).transposed(0, 2, 1, 3)

        let list = indexer == nil ? nil : cache as? CacheList
        let kvCache = indexer == nil ? cache : list?[0]
        let cached = MistralLarge5CachedRows.update(kvCache, keys: keys, values: values)
        let selected = indexer?(x, cache: list?[1])

        if let selected, usesKernels, length <= MistralLarge5SparseKernel.mostRows {
            let rowQueries = qkv[.ellipsis, ..<querySize].reshaped(batch, length, heads, headDim)
            if let keyParts = cached.keys.kernelParts, let valueParts = cached.values.kernelParts,
                MistralLarge5SparseKernel.canAttend(
                    queries: rowQueries, keys: keyParts.main, values: valueParts.main,
                    selected: selected)
            {
                let output = MistralLarge5SparseKernel.attend(
                    queries: rowQueries, keys: keyParts.main, values: valueParts.main,
                    tailKeys: keyParts.tail, tailValues: valueParts.tail, selected: selected,
                    offset: cached.keys.count - length, scale: scale)
                return oProj(output.reshaped(batch, length, heads * valueHeadDim))
            }
        }

        let output: MLXArray
        if let selected {
            output = sparseAttention(
                queries: queries, keys: cached.keys, values: cached.values, selected: selected)
        } else {
            output = cached.attention(queries: queries, scale: scale, mask: mask)
        }
        return oProj(
            output.transposed(0, 2, 1, 3).reshaped(batch, length, heads * valueHeadDim))
    }

    /// Attention of each query over its selected keys only.
    ///
    /// - Parameters:
    ///   - queries: `[B, heads, L, D]`.
    ///   - keys: The cached keys, `[B, 1, keys, D]`.
    ///   - values: The cached values, `[B, 1, keys, Dv]`.
    ///   - selected: The selected key positions, `[B, L, topK]`.
    /// - Returns: `[B, heads, L, Dv]`.
    private func sparseAttention(
        queries: MLXArray, keys: MistralLarge5CachedRows, values: MistralLarge5CachedRows,
        selected: MLXArray
    ) -> MLXArray {
        let batch = queries.dim(0)
        let length = queries.dim(2)
        let keyCount = keys.count
        let topK = selected.dim(-1)
        let offset = keyCount - length
        let queryPositions = MLXArray.arange(offset, keyCount, dtype: .int32)[
            .newAxis, 0..., .newAxis]
        let valid = selected .<= queryPositions

        var batchOutputs: [MLXArray] = []
        for b in 0 ..< batch {
            var chunks: [MLXArray] = []
            var start = 0
            while start < length {
                let end = min(length, start + Self.sparseRowsPerChunk)
                let rows = end - start
                let idx = selected[b, start ..< end]
                let keySel = keys.rows(idx, batch: b, dtype: queries.dtype)
                    .reshaped(rows, 1, topK, headDim)
                let valueSel = values.rows(idx, batch: b, dtype: queries.dtype)
                    .reshaped(rows, 1, topK, valueHeadDim)
                let q = queries[b, 0..., start ..< end].transposed(1, 0, 2).reshaped(
                    rows, heads, 1, headDim)
                let mask = valid[b, start ..< end].reshaped(rows, 1, 1, topK)
                let out = MLXFast.scaledDotProductAttention(
                    queries: q, keys: keySel, values: valueSel, scale: scale,
                    mask: .array(mask))
                chunks.append(out.reshaped(rows, heads, valueHeadDim).transposed(1, 0, 2))
                start = end
            }
            batchOutputs.append(chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 1))
        }
        return stacked(batchOutputs, axis: 0)
    }
}

// MARK: - Decoder

/// One wide-residual hybrid block: a GDP or an attention mixer, then an optional FFN or MoE.
final class MistralLarge5DecoderLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "attention_wide_residual") var attentionWideResidual: MistralLarge5WideResidual
    @ModuleInfo(key: "self_attn") var selfAttn: Module
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm?
    @ModuleInfo(key: "ffn_wide_residual") var ffnWideResidual: MistralLarge5WideResidual?
    @ModuleInfo(key: "mlp") var mlp: Module?

    let mixer: MistralLarge5MixerKind
    let feedForward: MistralLarge5FeedForwardKind

    init(_ c: MistralLarge5TextConfiguration, index: Int) {
        mixer = c.mixers[index]
        feedForward = c.feedForwards[index]
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _attentionWideResidual.wrappedValue = MistralLarge5WideResidual(
            streamCount: c.residualStreams, maxForget: c.wideResidualMaxForget)
        switch mixer {
        case .linearAttention:
            _selfAttn.wrappedValue = MistralLarge5GDPAttention(c)
        case .fullAttention:
            _selfAttn.wrappedValue = MistralLarge5Attention(
                c, indexerTopK: c.hasIndexer(layer: index) ? c.indexTopK : nil,
                indexerHeads: c.indexHeads, indexerHeadDim: c.indexHeadDim,
                indexerNormEps: c.indexerNormEps)
        }
        if feedForward != .none {
            _postAttentionLayerNorm.wrappedValue = RMSNorm(
                dimensions: c.hiddenSize, eps: c.rmsNormEps)
            _ffnWideResidual.wrappedValue = MistralLarge5WideResidual(
                streamCount: c.residualStreams, maxForget: c.wideResidualMaxForget)
            switch feedForward {
            case .moe:
                _mlp.wrappedValue = MistralLarge5MoE(c, hasShortcut: true, usesWideResidual: true)
            default:
                _mlp.wrappedValue = MistralLarge5FeedForward(
                    hiddenSize: c.hiddenSize, intermediateSize: c.intermediateSize,
                    clampScale: c.activationClampScale)
            }
        }
        super.init()
    }

    /// The cache of the block: a `MambaCache` for a GDP mixer, the attention cache otherwise.
    ///
    /// - Parameter usesPlan: Whether a KV cache plan converts the attention caches.
    func makeCache(usesPlan: Bool = false) -> KVCache {
        switch selfAttn {
        case let attention as MistralLarge5Attention: attention.makeCache(usesPlan: usesPlan)
        default: MambaCache()
        }
    }

    /// The read groups of the stream kernel, kept until their parameters change: the reads
    /// before the mixer, and the read before the FFN.
    private var _streamReads = MistralLarge5DerivedValue<
        (MistralLarge5StreamKernel.Reads, MistralLarge5StreamKernel.Reads?)
    >()

    /// The reads of the stream kernel for streams of `dtype`.
    private func streamReads(_ dtype: DType) -> (
        MistralLarge5StreamKernel.Reads, MistralLarge5StreamKernel.Reads?
    ) {
        var readers: [(MistralLarge5WideResidualReadout, RMSNorm)] = [
            (attentionWideResidual, inputLayerNorm)
        ]
        if let moe = mlp as? MistralLarge5MoE, let shortcut = moe.shortcutWideResidual,
            let norm = moe.shortcutNorm
        {
            readers.append((shortcut, norm))
        }
        let ffnReader = ffnWideResidual.flatMap { residual in
            postAttentionLayerNorm.map { (residual as MistralLarge5WideResidualReadout, $0) }
        }
        let sources = (readers + (ffnReader.map { [$0] } ?? [])).flatMap {
            [$0.0.readLogit, $0.1.weight]
        }
        return _streamReads.value(sources: sources, dtype: dtype) {
            (
                MistralLarge5StreamKernel.reads(readers, dtype: dtype),
                ffnReader.map { MistralLarge5StreamKernel.reads([$0], dtype: dtype) }
            )
        }
    }

    /// The block through ``MistralLarge5StreamKernel``. The last write of the block is not
    /// done: the block returns it, and the next kernel (of the next block or of the readout)
    /// does it with its reads.
    ///
    /// - Parameters:
    ///   - streams: The wide residual streams, `[B, L, streams, hidden]`, before `pending`.
    ///   - pending: The write that the previous block did not do, or `nil` at the first block.
    ///   - attentionMask: The mask of an attention mixer.
    ///   - ssmMask: The mask of a GDP mixer, or `nil`.
    ///   - cache: The cache of ``makeCache()``, or `nil`.
    ///   - keepsSnapshots: The call is a verify that keeps the GDP states after each token.
    /// - Returns: The streams, and the write that is not done.
    func fused(
        _ streams: MLXArray, pending: MistralLarge5PendingWrite?,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode, ssmMask: MLXArray?,
        cache: KVCache?, keepsSnapshots: Bool
    ) -> (MLXArray, MistralLarge5PendingWrite) {
        let (beforeReads, ffnReads) = streamReads(streams.dtype)
        let (afterWrite, inputs) = MistralLarge5StreamKernel.run(
            streams: streams, updates: pending?.updates ?? [],
            write: pending?.residual.writeFactors, reads: beforeReads)
        let mixerOutput = mixer(
            inputs[0], attentionMask: attentionMask, ssmMask: ssmMask, cache: cache,
            keepsSnapshots: keepsSnapshots)
        guard let mlp, let ffnWideResidual, let ffnReads else {
            return (afterWrite, .init(residual: attentionWideResidual, updates: [mixerOutput]))
        }
        let (afterMixer, ffnInputs) = MistralLarge5StreamKernel.run(
            streams: afterWrite, updates: [mixerOutput],
            write: attentionWideResidual.writeFactors, reads: ffnReads)
        let updates: [MLXArray]
        if let moe = mlp as? MistralLarge5MoE {
            let (routed, shared) = moe.addends(ffnInputs[0], shortcutInput: inputs[1])
            updates = [routed, shared]
        } else if let dense = mlp as? MistralLarge5FeedForward {
            updates = [dense(ffnInputs[0])]
        } else {
            fatalError("unexpected FFN \(type(of: mlp))")
        }
        return (afterMixer, .init(residual: ffnWideResidual, updates: updates))
    }

    /// The mixer output of `input`.
    private func mixer(
        _ input: MLXArray, attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?, cache: KVCache?, keepsSnapshots: Bool
    ) -> MLXArray {
        switch selfAttn {
        case let gdp as MistralLarge5GDPAttention:
            gdp(input, mask: ssmMask, cache: cache as? ArraysCache, keepsSnapshots: keepsSnapshots)
        case let attention as MistralLarge5Attention:
            attention(input, mask: attentionMask, cache: cache)
        default:
            fatalError("unexpected mixer \(type(of: selfAttn))")
        }
    }

    /// - Parameters:
    ///   - streams: The wide residual streams, `[B, L, streams, hidden]`.
    ///   - attentionMask: The mask of an attention mixer.
    ///   - ssmMask: The mask of a GDP mixer, or `nil`.
    ///   - cache: The cache of ``makeCache()``, or `nil`.
    ///   - keepsSnapshots: The call is a verify that keeps the GDP states after each token.
    /// - Returns: The streams after the block.
    func callAsFunction(
        _ streams: MLXArray, attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?, cache: KVCache?, keepsSnapshots: Bool
    ) -> MLXArray {
        let moe = mlp as? MistralLarge5MoE
        let mixerInput = attentionWideResidual.read(streams, norm: inputLayerNorm)
        let shortcutInput = moe.map { moe in
            moe.shortcutWideResidual!.read(streams, norm: moe.shortcutNorm!)
        }

        let mixerOutput = mixer(
            mixerInput, attentionMask: attentionMask, ssmMask: ssmMask, cache: cache,
            keepsSnapshots: keepsSnapshots)
        var streams = attentionWideResidual.write(streams, mixerOutput)

        if let mlp, let ffnWideResidual, let postAttentionLayerNorm {
            let ffnInput = ffnWideResidual.read(streams, norm: postAttentionLayerNorm)
            let ffnOutput: MLXArray
            if let moe, let shortcutInput {
                ffnOutput = moe(ffnInput, shortcutInput: shortcutInput)
            } else if let dense = mlp as? MistralLarge5FeedForward {
                ffnOutput = dense(ffnInput)
            } else {
                fatalError("unexpected FFN \(type(of: mlp))")
            }
            streams = ffnWideResidual.write(streams, ffnOutput)
        }
        return streams
    }
}

/// A write to the wide residual streams that a block leaves to the next stream kernel.
struct MistralLarge5PendingWrite {
    /// The writer, with the factors of the write.
    let residual: MistralLarge5WideResidual
    /// The row blocks whose sum it writes, `[B, L, hidden]` each.
    let updates: [MLXArray]
}

/// The trunk: the embedding, the blocks over three wide residual streams, and the readout.
public final class MistralLarge5ModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [MistralLarge5DecoderLayer]
    @ModuleInfo(key: "wide_residual_readout") var wideResidualReadout:
        MistralLarge5WideResidualReadout
    @ModuleInfo(key: "norm") var norm: RMSNorm

    let streamCount: Int
    /// Run the blocks through ``MistralLarge5StreamKernel``. Tests turn it off to compare the
    /// kernel with the op path.
    var usesStreamKernel = true
    /// The read of the readout for the stream kernel, kept until its parameters change.
    private var _readoutReads = MistralLarge5DerivedValue<MistralLarge5StreamKernel.Reads>()

    /// The read of the readout for streams of `dtype`.
    private func readoutReads(_ dtype: DType) -> MistralLarge5StreamKernel.Reads {
        _readoutReads.value(sources: [wideResidualReadout.readLogit, norm.weight], dtype: dtype) {
            MistralLarge5StreamKernel.reads([(wideResidualReadout, norm)], dtype: dtype)
        }
    }

    /// The first attention block, whose cache makes the mask of every attention block.
    let firstAttentionLayer: Int?
    /// The first GDP block, whose cache makes the mask of every GDP block.
    let firstLinearLayer: Int?

    init(_ c: MistralLarge5TextConfiguration) {
        streamCount = c.residualStreams
        firstAttentionLayer = c.mixers.firstIndex(of: .fullAttention)
        firstLinearLayer = c.mixers.firstIndex(of: .linearAttention)
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: c.vocabularySize, dimensions: c.hiddenSize)
        _layers.wrappedValue = (0 ..< c.hiddenLayers).map {
            MistralLarge5DecoderLayer(c, index: $0)
        }
        _wideResidualReadout.wrappedValue = MistralLarge5WideResidualReadout(
            streamCount: c.residualStreams)
        _norm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        super.init()
    }

    /// The normalized hidden rows of `inputs`.
    ///
    /// - Parameters:
    ///   - inputs: The token ids, `[B, L]`.
    ///   - cache: One cache per block, or `nil`.
    ///   - keepsSnapshots: The call is a verify that keeps the GDP states after each token.
    /// - Returns: `[B, L, hidden]`.
    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?, keepsSnapshots: Bool = false)
        -> MLXArray
    {
        let h = embedTokens(inputs)
        var attentionMask = MLXFast.ScaledDotProductAttentionMaskMode.none
        if let firstAttentionLayer {
            var attentionCache = cache?[firstAttentionLayer]
            if let list = attentionCache as? CacheList { attentionCache = list[0] }
            attentionMask = createAttentionMask(h: h, cache: attentionCache)
        }
        let ssmMask = firstLinearLayer.flatMap {
            createSSMMask(h: h, cache: cache?[$0] as? MambaCache)
        }

        var streams = broadcast(
            h[0..., 0..., .newAxis, 0...], to: [h.dim(0), h.dim(1), streamCount, h.dim(2)])
        if usesStreamKernel, MistralLarge5StreamKernel.canRun(streams) {
            var pending: MistralLarge5PendingWrite?
            for (i, layer) in layers.enumerated() {
                (streams, pending) = layer.fused(
                    streams, pending: pending, attentionMask: attentionMask, ssmMask: ssmMask,
                    cache: cache?[i], keepsSnapshots: keepsSnapshots)
            }
            let readout = readoutReads(streams.dtype)
            return MistralLarge5StreamKernel.run(
                streams: streams, updates: pending?.updates ?? [],
                write: pending?.residual.writeFactors, reads: readout
            ).1[0]
        }
        for (i, layer) in layers.enumerated() {
            streams = layer(
                streams, attentionMask: attentionMask, ssmMask: ssmMask, cache: cache?[i],
                keepsSnapshots: keepsSnapshots)
        }
        return wideResidualReadout.read(streams, norm: norm)
    }
}

// MARK: - Model

/// The `mistral_large5` text model (NemoChonk-Nano-95B-A7B): a hybrid of gated DeltaProduct
/// linear attention and NoPE sparse multi-query attention over three wide residual streams,
/// with a 512-expert latent shortcut MoE. It loads the language model of a checkpoint and
/// leaves its Pixtral vision encoder and its MTP head out (the MTP head loads as
/// ``MistralLarge5MTPDraftModel``).
public final class MistralLarge5Model: Module, LLMModel, KVCacheDimensionProvider {
    public var kvCacheStart: KVCacheStart { .deferred }

    /// The configuration of the checkpoint.
    public let configuration: MistralLarge5Configuration

    /// The vocabulary size.
    public let vocabularySize: Int

    /// The key and value heads of an attention block, for every block.
    public let kvHeads: [Int]

    @ModuleInfo(key: "model") var model: MistralLarge5ModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ configuration: MistralLarge5Configuration) {
        self.configuration = configuration
        let text = configuration.textConfig
        vocabularySize = text.vocabularySize
        kvHeads = Array(repeating: text.kvHeads, count: text.hiddenLayers)
        _model.wrappedValue = MistralLarge5ModelInner(text)
        if !text.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        }
        super.init()
    }

    public var loraLayers: [Module] { model.layers }

    /// The logits of normalized hidden rows: the LM head over float32 rows when the
    /// configuration asks for it (`unemb_logits_in_fp32`).
    /// The logits of `hidden`, in float32 when the configuration asks for it
    /// (`unemb_logits_in_fp32`).
    ///
    /// The reference reads the head with float32 rows. The 8-bit head reads float32 rows
    /// approximately 40% slower than rows in their own dtype (2.4 ms against 1.7 ms of a decode
    /// step of NemoChonk), thus the default reads the rows in their own dtype and casts the
    /// logits.
    ///
    /// - Parameters:
    ///   - hidden: The normalized hidden rows.
    ///   - inputPrecision: `true` reads the head with float32 rows, as the reference does.
    func logits(of hidden: MLXArray, inputPrecision: Bool = false) -> MLXArray {
        let float32 = configuration.textConfig.logitsInFloat32
        let h = inputPrecision && float32 ? hidden.asType(.float32) : hidden
        let logits = headLogits(h)
        return float32 ? logits.asType(.float32) : logits
    }

    private func headLogits(_ h: MLXArray) -> MLXArray {
        if let lmHead { return lmHead(h) }
        return model.embedTokens.asLinear(h)
    }

    /// The target's token embedding, which the MTP head reads.
    var tokenEmbedding: Embedding { model.embedTokens }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(of: model(inputs, cache: cache))
    }

    /// The logits of `input` and, when `state` asks for the drafter state, the hidden rows
    /// under `mtpLastHiddenStatesKey`. A verify that asks for the snapshot slots keeps the
    /// state of each GDP block after each token, so that
    /// `rewindSpeculativePromptCache(_:numTokens:)` rewinds its rejected drafts in place.
    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        forward(input, cache: cache, state: state, lastTokenOnly: false)
    }

    /// The logits of the last token of `input`; a call that asks for the drafter state
    /// projects every row.
    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        forward(input, cache: cache, state: state, lastTokenOnly: true)
    }

    private func forward(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?, lastTokenOnly: Bool
    ) -> LMOutput {
        let emitsDrafterState = state?[mtpEmitFlagKey] ?? false
        let hidden = model(
            input.tokens, cache: cache,
            keepsSnapshots: emitsDrafterState && (state?[mtpVerifyKeepsSnapshotsKey] ?? false))
        let projected =
            lastTokenOnly && !emitsDrafterState ? hidden[0..., (-1)..., 0...] : hidden
        let logits = logits(of: projected)
        guard emitsDrafterState else { return LMOutput(logits: logits) }
        var emitted = state ?? LMOutput.State()
        emitted[mtpLastHiddenStatesKey] = hidden
        // The MTP head keeps a cache of its own and reads no target K/V.
        emitted[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: logits, state: emitted)
    }

    /// One cache per block: a `MambaCache` for a GDP block, a `KVCacheSimple` for an attention
    /// block, and a `CacheList` of the K/V cache and the indexer key cache for an attention
    /// block with an indexer. These are two ``MistralLarge5KVCache``s, or two `KVCacheSimple`s
    /// when `parameters` set a KV cache plan (`kvBits`, a KV scheme or a capacity), which
    /// converts only `KVCacheSimple`s.
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        let usesPlan = (try? parameters?.resolvedKVCacheConfiguration()) != nil
        return model.layers.map { $0.makeCache(usesPlan: usesPlan) }
    }

    /// The MTP head, the vision encoder and its projector, which this text model never reads.
    public var excludedCheckpointNamespaces: [String] {
        MistralLarge5Checkpoint.excludedNamespaces
    }

    /// Strips the `language_model` prefix from the tensors and from the per-layer quantization.
    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        try checkpoint.mapNames(using: MistralLarge5Checkpoint.textNameMapping)
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(ModelCheckpoint(weights: weights)).weights
    }
}

extension MistralLarge5Model {
    /// The `[THINK]` / `[/THINK]` reasoning of the `mistral_large5` chat template.
    public var reasoningConfig: ReasoningConfig? { .mistralLarge5 }
}

extension ReasoningConfig {
    /// The reasoning protocol of `mistral_large5` (NemoChonk): the model opens `[THINK]` itself
    /// after `[/INST]` and closes it with `[/THINK]`. Neither marker is a special token, so both
    /// reach the detokenized text.
    ///
    /// The template has no off switch: `enable_thinking: false`, and a `reasoning_effort` of
    /// `none` or `minimal`, all render `reasoning_effort: low`, and at `low` the model still
    /// writes a short `[THINK]` block. Thinking is thus `alwaysOn`; a caller lowers its effort
    /// through the `reasoning_effort` template value.
    ///
    /// A tool call may open before `[/THINK]`, so `[TOOL_CALLS]` also ends a reasoning span.
    /// The template writes the `reasoning_content` of a past turn back inside `[THINK]` and
    /// `[/THINK]`, where the model wrote it, so the history replays the reasoning and a later
    /// round extends the prompt cache.
    public static let mistralLarge5 = ReasoningConfig(
        startDelimiter: "[THINK]", endDelimiter: "[/THINK]", promptStrategy: .alwaysOn,
        implicitEndDelimiters: ["[TOOL_CALLS]"], replaysReasoningIntoHistory: true,
        replaysUnclosedReasoningIntoHistory: true)
}

extension MistralLarge5Model: SpeculativeCacheRewindModel {
    /// The drafts of the longest verify whose rejected tokens the model rewinds in place.
    public var maximumNativeTargetCacheRewind: Int { GatedDeltaDecodeKernel.mostRewoundTokens }
}

/// The checkpoint names of a `mistral_large5` checkpoint.
enum MistralLarge5Checkpoint {
    /// The namespaces the text model never reads: the MTP head and the vision encoder.
    static let excludedNamespaces = [
        "language_model.mtp", "mtp", "vision_tower", "multi_modal_projector",
    ]

    /// The names of the text model: the excluded namespaces dropped and the mlx-vlm
    /// `language_model` wrapper removed.
    static let textNameMapping = CheckpointNameMapping(
        excludedNamespaces.map { .excludePrefix($0) } + [
            .replacePrefix("language_model", with: "")
        ])
}
