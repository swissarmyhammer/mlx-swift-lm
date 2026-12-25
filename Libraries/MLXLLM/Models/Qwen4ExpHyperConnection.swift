// Copyright © 2026 Apple Inc.

// Port of the `qwen4_exp` hyper connections of mlx-lm bf0446b
// (`mlx_lm/models/qwen4_exp/layers.py`: `GatedResidual`, `_inject`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// A `qwen4_exp` hyper connection: it mixes the streams into one block input and, with the
/// combine, scales that block's output back into each stream.
///
/// The decoder layers use the combine (`attn_hyper_connection`, `mlp_hyper_connection`); the
/// final `hyper_connection_mixer` does not. With the combine, `input_mix_weight_down` holds
/// `lowRank` mix rows and then `streamCount` block-inject rows, which
/// ``Qwen4ExpCheckpoint/mergeBlockInject(_:)`` merges from the checkpoint's
/// `block_inject_weight`, so one matmul gives both.
public final class Qwen4ExpGatedResidual: Module {
    /// The width of one stream.
    public let hiddenSize: Int

    /// The number of streams.
    public let streamCount: Int

    /// The rank of the mix.
    public let lowRank: Int

    /// Whether the down projection also gives the block-inject scales.
    public let combinesBlock: Bool

    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4ExpGroupedRMSNorm
    @ModuleInfo(key: "input_mix_weight_down") var inputMixWeightDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixWeightUp: Linear

    /// Creates a hyper connection of random weight.
    ///
    /// - Parameters:
    ///   - hiddenSize: `hidden_size`, the width of one stream.
    ///   - streamCount: `hc_count`.
    ///   - lowRank: `hc_lowrank`.
    ///   - epsilon: `rms_norm_eps`.
    ///   - combinesBlock: `use_combine`: true in the decoder layers, false in the final mixer.
    public init(
        hiddenSize: Int, streamCount: Int, lowRank: Int, epsilon: Float, combinesBlock: Bool
    ) {
        self.hiddenSize = hiddenSize
        self.streamCount = streamCount
        self.lowRank = lowRank
        self.combinesBlock = combinesBlock
        let width = hiddenSize * streamCount
        let downRows = lowRank + (combinesBlock ? streamCount : 0)
        _hcNorm.wrappedValue = Qwen4ExpGroupedRMSNorm(
            dimensions: width, groupSize: hiddenSize, epsilon: epsilon)
        _inputMixWeightDown.wrappedValue = Linear(width, downRows, bias: false)
        _inputMixWeightUp.wrappedValue = Linear(lowRank, width, bias: false)
        super.init()
    }

    /// The block input: a gated mean of the normalized streams.
    ///
    /// - Parameter hyper: the streams, `[B, S, streamCount * hiddenSize]`.
    /// - Returns: `[B, S, hiddenSize]`.
    public func mixed(_ hyper: MLXArray) -> MLXArray {
        mixed(normed: hcNorm(hyper))
    }

    /// The block input from streams that ``hcNorm`` already normed, as
    /// ``Qwen4ExpHyperStreams/normed(by:)`` gives them.
    ///
    /// - Parameter normed: the normed streams, `[B, S, streamCount * hiddenSize]`.
    /// - Returns: `[B, S, hiddenSize]`.
    func mixed(normed: MLXArray) -> MLXArray {
        if let fused = fusedMix(normed) { return fused.mixed }
        return mix(normed, down: inputMixWeightDown(normed))
    }

    /// The block input and the scale of the block output for each stream.
    ///
    /// - Parameter hyper: the streams, `[B, S, streamCount * hiddenSize]`.
    /// - Returns: the block input, `[B, S, hiddenSize]`, and the inject scales,
    ///   `[B, S, streamCount]`, for ``inject(_:into:scales:)``.
    public func mixedWithInject(_ hyper: MLXArray) -> (mixed: MLXArray, inject: MLXArray) {
        mixedWithInject(normed: hcNorm(hyper))
    }

    /// The block input and the inject scales from streams that ``hcNorm`` already normed, as
    /// ``Qwen4ExpHyperStreams/normed(by:)`` gives them.
    ///
    /// - Parameter normed: the normed streams, `[B, S, streamCount * hiddenSize]`.
    /// - Returns: the block input, `[B, S, hiddenSize]`, and the inject scales,
    ///   `[B, S, streamCount]`.
    func mixedWithInject(normed: MLXArray) -> (mixed: MLXArray, inject: MLXArray) {
        precondition(combinesBlock, "a hyper connection without the combine has no inject")
        if let fused = fusedMix(normed) { return fused }
        let down = inputMixWeightDown(normed)
        let inject =
            HyperConnectionMixKernel.injectGain
            * sigmoid(down[.ellipsis, lowRank...] / Float(streamCount))
        return (mix(normed, down: down), inject)
    }

    /// Adds `block` to every stream of `hyper`, scaled per stream (`_inject`).
    ///
    /// - Parameters:
    ///   - block: the block output, `[B, S, hiddenSize]`.
    ///   - hyper: the streams, `[B, S, streamCount * hiddenSize]`.
    ///   - scales: the inject scales, `[B, S, streamCount]`.
    /// - Returns: the updated streams, of the shape of `hyper`.
    public static func inject(_ block: MLXArray, into hyper: MLXArray, scales: MLXArray)
        -> MLXArray
    {
        let scaled =
            block.expandedDimensions(axis: Qwen4ExpHyperStreams.streamAxis)
            * scales[.ellipsis, .newAxis]
        return hyper + scaled.mergedStreams()
    }

    /// The mix and the inject scales from ``HyperConnectionMixKernel``, or `nil` when it cannot
    /// read the operands or in training: a Metal kernel has no gradient.
    private func fusedMix(_ normed: MLXArray) -> (mixed: MLXArray, inject: MLXArray)? {
        guard !training else { return nil }
        return HyperConnectionMixKernel(
            streamCount: streamCount, streamWidth: hiddenSize, lowRank: lowRank
        )(normed, down: inputMixWeightDown, up: inputMixWeightUp)
    }

    /// The gated mean of the normalized streams, from the mix rows of `down`.
    private func mix(_ normed: MLXArray, down: MLXArray) -> MLXArray {
        let low = silu(down[.ellipsis, ..<lowRank] / Float(streamCount))
        let weights = sigmoid(inputMixWeightUp(low))
        return (weights.splitStreams(streamCount) * normed.splitStreams(streamCount)).mean(
            axis: Qwen4ExpHyperStreams.streamAxis)
    }
}

/// The hyper-connection streams between two blocks: the streams, and the block output not yet
/// injected into them.
///
/// A block output joins the streams in the `hc_norm` that reads them, one
/// ``HyperConnectionInjectNormKernel`` dispatch, so a layer runs no inject of its own before a
/// norm.
struct Qwen4ExpHyperStreams {
    /// The axis of the streams after ``MLXArray/splitStreams(_:)``: the one before the hidden
    /// axis.
    static let streamAxis = -2

    /// The streams before the pending inject, `[B, S, streamCount * hiddenSize]`.
    private let hyper: MLXArray

    /// The block output not yet injected, `[B, S, hiddenSize]`, and its inject scales,
    /// `[B, S, streamCount]`, or `nil`.
    private let pending: (block: MLXArray, scales: MLXArray)?

    /// The streams with no pending inject.
    ///
    /// - Parameter hyper: the streams, `[B, S, streamCount * hiddenSize]`.
    init(_ hyper: MLXArray) {
        self.hyper = hyper
        self.pending = nil
    }

    /// The streams of ``Qwen4ExpGatedResidual/inject(_:into:scales:)``, whose inject the next
    /// norm runs.
    ///
    /// - Parameters:
    ///   - hyper: the streams, `[B, S, streamCount * hiddenSize]`.
    ///   - block: the block output, `[B, S, hiddenSize]`.
    ///   - scales: the inject scales, `[B, S, streamCount]`.
    init(_ hyper: MLXArray, injecting block: MLXArray, scales: MLXArray) {
        self.hyper = hyper
        self.pending = (block, scales)
    }

    /// The tokens of the streams, `S`.
    var tokenCount: Int { hyper.dim(1) }

    /// The streams, with the pending inject applied.
    var streams: MLXArray {
        pending.map { Qwen4ExpGatedResidual.inject($0.block, into: hyper, scales: $0.scales) }
            ?? hyper
    }

    /// The streams and their norm by `norm`, in one kernel when an inject is pending.
    ///
    /// - Parameter norm: the `hc_norm` that reads the streams.
    /// - Returns: the streams and their norm.
    func normed(by norm: Qwen4ExpGroupedRMSNorm) -> (streams: MLXArray, normed: MLXArray) {
        guard let pending else { return (hyper, norm(hyper)) }
        return norm.normalizingInject(of: pending.block, into: hyper, scales: pending.scales)
    }
}

extension Qwen4ExpGroupedRMSNorm {
    /// The streams after the inject of `block` and their norm, as
    /// ``Qwen4ExpGatedResidual/inject(_:into:scales:)`` and this norm give them, in one
    /// ``HyperConnectionInjectNormKernel`` dispatch when it can.
    ///
    /// Operands the kernel cannot read take the op path, and so does training: a Metal kernel
    /// has no gradient.
    ///
    /// - Parameters:
    ///   - block: the block output, `[B, S, groupSize]`.
    ///   - hyper: the streams, `[B, S, streamCount * groupSize]`.
    ///   - scales: the inject scales, `[B, S, streamCount]`.
    /// - Returns: the streams and their norm.
    func normalizingInject(of block: MLXArray, into hyper: MLXArray, scales: MLXArray) -> (
        streams: MLXArray, normed: MLXArray
    ) {
        if !training,
            let kernel = HyperConnectionInjectNormKernel(streamWidth: groupSize, eps: epsilon),
            let fused = kernel(block: block, into: hyper, scales: scales, weight: weight)
        {
            return fused
        }
        let streams = Qwen4ExpGatedResidual.inject(block, into: hyper, scales: scales)
        return (streams, self(streams))
    }
}

extension MLXArray {
    /// Splits the last axis of `qwen4_exp` hyper-connection streams into
    /// `[streamCount, hiddenSize]`.
    ///
    /// - Parameter streamCount: the number of streams.
    /// - Returns: the array with one more axis.
    func splitStreams(_ streamCount: Int) -> MLXArray {
        reshaped(shape.dropLast() + [streamCount, -1])
    }

    /// Joins the stream axis and the hidden axis of `qwen4_exp` hyper-connection streams, the
    /// inverse of ``splitStreams(_:)``.
    ///
    /// - Returns: the array with one axis less.
    func mergedStreams() -> MLXArray {
        reshaped(Array(shape[..<(ndim + Qwen4ExpHyperStreams.streamAxis)]) + [-1])
    }
}
