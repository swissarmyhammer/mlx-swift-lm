// Copyright © 2026 Apple Inc.

// Port of the `qwen4_exp` hyper connections of mlx-lm bf0446b
// (`mlx_lm/models/qwen4_exp/layers.py`: `GatedResidual`, `_inject`).

import Foundation
import MLX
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

    /// The block-inject scale is `injectGain * sigmoid(row / streamCount)`.
    private static let injectGain: Float = 2

    /// Creates a hyper connection of random weight.
    ///
    /// - Parameters:
    ///   - hiddenSize: `hidden_size`, the width of one stream.
    ///   - streamCount: `hc_count`.
    ///   - lowRank: `hc_lowrank`.
    ///   - eps: `rms_norm_eps`.
    ///   - combinesBlock: `use_combine`: true in the decoder layers, false in the final mixer.
    public init(hiddenSize: Int, streamCount: Int, lowRank: Int, eps: Float, combinesBlock: Bool) {
        self.hiddenSize = hiddenSize
        self.streamCount = streamCount
        self.lowRank = lowRank
        self.combinesBlock = combinesBlock
        let width = hiddenSize * streamCount
        let downRows = lowRank + (combinesBlock ? streamCount : 0)
        _hcNorm.wrappedValue = Qwen4ExpGroupedRMSNorm(
            dimensions: width, groupSize: hiddenSize, eps: eps)
        _inputMixWeightDown.wrappedValue = Linear(width, downRows, bias: false)
        _inputMixWeightUp.wrappedValue = Linear(lowRank, width, bias: false)
        super.init()
    }

    /// The block input: a gated mean of the normalized streams.
    ///
    /// - Parameter hyper: the streams, `[B, S, streamCount * hiddenSize]`.
    /// - Returns: `[B, S, hiddenSize]`.
    public func mixed(_ hyper: MLXArray) -> MLXArray {
        let normed = hcNorm(hyper)
        return mix(normed, down: inputMixWeightDown(normed))
    }

    /// The block input and the scale of the block output for each stream.
    ///
    /// - Parameter hyper: the streams, `[B, S, streamCount * hiddenSize]`.
    /// - Returns: the block input, `[B, S, hiddenSize]`, and the inject scales,
    ///   `[B, S, streamCount]`, for ``inject(_:into:scales:)``.
    public func mixedWithInject(_ hyper: MLXArray) -> (mixed: MLXArray, inject: MLXArray) {
        precondition(combinesBlock, "a hyper connection without the combine has no inject")
        let normed = hcNorm(hyper)
        let down = inputMixWeightDown(normed)
        let inject = Self.injectGain * sigmoid(down[.ellipsis, lowRank...] / Float(streamCount))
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
        let scaled = block[.ellipsis, .newAxis, 0...] * scales[.ellipsis, .newAxis]
        return hyper + scaled.reshaped(block.shape.dropLast() + [-1])
    }

    /// The gated mean of the normalized streams, from the mix rows of `down`.
    private func mix(_ normed: MLXArray, down: MLXArray) -> MLXArray {
        let low = silu(down[.ellipsis, ..<lowRank] / Float(streamCount))
        let weights = sigmoid(inputMixWeightUp(low))
        return (weights.splitStreams(streamCount) * normed.splitStreams(streamCount)).mean(
            axis: -2)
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
}
