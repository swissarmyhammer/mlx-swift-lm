// Copyright © 2026 Apple Inc.
//
// Two Metal kernels for the gated mix of the hyper-connection streams.
//
// A `qwen4_exp` hyper connection projects the normed streams down to a low rank, projects that
// up to one gate for each number of each stream, and takes the gated mean of the streams. MLX
// runs that as two quantized matmuls and a chain of casts, sigmoids, products and a reduction,
// each a pass that waits for the one before it.
//
//  - `down` splits each wide row across the SIMD groups of one threadgroup. The MLX matvec gives
//    a threadgroup eight rows, so the few rows of this projection leave most of the GPU idle.
//  - `up` gives each hidden index one SIMD group, which computes the gates of that index in every
//    stream and writes the gated mean. The gates never reach memory.
//
// The layout of both follows the `affine_k8` and `hc_up_mix` kernels of inferrax
// (github.com/erfanzar/inferrax, MIT; see ACKNOWLEDGMENTS.md).
//
// The kernels compute in float32 and round only their outputs, where the operations they replace
// round each step to the dtype of the streams. The results are thus not the same bits, but
// nearer to the exact ones.

import Foundation
import MLX
import MLXNN

/// The gated mix of hyper-connection streams, from a quantized down and a quantized up
/// projection, for the few rows of a decode step or of a speculative verify.
package struct HyperConnectionMixKernel {

    /// The most rows a call takes: a batch of two verifies of the longest draft block. A prefill
    /// gains from the matmuls over many rows.
    ///
    /// A token has the same bits in every call of the kernels, but not in the operations that run
    /// above this limit, so the longest verify must stay within it.
    package static let maxRows = 2 * GatedDeltaDecodeKernel.mostTokens

    /// The SIMD groups that share one row of the down projection.
    private static let downGroups = 8

    /// The SIMD groups of an up threadgroup. Each works on its own.
    private static let upGroups = 4

    /// The gain of an inject scale, `injectGain * sigmoid(row / STREAMS)`.
    package static let injectGain: Float = 2

    /// Threadgroup `(row, token)` computes one number of the projection of one token.
    private static let downSource = """
        uint row = threadgroup_position_in_grid.x;
        uint token = threadgroup_position_in_grid.y;
        uint group = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        constexpr uint part = COLUMNS / GROUPS;
        threadgroup float parts[GROUPS];

        parts[group] = simd_sum(rowPartDot<BITS, GROUP>(
            weight + size_t(row) * (COLUMNS * BITS / 32), scales + size_t(row) * (COLUMNS / GROUP),
            biases + size_t(row) * (COLUMNS / GROUP), x + size_t(token) * COLUMNS,
            group * part, part, lane));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0 && lane == 0) {
            float sum = 0;
            for (uint g = 0; g < GROUPS; g++) { sum += parts[g]; }
            sum /= STREAMS;
            float gate = 1 / (1 + metal::exp(-sum));
            if (row < RANK) {
                low[size_t(token) * RANK + row] = static_cast<T>(sum * gate);
            } else if (row < RANK + STREAMS) {
                inject[size_t(token) * STREAMS + row - RANK] = static_cast<T>(INJECT_GAIN * gate);
            }
        }
        """

    /// SIMD group `(hidden, token)` computes one number of the mix of one token.
    private static let upSource = """
        uint hidden = thread_position_in_grid.x / SIMD_WIDTH;
        uint token = thread_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        float sum = 0;
        for (uint stream = 0; stream < STREAMS; stream++) {
            size_t row = size_t(stream) * WIDTH + hidden;
            float logit = rowDot<BITS, GROUP>(
                weight, scales, biases, row, RANK, low + size_t(token) * RANK, lane);
            sum += static_cast<float>(normed[size_t(token) * STREAMS * WIDTH + row])
                / (1 + metal::exp(-logit));
        }
        if (lane == 0) {
            mixed[size_t(token) * WIDTH + hidden] = static_cast<T>(sum / STREAMS);
        }
        """

    private static let downKernel = MLXFast.metalKernel(
        name: "hyper_connection_mix_down", inputNames: ["x", "weight", "scales", "biases"],
        outputNames: ["low", "inject"], source: downSource,
        header: RowDot.header + "constant float INJECT_GAIN = \(injectGain);\n")

    private static let upKernel = MLXFast.metalKernel(
        name: "hyper_connection_mix_up",
        inputNames: ["low", "normed", "weight", "scales", "biases"],
        outputNames: ["mixed"], source: upSource,
        header: RowDot.header)

    /// The number of streams.
    private let streamCount: Int

    /// The numbers of one stream.
    private let streamWidth: Int

    /// The rank of the mix.
    private let lowRank: Int

    /// The kernels of a hyper connection.
    ///
    /// - Parameters:
    ///   - streamCount: The number of streams.
    ///   - streamWidth: The numbers of one stream, the hidden width.
    ///   - lowRank: The rank of the mix.
    package init(streamCount: Int, streamWidth: Int, lowRank: Int) {
        self.streamCount = streamCount
        self.streamWidth = streamWidth
        self.lowRank = lowRank
    }

    /// The gated mean of `normed` and the inject scales, or `nil` when the kernels cannot read
    /// the operands: more than ``maxRows`` rows, a projection that is not a plain affine one of
    /// 4 or 8 bits, or widths that do not fill the SIMD groups.
    ///
    /// - Parameters:
    ///   - normed: The normed streams, `[..., streamCount * streamWidth]`.
    ///   - down: The projection to the low rank, and to the inject scales when it has
    ///     `streamCount` more rows.
    ///   - up: The projection of the low rank to the gates.
    /// - Returns: The mix, `[..., streamWidth]`, and the inject scales, `[..., streamCount]`,
    ///   which hold nothing when `down` has no rows for them.
    package func callAsFunction(_ normed: MLXArray, down: Linear, up: Linear) -> (
        mixed: MLXArray, inject: MLXArray
    )? {
        let width = streamCount * streamWidth
        let leading = Array(normed.shape.dropLast())
        let rows = leading.reduce(1, *)
        guard Device.defaultDevice().deviceType == .gpu, normed.dim(-1) == width,
            (1 ... Self.maxRows).contains(rows),
            let down = RowDot.Weights(
                down, columns: width, parts: Self.downGroups, dtype: normed.dtype),
            let up = RowDot.Weights(up, columns: lowRank, dtype: normed.dtype),
            up.rows == width, [lowRank, lowRank + streamCount].contains(down.rows)
        else { return nil }

        let shape: [(String, any KernelTemplateArg)] = [
            ("T", normed.dtype), ("STREAMS", streamCount), ("RANK", lowRank),
        ]
        let downThreads = metalSimdWidth * Self.downGroups
        let projected = Self.downKernel(
            [normed] + down.arrays,
            template: shape + down.template() + [("COLUMNS", width), ("GROUPS", Self.downGroups)],
            grid: (down.rows * downThreads, rows, 1), threadGroup: (downThreads, 1, 1),
            outputShapes: [leading + [lowRank], leading + [streamCount]],
            outputDTypes: [normed.dtype, normed.dtype])
        let mixed = Self.upKernel(
            [projected[0], normed] + up.arrays,
            template: shape + up.template() + [("WIDTH", streamWidth)],
            grid: (streamWidth * metalSimdWidth, rows, 1),
            threadGroup: (Self.upGroups * metalSimdWidth, 1, 1),
            outputShapes: [leading + [streamWidth]], outputDTypes: [normed.dtype])
        return (mixed[0], projected[1])
    }
}
