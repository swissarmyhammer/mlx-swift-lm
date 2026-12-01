// Copyright © 2026 Apple Inc.
//
// One Metal kernel for the inject of a block output into the hyper-connection
// streams and the grouped RMS norm of the next hyper connection that reads
// them (task ^p5q2wv9).
//
// A `qwen4_exp` decoder layer adds the output of each block to each of its
// hyper-connection streams, scaled per stream:
// `streams = hyper + broadcast(block) * scales`. The next hyper connection
// then norms each stream on its own with a unit weight and scales the norm by
// a weight of the full width (`hc_norm`, `Qwen4ExpGroupedRMSNorm`). MLX runs
// the inject, the norm and the weight as three dispatches, and `compile` does
// not fuse them, because the norm is a primitive of its own. This kernel
// writes the streams and their norm in one dispatch.
//
// The kernel gives the SAME BITS as the MLX operations:
//
//  - The product `block * scale` rounds in the dtype `T`, then the sum
//    `hyper + product` rounds in `T`, as the MLX `Multiply` and `Add` do,
//    and the norm reads those rounded streams.
//  - One threadgroup norms one stream of one row, with the threads, the
//    `fma` and the reduction of the MLX RMS norm (`RMSNormRowKernel`; see
//    the notes of `ResidualRMSNormKernel.swift`).
//  - The unit weight of the norm leaves `T(x * inverse)` as it is, in every
//    order the fast math of the MLX kernel can take, and the full-width weight
//    then multiplies it in `T`, as the MLX `Multiply` does.
//
// Tests/MLXLMTests/HyperConnectionInjectNormKernelTests.swift compares the
// bits.

import Foundation
import MLX

/// The inject of a block output into the hyper-connection streams and the
/// grouped RMS norm of those streams, in one Metal kernel.
///
/// For each row it writes `streams = hyper + broadcast(block) * scales`,
/// rounded in the dtype of the operands, and
/// `normed = T(rmsNorm(stream, unit)) * weight` for each stream, with the bits
/// of those MLX operations.
package struct HyperConnectionInjectNormKernel {

    /// The index of the streams among the outputs of the kernel.
    private static let streamsOutput = 0

    /// The index of the normed streams among the outputs of the kernel.
    private static let normedOutput = 1

    /// The kernel body. Threadgroup `y` norms stream `y % STREAMS` of row
    /// `y / STREAMS`, which is also the place of its scale.
    private static let source = """
        constexpr int perThread = PER_THREAD;
        constexpr int passWidth = THREADS * perThread;
        constexpr int passes = (WIDTH + passWidth - 1) / passWidth;

        uint threadIndex = thread_position_in_threadgroup.x;
        uint simdLane = thread_index_in_simdgroup;
        uint simdGroup = simdgroup_index_in_threadgroup;
        uint streamRow = threadgroup_position_in_grid.y;
        size_t streamStart = size_t(streamRow) * WIDTH;
        size_t blockStart = size_t(streamRow / STREAMS) * WIDTH;
        size_t weightStart = size_t(streamRow % STREAMS) * WIDTH;
        T scale = scales[streamRow];

        T rowStreams[passes][perThread];
        float squares = 0;
        for (int p = 0; p < passes; p++) {
            for (int i = 0; i < perThread; i++) {
                int d = p * passWidth + int(threadIndex) * perThread + i;
                if (d < WIDTH) {
                    T scaled = block[blockStart + d] * scale;
                    T injected = hyper[streamStart + d] + scaled;
                    rowStreams[p][i] = injected;
                    streams[streamStart + d] = injected;
                    float x = static_cast<float>(injected);
                    squares = fma(x, x, squares);
                }
            }
        }
        """ + RMSNormRowKernel.inverseSource + """

            for (int p = 0; p < passes; p++) {
                for (int i = 0; i < perThread; i++) {
                    int d = p * passWidth + int(threadIndex) * perThread + i;
                    if (d < WIDTH) {
                        float x = static_cast<float>(rowStreams[p][i]);
                        normed[streamStart + d] =
                            static_cast<T>(x * inverse) * weight[weightStart + d];
                    }
                }
            }
            """

    /// The numbers of one stream.
    private let streamWidth: Int

    /// The threads of one threadgroup, the threads the MLX RMS norm
    /// dispatches for a row of ``streamWidth`` numbers.
    private let threads: Int

    /// The kernel of the stream width and the epsilon. Its header holds both,
    /// thus a call names only the dtype and the stream count.
    private let kernel: MLXFast.MLXFastKernel

    /// The kernel of a stream width and an epsilon, or `nil` for an empty
    /// stream.
    ///
    /// - Parameters:
    ///   - streamWidth: The numbers of one stream, the hidden width.
    ///   - eps: The epsilon of the norm.
    package init?(streamWidth: Int, eps: Float) {
        guard streamWidth > 0 else { return nil }
        self.streamWidth = streamWidth
        self.threads = RMSNormRowKernel.threads(width: streamWidth)
        self.kernel = MLXFast.metalKernel(
            name: RMSNormRowKernel.name(
                "hyper_connection_inject_norm", width: streamWidth, eps: eps),
            inputNames: ["block", "hyper", "scales", "weight"],
            outputNames: ["streams", "normed"], source: Self.source,
            header: RMSNormRowKernel.header(width: streamWidth, eps: eps))
    }

    /// The streams after the inject of `block` and their grouped RMS norm,
    /// with the bits of the op path, or `nil` when the kernel cannot read
    /// them.
    ///
    /// The kernel runs when the default device is the GPU, the operands hold
    /// one float dtype, `block` ends in the stream width, `scales` has the
    /// leading axes of `block` and one scale for each stream, `hyper` holds
    /// those streams, and `weight` spans every stream.
    ///
    /// - Parameters:
    ///   - block: The block output, shape `[..., streamWidth]`.
    ///   - hyper: The streams, shape `[..., streams * streamWidth]`.
    ///   - scales: The inject scales, shape `[..., streams]`.
    ///   - weight: The weight of the norm, shape `[streams * streamWidth]`.
    /// - Returns: The streams and their norm, each the shape of `hyper`, or
    ///   `nil`.
    package func callAsFunction(
        block: MLXArray, into hyper: MLXArray, scales: MLXArray, weight: MLXArray
    ) -> (streams: MLXArray, normed: MLXArray)? {
        let dtype = hyper.dtype
        let leading = Array(block.shape.dropLast())
        guard RMSNormRowKernel.runs(dtype), block.ndim > 0, block.shape.last == streamWidth,
            scales.ndim == block.ndim, Array(scales.shape.dropLast()) == leading,
            let streamCount = scales.shape.last, streamCount > 0, scales.size > 0,
            hyper.shape == leading + [streamCount * streamWidth],
            weight.shape == [streamCount * streamWidth],
            [block, scales, weight].allSatisfy({ $0.dtype == dtype })
        else { return nil }
        let results = kernel(
            [block, hyper, scales, weight],
            template: [("T", dtype), ("STREAMS", streamCount)],
            grid: (threads, scales.size, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [hyper.shape, hyper.shape],
            outputDTypes: [dtype, dtype])
        return (results[Self.streamsOutput], results[Self.normedOutput])
    }
}
