// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The orthogonal input basis of coded matrices: signs and a Hadamard transform of each block of
/// the input, then an orthogonal mix of the blocks.
///
/// Matrices that read one input share one basis, so rotating the input once stands in for
/// rotating every decoded matrix back.
final class Inkling2CodedRotation: Module {
    /// float32, one ±1 per input.
    let signs: MLXArray
    /// float32 `[blocks, blocks]`, orthogonal.
    let mix: MLXArray

    init(signs: MLXArray, mix: MLXArray) {
        self.signs = signs
        self.mix = mix
        super.init()
    }

    /// `x`, shaped `[..., D]`, in the basis of the coded weights: float32 for float32, and
    /// float16 for the 16-bit types, whose three more bits of fraction the products keep.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        rotate(x, by: Self.forward, outputDType: x.dtype == .float32 ? .float32 : .float16)
    }

    /// Rows `[..., D]` in the basis of the coded weights back in the basis of the inputs.
    func inverse(_ x: MLXArray, outputDType: DType) -> MLXArray {
        rotate(x, by: Self.inverse, outputDType: outputDType)
    }

    private func rotate(
        _ x: MLXArray, by kernel: MLXFast.MLXFastKernel, outputDType: DType
    ) -> MLXArray {
        let (blocks, width) = (mix.dim(0), x.dim(-1))
        preconditionOnResults(
            width.isMultiple(of: blocks * metalSimdWidth)
                && SignedBlockHadamard.isValidBlockSize(width / blocks),
            "a rotation takes a power of two inputs a block, at least one a lane")
        let threads = blocks * metalSimdWidth
        return kernel(
            [x, signs, mix],
            template: [("BLOCKS", blocks), ("N", width / blocks), ("OUT", outputDType)],
            grid: (threads, x.size / width, 1), threadGroup: (threads, 1, 1),
            outputShapes: [x.shape],
            outputDTypes: [outputDType])[0]
    }

    /// One threadgroup a row: each simdgroup transforms one block, then mixes one block of the
    /// output.
    private static let forward = MLXFast.metalKernel(
        name: "inkling2_coded_rotation", inputNames: ["x", "signs", "mix"],
        outputNames: ["out"],
        source: """
            constexpr int R = N / 32;
            const uint lane = thread_index_in_simdgroup;
            const uint block = simdgroup_index_in_threadgroup;
            const size_t row = size_t(threadgroup_position_in_grid.y) * BLOCKS * N;
            threadgroup float blocks[BLOCKS * N];
            float v[R];
            #pragma clang loop unroll(full)
            for (int r = 0; r < R; r++) {
                const uint c = block * N + r * 32 + lane;
                v[r] = float(x[row + c]) * signs[c];
            }
            hadamard_butterflies<32>(v, lane);
            #pragma clang loop unroll(full)
            for (int r = 0; r < R; r++) {
                blocks[block * N + r * 32 + lane] = v[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float scale = 1.0f / metal::precise::sqrt(float(N));
            #pragma clang loop unroll(full)
            for (int r = 0; r < R; r++) {
                const uint c = r * 32 + lane;
                float sum = 0.0f;
                for (int b = 0; b < BLOCKS; b++) {
                    sum += mix[block * BLOCKS + b] * blocks[b * N + c];
                }
                out[row + block * N + c] = OUT(sum * scale);
            }
            """,
        header: signedBlockHadamardHeader)

    /// One threadgroup a row: each simdgroup mixes one block and transforms it.
    private static let inverse = MLXFast.metalKernel(
        name: "inkling2_coded_rotation_inverse", inputNames: ["x", "signs", "mix"],
        outputNames: ["out"],
        source: """
            constexpr int R = N / 32;
            const uint lane = thread_index_in_simdgroup;
            const uint block = simdgroup_index_in_threadgroup;
            const size_t row = size_t(threadgroup_position_in_grid.y) * BLOCKS * N;
            float v[R];
            #pragma clang loop unroll(full)
            for (int r = 0; r < R; r++) {
                v[r] = 0.0f;
                for (int b = 0; b < BLOCKS; b++) {
                    v[r] += mix[b * BLOCKS + block] * float(x[row + b * N + r * 32 + lane]);
                }
            }
            hadamard_butterflies<32>(v, lane);
            const float scale = 1.0f / metal::precise::sqrt(float(N));
            #pragma clang loop unroll(full)
            for (int r = 0; r < R; r++) {
                const uint c = block * N + r * 32 + lane;
                out[row + c] = OUT(v[r] * scale * signs[c]);
            }
            """,
        header: signedBlockHadamardHeader)
}
