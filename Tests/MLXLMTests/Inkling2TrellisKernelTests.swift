// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// The trellis kernels against a decoder that follows the format one weight at a time.
///
/// Every byte string is a valid matrix, so random bytes and a random codebook cover the format
/// without an encoder.
@Suite(.serialized)
struct Inkling2TrellisKernelTests {

    /// Two rings of tiles, the least that tells one ring from the next.
    private static let columns = 1152
    /// Two bands of rows.
    private static let rows = 64
    private static let blocks = 9
    private static let softcaps: [Float] = [4, 25]
    private static var routed: MLXArray {
        MLXArray([0, 1, 2, 3, 4, 2, 0, 4] as [UInt32], [2, 4])
    }
    private static let precisions: [(DType, Float)] = [
        (.float32, 1e-5), (.bfloat16, 0.03), (.float16, 0.01),
    ]

    /// Made-up matrices of one projection: one expert of each rate.
    private struct Projection {
        let tensors: Inkling2TrellisExpertTensors
        /// float32 `[E, rows, columns]`, decoded on the CPU.
        let decoded: MLXArray

        init(rows: Int, columns: Int, using generator: inout SeededGenerator) {
            let rates = Array(Inkling2TrellisFormat.rates)
            let codebook: [Int8] = (0 ..< 4096).map { _ in
                .random(in: -127 ... 127, using: &generator)
            }
            var bytes: [UInt8] = []
            var layout: [UInt32] = []
            var weights: [Float] = []
            let scales = (0 ..< rates.count * rows).map { _ in
                Float(Float16.random(in: 0.01 ... 0.05, using: &generator))
            }
            for (expert, rate) in rates.enumerated() {
                layout += [UInt32(rate), UInt32(bytes.count)]
                let count = Inkling2TrellisFormat.byteCount(
                    rows: rows, columns: columns, rate: rate)
                let matrix: [UInt8] = (0 ..< count).map { _ in
                    .random(in: .min ... .max, using: &generator)
                }
                bytes += matrix
                for row in 0 ..< rows {
                    weights += decodeRow(
                        row, of: matrix, columns: columns, rate: rate, codebook: codebook
                    ).map { $0 * scales[expert * rows + row] }
                }
            }
            tensors = Inkling2TrellisExpertTensors(
                payload: MLXArray(Data(bytes), [bytes.count / 4], dtype: .uint32),
                layout: MLXArray(layout, [rates.count, 2]),
                scales: MLXArray(scales, [rates.count, rows]).asType(.float16),
                codewords: inkling2TrellisCodewords(MLXArray(codebook, [codebook.count / 4, 4])))
            decoded = MLXArray(weights, [rates.count, rows, columns])
        }
    }

    /// One row of a coded matrix, from the bits of its rings.
    private static func decodeRow(
        _ row: Int, of matrix: [UInt8], columns: Int, rate: Int, codebook: [Int8]
    ) -> [Float] {
        let planes = [4: [8], 5: [8, 2], 6: [8, 4], 7: [8, 4, 2], 8: [16]][rate]!
        let (band, line) = row.quotientAndRemainder(dividingBy: 32)
        let tiles = columns / 64
        let tileBits = 16 * rate
        var weights: [Float] = []
        for ring in 0 ..< tiles / 9 {
            var bits: [Int] = []
            for tile in 0 ..< 9 {
                var plane = (band * tiles + ring * 9 + tile) * 32 * tileBits / 8
                for width in planes {
                    let entry = plane + line * width
                    let word = min(width, 4)
                    for byte in 0 ..< width {
                        // Bytes are reversed within a word.
                        let value = matrix[entry + byte / word * word + word - 1 - byte % word]
                        bits += (0 ..< 8).map { Int(value >> (7 - $0)) & 1 }
                    }
                    plane += 32 * width
                }
            }
            for end in stride(from: rate, through: bits.count, by: rate) {
                let state = (end - 16 ..< end).reduce(0) {
                    $0 << 1 | bits[($1 + bits.count) % bits.count]
                }
                var h = state ^ (state >> 8)
                h = h * 0x88b5 & 0xffff
                h ^= h >> 7
                h = h * 0xdb2d & 0xffff
                h ^= h >> 9
                weights += (0 ..< 4).map { c in
                    let entry = Float(codebook[(h & 1023) * 4 + (c + h >> 14) % 4]) / 36
                    return h >> (10 + c) & 1 == 1 ? -entry : entry
                }
            }
        }
        return weights
    }

    /// An orthogonal basis: the reflection `I - 2vvᵀ` and random signs.
    private static func rotation(width: Int, using generator: inout SeededGenerator)
        -> Inkling2TrellisRotation
    {
        let v = (0 ..< blocks).map { _ in Float.random(in: -1 ... 1, using: &generator) }
        let norm = v.reduce(0) { $0 + $1 * $1 }
        let mix = (0 ..< blocks * blocks).map { i -> Float in
            let (a, b) = i.quotientAndRemainder(dividingBy: blocks)
            return (a == b ? 1 : 0) - 2 * v[a] * v[b] / norm
        }
        let signs = (0 ..< width).map { _ in Bool.random(using: &generator) ? Float(1) : -1 }
        return Inkling2TrellisRotation(
            signs: MLXArray(signs), mix: MLXArray(mix, [blocks, blocks]))
    }

    /// The largest difference, relative to the largest expected value.
    private static func error(_ actual: MLXArray, _ expected: MLXArray) -> Float {
        (abs(actual.asType(.float32) - expected).max() / abs(expected).max()).item(Float.self)
    }

    private static func random(_ shape: [Int], using generator: inout SeededGenerator) -> MLXArray {
        MLXArray(
            (0 ..< shape.reduce(1, *)).map { _ in Float.random(in: -1 ... 1, using: &generator) },
            shape)
    }

    @Test(
        "The gate and up kernel computes what the decoded matrices of every rate compute",
        arguments: precisions)
    func gateUp(dtype: DType, tolerance: Float) {
        var generator = SeededGenerator(seed: 7)
        let experts = Projection(rows: 2 * Self.rows, columns: Self.columns, using: &generator)
        let x = Self.random([2, Self.columns], using: &generator).asType(dtype)

        let activations = inkling2TrellisExpertGateUp(
            x, experts: experts.tensors, indices: Self.routed, softcaps: MLXArray(Self.softcaps))

        let dots = matmul(
            experts.decoded[Self.routed], x.asType(.float32)[0..., .newAxis, 0..., .newAxis])
        let (gate, up) = (dots[0..., 0..., ..<Self.rows, 0], dots[0..., 0..., Self.rows..., 0])
        let expected =
            tanh(gate / Self.softcaps[0]) * Self.softcaps[0] * sigmoid(gate)
            * tanh(up / Self.softcaps[1]) * Self.softcaps[1]
        #expect(activations.dtype == dtype)
        #expect(Self.error(activations, expected) < tolerance)
    }

    @Test(
        "The down kernel computes the weighted sums of the decoded matrices of every rate",
        arguments: precisions)
    func down(dtype: DType, tolerance: Float) {
        var generator = SeededGenerator(seed: 9)
        let experts = Projection(rows: Self.rows, columns: Self.columns, using: &generator)
        let activations = Self.random([2, 4, Self.columns], using: &generator).asType(dtype)
        let weights = MLXArray([0.4, 0.3, 0.2, 0.1, 0.1, 0.2, 0.3, 0.4] as [Float], [2, 4])

        let sums = inkling2TrellisExpertDown(
            activations, experts: experts.tensors, indices: Self.routed, weights: weights)

        let outputs = matmul(
            experts.decoded[Self.routed], activations.asType(.float32)[.ellipsis, .newAxis])
        let expected = (outputs[.ellipsis, 0] * weights[.ellipsis, .newAxis]).sum(axis: 1)
        #expect(sums.dtype == dtype)
        #expect(Self.error(sums, expected) < tolerance)
    }

    @Test("Rotating the input stands in for rotating the matrix back")
    func rotation() {
        var generator = SeededGenerator(seed: 11)
        let width = Self.columns
        let rotation = Self.rotation(width: width, using: &generator)
        let x = Self.random([3, width], using: &generator)
        let coded = Self.random([8, width], using: &generator)

        // The format's own order: Qᵀ, the Hadamard transform, then the signs.
        let size = width / Self.blocks
        let mixed = matmul(rotation.mix.T, coded.reshaped(8, Self.blocks, size)).reshaped(8, width)
        let restored = SignedBlockHadamard(blockSize: size).inverse(mixed, signs: rotation.signs)

        #expect(Self.error(matmul(rotation(x), coded.T), matmul(x, restored.T)) < 1e-5)
    }
}
