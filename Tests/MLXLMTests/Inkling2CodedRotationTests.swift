// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// Uniform values in `-1 ... 1`, for the tests of the coded kernels.
func randomArray(_ shape: [Int], using generator: inout SeededGenerator) -> MLXArray {
    MLXArray(
        (0 ..< shape.reduce(1, *)).map { _ in Float.random(in: -1 ... 1, using: &generator) },
        shape)
}

/// The largest difference, relative to the largest expected value.
func codedError(_ actual: MLXArray, _ expected: MLXArray) -> Float {
    (abs(actual.asType(.float32) - expected).max() / abs(expected).max()).item(Float.self)
}

@Suite(.serialized)
struct Inkling2CodedRotationTests {

    /// An orthogonal basis: the reflection `I - 2vvᵀ` and random signs.
    private static func rotation(
        blocks: Int, width: Int, using generator: inout SeededGenerator
    ) -> Inkling2CodedRotation {
        let v = randomArray([blocks, 1], using: &generator)
        let mix = MLXArray.identity(blocks) - 2 * matmul(v, v.T) / (v * v).sum()
        return Inkling2CodedRotation(
            signs: sign(randomArray([width], using: &generator)), mix: mix)
    }

    @Test(
        "Rotating the input stands in for rotating the matrix back",
        arguments: [(9, 128), (9, 256), (3, 1024)])
    func rotation(blocks: Int, size: Int) {
        var generator = SeededGenerator(seed: 11)
        let width = blocks * size
        let rotation = Self.rotation(blocks: blocks, width: width, using: &generator)
        let x = randomArray([3, width], using: &generator)
        let coded = randomArray([8, width], using: &generator)

        // The format's own order: the transposed mix, the Hadamard transform, then the signs.
        let mixed = matmul(rotation.mix.T, coded.reshaped(8, blocks, size)).reshaped(8, width)
        let restored = SignedBlockHadamard(blockSize: size).inverse(mixed, signs: rotation.signs)

        #expect(codedError(matmul(rotation(x), coded.T), matmul(x, restored.T)) < 1e-5)
        #expect(codedError(rotation.inverse(coded, outputDType: .float32), restored) < 1e-5)
        #expect(rotation(x.asType(.bfloat16)).dtype == .float16)
    }
}
