// Copyright © 2026 Apple Inc.
//
// Tests for ``HyperConnectionMixKernel``. The kernel rounds only its outputs, so it does not give
// the bits of the operations it replaces: these tests hold it to the float32 operations instead.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct HyperConnectionMixKernelTests {

    /// The sizes of Qwen4-35B-A3B: four streams of 2048 numbers and a mix of rank 256.
    private static let streamCount = 4
    private static let streamWidth = 2048
    private static let lowRank = 256

    private static let kernel = HyperConnectionMixKernel(
        streamCount: streamCount, streamWidth: streamWidth, lowRank: lowRank)

    /// The largest error of an output of each dtype. The outputs lie within 2 of zero, where one
    /// unit in the last place of bfloat16 is 2^-7.
    private static func tolerance(_ dtype: DType) -> Float {
        dtype == .float32 ? 1e-4 : 1.0 / 128
    }

    /// A quantized projection of random weights whose scales and biases have `dtype`.
    private static func projection(
        _ columns: Int, _ rows: Int, bits: Int = 4, dtype: DType, seed: UInt64
    ) -> QuantizedLinear {
        let weight = MLXRandom.normal([rows, columns], key: MLXRandom.key(seed)) * 0.05
        let linear = QuantizedLinear(
            weight: weight.asType(dtype), bias: nil, groupSize: 64, bits: bits)
        eval(linear)
        return linear
    }

    private static func down(
        rows: Int = lowRank + streamCount, bits: Int = 4, dtype: DType
    ) -> QuantizedLinear {
        projection(streamCount * streamWidth, rows, bits: bits, dtype: dtype, seed: 1)
    }

    private static func up(bits: Int = 4, dtype: DType) -> QuantizedLinear {
        projection(lowRank, streamCount * streamWidth, bits: bits, dtype: dtype, seed: 2)
    }

    private static func normed(tokens: Int, dtype: DType) -> MLXArray {
        MLXRandom.normal([1, tokens, streamCount * streamWidth], key: MLXRandom.key(3))
            .asType(dtype)
    }

    /// The mix and the inject scales by the definition, in float32 over the unpacked weights.
    private static func reference(
        _ normed: MLXArray, down: QuantizedLinear, up: QuantizedLinear
    ) -> (mixed: MLXArray, inject: MLXArray) {
        func apply(_ linear: QuantizedLinear, _ x: MLXArray) -> MLXArray {
            matmul(
                x,
                dequantized(
                    linear.weight, scales: linear.scales.asType(.float32),
                    biases: linear.biases?.asType(.float32), groupSize: linear.groupSize,
                    bits: linear.bits
                ).T)
        }
        let normed = normed.asType(.float32)
        let projected = apply(down, normed) / Float(streamCount)
        let gates = sigmoid(apply(up, silu(projected[.ellipsis, ..<lowRank])))
        let shape = Array(normed.shape.dropLast()) + [streamCount, streamWidth]
        return (
            (gates * normed).reshaped(shape).mean(axis: -2),
            2 * sigmoid(projected[.ellipsis, lowRank...])
        )
    }

    private static func largestDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    @Test(arguments: [4, 8], [DType.float32, .bfloat16, .float16])
    func theKernelsGiveTheMixAndTheInjectScales(bits: Int, dtype: DType) throws {
        let (down, up) = (Self.down(bits: bits, dtype: dtype), Self.up(bits: bits, dtype: dtype))
        let normed = Self.normed(tokens: 3, dtype: dtype)

        let fused = try #require(Self.kernel(normed, down: down, up: up))

        let expected = Self.reference(normed, down: down, up: up)
        #expect(fused.mixed.dtype == dtype)
        #expect(fused.mixed.shape == expected.mixed.shape)
        #expect(fused.inject.shape == expected.inject.shape)
        #expect(Self.largestDifference(fused.mixed, expected.mixed) < Self.tolerance(dtype))
        #expect(Self.largestDifference(fused.inject, expected.inject) < Self.tolerance(dtype))
    }

    /// The final mixer has no inject rows.
    @Test func aDownProjectionWithoutInjectRowsGivesTheMix() throws {
        let (down, up) = (
            Self.down(rows: Self.lowRank, dtype: .bfloat16), Self.up(dtype: .bfloat16)
        )
        let normed = Self.normed(tokens: 1, dtype: .bfloat16)

        let fused = try #require(Self.kernel(normed, down: down, up: up))

        let expected = Self.reference(normed, down: down, up: up)
        #expect(Self.largestDifference(fused.mixed, expected.mixed) < Self.tolerance(.bfloat16))
    }

    /// A speculative verify must accept the token the decode step would write.
    @Test func aTokenGetsTheSameBitsAloneAndAmongOthers() throws {
        let (down, up) = (Self.down(dtype: .bfloat16), Self.up(dtype: .bfloat16))
        let normed = Self.normed(tokens: HyperConnectionMixKernel.maxRows, dtype: .bfloat16)
        let together = try #require(Self.kernel(normed, down: down, up: up))

        for token in 0 ..< normed.dim(1) {
            let row = token ..< token + 1
            let alone = try #require(Self.kernel(normed[0..., row], down: down, up: up))
            #expect(BitwiseComparison.mismatchCount(alone.mixed, together.mixed[0..., row]) == 0)
            #expect(BitwiseComparison.mismatchCount(alone.inject, together.inject[0..., row]) == 0)
        }
    }

    /// In training the hyper connection runs MLX operations, so a gradient passes through it.
    @Test func trainingHasAGradientThroughAQuantizedHyperConnection() {
        let residual = Qwen4ExpGatedResidual(
            hiddenSize: Self.streamWidth, streamCount: Self.streamCount, lowRank: Self.lowRank,
            epsilon: 1e-6, combinesBlock: true)
        quantize(model: residual, groupSize: 64, bits: 4)
        residual.train(true)
        let block = MLXRandom.normal([1, 2, Self.streamWidth], key: MLXRandom.key(4))
        let scales = MLXArray.ones([1, 2, Self.streamCount])

        let gradient = grad { (streams: MLXArray) in
            let pending = Qwen4ExpHyperStreams(streams, injecting: block, scales: scales)
            let (mixed, inject) = residual.mixedWithInject(
                normed: pending.normed(by: residual.hcNorm).normed)
            return mixed.square().sum() + inject.sum()
        }(Self.normed(tokens: 2, dtype: .float32))

        #expect(abs(gradient).max().item(Float.self) > 0)
    }

    @Test func operandsTheKernelsCannotReadTakeTheOperations() {
        let (down, up) = (Self.down(dtype: .bfloat16), Self.up(dtype: .bfloat16))
        let normed = Self.normed(tokens: 1, dtype: .bfloat16)
        let tooManyRows = Self.normed(
            tokens: HyperConnectionMixKernel.maxRows + 1, dtype: .bfloat16)
        let dense = Linear(Self.lowRank, Self.streamCount * Self.streamWidth, bias: false)

        #expect(Self.kernel(tooManyRows, down: down, up: up) == nil)
        #expect(Self.kernel(normed.asType(.float32), down: down, up: up) == nil)
        #expect(Self.kernel(normed, down: down, up: dense) == nil)
        #expect(Self.kernel(normed, down: Self.down(rows: 8, dtype: .bfloat16), up: up) == nil)
    }
}
