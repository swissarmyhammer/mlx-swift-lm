// Copyright © 2026 Apple Inc.
//
// Parity tests for ``HyperConnectionInjectNormKernel``.
//
// The kernel replaces the inject of a `qwen4_exp` block output into the
// hyper-connection streams and the grouped RMS norm (`hc_norm`) of the next
// hyper connection. It must give the SAME BITS as the MLX operations it
// replaces: one unit in the last place of one stream reaches every later
// layer and, through the caches, every later token, thus a tolerance would
// hide a real difference. Every parity test below compares the bits.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct HyperConnectionInjectNormKernelTests {

    // MARK: - The shapes

    /// The widths of one stream: the hidden width of the tiny `qwen4_exp`
    /// fixture, and the hidden width of Qwen3.8-Flash-Next.
    private static let streamWidths = [64, 2560]

    /// The dtypes of the parity cases: the float32 of the tests, the
    /// bfloat16 of the checkpoints, and float16.
    private static let dtypes: [DType] = [.float32, .bfloat16, .float16]

    /// The rows of the parity cases: one decode token up to a verify of six.
    private static let rowCounts = Array(1 ... 6)

    /// The hyper-connection streams of `qwen4_exp` (`hc_count`).
    private static let streamCount = 4

    /// The epsilon of the norm, the `rms_norm_eps` of Qwen3.8.
    private static let normEps: Float = 1e-6

    /// The spread of the random norm weights around one.
    private static let normWeightSpread: Float = 0.25

    /// The spread of the random streams and block outputs. A wide spread
    /// gives the inject and the norm large values to round.
    private static let valueSpread: Float = 4

    /// The block-inject scale is `injectGain * sigmoid(row)`, as the model
    /// makes it.
    private static let injectGain: Float = 2

    /// The width of one stream of the cases that need only one width.
    private static let plainWidth = 64

    /// The seeds of the random arrays, one for each role.
    private enum Seed {
        static let hyper: UInt64 = 61
        static let block: UInt64 = 62
        static let scales: UInt64 = 63
        static let weight: UInt64 = 64
    }

    /// One parity case of the kernel.
    struct InjectCase: CustomTestStringConvertible, Sendable {
        /// The width of one stream.
        let streamWidth: Int
        /// The dtype of every operand.
        let dtype: DType
        /// The rows: the tokens of one sequence.
        let rows: Int

        /// The text the test report shows for this case.
        var testDescription: String {
            "stream width \(streamWidth), \(dtype), \(rows) rows"
        }
    }

    /// Each stream width with each dtype and row count.
    static let injectCases = streamWidths.flatMap { width in
        dtypes.flatMap { dtype in
            rowCounts.map { InjectCase(streamWidth: width, dtype: dtype, rows: $0) }
        }
    }

    // MARK: - Helpers

    /// A random array of `shape`, spread by `spread`, in `dtype`.
    private static func randomArray(
        _ shape: [Int], seed: UInt64, spread: Float, dtype: DType
    ) -> MLXArray {
        (MLXRandom.normal(shape, key: MLXRandom.key(seed)) * spread).asType(dtype)
    }

    /// The operands of `injectCase`: the streams `[1, rows, streams * width]`,
    /// the block output `[1, rows, width]` and the inject scales
    /// `[1, rows, streams]`.
    private static func operands(_ injectCase: InjectCase) -> (
        hyper: MLXArray, block: MLXArray, scales: MLXArray
    ) {
        let rows = [1, injectCase.rows]
        let dtype = injectCase.dtype
        let scaleRows = MLXRandom.normal(rows + [streamCount], key: MLXRandom.key(Seed.scales))
        return (
            randomArray(
                rows + [streamCount * injectCase.streamWidth], seed: Seed.hyper,
                spread: valueSpread, dtype: dtype),
            randomArray(
                rows + [injectCase.streamWidth], seed: Seed.block, spread: valueSpread,
                dtype: dtype),
            (injectGain * sigmoid(scaleRows)).asType(dtype)
        )
    }

    /// The `hc_norm` of `streamCount` streams of `streamWidth`, whose weight
    /// is random around one, in `dtype`.
    private static func norm(streamWidth: Int, dtype: DType) throws -> Qwen4ExpGroupedRMSNorm {
        let width = streamCount * streamWidth
        let norm = Qwen4ExpGroupedRMSNorm(
            dimensions: width, groupSize: streamWidth, epsilon: normEps)
        let weight =
            1 + randomArray([width], seed: Seed.weight, spread: normWeightSpread, dtype: .float32)
        try norm.update(
            parameters: ModuleParameters.unflattened(["weight": weight.asType(dtype)]),
            verify: .all)
        return norm
    }

    /// Checks that two arrays hold the same dtype, the same shape and the
    /// same bits.
    private func expectSameBits(
        _ kernel: MLXArray, _ reference: MLXArray, _ what: String,
        sourceLocation: SourceLocation = #_sourceLocation
    ) {
        #expect(kernel.dtype == reference.dtype, "\(what): dtype", sourceLocation: sourceLocation)
        #expect(kernel.shape == reference.shape, "\(what): shape", sourceLocation: sourceLocation)
        #expect(
            BitwiseComparison.mismatchCount(kernel, reference) == 0, "\(what): bits",
            sourceLocation: sourceLocation)
    }

    // MARK: - The kernel

    @Test(arguments: injectCases)
    func theKernelGivesTheBitsOfTheOpPath(injectCase: InjectCase) throws {
        let (hyper, block, scales) = Self.operands(injectCase)
        let norm = try Self.norm(streamWidth: injectCase.streamWidth, dtype: injectCase.dtype)
        let kernel = try #require(
            HyperConnectionInjectNormKernel(streamWidth: injectCase.streamWidth, eps: Self.normEps)
        )

        let fused = try #require(
            kernel(block: block, into: hyper, scales: scales, weight: norm.weight))

        let streams = Qwen4ExpGatedResidual.inject(block, into: hyper, scales: scales)
        expectSameBits(fused.streams, streams, "streams")
        expectSameBits(fused.normed, norm(streams), "normed")
    }

    @Test func aNormWeightOfAnotherDtypeTakesNoKernel() throws {
        let injectCase = InjectCase(streamWidth: Self.plainWidth, dtype: .bfloat16, rows: 1)
        let (hyper, block, scales) = Self.operands(injectCase)
        let norm = try Self.norm(streamWidth: injectCase.streamWidth, dtype: .float32)
        let kernel = try #require(
            HyperConnectionInjectNormKernel(streamWidth: injectCase.streamWidth, eps: Self.normEps)
        )

        #expect(kernel(block: block, into: hyper, scales: scales, weight: norm.weight) == nil)
    }

    @Test func aStreamOfAnotherWidthTakesNoKernel() throws {
        let injectCase = InjectCase(streamWidth: Self.plainWidth, dtype: .bfloat16, rows: 1)
        let (hyper, block, scales) = Self.operands(injectCase)
        let norm = try Self.norm(streamWidth: injectCase.streamWidth, dtype: .bfloat16)
        let kernel = try #require(
            HyperConnectionInjectNormKernel(
                streamWidth: injectCase.streamWidth + 1, eps: Self.normEps))

        #expect(kernel(block: block, into: hyper, scales: scales, weight: norm.weight) == nil)
    }

    @Test func anEmptyStreamHasNoKernel() {
        #expect(HyperConnectionInjectNormKernel(streamWidth: 0, eps: Self.normEps) == nil)
    }
}
