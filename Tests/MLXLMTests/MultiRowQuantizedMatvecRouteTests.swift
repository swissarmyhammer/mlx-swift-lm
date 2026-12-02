// Copyright © 2026 Apple Inc.
//
// The route of a quantized projection inside a speculative verify: the
// kernel of ``MultiRowQuantizedMatvec``, or the matvec of MLX where MLX runs
// `qmv_nax` faster. MLX runs `qmv_nax` for affine 4-bit weights from 4 rows on
// a GPU with neural accelerators, over an output width of at least 512 and an
// input width of at least 1024 in whole blocks of 128.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

struct MultiRowQuantizedMatvecRouteTests {

    /// An M5 GPU on a system that runs its neural accelerators.
    private static let m5 = GPUArchitecture(
        generation: 17, variant: "s", systemRunsNeuralAccelerators: true)

    /// An M4 GPU, which has no neural accelerators.
    private static let m4 = GPUArchitecture(
        generation: 16, variant: "s", systemRunsNeuralAccelerators: true)

    /// The output width of the Qwen3.8 down projection, the hidden size.
    private static let qwen38Outputs = 5120

    /// The input width of the Qwen3.8 down projection, the MLP width.
    private static let qwen38Width = 17_408

    /// The bits of the 4-bit checkpoint.
    private static let fourBits = 4

    /// The bits of the 8-bit checkpoint.
    private static let eightBits = 8

    /// The rows of a verify below the 6 rows from which MLX runs `qmv_nax`
    /// for 8-bit weights.
    private static let rowsBelowTheEightBitNAXRows = 5

    /// An output width under the 512 that `qmv_nax` reads.
    private static let narrowOutputs = 256

    /// An input width under the 1024 that `qmv_nax` reads.
    private static let narrowWidth = 512

    /// An input width above 1024 that is not a whole number of blocks of 128.
    private static let unalignedWidth = 1088

    /// An output width above 512 that is not a whole number of tiles of 32.
    private static let unalignedOutputs = 528

    /// The fewest rows that MLX runs faster on the M5 for 4-bit weights.
    private static var fewestFasterRows: Int {
        MultiRowQuantizedMatvec.fewestRowsMLXRunsFaster[fourBits] ?? Int.max
    }

    /// Tells if the matvec of MLX runs a 4-bit affine Qwen3.8 down
    /// projection faster, with the shape changes of the arguments.
    private static func mlxIsFaster(
        rows: Int, outputs: Int = qwen38Outputs, width: Int = qwen38Width, bits: Int = fourBits,
        mode: QuantizationMode = .affine, gpu: GPUArchitecture? = m5
    ) -> Bool {
        MultiRowQuantizedMatvec.matvecOfMLXIsFaster(
            rows: rows, outputs: outputs, width: width, bits: bits, mode: mode, gpu: gpu)
    }

    /// From the fewest rows of the measured threshold, the 4-bit Qwen3.8
    /// projections of a verify on the M5 take the matvec of MLX.
    @Test func fourBitRowsFromTheThresholdTakeTheMatvecOfMLXOnTheM5() {
        #expect(Self.mlxIsFaster(rows: Self.fewestFasterRows))
    }

    /// The rows of the longest verify take the matvec of MLX too.
    @Test func theMostRowsTakeTheMatvecOfMLXOnTheM5() {
        #expect(Self.mlxIsFaster(rows: MultiRowQuantizedMatvec.mostRows))
    }

    /// One row fewer than the threshold keeps the kernel.
    @Test func rowsBelowTheThresholdKeepTheKernel() {
        #expect(!Self.mlxIsFaster(rows: Self.fewestFasterRows - 1))
    }

    /// A GPU without neural accelerators keeps the kernel.
    @Test func aGPUWithoutNeuralAcceleratorsKeepsTheKernel() {
        #expect(!Self.mlxIsFaster(rows: MultiRowQuantizedMatvec.mostRows, gpu: Self.m4))
    }

    /// A device that is not an Apple GPU keeps the kernel.
    @Test func noAppleGPUKeepsTheKernel() {
        #expect(!Self.mlxIsFaster(rows: MultiRowQuantizedMatvec.mostRows, gpu: nil))
    }

    /// 8-bit weights below the rows from which MLX runs `qmv_nax` for them
    /// keep the kernel.
    @Test func eightBitRowsBelowTheNAXRowsKeepTheKernel() {
        #expect(!Self.mlxIsFaster(rows: Self.rowsBelowTheEightBitNAXRows, bits: Self.eightBits))
    }

    /// 8-bit weights from the rows from which MLX runs `qmv_nax` for them
    /// take the matvec of MLX on the M5.
    @Test func eightBitRowsFromTheNAXRowsTakeTheMatvecOfMLXOnTheM5() {
        #expect(
            Self.mlxIsFaster(rows: Self.rowsBelowTheEightBitNAXRows + 1, bits: Self.eightBits))
    }

    /// mxfp4 weights keep the kernel: `qmv_nax` reads affine weights only.
    @Test func mxfp4WeightsKeepTheKernel() {
        #expect(!Self.mlxIsFaster(rows: MultiRowQuantizedMatvec.mostRows, mode: .mxfp4))
    }

    /// An output width under 512 keeps the kernel.
    @Test func aNarrowOutputKeepsTheKernel() {
        #expect(
            !Self.mlxIsFaster(rows: MultiRowQuantizedMatvec.mostRows, outputs: Self.narrowOutputs))
    }

    /// An input width under 1024 keeps the kernel.
    @Test func aNarrowInputKeepsTheKernel() {
        #expect(!Self.mlxIsFaster(rows: MultiRowQuantizedMatvec.mostRows, width: Self.narrowWidth))
    }

    /// An input width of no whole number of blocks of 128 keeps the kernel.
    @Test func anUnalignedInputKeepsTheKernel() {
        #expect(
            !Self.mlxIsFaster(rows: MultiRowQuantizedMatvec.mostRows, width: Self.unalignedWidth))
    }

    /// An output width of no whole number of tiles of 32 keeps the kernel.
    @Test func anUnalignedOutputKeepsTheKernel() {
        #expect(
            !Self.mlxIsFaster(
                rows: MultiRowQuantizedMatvec.mostRows, outputs: Self.unalignedOutputs))
    }
}

/// The projection of a verify on this GPU takes the route the threshold
/// picks: the bits of the matvec of MLX where MLX runs faster, else the bits
/// of the kernel.
@Suite(.serialized)
struct MultiRowQuantizedMatvecRouteWiringTests {

    /// The output width of the layer: the fewest that `qmv_nax` reads.
    private static let outputs = 512

    /// The input width of the layer: the fewest that `qmv_nax` reads.
    private static let width = 1024

    /// The group size of the layer, that of the Qwen3.8 checkpoints.
    private static let groupSize = 64

    /// The bits of the layer.
    private static let bits = 4

    /// The bound of the random weights, about the scale of a trained
    /// projection.
    private static let weightScale: Float = 0.02

    /// The seed of the weights.
    private static let weightSeed: UInt64 = 20_261_201

    /// The seed of the rows.
    private static let rowSeed: UInt64 = 20_261_202

    /// The rows of each verify the kernel reads.
    static let verifyRows = Array(
        MultiRowQuantizedMatvec.fewestRows ... MultiRowQuantizedMatvec.mostRows)

    /// The 4-bit layer of the test.
    private static func layer() -> QuantizedLinear {
        MultiRowQuantizedMatvecTests.Format(groupSize: groupSize, bits: bits, mode: .affine)
            .makeLayer(
                inputs: width, outputs: outputs, dtype: .bfloat16, seed: weightSeed,
                weightScale: weightScale)
    }

    /// Inside a verify, each row count gives the bits of the path the
    /// threshold picks for this GPU.
    @Test(arguments: verifyRows)
    func aVerifyProjectionGivesTheBitsOfThePickedPath(rows: Int) {
        let layer = Self.layer()
        let x = MLXRandom.normal([1, rows, Self.width], key: MLXRandom.key(Self.rowSeed))
            .asType(.bfloat16)
        let mlxIsFaster = MultiRowQuantizedMatvec.matvecOfMLXIsFaster(
            rows: rows, outputs: Self.outputs, width: Self.width, bits: Self.bits, mode: .affine,
            gpu: GPUArchitecture.current)

        let got = MultiRowQuantizedMatvec.run(asSpeculativeVerify: true) {
            MultiRowQuantizedMatvec.projection(x, by: layer)
        }
        let want = mlxIsFaster ? layer(x) : MultiRowQuantizedMatvec.quantizedMatmulRows(x, layer)
        eval(got, want)

        #expect(
            BitwiseComparison.mismatchCount(got, want) == 0,
            "\(rows) rows: the verify projection left the \(mlxIsFaster ? "MLX" : "kernel") path")
    }
}
