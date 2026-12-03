// Copyright © 2026 Apple Inc.
//
// SmallestIndicesKernel gives the first indices of `argPartition` of MLX, in its order, for the
// rows the QSA indexer of qwen4_exp partitions: its negated block scores, with negative infinity
// for the blocks a query cannot see, past the budget of 512 blocks.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

struct SmallestIndicesKernelTests {

    /// The indices the indexer of qwen4_exp keeps: its budget of 2048 keys in blocks of 4.
    private static let indexerCount = 512

    /// The first `count` indices of the partition of MLX, as the indexer takes them.
    private static func partitionIndices(_ values: MLXArray, count: Int) -> [Int32] {
        argPartition(values, kth: count - 1, axis: -1)[.ellipsis, ..<count].asType(.int32)
            .asArray(Int32.self)
    }

    /// The kernel indices.
    private static func kernelIndices(_ values: MLXArray, count: Int) -> [Int32] {
        SmallestIndicesKernel.indices(ofSmallest: count, in: values).asArray(Int32.self)
    }

    /// Indexer-shaped rows: negated scores that are zero for about a sixteenth of the blocks
    /// (the relu of all four indexer heads), and positive infinity for the blocks after the
    /// complete blocks of each row.
    private static func indexerRows(rows: Int, blocks: Int, visible: [Int], seed: UInt64)
        -> MLXArray
    {
        let key = MLXRandom.key(seed)
        let heads = MLXRandom.normal([rows, blocks, 4], key: key)
        let scores = maximum(heads, 0).sum(axis: -1) / sqrt(Float(128))
        let seen =
            MLXArray(Int32(0) ..< Int32(blocks)).reshaped(1, -1)
            .< MLXArray(visible.map(Int32.init)).reshaped(-1, 1)
        return -which(seen, scores, MLXArray(-Float.infinity))
    }

    @Test(arguments: [513, 2048, 7500, 7501, 15_000, 22_500, 65_536])
    func indexerRowsMatchThePartition(blocks: Int) {
        let rows = 4
        let visible = (0 ..< rows).map { blocks - rows + 1 + $0 }
        let values = Self.indexerRows(rows: rows, blocks: blocks, visible: visible, seed: 7)
        #expect(
            Self.kernelIndices(values, count: Self.indexerCount)
                == Self.partitionIndices(values, count: Self.indexerCount))
    }

    /// Many ties at the threshold: rows of a few distinct numbers, both zeros, NaN and both
    /// infinities.
    @Test func tiesZerosNaNAndInfinitiesMatchThePartition() {
        let pool: [Float] = [0, -0.0, 1, -1, .infinity, -.infinity, .nan, 0.5]
        var generator = SplitMix(seed: 3)
        let length = 5000
        let numbers = (0 ..< 3 * length).map { _ in pool[Int(generator.next() % 8)] }
        let values = MLXArray(numbers).reshaped(3, length)
        for count in [1, 7, 512, 1000, 1024] {
            #expect(
                Self.kernelIndices(values, count: count)
                    == Self.partitionIndices(values, count: count))
        }
    }

    /// Rows of every count up to the most, and a row as long as the count.
    @Test func countsAndShortRowsMatchThePartition() {
        let values = MLXRandom.normal([2, 3, 1024], key: MLXRandom.key(11))
        for count in [1, 2, 3, 100, 511, 512, 513, 1024] {
            #expect(
                Self.kernelIndices(values, count: count)
                    == Self.partitionIndices(values, count: count))
        }
        #expect(SmallestIndicesKernel.indices(ofSmallest: 3, in: values).shape == [2, 3, 3])
    }

    /// Inputs of fewer than 8 numbers, which MLX binds in the constant address space, as the
    /// indexer of a tiny model gives them.
    @Test func tinyInputsMatchThePartition() {
        for shape in [[1, 1], [1, 3], [1, 7], [2, 3], [1, 2, 3]] {
            let values = MLXRandom.normal(shape, key: MLXRandom.key(13))
            for count in 1 ... shape.last! {
                #expect(
                    Self.kernelIndices(values, count: count)
                        == Self.partitionIndices(values, count: count))
            }
        }
    }

    @Test func rejectsWhatItCannotRead() {
        let values = MLXRandom.normal([2, 600])
        #expect(SmallestIndicesKernel.canRun(count: 512, in: values))
        #expect(!SmallestIndicesKernel.canRun(count: 601, in: values))
        #expect(!SmallestIndicesKernel.canRun(count: 0, in: values))
        #expect(!SmallestIndicesKernel.canRun(count: 512, in: values.asType(.bfloat16)))
        #expect(
            !SmallestIndicesKernel.canRun(
                count: SmallestIndicesKernel.mostCount + 1, in: MLXRandom.normal([1, 2048])))
    }
}

/// A small deterministic generator of the tie test.
private struct SplitMix {
    var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
