// Copyright © 2026 Apple Inc.
//
// The top blocks of the QSA indexer of qwen4_exp in one dispatch: `Qwen4ExpBlockTopKKernel`
// gives the blocks of the stable `argPartition` of the negated, masked scores, in the same
// order, bit for bit, at the per-query shapes of a decode step and of an MTP verify past the
// budget, with ties, zeros of both signs, NaN and rows that see fewer blocks than they pick.

import Foundation
import MLX
import Testing

@testable import MLXLLM

@Suite(.serialized)
struct Qwen4ExpBlockTopKKernelTests {

    /// The picks of each query of Qwen3.8-Flash-Next: the budget of 2048 keys over blocks of 4.
    private static let picks = 512

    /// The blocks of each call: just past the picks, and those of contexts of 30k and 90k keys.
    private static let blockCounts = [513, 7_680, 23_040]

    /// The query rows of a decode step and of an MTP verify of three drafts.
    private static let rowCounts = [1, 4]

    /// The random seed of the scores.
    private static let seed: UInt64 = 2026_12_02

    /// The top blocks of the indexer as it picks them without the kernel.
    private static func reference(scores: MLXArray, completeBlocks: MLXArray, k: Int)
        -> MLXArray
    {
        let blocks = scores.dim(-1)
        let visible =
            MLXArray(Int32(0) ..< Int32(blocks)) .< completeBlocks.expandedDimensions(axis: -1)
        return argPartition(
            -which(visible, scores, MLXArray(-Float.infinity)), kth: k - 1, axis: -1
        )[.ellipsis, ..<k].asType(.int32)
    }

    /// Scores as the indexer gives them: the sum over heads of a ReLU, so many are zero.
    private static func scores(rows: Int, blocks: Int) -> MLXArray {
        let raw = MLXRandom.normal([1, rows, blocks, 4], key: MLXRandom.key(seed))
        return maximum(raw, 0).sum(axis: -1)
    }

    /// The complete blocks of each row of a call whose last row sees every block, as a verify
    /// of `rows` tokens over `blocks` blocks sees them.
    private static func completeBlocks(rows: Int, blocks: Int) -> MLXArray {
        MLXArray((0 ..< rows).map { Int32(blocks - rows + 1 + $0) }).reshaped(1, rows)
    }

    @Test(arguments: blockCounts, rowCounts)
    func matchesTheStablePartition(blocks: Int, rows: Int) {
        let scores = Self.scores(rows: rows, blocks: blocks)
        let complete = Self.completeBlocks(rows: rows, blocks: blocks)
        let kernel = Qwen4ExpBlockTopKKernel.topBlocks(
            scores: scores, completeBlocks: complete, k: Self.picks)
        let reference = Self.reference(scores: scores, completeBlocks: complete, k: Self.picks)
        #expect(kernel.shape == reference.shape)
        #expect(kernel.dtype == .int32)
        #expect(arrayEqual(kernel, reference).item(Bool.self))
    }

    /// Ties break by block index: a row of equal scores, zeros of both signs among them, picks
    /// its first blocks, and the hidden blocks of a short row come after every visible one.
    @Test func breaksTiesAsTheStableSort() {
        let blocks = 2_000
        let pattern: [Float] = [1, 0, -0.0, 1, 2, 0, .nan, 1]
        let values = (0 ..< 2 * blocks).map { pattern[$0 % pattern.count] }
        let scores = MLXArray(values).reshaped(1, 2, blocks)
        let complete = MLXArray([Int32(blocks), Int32(Self.picks / 2)]).reshaped(1, 2)
        let kernel = Qwen4ExpBlockTopKKernel.topBlocks(
            scores: scores, completeBlocks: complete, k: Self.picks)
        let reference = Self.reference(scores: scores, completeBlocks: complete, k: Self.picks)
        #expect(arrayEqual(kernel, reference).item(Bool.self))
    }

    /// A call of few blocks, whose scores MLX binds as a constant buffer, as a left-padded
    /// decode of a short row gives them.
    @Test func picksAmongFewBlocks() {
        let scores = MLXArray([Float(0.5), 2, 0, 2, 1, 3]).reshaped(1, 2, 3)
        let complete = MLXArray([Int32(2), Int32(3)]).reshaped(1, 2)
        for k in 1 ... 3 {
            let kernel = Qwen4ExpBlockTopKKernel.topBlocks(
                scores: scores, completeBlocks: complete, k: k)
            let reference = Self.reference(scores: scores, completeBlocks: complete, k: k)
            #expect(arrayEqual(kernel, reference).item(Bool.self), "k \(k)")
        }
    }

    /// A pick count that is not a power of two sorts its padding below every block.
    @Test func picksACountThatIsNotAPowerOfTwo() {
        let scores = Self.scores(rows: 2, blocks: 3_000)
        let complete = Self.completeBlocks(rows: 2, blocks: 3_000)
        for k in [1, 3, 300, 1_000] {
            let kernel = Qwen4ExpBlockTopKKernel.topBlocks(
                scores: scores, completeBlocks: complete, k: k)
            let reference = Self.reference(scores: scores, completeBlocks: complete, k: k)
            #expect(arrayEqual(kernel, reference).item(Bool.self), "k \(k)")
        }
    }
}
