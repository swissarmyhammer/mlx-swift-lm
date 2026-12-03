// Copyright © 2026 Apple Inc.
//
// The route of the top-block pick of the qwen4_exp indexer (task ^kzjzz19): the kernel of
// SmallestIndicesKernel for a call it runs, `argPartition` of MLX for any other, with the same
// indices in the same order either way.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

struct Qwen4ExpIndexerTopBlocksTests {

    /// The blocks the indexer of qwen4_exp keeps: its budget of 2048 keys in blocks of 4.
    private static let keptBlocks = 512

    /// The first `count` indices of the partition of MLX, as the indexer took them before.
    private static func partition(_ keys: MLXArray, count: Int) -> [Int32] {
        argPartition(keys, kth: count - 1, axis: -1)[.ellipsis, ..<count].asType(.int32)
            .asArray(Int32.self)
    }

    /// Negated block scores of `batch` rows of `tokens` queries, with positive infinity for the
    /// last blocks of each query, which it cannot see.
    private static func keys(batch: Int, tokens: Int, blocks: Int) -> MLXArray {
        let scores = maximum(
            MLXRandom.normal([batch, tokens, blocks, 4], key: MLXRandom.key(5)), 0
        ).sum(axis: -1)
        let seen =
            MLXArray.arange(blocks, dtype: .int32)
            .< MLXArray(Int32(blocks - tokens) ..< Int32(blocks)).reshaped(1, -1, 1)
        return -which(seen, scores, MLXArray(-Float.infinity))
    }

    @Test("a decode step and a verify at 30k and 90k keys take the kernel, same indices")
    func kernelRoute() {
        for blocks in [7500, 22_500] {
            for tokens in [1, 4] {
                let keys = Self.keys(batch: 1, tokens: tokens, blocks: blocks)
                #expect(SmallestIndicesKernel.canRun(count: Self.keptBlocks, in: keys))
                let top = Qwen4ExpIndexer.topBlocks(keys, count: Self.keptBlocks)
                #expect(top.dtype == .int32)
                #expect(top.shape == [1, tokens, Self.keptBlocks])
                #expect(top.asArray(Int32.self) == Self.partition(keys, count: Self.keptBlocks))
            }
        }
    }

    @Test("a pick of more blocks than the kernel holds keeps argPartition, same indices")
    func wideCountRoute() {
        let count = SmallestIndicesKernel.mostCount + 1
        let keys = Self.keys(batch: 2, tokens: 2, blocks: 3000)
        #expect(!SmallestIndicesKernel.canRun(count: count, in: keys))
        let top = Qwen4ExpIndexer.topBlocks(keys, count: count)
        #expect(top.dtype == .int32)
        #expect(top.asArray(Int32.self) == Self.partition(keys, count: count))
    }

    @Test("a pick on the CPU keeps argPartition, same indices")
    func cpuRoute() {
        let keys = Self.keys(batch: 1, tokens: 2, blocks: 4000)
        eval(keys)
        Device.withDefaultDevice(.cpu) {
            #expect(!SmallestIndicesKernel.canRun(count: Self.keptBlocks, in: keys))
            let top = Qwen4ExpIndexer.topBlocks(keys, count: Self.keptBlocks)
            #expect(top.asArray(Int32.self) == Self.partition(keys, count: Self.keptBlocks))
        }
    }
}
