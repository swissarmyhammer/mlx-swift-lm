// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLLM

/// The `qwen4_exp` sanitize helpers: `_split_rows`, the n-gram constant check and the block
/// inject merge.
@Suite struct Qwen4ExpCheckpointTests {
    /// Cuts a whole table into the equal row shards of the goldens.
    private func shards(of table: MLXArray) -> [MLXArray] {
        let rows = Qwen4ExpGoldens.splitShardRows
        return stride(from: 0, to: table.dim(0), by: rows).map { table[$0 ..< ($0 + rows)] }
    }

    /// Splits the shards of `table` into the head tables of the goldens.
    private func split(_ table: MLXArray) -> [MLXArray] {
        Qwen4ExpCheckpoint.splitRows(shards(of: table), sizes: Qwen4ExpGoldens.splitSizes.ints)
    }

    @Test func splitRowsOfTheQuantizedWeightEqualsTheReference() {
        let tables = split(Qwen4ExpGoldens.splitWeight.uint32Array)
        #expect(
            tables.map { $0.asArray(UInt32.self) }
                == Qwen4ExpGoldens.splitWeightTables.map { $0.uint32Array.asArray(UInt32.self) })
    }

    @Test func splitRowsOfTheScalesEqualsTheReference() {
        let tables = split(Qwen4ExpGoldens.splitScales.array)
        #expect(
            tables.map { $0.asArray(Float.self) }
                == Qwen4ExpGoldens.splitScalesTables.map(\.values))
    }

    @Test func splitRowsOfTheBiasesEqualsTheReference() {
        let tables = split(Qwen4ExpGoldens.splitBiases.array)
        #expect(
            tables.map { $0.asArray(Float.self) }
                == Qwen4ExpGoldens.splitBiasesTables.map(\.values))
    }

    /// A table of no rows at the end of a shard splits to an empty table, as the window of a
    /// head that a tensor-parallel process holds no row of.
    @Test func aTableOfNoRowsAtTheEndOfAShardIsEmpty() {
        let rows = Qwen4ExpGoldens.splitShardRows
        let table = MLXArray(Int32(0) ..< Int32(2 * rows)).reshaped(-1, 1)

        let tables = Qwen4ExpCheckpoint.splitRows(shards(of: table), sizes: [rows, 0, rows])

        #expect(tables.map { $0.dim(0) } == [rows, 0, rows])
    }

    /// The hash of the tiny config, whose seed the checks test.
    private let hasher = Qwen4ExpNGramHasher(
        configuration: tinyNGramConfiguration, pleLayerIndex: tinyPLELayerIndex)

    @Test func constantCheckAcceptsTheRebuiltMultipliers() throws {
        try Qwen4ExpCheckpoint.checkNGramConstant(
            .layerMultipliers, value: MLXArray(Qwen4ExpGoldens.tinyMultipliers.values),
            hasher: hasher)
    }

    @Test func constantCheckRejectsTheMultipliersOfAWrongSeed() {
        var wrongSeed = tinyNGramConfiguration
        wrongSeed.seed += 1
        let wrong = Qwen4ExpNGramHasher(configuration: wrongSeed, pleLayerIndex: tinyPLELayerIndex)
        #expect(throws: Qwen4ExpCheckpointError.self) {
            try Qwen4ExpCheckpoint.checkNGramConstant(
                .layerMultipliers, value: MLXArray(wrong.multipliers), hasher: hasher)
        }
    }

    @Test func constantCheckRejectsWrongOffsets() {
        let offsets = Qwen4ExpGoldens.tinyOffsets.values.map { $0 + 1 }
        #expect(throws: Qwen4ExpCheckpointError.self) {
            try Qwen4ExpCheckpoint.checkNGramConstant(
                .headOffsets, value: MLXArray(offsets), hasher: hasher)
        }
    }

    @Test func constantIsReadFromTheEndOfAWeightKey() {
        let key = "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"
        #expect(Qwen4ExpNGramConstant(weightKey: key) == .headVocabularySizes)
    }

    @Test func aWeightKeyOfATableIsNotAConstant() {
        let key = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight"
        #expect(Qwen4ExpNGramConstant(weightKey: key) == nil)
    }

    /// The weights of one quantized hyper connection: a mix down of 3 rows and a block inject
    /// of 2 rows, each with its scales and biases.
    private func hyperConnectionWeights() -> [String: MLXArray] {
        let prefix = "model.layers.1.attn_hyper_connection."
        let parts = ["weight", "scales", "biases"]
        let down = parts.map { ("\(prefix)input_mix_weight_down.\($0)", MLXArray.zeros([3, 8])) }
        let inject = parts.map { ("\(prefix)block_inject_weight.\($0)", MLXArray.ones([2, 8])) }
        return Dictionary(uniqueKeysWithValues: down + inject)
    }

    @Test func blockInjectMergeAppendsTheInjectRowsToTheMixDown() throws {
        var weights = hyperConnectionWeights()
        try Qwen4ExpCheckpoint.mergeBlockInject(&weights)
        let merged = weights["model.layers.1.attn_hyper_connection.input_mix_weight_down.scales"]
        let expected = concatenated([MLXArray.zeros([3, 8]), MLXArray.ones([2, 8])])
        #expect(merged?.asArray(Float.self) == expected.asArray(Float.self))
    }

    @Test func blockInjectMergeRemovesTheBlockInjectKeys() throws {
        var weights = hyperConnectionWeights()
        try Qwen4ExpCheckpoint.mergeBlockInject(&weights)
        #expect(!weights.keys.contains { $0.contains("block_inject_weight") })
    }

    /// A block inject whose mix down is missing is reported, not left unmerged.
    @Test func blockInjectMergeRejectsABlockInjectWithoutAMixDown() {
        let missing = "model.layers.1.attn_hyper_connection.input_mix_weight_down.weight"
        var weights = hyperConnectionWeights()
        weights.removeValue(forKey: missing)
        #expect(throws: Qwen4ExpCheckpointError.linearPartMissing(key: missing)) {
            try Qwen4ExpCheckpoint.mergeBlockInject(&weights)
        }
    }

    /// A quantized block inject that has its scales but no weight is reported, not left
    /// unmerged.
    @Test func blockInjectMergeRejectsABlockInjectWithoutItsWeight() {
        let prefix = "model.layers.1.attn_hyper_connection.block_inject_weight"
        var weights = hyperConnectionWeights()
        weights.removeValue(forKey: "\(prefix).weight")
        weights.removeValue(forKey: "\(prefix).biases")
        #expect(throws: Qwen4ExpCheckpointError.linearPartMissing(key: "\(prefix).weight")) {
            try Qwen4ExpCheckpoint.mergeBlockInject(&weights)
        }
    }

    /// A quantized block inject whose mix down has no scales is reported.
    @Test func blockInjectMergeRejectsAMixDownWithoutTheInjectScales() {
        let missing = "model.layers.1.attn_hyper_connection.input_mix_weight_down.scales"
        var weights = hyperConnectionWeights()
        weights.removeValue(forKey: missing)
        #expect(throws: Qwen4ExpCheckpointError.linearPartMissing(key: missing)) {
            try Qwen4ExpCheckpoint.mergeBlockInject(&weights)
        }
    }
}
