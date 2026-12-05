// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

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

    /// `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` quantizes the mix down and the block inject of a
    /// hyper connection at different bits: their packed rows cannot be concatenated.
    @Suite struct MixedBits {
        private static let prefix = "model.layers.1.attn_hyper_connection."
        private static let down = "\(prefix)input_mix_weight_down"
        private static let inject = "\(prefix)block_inject_weight"
        private static let inputs = 128

        /// The settings of the checkpoint's `config.json`.
        private static func plan(down: Int, inject: Int) -> BaseConfiguration.PerLayerQuantization {
            BaseConfiguration.PerLayerQuantization(
                quantization: .init(groupSize: 64, bits: 3),
                perLayerQuantization: [
                    Self.down: .quantize(.init(groupSize: 64, bits: down)),
                    Self.inject: .quantize(.init(groupSize: 64, bits: inject)),
                ])
        }

        /// A quantized linear layer of `rows` random rows, as stored, and its float rows.
        private static func layer(_ name: String, rows: Int, bits: Int, seed: UInt64)
            -> (weights: [String: MLXArray], dequantized: MLXArray)
        {
            let w = MLXRandom.uniform(low: -1, high: 1, [rows, inputs], key: MLXRandom.key(seed))
            let (wq, scales, biases) = quantized(w, groupSize: 64, bits: bits)
            let dequantized = MLX.dequantized(
                wq, scales: scales, biases: biases, groupSize: 64, bits: bits)
            return (
                ["\(name).weight": wq, "\(name).scales": scales, "\(name).biases": biases!],
                dequantized
            )
        }

        /// Merges a mix down at `downBits` and a block inject at `injectBits`.
        private static func merge(downBits: Int, injectBits: Int) throws -> (
            plan: BaseConfiguration.PerLayerQuantization?, merged: MLXArray, down: MLXArray,
            inject: MLXArray
        ) {
            let down = layer(Self.down, rows: 6, bits: downBits, seed: 1)
            let inject = layer(Self.inject, rows: 2, bits: injectBits, seed: 2)
            var weights = down.weights.merging(inject.weights) { a, _ in a }
            var plan: BaseConfiguration.PerLayerQuantization? = Self.plan(
                down: downBits, inject: injectBits)
            try Qwen4ExpCheckpoint.mergeBlockInject(&weights, quantization: &plan)
            let bits = max(downBits, injectBits)
            let merged = MLX.dequantized(
                try #require(weights["\(Self.down).weight"]),
                scales: try #require(weights["\(Self.down).scales"]),
                biases: weights["\(Self.down).biases"], groupSize: 64, bits: bits)
            return (plan, merged, down.dequantized, inject.dequantized)
        }

        @Test(
            "the merged layer takes the wider bits, and the wider part keeps its rows exactly",
            arguments: [(6, 4), (4, 6), (5, 6)])
        func requantizesTheNarrowerPart(downBits: Int, injectBits: Int) throws {
            let (plan, merged, down, inject) = try Self.merge(
                downBits: downBits, injectBits: injectBits)
            let bits = max(downBits, injectBits)

            #expect(plan?.quantization(layer: Self.down)?.bits == bits)
            #expect(merged.shape == [8, Self.inputs])
            let (wide, narrow, wideRows, narrowRows) =
                downBits >= injectBits
                ? (down, inject, merged[..<6], merged[6...])
                : (inject, down, merged[6...], merged[..<6])
            #expect(arrayEqual(wideRows, wide).item(Bool.self))
            // The narrow rows move to the finer grid. MLX's affine grid keeps zero exact, so
            // its rounding error reaches a step of the finer grid, not a half step; still far
            // below the step of the narrower grid the checkpoint stored.
            let step = 2.0 / Float((1 << bits) - 1)
            #expect(abs(narrowRows - narrow).max().item(Float.self) <= step)
        }

        @Test("equal bits merge the packed rows as stored")
        func keepsEqualBits() throws {
            let (plan, merged, down, inject) = try Self.merge(downBits: 4, injectBits: 4)
            #expect(plan?.quantization(layer: Self.down)?.bits == 4)
            #expect(arrayEqual(merged, concatenated([down, inject])).item(Bool.self))
        }
    }
}
