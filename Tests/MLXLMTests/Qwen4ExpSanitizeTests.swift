// Copyright © 2026 Apple Inc.

import Foundation
import IntegrationTestHelpers
import MLX
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The `qwen4_exp` checkpoint preparation on the tiny checkpoint of ``Qwen4ExpTinyFixture``,
/// which has the naming of `mlx-community/Qwen3.8-Flash-Next-4bit-mtp`, and on small synthetic
/// checkpoints for the rules that checkpoint does not reach.
struct Qwen4ExpSanitizeTests {
    /// The hyper connection of decoder layer 0 that the checks read.
    private static let hyperConnection = "model.layers.0.attn_hyper_connection"

    /// The n-gram tables of PLE layer 0.
    private static let ngramTables = "model.layers.0.ple.ple_embedding.ngram_embedding"

    /// The bits and the group size of a quantized layer.
    private struct QuantizationSettings: Equatable {
        let bits: Int
        let groupSize: Int
    }

    /// The settings of the router and of the shared expert gate in `config.json`.
    private static let routerSettings = QuantizationSettings(bits: 8, groupSize: 64)

    /// The default settings of `config.json`.
    private static let defaultSettings = QuantizationSettings(bits: 4, groupSize: 32)

    /// The settings of `layer`.
    private static func settings(of layer: QuantizedLinear) -> QuantizationSettings {
        QuantizationSettings(bits: layer.bits, groupSize: layer.groupSize)
    }

    /// A model of random weight with the configuration of the tiny checkpoint.
    private static func tinyModel() throws -> Qwen4ExpModel {
        Qwen4ExpModel(try Qwen4ExpTinyFixture.configuration())
    }

    /// The tiny checkpoint prepared for ``tinyModel()``, and that model.
    private static func prepared() throws -> (checkpoint: ModelCheckpoint, model: Qwen4ExpModel) {
        try prepared(model: tinyModel())
    }

    /// The tiny checkpoint prepared for `model`, and `model`.
    private static func prepared(model: Qwen4ExpModel) throws -> (
        checkpoint: ModelCheckpoint, model: Qwen4ExpModel
    ) {
        (try model.prepareCheckpoint(Qwen4ExpTinyFixture.rawCheckpoint()), model)
    }

    /// Expects the preparation of `checkpoint` for ``tinyModel()`` to throw the
    /// ``Qwen4ExpCheckpointError`` that `isExpected` accepts.
    private static func expectPrepareThrows(
        _ checkpoint: ModelCheckpoint, _ isExpected: (Qwen4ExpCheckpointError) -> Bool
    ) throws {
        try expectPrepareThrows(checkpoint, model: tinyModel(), isExpected)
    }

    /// Expects the preparation of the tiny checkpoint for `model` to throw the
    /// ``Qwen4ExpCheckpointError`` that `isExpected` accepts.
    private static func expectPrepareThrows(
        model: Qwen4ExpModel, _ isExpected: (Qwen4ExpCheckpointError) -> Bool
    ) throws {
        try expectPrepareThrows(Qwen4ExpTinyFixture.rawCheckpoint(), model: model, isExpected)
    }

    /// Expects the preparation of `checkpoint` for `model` to throw the
    /// ``Qwen4ExpCheckpointError`` that `isExpected` accepts, and no other error.
    private static func expectPrepareThrows(
        _ checkpoint: ModelCheckpoint, model: Qwen4ExpModel,
        _ isExpected: (Qwen4ExpCheckpointError) -> Bool
    ) {
        let error = #expect(throws: Qwen4ExpCheckpointError.self) {
            try model.prepareCheckpoint(checkpoint)
        }
        #expect(error.map(isExpected) == true, "unexpected error \(String(describing: error))")
    }

    /// The tiny checkpoint with the quantization setting of `shard` of the n-gram tables of PLE
    /// layer 0 copied to the same shard of layer 1, which has no PLE.
    ///
    /// - Returns: the checkpoint and the name of the copied setting after the rename.
    private static func shardQuantizationOfALayerWithoutAPLE(shard: Int) throws -> (
        checkpoint: ModelCheckpoint, key: String
    ) {
        var raw = try Qwen4ExpTinyFixture.rawCheckpoint()
        var plan = try #require(raw.perLayerQuantization)
        let source = "\(Self.ngramTables).shards.\(shard)"
        let option = try #require(plan.perLayerQuantization["language_model.\(source)"])
        let target = source.replacingOccurrences(of: ".layers.0.", with: ".layers.1.")
        plan.perLayerQuantization["language_model.\(target)"] = option
        raw.perLayerQuantization = plan
        return (raw, target)
    }

    @Test("the text model drops the mtp and vision tensors and the language_model prefix")
    func dropsTheMTPAndVisionTensors() throws {
        let keys = try Self.prepared().checkpoint.weights.keys

        #expect(
            !keys.contains {
                $0.hasPrefix("mtp.") || $0.hasPrefix("vision_tower.")
                    || $0.hasPrefix("language_model.")
            })
    }

    @Test("every prepared tensor has a parameter of the model")
    func everyTensorHasAParameter() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let parameters = Set(model.parameters().flattened().map(\.0))

        let keys = Set(try Self.prepared().checkpoint.weights.keys)

        #expect(keys == parameters)
    }

    @Test("the block inject rows follow the mix rows of input_mix_weight_down")
    func mergesTheBlockInject() throws {
        let (checkpoint, _) = try Self.prepared()
        let text = try Qwen4ExpTinyFixture.configuration().textConfiguration
        let raw = try Qwen4ExpTinyFixture.rawCheckpoint().weights
        let prefix = "language_model.\(Self.hyperConnection)"

        let merged = try #require(
            checkpoint.weights["\(Self.hyperConnection).input_mix_weight_down.weight"])
        let expected = concatenated(
            [
                try #require(raw["\(prefix).input_mix_weight_down.weight"]),
                try #require(raw["\(prefix).block_inject_weight.weight"]),
            ], axis: 0)

        #expect(merged.dim(0) == text.hyperConnectionLowRank + text.hyperConnectionCount)
        #expect(arrayEqual(merged, expected).item(Bool.self))
        #expect(!checkpoint.weights.keys.contains { $0.contains("block_inject_weight") })
    }

    @Test("the n-gram shards become one table per head")
    func splitsTheNGramShardsPerHead() throws {
        let (checkpoint, model) = try Self.prepared()
        let sizes = try #require(model.model.layers[0].ple).pleEmbedding.hasher
            .headVocabularySizes

        let rows = sizes.indices.map {
            checkpoint.weights["\(Self.ngramTables).\($0).weight"]?.dim(0)
        }

        #expect(rows == sizes)
        #expect(!checkpoint.weights.keys.contains { $0.contains(".shards.") })
    }

    /// A model of the tiny checkpoint whose config states `split_ngram_parts` as `parts`.
    private static func model(ngramShardCount parts: Int) throws -> Qwen4ExpModel {
        var configuration = try tinyModel().configuration
        configuration.textConfiguration.ngramShardCount = parts
        return Qwen4ExpModel(configuration)
    }

    /// The n-gram shards of the tiny checkpoint.
    private static let tinyShardCount = 3

    @Test("n-gram shards that split_ngram_parts states load")
    func acceptsTheStatedShardCount() throws {
        let model = try Self.model(ngramShardCount: Self.tinyShardCount)

        let prepared = try Self.prepared(model: model).checkpoint

        #expect(prepared.weights["\(Self.ngramTables).0.weight"] != nil)
    }

    /// A model of the tiny checkpoint whose config states `split_ngram_parts` as the shards of
    /// the checkpoint and `make_ngram_vocab_size_divisible_by` as `multiple`.
    private static func model(ngramPaddingMultiple multiple: Int) throws -> Qwen4ExpModel {
        var configuration = try model(ngramShardCount: tinyShardCount).configuration
        configuration.textConfiguration.ngramVocabularyPaddingMultiple = multiple
        return Qwen4ExpModel(configuration)
    }

    /// A `make_ngram_vocab_size_divisible_by` larger than the rows of every PLE layer of the
    /// tiny checkpoint, which no layer's shards hold.
    private static let paddingPastTheShards = 4096

    @Test("n-gram shards that already meet make_ngram_vocab_size_divisible_by load")
    func acceptsTheStatedPadding() throws {
        let model = try Self.model(ngramPaddingMultiple: Self.tinyShardCount)

        let prepared = try Self.prepared(model: model).checkpoint

        #expect(prepared.weights["\(Self.ngramTables).0.weight"] != nil)
    }

    @Test("n-gram shards short of the stated padding throw")
    func rejectsShardsShortOfThePadding() throws {
        try Self.expectPrepareThrows(
            model: try Self.model(ngramPaddingMultiple: Self.paddingPastTheShards)
        ) {
            guard case .ngramShardLayoutMismatch = $0 else { return false }
            return true
        }
    }

    /// The tiny checkpoint with a shared n-gram weight scale of `value` beside the shards of a
    /// PLE layer, and its name.
    private static func checkpointWithNGramWeightScale(_ value: Float) throws -> (
        checkpoint: ModelCheckpoint, key: String
    ) {
        var raw = try Qwen4ExpTinyFixture.rawCheckpoint()
        let shard = try #require(raw.weights.keys.first { $0.hasSuffix(".shards.0.weight") })
        let key =
            String(shard.prefix(upTo: try #require(shard.range(of: ".shards.")).lowerBound))
            + ".weight_scale"
        raw.weights[key] = MLXArray([value]).asType(.bfloat16)
        return (raw, key)
    }

    @Test("a shared n-gram weight scale of 1 is dropped")
    func dropsAUnitNGramWeightScale() throws {
        let (raw, _) = try Self.checkpointWithNGramWeightScale(1)

        let prepared = try Self.tinyModel().prepareCheckpoint(raw)

        #expect(!prepared.weights.keys.contains { $0.hasSuffix(".weight_scale") })
        #expect(prepared.weights["\(Self.ngramTables).0.weight"] != nil)
    }

    @Test("a shared n-gram weight scale other than 1 throws")
    func rejectsANonUnitNGramWeightScale() throws {
        let (raw, _) = try Self.checkpointWithNGramWeightScale(2)

        try Self.expectPrepareThrows(raw) {
            guard case .ngramWeightScaleNotOne(let key, let value) = $0 else { return false }
            return key.hasSuffix(".ngram_embedding.weight_scale") && value == 2
        }
    }

    @Test("a gap in the n-gram shard numbers throws instead of building short tables")
    func rejectsAGapInTheShardNumbers() throws {
        var raw = try Qwen4ExpTinyFixture.rawCheckpoint()
        let last = Self.tinyShardCount - 1
        let lastShard = raw.weights.keys.filter { $0.contains(".shards.\(last).") }
        try #require(!lastShard.isEmpty)
        for key in lastShard {
            let renamed = key.replacingOccurrences(
                of: ".shards.\(last).", with: ".shards.\(last + 1).")
            raw.weights[renamed] = raw.weights.removeValue(forKey: key)
        }

        try Self.expectPrepareThrows(raw) {
            guard case .ngramShardMissing(let key) = $0 else { return false }
            return key.contains(".shards.\(last).")
        }
    }

    @Test(
        "n-gram shards that split_ngram_parts does not state throw, as a split would misplace them")
    func rejectsAnotherShardCount() throws {
        try Self.expectPrepareThrows(
            model: try Self.model(ngramShardCount: Self.tinyShardCount + 1)
        ) {
            guard case .ngramShardLayoutMismatch = $0 else { return false }
            return true
        }
    }

    @Test("the quantization of n-gram shards of a layer without a PLE throws, as no table takes it")
    func rejectsTheShardQuantizationOfALayerWithoutAPLE() throws {
        let (raw, key) = try Self.shardQuantizationOfALayerWithoutAPLE(shard: 0)

        try Self.expectPrepareThrows(raw) { $0 == .noPLELayer(key: key) }
    }

    @Test("the quantization of a later n-gram shard of a layer without a PLE throws too")
    func rejectsALaterShardQuantizationOfALayerWithoutAPLE() throws {
        let (raw, key) = try Self.shardQuantizationOfALayerWithoutAPLE(
            shard: Self.tinyShardCount - 1)

        try Self.expectPrepareThrows(raw) { $0 == .noPLELayer(key: key) }
    }

    @Test("the per-head tables keep the quantization of the shards")
    func perHeadTablesKeepTheShardQuantization() throws {
        let plan = try #require(try Self.prepared().checkpoint.perLayerQuantization)

        #expect(plan.perLayerQuantization.keys.allSatisfy { !$0.contains(".shards.") })
        #expect(
            plan.quantization(layer: "\(Self.ngramTables).0")?.bits == Self.defaultSettings.bits)
    }

    @Test("the hash constants are checked and dropped")
    func dropsTheHashConstants() throws {
        let keys = try Self.prepared().checkpoint.weights.keys

        #expect(!keys.contains { Qwen4ExpNGramConstant(weightKey: $0) != nil })
    }

    @Test("a hash constant that the config does not rebuild throws")
    func rejectsAForeignHashConstant() throws {
        var raw = try Qwen4ExpTinyFixture.rawCheckpoint()
        let key = "language_model.model.layers.0.ple.ple_embedding.layer_multipliers"
        raw.weights[key] = try #require(raw.weights[key]) + 2

        try Self.expectPrepareThrows(raw) {
            guard case .ngramConstantMismatch(let constant, _, _) = $0 else { return false }
            return constant == .layerMultipliers
        }
    }

    @Test("an mlx-vlm checkpoint with n-gram shards stores w for the 1 + w norms")
    func foldsTheNormsOfAnMLXVLMCheckpoint() throws {
        let (checkpoint, _) = try Self.prepared()
        let raw = try Qwen4ExpTinyFixture.rawCheckpoint().weights
        let key = "\(Self.hyperConnection).hc_norm.weight"

        let stored = try #require(raw["language_model.\(key)"])
        let folded = try #require(checkpoint.weights[key])

        #expect(allClose(folded, stored + 1).item(Bool.self))
    }

    @Test("the gated delta norm is not a 1 + w norm")
    func keepsTheGatedDeltaNorm() throws {
        let (checkpoint, _) = try Self.prepared()
        let raw = try Qwen4ExpTinyFixture.rawCheckpoint().weights
        let key = "model.layers.0.linear_attn.norm.weight"

        let kept = try #require(checkpoint.weights[key])

        #expect(arrayEqual(kept, try #require(raw["language_model.\(key)"])).item(Bool.self))
    }

    @Test("a converted checkpoint without shards keeps its norms as stored")
    func keepsTheNormsOfAConvertedCheckpoint() throws {
        let model = try Self.tinyModel()
        let key = "\(Self.hyperConnection).hc_norm.weight"
        let norm = MLXArray.ones([4])

        let sanitized = try model.sanitize(weights: [key: norm])

        #expect(arrayEqual(try #require(sanitized[key]), norm).item(Bool.self))
    }

    @Test("two stored names of one model tensor throw on the sanitize path, as on prepare")
    func sanitizeRejectsTwoNamesOfOneTensor() throws {
        let model = try Self.tinyModel()
        let path = "layers.0.attn_hyper_connection.hc_norm.weight"
        let norm = MLXArray.zeros([4])

        #expect(throws: ModelCheckpoint.MappingError.self) {
            try model.sanitize(
                weights: [
                    "model.language_model.\(path)": norm, "language_model.model.\(path)": norm,
                ])
        }
    }

    @Test("an HF checkpoint under model.language_model folds its norms")
    func foldsTheNormsOfAnHFCheckpoint() throws {
        let model = try Self.tinyModel()
        let key = "\(Self.hyperConnection).hc_norm.weight"
        let norm = MLXArray.zeros([4])

        let sanitized = try model.sanitize(
            weights: ["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": norm])

        #expect(arrayEqual(try #require(sanitized[key]), norm + 1).item(Bool.self))
    }

    @Test("a torch conv1d (C, 1, K) becomes the mlx layout (C, K, 1)")
    func transposesATorchConv() throws {
        let (checkpoint, model) = try Self.prepared()
        let deltaNet = try #require(model.model.layers[0].linearAttn)

        let conv1dWeight = try #require(
            checkpoint.weights["model.layers.0.linear_attn.conv1d.weight"])

        #expect(conv1dWeight.shape == [deltaNet.convDim, deltaNet.convKernelSize, 1])
    }

    @Test("an HF expert gate_up_proj splits into the gate and up projections")
    func splitsTheExpertGateUpProjection() throws {
        let model = try Self.tinyModel()
        let gateUp = MLXArray(0 ..< 24, [2, 4, 3]).asType(.float32)
        let prefix = "model.layers.0.mlp"

        let sanitized = try model.sanitize(weights: ["\(prefix).experts.gate_up_proj": gateUp])

        #expect(
            arrayEqual(
                try #require(sanitized["\(prefix).switch_mlp.gate_proj.weight"]),
                gateUp[0..., ..<2, 0...]
            ).item(Bool.self))
        #expect(
            arrayEqual(
                try #require(sanitized["\(prefix).switch_mlp.up_proj.weight"]),
                gateUp[0..., 2..., 0...]
            ).item(Bool.self))
    }

    /// `mlx-community/Qwen4-35B-A3B-affine8-mtp` quantizes the HF experts in place: the bare
    /// `experts.gate_up_proj` and `experts.down_proj` hold the packed weight, beside their
    /// `scales` and `biases`.
    @Test(
        "a quantized HF expert splits its weight, scales and biases into the switch MLP",
        arguments: ["", ".scales", ".biases"])
    func splitsTheQuantizedExperts(part: String) throws {
        let model = try Self.tinyModel()
        let gateUp = MLXArray(0 ..< 24, [2, 4, 3]).asType(.float32)
        let down = MLXArray(0 ..< 12, [2, 3, 2]).asType(.float32)
        let prefix = "model.language_model.layers.0.mlp"
        let target = "model.layers.0.mlp.switch_mlp"
        let name = part.isEmpty ? ".weight" : part

        let sanitized = try model.sanitize(weights: [
            "\(prefix).experts.gate_up_proj\(part)": gateUp,
            "\(prefix).experts.down_proj\(part)": down,
        ])

        #expect(
            Set(sanitized.keys) == [
                "\(target).gate_proj\(name)", "\(target).up_proj\(name)",
                "\(target).down_proj\(name)",
            ])
        #expect(
            arrayEqual(
                try #require(sanitized["\(target).gate_proj\(name)"]), gateUp[0..., ..<2, 0...]
            ).item(Bool.self))
        #expect(
            arrayEqual(
                try #require(sanitized["\(target).up_proj\(name)"]), gateUp[0..., 2..., 0...]
            ).item(Bool.self))
        #expect(
            arrayEqual(try #require(sanitized["\(target).down_proj\(name)"]), down)
                .item(Bool.self))
    }

    /// A Metal kernel copies a weight that is a slice of the fused tensor in every call, so the
    /// loader gives each half an array of its own.
    @Test("a checkpoint with fused HF experts loads into contiguous weights")
    func loadsTheFusedExpertsIntoContiguousWeights() async throws {
        var weights = try Qwen4ExpTinyFixture.rawCheckpoint().weights
        for key in weights.keys where key.contains(".switch_mlp.gate_proj.") {
            let up = key.replacingOccurrences(of: ".gate_proj.", with: ".up_proj.")
            let fused = key.replacingOccurrences(
                of: ".switch_mlp.gate_proj.", with: ".experts.gate_up_proj."
            ).replacingOccurrences(of: ".weight", with: "")
            let halves = [weights.removeValue(forKey: key), weights.removeValue(forKey: up)]
            weights[fused] = concatenated(halves.compactMap { $0 }, axis: 1)
        }
        try #require(weights.keys.contains { $0.hasSuffix(".experts.gate_up_proj") })
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))

        let model = try await Qwen4ExpTinyFixture.loadModel(weights: directory)

        let expected = try await Qwen4ExpTinyFixture.loadModel()
        for (layer, expectedLayer) in zip(model.model.layers, expected.model.layers) {
            #expect(layer.mlp.parametersNotRowContiguous.isEmpty)
            #expect(
                arrayEqual(
                    layer.mlp.switchMLP.upProj.weight, expectedLayer.mlp.switchMLP.upProj.weight
                ).item(Bool.self))
        }
    }

    @Test("the router and the shared expert gate load at 8 bits, group size 64")
    func loadsTheMixedQuantization() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let block = model.model.layers[0].mlp

        let gate = try #require(block.gate as? QuantizedLinear)
        let sharedGate = try #require(block.sharedExpertGate as? QuantizedLinear)
        let expert = try #require(block.sharedExpert.upProj as? QuantizedLinear)

        #expect(Self.settings(of: gate) == Self.routerSettings)
        #expect(Self.settings(of: sharedGate) == Self.routerSettings)
        #expect(Self.settings(of: expert) == Self.defaultSettings)
    }

    @Test("loadModelContainer resolves qwen4_moe (Qwen4-35B-A3B) to the text model")
    func loadModelContainerResolvesQwen4MoE() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "qwen4-moe-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.copyItem(at: Qwen4ExpTinyFixture.directory(), to: directory)
        let configURL = directory.appending(component: "config.json")
        var config = try #require(
            try JSONSerialization.jsonObject(with: Data(contentsOf: configURL))
                as? [String: Any])
        config["model_type"] = "qwen4_moe"
        try JSONSerialization.data(withJSONObject: config).write(to: configURL)

        let container = try await loadModelContainer(
            from: directory, using: PseudoWordTokenizerLoader())

        let isTextModel = await container.perform { context in
            context.model is Qwen4ExpModel
        }
        #expect(isTextModel)
    }

    @Test("The text model drops the vision tower that mlx-lm saves under model.")
    func dropsTheMLXLMVisionTower() {
        #expect(
            Qwen4ExpCheckpoint.textModelName("model.vision_tower.blocks.0.attn.qkv.weight") == nil)
        #expect(
            Qwen4ExpCheckpoint.textModelName("model.layers.0.linear_attn.norm.weight")
                == "model.layers.0.linear_attn.norm.weight")
    }

    @Test("loadModelContainer resolves qwen4_exp to the text model")
    func loadModelContainerResolvesTheTextModel() async throws {
        let container = try await loadModelContainer(
            from: Qwen4ExpTinyFixture.directory(), using: PseudoWordTokenizerLoader())

        let isTextModel = await container.perform { context in
            context.model is Qwen4ExpModel
        }

        #expect(isTextModel)
    }
}
