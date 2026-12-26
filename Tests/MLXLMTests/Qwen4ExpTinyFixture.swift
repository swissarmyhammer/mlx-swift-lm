// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The tiny `qwen4_exp` checkpoint in the real (mlx-vlm) naming, and the goldens the mlx-lm
/// reference computed from it.
///
/// `tools/qwen4exp_model_goldens.py` writes both resources: `Resources/Qwen4ExpTiny` holds
/// `config.json` and `model.safetensors` in the layout of
/// `mlx-community/Qwen3.8-Flash-Next-4bit-mtp` (keys under `language_model.`, the n-gram tables
/// as `shards.K`, `block_inject_weight`, `w` norms, 8-bit gs64 router and shared expert gate,
/// extra `mtp.*` and `vision_tower.*` tensors), and `Resources/Qwen4ExpTinyGoldens.safetensors`
/// holds what the reference computes after its own `sanitize` loads that checkpoint.
enum Qwen4ExpTinyFixture {
    /// The name of the checkpoint directory among the resources of the bundle.
    private static let checkpointName = "Qwen4ExpTiny"

    /// The name of the golden file among the resources of the bundle.
    private static let goldensName = "Qwen4ExpTinyGoldens"

    /// The extension of a weight file.
    private static let weightsExtension = "safetensors"

    /// The name of the configuration file of a checkpoint.
    private static let configName = "config.json"

    /// The first token of the second chunk of the reference's chunked run
    /// (`tools/qwen4exp_model_goldens.py`).
    private static let secondChunkStart = 7

    /// The first token of the third chunk of the reference's chunked run.
    private static let thirdChunkStart = 13

    /// The tokens of the golden prompt, `ids`.
    private static let promptLength = 20

    /// The tokens the reference prefilled in its chunked run, `[start, end)` each.
    static let referenceChunks = [
        0 ..< secondChunkStart, secondChunkStart ..< thirdChunkStart,
        thirdChunkStart ..< promptLength,
    ]

    /// The directory of the tiny checkpoint.
    static func directory() throws -> URL {
        try #require(Bundle.module.url(forResource: checkpointName, withExtension: nil))
    }

    /// The bytes of the `config.json` of the checkpoint in `directory`, or of the tiny one.
    private static func configData(in directory: URL? = nil) throws -> Data {
        try Data(contentsOf: (directory ?? Self.directory()).appendingPathComponent(configName))
    }

    /// The base configuration, with its per-layer quantization, in the bytes of a `config.json`.
    private static func baseConfiguration(from data: Data) throws -> BaseConfiguration {
        try JSONDecoder().decode(BaseConfiguration.self, from: data)
    }

    /// The configuration of the tiny checkpoint.
    static func configuration() throws -> Qwen4ExpConfiguration {
        try configuration(from: configData())
    }

    /// The configuration in the bytes of a `config.json`.
    private static func configuration(from data: Data) throws -> Qwen4ExpConfiguration {
        try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data)
    }

    /// The tiny model with the weights of the checkpoint, loaded as the model factory loads
    /// them: through `prepareCheckpoint`, with the per-layer quantization of `config.json`, in
    /// inference mode, so that the decode kernels and the compiled decode schedule run.
    ///
    /// - Parameters:
    ///   - directory: The checkpoint, or `nil` for the tiny one of the resources.
    ///   - embeddingStorage: Where the n-gram tables live: read from the mapped checkpoint by
    ///     default, or `.resident` in memory.
    ///   - adjust: Changes the text configuration before the model is made, for a size
    ///     that no weight depends on, such as the indexer budget; nothing by default.
    static func loadModel(
        from directory: URL? = nil,
        embeddingStorage: EmbeddingStoragePolicy = .automatic,
        adjusting adjust: (inout Qwen4ExpTextConfiguration) -> Void = { _ in }
    ) async throws -> Qwen4ExpModel {
        let data = try configData(in: directory)
        let base = try baseConfiguration(from: data)
        var configuration = try configuration(from: data)
        adjust(&configuration.textConfiguration)
        let model = Qwen4ExpModel(configuration)
        try await loadWeights(
            modelDirectory: try directory ?? Self.directory(), model: model,
            perLayerQuantization: base.perLayerQuantization, embeddingStorage: embeddingStorage)
        model.train(false)
        return model
    }

    /// The builds of the tiny model, in inference mode.
    enum Build: String, CaseIterable, Sendable {
        /// The checkpoint, which computes in float32 and is too narrow for the kernels of the MoE
        /// block.
        case tinyCheckpoint
        /// The configuration at a width those kernels take, on seeded bfloat16 weights quantized
        /// to 4 bits.
        case quantizedBFloat16
    }

    /// The model of `build`.
    static func model(_ build: Build) async throws -> Qwen4ExpModel {
        switch build {
        case .tinyCheckpoint: try await loadModel()
        case .quantizedBFloat16: try quantizedBFloat16Model()
        }
    }

    /// The width, and the inner width of the experts, of the quantized bfloat16 build: the
    /// numbers a SIMD group of the MoE kernels reads at a time.
    private static let quantizedWidth = 256

    /// The group size of the quantized bfloat16 build.
    private static let quantizedGroupSize = 32

    /// The bits of the quantized bfloat16 build.
    private static let quantizedBits = 4

    /// The seed of the weights of the quantized bfloat16 build.
    private static let weightSeed: UInt64 = 20_261_204

    /// The quantized bfloat16 build: each projection whose input fills groups of
    /// ``quantizedGroupSize`` is quantized, and the model prepared as the loader prepares one.
    /// Every MoE block runs in ``SharedExpertMoEKernel``.
    private static func quantizedBFloat16Model() throws -> Qwen4ExpModel {
        var configuration = try configuration()
        configuration.textConfiguration.hiddenSize = quantizedWidth
        configuration.textConfiguration.moeIntermediateSize = quantizedWidth
        configuration.textConfiguration.sharedExpertIntermediateSize = quantizedWidth
        let model = withRandomState(MLXRandom.RandomState(seed: weightSeed)) {
            Qwen4ExpModel(configuration)
        }
        model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
        quantize(model: model, groupSize: quantizedGroupSize, bits: quantizedBits) { _, module in
            let weight = module.parameters().flattened().first { $0.0 == "weight" }?.1
            return weight.map { $0.dim(-1) % quantizedGroupSize == 0 } ?? false
        }
        try model.prepare()
        model.train(false)
        eval(model)
        for layer in model.model.layers {
            _ = try #require(layer.mlp.kernel(for: .bfloat16), "the kernels must take the block")
        }
        return model
    }

    /// The raw tensors of the checkpoint, before any sanitize.
    static func rawCheckpoint() throws -> ModelCheckpoint {
        let weights = try loadArrays(
            url: directory().appendingPathComponent("model.\(weightsExtension)"))
        return ModelCheckpoint(
            weights: weights,
            perLayerQuantization: try baseConfiguration(from: configData()).perLayerQuantization)
    }

    /// The layouts of the other real checkpoints.
    enum Layout: CaseIterable {
        /// `mlx-community/Qwen4-35B-A3B-affine8-mtp`: the HF names, the n-gram tables as
        /// `shard_K`, the stacked experts quantized in place, every quantized tensor at the one
        /// setting of the config, 8 bits, and bfloat16 scales and biases.
        case affine8

        /// The stacked experts under their HF names, the gate and up projections fused.
        case fusedExperts

        /// `mlx-community/Qwen4-35B-A3B-4bit`: the tensors as the model names them, with one
        /// n-gram table per head.
        case perHeadTables

        /// The tensors dequantized, with no quantization in the config, as a model conversion
        /// takes them.
        case floatingPoint

        /// The bits of the n-gram tables, or `nil` for floating-point rows.
        var tableBits: Int? {
            switch self {
            case .affine8: 8
            case .fusedExperts, .perHeadTables: 4
            case .floatingPoint: nil
            }
        }
    }

    /// Calls `body` with a directory that holds the tiny checkpoint in `layout`, and removes it.
    static func withCheckpoint<R>(_ layout: Layout, _ body: (URL) async throws -> R) async throws
        -> R
    {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "qwen4-\(layout)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        try writeCheckpoint(layout, to: directory)
        return try await body(directory)
    }

    /// Writes the tiny checkpoint to `directory` in `layout`.
    private static func writeCheckpoint(_ layout: Layout, to directory: URL) throws {
        let weights: [String: MLXArray]
        var config = try #require(
            try JSONSerialization.jsonObject(with: configData()) as? [String: Any])
        config["model_type"] = Qwen4ExpModel.qwen4MoEModelType
        config["quantization_config"] = nil
        switch layout {
        case .affine8:
            let settings = BaseConfiguration.Quantization(groupSize: 32, bits: 8)
            weights = try affine8Weights(settings)
            config["quantization"] = json(of: settings)
        case .floatingPoint:
            weights = try dequantizedWeights().weights
            config["quantization"] = nil
        case .fusedExperts:
            weights = try fusingExperts(of: rawCheckpoint().weights)
        case .perHeadTables:
            let prepared = try model().prepareCheckpoint(rawCheckpoint())
            weights = prepared.weights
            let plan = try #require(prepared.perLayerQuantization)
            var quantization = json(of: try #require(plan.quantization))
            for (layer, option) in plan.perLayerQuantization {
                guard case .quantize(let settings) = option else { continue }
                quantization[layer] = json(of: settings)
            }
            config["quantization"] = quantization
        }
        try save(
            arrays: weights, url: directory.appendingPathComponent("model.\(weightsExtension)"))
        try JSONSerialization.data(withJSONObject: config)
            .write(to: directory.appendingPathComponent(configName))
    }

    /// `settings` as a `config.json` states them.
    private static func json(of settings: BaseConfiguration.Quantization) -> [String: Any] {
        ["group_size": settings.groupSize, "bits": settings.bits, "mode": "affine"]
    }

    /// A model of random weight with the configuration of the tiny checkpoint.
    static func model() throws -> Qwen4ExpModel {
        try Qwen4ExpModel(configuration())
    }

    /// The tensors of the tiny checkpoint in ``Layout/affine8``, quantized at `settings`.
    private static func affine8Weights(_ settings: BaseConfiguration.Quantization) throws
        -> [String: MLXArray]
    {
        var (weights, quantizedLayers) = try dequantizedWeights()
        for layer in quantizedLayers {
            let packed = quantized(
                try #require(weights["\(layer).weight"]), groupSize: settings.groupSize,
                bits: settings.bits)
            weights["\(layer).weight"] = packed.wq
            weights["\(layer).scales"] = packed.scales.asType(.bfloat16)
            weights["\(layer).biases"] = packed.biases?.asType(.bfloat16)
        }
        return try Dictionary(
            uniqueKeysWithValues: fusingExperts(of: weights).map { (hfName($0), $1) })
    }

    /// The tensors of the tiny checkpoint in floating point, and the layers it quantizes.
    private static func dequantizedWeights() throws
        -> (weights: [String: MLXArray], quantizedLayers: [String])
    {
        let raw = try rawCheckpoint()
        var weights = raw.weights
        let scales = ".scales"
        let layers = weights.keys.filter { $0.hasSuffix(scales) }.map {
            String($0.dropLast(scales.count))
        }
        for layer in layers {
            let stored = try #require(raw.perLayerQuantization?.quantization(layer: layer))
            let packed = try #require(weights["\(layer).weight"])
            let packedScales = try #require(raw.weights["\(layer)\(scales)"])
            weights["\(layer)\(scales)"] = nil
            weights["\(layer).weight"] = dequantized(
                packed, scales: packedScales,
                biases: weights.removeValue(forKey: "\(layer).biases"),
                groupSize: stored.groupSize, bits: stored.bits)
        }
        return (weights, layers)
    }

    /// `weights` with the gate and up projections of the experts fused under the HF name,
    /// `experts.gate_up_proj`, which holds the packed weight itself.
    private static func fusingExperts(of weights: [String: MLXArray]) throws
        -> [String: MLXArray]
    {
        var fused = weights
        for (name, gateRows) in weights where name.contains(".switch_mlp.gate_proj.") {
            let upName = name.replacingOccurrences(of: ".gate_proj.", with: ".up_proj.")
            let upRows = try #require(weights[upName])
            fused[name] = nil
            fused[upName] = nil
            fused[
                hfExpertName(name).replacingOccurrences(of: ".gate_proj", with: ".gate_up_proj")] =
                concatenated([gateRows, upRows], axis: 1)
        }
        return fused
    }

    /// The HF name of a stacked expert tensor: `experts`, with the packed weight under the bare
    /// name of its projection. Any other name stays.
    private static func hfExpertName(_ name: String) -> String {
        guard name.contains(".switch_mlp.") else { return name }
        let expert = name.replacingOccurrences(of: ".switch_mlp.", with: ".experts.")
        return expert.hasSuffix(".weight") ? String(expert.dropLast(".weight".count)) : expert
    }

    /// The HF name of a tensor of the tiny checkpoint.
    private static func hfName(_ name: String) -> String {
        hfExpertName(name)
            .replacingOccurrences(of: "language_model.model.", with: "model.language_model.")
            .replacingOccurrences(of: "language_model.lm_head", with: "lm_head")
            .replacingOccurrences(of: ".ngram_embedding.shards.", with: ".ngram_embedding.shard_")
    }

    /// The goldens of the reference, by name: `ids`, `logits`, `hyperStreams`,
    /// `chunkedLogits`, `decodeTokens` and `decodeLogits`.
    static func goldens() throws -> [String: MLXArray] {
        let url = try #require(
            Bundle.module.url(forResource: goldensName, withExtension: weightsExtension))
        return try loadArrays(url: url)
    }

    /// The golden named `name`.
    static func golden(_ name: String) throws -> MLXArray {
        try #require(try goldens()[name])
    }
}
