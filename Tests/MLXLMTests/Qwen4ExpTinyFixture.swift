// Copyright © 2026 Apple Inc.

import Foundation
import MLX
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

    /// The bytes of the `config.json` of the tiny checkpoint.
    private static func configData() throws -> Data {
        try Data(contentsOf: directory().appendingPathComponent("config.json"))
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
    /// - Parameter adjust: Changes the text configuration before the model is made, for a size
    ///   that no weight depends on, such as the indexer budget; nothing by default.
    static func loadModel(
        adjusting adjust: (inout Qwen4ExpTextConfiguration) -> Void = { _ in }
    ) async throws -> Qwen4ExpModel {
        let data = try configData()
        let base = try baseConfiguration(from: data)
        var configuration = try configuration(from: data)
        adjust(&configuration.textConfiguration)
        let model = Qwen4ExpModel(configuration)
        try await loadWeights(
            modelDirectory: try directory(), model: model,
            perLayerQuantization: base.perLayerQuantization)
        model.train(false)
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
