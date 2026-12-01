// Copyright © 2026 Apple Inc.
//
// A profile of one greedy decode step of a `qwen4_exp` (Qwen3.8-Flash-Next) model on random
// weights: four decoder layers (three gated delta net layers, then one QSA attention layer, a
// PLE on the third layer) at the real widths — hidden 2560, 16 key and 48 value GDN heads of
// 128, 24 query and 2 key-value heads of 256, 512 experts of 640 with 10 per token, a shared
// expert of 640, 4 hyper-connection streams of rank 320, and the real vocabulary — quantized
// as the 4-bit checkpoint is: affine 4-bit in groups of 32, the router and the shared expert
// gate 8-bit in groups of 64. The PLE n-gram tables are small: their size does not change the
// work of a step, one row per head.
//
// It downloads nothing and holds nothing of the times: it prints them. Build for Release, or
// the numbers measure the debug build:
//
//     xcodebuild test -skipPackagePluginValidation \
//         -project IntegrationTesting/IntegrationTesting.xcodeproj \
//         -scheme IntegrationTesting -destination 'platform=macOS' \
//         -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
//         -only-testing:IntegrationTestingTests/Qwen4ExpDecodeProfileTests
//
// Each measurement line starts with `QWEN4EXP DECODE PROFILE:`.
//
// The context sweep times the same step after a context of 2k, 8k, 32k and 64k tokens, on the
// gathered QSA path and on the reference path of mlx-lm (`gathersSparseAttention`), and prints
// one `QWEN4EXP CONTEXT PROFILE:` line for each context and path. The two paths alternate run
// by run in one process, so a shared GPU loads both alike. Random keys and values fill
// the context of each full-attention layer: the cost of a step depends on the count of cached
// keys, not on their values, and a 64k prefill at the real widths would take minutes.
//
// `swift test` is BLIND to this file. No SwiftPM target holds `IntegrationTesting/`.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct Qwen4ExpDecodeProfileTests {

    /// The text configuration of the profile: the real widths over four layers.
    private static let configurationJSON = """
        {
          "model_type": "qwen4_exp",
          "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560, "num_hidden_layers": 4, "full_attention_interval": 4,
            "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256,
            "vocab_size": 248320, "rms_norm_eps": 1e-6, "eos_token_id": 248044,
            "rope_parameters": {
              "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25
            },
            "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "hc_count": 4, "hc_lowrank": 320,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 20000,
            "ple_embed_dim": 2560, "ple_layer_ids": [2], "ple_conv_kernel_size": 4,
            "output_gate_type": "sigmoid", "tie_word_embeddings": false
          }
        }
        """

    /// The bits and the group size of most weights of the 4-bit checkpoint.
    private static let bits = 4
    private static let groupSize = 32

    /// The bits and the group size of the router and of the shared expert gate.
    private static let gateBits = 8
    private static let gateGroupSize = 64

    /// The modules the checkpoint keeps at 8 bits, by the last part of their path.
    private static let eightBitModules: Set<String> = ["gate", "shared_expert_gate"]

    /// The prompt tokens before the timed steps.
    private static let promptTokens = 64

    /// The untimed decode steps before the timed ones.
    private static let warmUpSteps = 16

    /// The timed decode steps of one measurement.
    private static let timedSteps = 128

    /// The measurements; the median counts.
    private static let measurements = 5

    /// The random seed of the weights and of the prompt.
    private static let seed: UInt64 = 2026_12_01

    /// The milliseconds of one second.
    private static let millisecondsPerSecond = 1e3

    /// The prefix of each measurement line.
    private static let prefix = "QWEN4EXP DECODE PROFILE:"

    /// The model on random weights, quantized as the checkpoint is, one layer at a time so that
    /// the float32 expert weights of only one layer stand at once.
    private static func makeModel() throws -> Qwen4ExpModel {
        MLXRandom.seed(seed)
        let configuration = try JSONDecoder().decode(
            Qwen4ExpConfiguration.self, from: Data(configurationJSON.utf8))
        let model = Qwen4ExpModel(configuration)
        for layer in model.model.layers {
            toBFloat16(layer)
            quantize(model: layer, filter: quantization)
            eval(layer)
            Memory.clearCache()
        }
        let outerModules: [Module] =
            [model.model.embedTokens, model.model.hyperConnectionMixer]
            + (model.lmHead.map { [$0] } ?? [])
        outerModules.forEach(toBFloat16)
        quantize(model: model) { path, module in
            path.hasPrefix(layersPath) ? nil : quantization(path, module)
        }
        eval(model)
        try model.prepare()
        // Inference mode, as the model factory leaves a loaded model.
        model.train(false)
        return model
    }

    /// The path of the decoder layers, which ``makeModel()`` quantizes one at a time.
    private static let layersPath = "model.layers."

    /// Casts the parameters of `module` to bfloat16, the dtype of the checkpoint.
    private static func toBFloat16(_ module: Module) {
        module.update(parameters: module.parameters().mapValues { $0.asType(.bfloat16) })
    }

    /// The quantization of the module at `path`, as the 4-bit checkpoint has it, or `nil` for a
    /// module that does not quantize.
    private static func quantization(_ path: String, _ module: Module) -> (
        groupSize: Int, bits: Int, mode: QuantizationMode
    )? {
        guard module is Quantizable, !(module is Quantized) else { return nil }
        let name = path.split(separator: ".").last.map(String.init) ?? path
        return eightBitModules.contains(name)
            ? (gateGroupSize, gateBits, .affine) : (groupSize, bits, .affine)
    }

    /// The milliseconds of `timedSteps` greedy decode steps, each one evaluated before the
    /// next, as a generation runs them, after a prompt and `warmUpSteps` steps.
    ///
    /// - Parameters:
    ///   - model: The model.
    ///   - timedSteps: The timed steps.
    ///   - context: The random keys and values ``fillContext(_:cache:tokens:)`` appends after
    ///     the prompt.
    /// - Returns: The milliseconds of all the timed steps.
    private static func decodeMilliseconds(
        _ model: Qwen4ExpModel, timedSteps: Int = Self.timedSteps, context: Int = 0
    ) throws -> Double {
        let cache = try model.newCache(parameters: nil)
        let prompt = MLXRandom.randInt(
            low: 0, high: model.vocabularySize, [1, promptTokens], key: MLXRandom.key(seed))
        var token = step(model, prompt, cache: cache)
        if context > 0 {
            fillContext(model, cache: cache, tokens: context)
        }
        for _ in 0 ..< warmUpSteps {
            token = step(model, token, cache: cache)
        }
        let clock = ContinuousClock()
        let start = clock.now
        for _ in 0 ..< timedSteps {
            token = step(model, token, cache: cache)
        }
        let elapsed = (clock.now - start).components
        return Double(elapsed.seconds) * millisecondsPerSecond
            + Double(elapsed.attoseconds) / 1e15
    }

    /// One greedy step: the argmax of the last logits, `[1, 1]`, evaluated.
    private static func step(_ model: Qwen4ExpModel, _ tokens: MLXArray, cache: [KVCache])
        -> MLXArray
    {
        let logits = model(LMInput.Text(tokens: tokens), cache: cache, state: nil).logits
        let next = argMax(logits[0..., -1, 0...], axis: -1).reshaped(1, 1)
        eval(next)
        return next
    }

    /// The contexts of the sweep, in tokens past the prompt.
    private static let sweepContexts = [2048, 8192, 32768, 65536]

    /// The timed decode steps of one measurement of the sweep.
    private static let sweepTimedSteps = 32

    /// The measurements of each context and path of the sweep; the median counts.
    private static let sweepMeasurements = 3

    /// The prefix of each line of the sweep.
    private static let sweepPrefix = "QWEN4EXP CONTEXT PROFILE:"

    /// The paths of the sweep: the name of each, and whether it gathers its keys.
    private static let sweepPaths = [("gathered", true), ("reference", false)]

    /// Appends `tokens` random keys and values to each full-attention cache of `cache`, in both
    /// children, as a prefill of `tokens` tokens would leave them.
    private static func fillContext(_ model: Qwen4ExpModel, cache: [KVCache], tokens: Int) {
        let sizes = model.configuration.textConfiguration.attentionConfiguration
        for case let list as CacheList in cache {
            let keys = MLXRandom.normal([1, sizes.kvHeads, tokens, sizes.headDim])
                .asType(.bfloat16)
            _ = list[Qwen4ExpAttentionCacheChild.attention].update(keys: keys, values: keys)
            let indexerKeys = MLXRandom.normal([1, 1, tokens, sizes.indexerHeadDim])
                .asType(.bfloat16)
            _ = list[Qwen4ExpAttentionCacheChild.indexer].update(
                keys: indexerKeys,
                values: Qwen4ExpIndexerKeyCache.placeholderValues(for: indexerKeys))
            eval(list.innerState())
        }
    }

    /// The milliseconds of one decode step after a context of `context` tokens on each path of
    /// `attentions`: the median of ``sweepMeasurements`` runs of ``sweepTimedSteps`` steps,
    /// each run after ``warmUpSteps`` steps. The paths alternate run by run, so a load that
    /// another process puts on the GPU falls on both paths alike.
    ///
    /// - Returns: The median milliseconds of each path, in the order of ``sweepPaths``.
    private static func interleavedSweepMilliseconds(
        _ model: Qwen4ExpModel, attentions: [Qwen4ExpAttention], context: Int
    ) throws -> [Double] {
        var times = Array(repeating: [Double](), count: sweepPaths.count)
        for _ in 0 ..< sweepMeasurements {
            for (index, path) in sweepPaths.enumerated() {
                attentions.forEach { $0.gathersSparseAttention = path.1 }
                times[index].append(
                    try decodeMilliseconds(model, timedSteps: sweepTimedSteps, context: context)
                        / Double(sweepTimedSteps))
            }
        }
        return times.map { $0.sorted()[$0.count / 2] }
    }

    @Test func decodeStepAgainstContext() throws {
        let model = try Self.makeModel()
        let attentions = model.model.layers.compactMap(\.selfAttn)
        #expect(!attentions.isEmpty)
        for context in Self.sweepContexts {
            let medians = try Self.interleavedSweepMilliseconds(
                model, attentions: attentions, context: context)
            for (path, median) in zip(Self.sweepPaths, medians) {
                print(
                    "\(Self.sweepPrefix) context \(context) \(path.0): "
                        + "\(String(format: "%.3f", median)) ms/token median, "
                        + "\(String(format: "%.1f", Self.millisecondsPerSecond / median)) tok/s")
                #expect(median > 0)
            }
        }
        attentions.forEach { $0.gathersSparseAttention = true }
    }

    @Test func greedyDecodeStep() throws {
        let model = try Self.makeModel()
        let times = try (0 ..< Self.measurements).map { _ in
            try Self.decodeMilliseconds(model) / Double(Self.timedSteps)
        }.sorted()
        let median = times[times.count / 2]
        print(
            "\(Self.prefix) \(String(format: "%.3f", median)) ms/token median, "
                + "\(String(format: "%.1f", Self.millisecondsPerSecond / median)) tok/s, "
                + "runs \(times.map { String(format: "%.3f", $0) }.joined(separator: " "))")
        #expect(median > 0)
    }
}
