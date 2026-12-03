// Copyright © 2026 Apple Inc.
//
// The measurement behind the int8 NAX path of the affine quantized matmul of MLX (#4802,
// `qmm_int_nax`) for the prefill of Qwen3.8-27B (`qwen3_5`) and of Qwen3.8-Flash-Next
// (`qwen4_exp`) at the widths of one process of two (tensor parallel), on random weights.
//
// On a GPU with neural accelerators, MLX quantizes the bfloat16 rows of an affine quantized
// matmul to int8 in groups of the weight group size, and multiplies them with int8 MMAs, when
// `MLX_ENABLE_INT8_QMM` is not `0`, the weights have 4, 6 or 8 bits in groups of 64 or more,
// the input and output widths are multiples of 64, there are 32 rows or more, and the output
// tiles of 64 by 64 number at least 1.5 per GPU core (`use_qmm_int_nax` in
// `mlx/backend/metal/quantized.cpp`). MLX reads the variable through `config::get` at each
// dispatch, which keeps the value of the environment at the first read for the rest of the
// process, so a later `setenv` changes nothing. The profile sets the value through
// `mlx::core::config::update`, which MLX exports but the C API of mlx-swift does not wrap, and
// evaluates each path whole before the next.
//
//  - `projections`: each quantized projection of one process at prefill row counts, int8 on
//    (A) and off (B), timed in turn: A B, then B A. Each line gives the median milliseconds
//    of each path, whether the int8 path ran (its output differs from that of the bfloat16
//    path), and the RMS error of each path relative to the RMS of a float32 product of the
//    dequantized weights and the same bfloat16 rows.
//  - `qwen38Prefill` and `qwen4ExpPrefill`: the prefill of a prompt of 1536 and of 8192
//    tokens in steps of 2048 (`Qwen35PrefillPolicy.defaultStepSize`), int8 on and off, timed
//    in turn, then the logits of the last token with int8 on against off; then the prompt
//    cache reuse: a prompt of ``reusePrefixTokens`` tokens, then a continuation of each of
//    ``continuationTokens`` tokens on the warm cache, against a cold prefill of both, with
//    int8 off and on. The steps of a cold prefill and of a warm continuation have different
//    row counts, and so different projections take the int8 path.
//
// Logit lines give the largest absolute difference, the KL divergence of the second
// distribution from the first in nats, and whether the argmax agrees.
//
// It downloads nothing and holds nothing of the numbers: it prints them. Build for Release,
// or the numbers measure the debug build:
//
//     xcodebuild test -skipPackagePluginValidation \
//         -project IntegrationTesting/IntegrationTesting.xcodeproj \
//         -scheme IntegrationTesting -destination 'platform=macOS' \
//         -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
//         -only-testing:IntegrationTestingTests/Int8QuantizedMatmulProfileTests
//
// Each measurement line starts with `INT8 QMM PROFILE:`.
//
// `swift test` is BLIND to this file. No SwiftPM target holds `IntegrationTesting/`.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct Int8QuantizedMatmulProfileTests {

    // MARK: - The switch

    /// The setting that MLX reads at each dispatch of an affine quantized matmul.
    private static let int8Setting = "MLX_ENABLE_INT8_QMM"

    /// The setting that MLX reads to compute a float32 matmul in TF32 on NAX kernels. The
    /// float32 reference of ``projections()`` needs float32 arithmetic.
    private static let tf32Setting = "MLX_ENABLE_TF32"

    /// `void mlx::core::config::update(const char *name, int value)`.
    private typealias ConfigUpdate = @convention(c) (UnsafePointer<CChar>, Int32) -> Void

    /// The mangled name of `mlx::core::config::update(const char *, int)`.
    private static let configUpdateSymbol = "_ZN3mlx4core6config6updateEPKci"

    /// `RTLD_DEFAULT`: a `dlsym` over every image of the process.
    private static let everyImage = UnsafeMutableRawPointer(bitPattern: -2)

    /// The setter of the MLX settings, or `nil` when no image of the process exports it.
    private static let configUpdate: ConfigUpdate? = dlsym(everyImage, configUpdateSymbol).map {
        unsafeBitCast($0, to: ConfigUpdate.self)
    }

    /// Sets the MLX setting `name` to `enabled` for the dispatches that follow.
    private static func set(_ name: String, _ enabled: Bool) throws {
        let update = try #require(configUpdate, "MLX exports \(configUpdateSymbol)")
        update(name, enabled ? 1 : 0)
    }

    /// Sets the int8 path of MLX on or off for the dispatches that follow.
    private static func setInt8(_ enabled: Bool) throws {
        try set(int8Setting, enabled)
    }

    /// The two settings of each measurement, in the order of a line: on, then off.
    private static let settings = [true, false]

    // MARK: - The profile

    /// The random seed of the weights, the rows and the prompts.
    private static let seed: UInt64 = 2026_12_02

    /// The prefix of each measurement line.
    private static let prefix = "INT8 QMM PROFILE:"

    /// The milliseconds of one second.
    private static let millisecondsPerSecond = 1e3

    /// The attoseconds of one millisecond.
    private static let attosecondsPerMillisecond = 1e15

    /// Prints one measurement line.
    private static func log(_ line: String) {
        // swiftlint:disable:next no_direct_standard_out_logs — a profile; its output is the measurement.
        print(prefix, line)
    }

    /// `value` with three decimals.
    private static func format(_ value: Double) -> String {
        String(format: "%.3f", value)
    }

    /// `value` in scientific notation with two decimals.
    private static func formatSmall(_ value: Double) -> String {
        String(format: "%.2e", value)
    }

    /// Runs `body` and measures it.
    ///
    /// - Parameter body: The work to time.
    /// - Returns: The milliseconds that `body` took.
    private static func measure(_ body: () throws -> Void) rethrows -> Double {
        let clock = ContinuousClock()
        let start = clock.now
        try body()
        let elapsed = (clock.now - start).components
        return Double(elapsed.seconds) * millisecondsPerSecond
            + Double(elapsed.attoseconds) / attosecondsPerMillisecond
    }

    /// The median milliseconds of `body` with int8 on and with int8 off, timed in turn: on then
    /// off in one sample, off then on in the next, after `warmUps` untimed runs of each.
    ///
    /// - Parameters:
    ///   - samples: The timed runs of each setting; the median counts.
    ///   - warmUps: The untimed runs of each setting before the samples.
    ///   - body: One run, which evaluates all it builds.
    /// - Returns: The median of the run with int8 on and with int8 off.
    private static func interleavedMedians(
        samples: Int, warmUps: Int, _ body: () throws -> Void
    ) throws -> (on: Double, off: Double) {
        for enabled in settings {
            try setInt8(enabled)
            for _ in 0 ..< warmUps { try body() }
        }
        let timed = try (0 ..< samples).flatMap { sample in
            let order = sample.isMultiple(of: 2) ? [0, 1] : [1, 0]
            return try order.map { index in
                try setInt8(settings[index])
                return (setting: index, milliseconds: try measure(body))
            }
        }
        let medians = settings.indices.map { index in
            let times = timed.filter { $0.setting == index }.map(\.milliseconds).sorted()
            return times[times.count / 2]
        }
        return (medians[0], medians[1])
    }

    // MARK: - Projections

    /// One quantized projection of one process.
    private struct Projection {
        /// The name in a measurement line.
        let name: String
        /// The input width.
        let inputs: Int
        /// The output width.
        let outputs: Int
        /// The bits of the weights.
        let bits: Int
        /// The group size of the weights.
        let groupSize: Int
    }

    /// The group size of the Qwen3.8-27B checkpoints, 4-bit and 8-bit.
    private static let qwen38GroupSize = 64

    /// The bit widths of the Qwen3.8-27B checkpoints.
    private static let qwen38BitWidths = [4, 8]

    /// The projections of one process of two of Qwen3.8-27B that a prefill runs: half of the
    /// heads, of the gated delta value heads and of the MLP width. `in_proj_b` and `in_proj_a`
    /// (24 outputs) and the LM head (the last token only) are not among them.
    private static func qwen38Projections(bits: Int) -> [Projection] {
        [
            ("GDN in_proj_qkv", 5120, 5120), ("GDN in_proj_z", 5120, 3072),
            ("GDN out_proj", 3072, 5120), ("attention q_proj", 5120, 6144),
            ("attention k_proj/v_proj", 5120, 512), ("attention o_proj", 3072, 5120),
            ("MLP gate_proj/up_proj", 5120, 8704), ("MLP down_proj", 8704, 5120),
        ].map {
            Projection(
                name: "Qwen3.8-27B \(bits)-bit \($0.0)", inputs: $0.1, outputs: $0.2, bits: bits,
                groupSize: qwen38GroupSize)
        }
    }

    /// The projections of one process of two of Qwen3.8-Flash-Next: the router, 8-bit in
    /// groups of 64, which each process keeps whole, and the shared expert gate/up projection,
    /// 4-bit in groups of 32 as every other projection of the checkpoint, which the int8 path
    /// does not take.
    private static let qwen4ExpProjections = [
        Projection(
            name: "Qwen3.8-Flash-Next 8-bit router", inputs: 2560, outputs: 512, bits: 8,
            groupSize: 64),
        Projection(
            name: "Qwen3.8-Flash-Next 4-bit shared expert gate_proj", inputs: 2560,
            outputs: 320, bits: 4, groupSize: 32),
    ]

    /// The rows of the projection profile: from the fewest rows of the int8 path to a prefill
    /// step.
    private static let projectionRows = [32, 64, 128, 256, 512, 1024, 2048]

    /// The untimed passes of each setting before the samples of a projection.
    private static let projectionWarmUps = 3

    /// The timed samples of each setting of a projection.
    private static let projectionSamples = 9

    /// The passes of one sample of a projection, each evaluated before the next.
    private static let projectionPassesPerSample = 8

    /// The RMS of `x`, in float32.
    private static func rms(_ x: MLXArray) -> Double {
        Double(sqrt(mean(square(x.asType(.float32)))).item(Float.self))
    }

    @Test func projections() throws {
        try Self.profileProjections()
    }

    /// The profile of each projection of ``qwen38Projections(bits:)`` and
    /// ``qwen4ExpProjections`` at each row count of ``projectionRows``.
    private static func profileProjections() throws {
        let gpu = try #require(GPUArchitecture.current)
        log(
            "GPU \(GPU.deviceInfo().architecture): generation \(gpu.generation), "
                + "neural accelerators \(gpu.hasNeuralAccelerators)")
        #expect(
            gpu.hasNeuralAccelerators,
            "the int8 path of MLX runs only on a GPU with neural accelerators")
        try set(tf32Setting, false)
        let projections =
            qwen38BitWidths.flatMap { qwen38Projections(bits: $0) } + qwen4ExpProjections
        for projection in projections {
            MLXRandom.seed(seed)
            let weight = MLXRandom.normal([projection.outputs, projection.inputs])
                .asType(.bfloat16)
            let (wq, scales, biases) = quantized(
                weight, groupSize: projection.groupSize, bits: projection.bits)
            let reference = dequantized(
                wq, scales: scales, biases: biases, groupSize: projection.groupSize,
                bits: projection.bits, dtype: .float32)
            eval(wq, scales, reference)
            let product = { (x: MLXArray) in
                quantizedMM(
                    x, wq, scales: scales, biases: biases, groupSize: projection.groupSize,
                    bits: projection.bits)
            }
            for rows in projectionRows {
                let x = MLXRandom.normal([rows, projection.inputs], key: MLXRandom.key(seed))
                    .asType(.bfloat16)
                let exact = matmul(x.asType(.float32), reference.transposed())
                let outputs = try settings.map { enabled in
                    try setInt8(enabled)
                    let output = product(x)
                    eval(exact, output)
                    return output
                }
                let ran = !arrayEqual(outputs[0], outputs[1]).item(Bool.self)
                let exactRMS = rms(exact)
                let errors = outputs.map { rms($0.asType(.float32) - exact) / exactRMS }
                let medians = try interleavedMedians(
                    samples: projectionSamples, warmUps: projectionWarmUps
                ) {
                    for _ in 0 ..< projectionPassesPerSample { eval(product(x)) }
                }
                log(
                    "\(projection.name) K=\(projection.inputs) N=\(projection.outputs) "
                        + "rows \(rows): int8 \(ran ? "ran" : "idle"), "
                        + "on \(format(medians.on / Double(projectionPassesPerSample))) ms, "
                        + "off \(format(medians.off / Double(projectionPassesPerSample))) ms, "
                        + "off/on \(format(medians.off / medians.on)), "
                        + "relative RMS error on \(formatSmall(errors[0])), "
                        + "off \(formatSmall(errors[1]))")
                #expect(medians.on > 0 && medians.off > 0)
            }
            Memory.clearCache()
        }
    }

    // MARK: - Models

    /// The prompts of the prefill profile: a typical agent follow-up turn, and a long prompt
    /// of four steps.
    private static let prefillPromptTokens = [1536, 8192]

    /// The prefill step of both models: `Qwen35PrefillPolicy.defaultStepSize`.
    private static let prefillStepSize = Qwen35PrefillPolicy.defaultStepSize

    /// The untimed prefills of each setting before the samples.
    private static let prefillWarmUps = 1

    /// The timed prefills of each setting.
    private static let prefillSamples = 5

    /// The prompt of the cache reuse profile before the continuation.
    private static let reusePrefixTokens = 1536

    /// The continuations of the cache reuse profile: below the fewest rows of the int8 path,
    /// past it for the widest projections only, past it for every projection but the
    /// narrowest, and past it for every projection.
    private static let continuationTokens = [24, 48, 200, 1000]

    /// Casts the parameters of `module` to bfloat16, the dtype of the checkpoints.
    private static func toBFloat16(_ module: Module) {
        module.update(parameters: module.parameters().mapValues { $0.asType(.bfloat16) })
    }

    /// Quantizes `model` as `quantization` says, one decoder layer at a time so that the
    /// float32 random weights of only one layer stand at once, then prepares it as the model
    /// factory does.
    ///
    /// - Parameters:
    ///   - model: The model of random weights.
    ///   - layers: Its decoder layers.
    ///   - layersPath: The path of its decoder layers.
    ///   - quantization: The quantization of the module at a path, or `nil` for a module that
    ///     does not quantize.
    private static func quantizeLayerByLayer<Model: LanguageModel>(
        _ model: Model, layers: [Module], layersPath: String,
        quantization:
            @escaping (String, Module) -> (
                groupSize: Int, bits: Int, mode: QuantizationMode
            )?
    ) throws {
        for layer in layers {
            toBFloat16(layer)
            quantize(model: layer, filter: quantization)
            eval(layer)
            Memory.clearCache()
        }
        let outer = model.parameters().flattened().filter { !$0.0.hasPrefix(layersPath) }
        model.update(
            parameters: ModuleParameters.unflattened(outer.map { ($0.0, $0.1.asType(.bfloat16)) }))
        quantize(model: model) { path, module in
            path.hasPrefix(layersPath) ? nil : quantization(path, module)
        }
        eval(model)
        try model.prepare()
        // Inference mode, as the model factory leaves a loaded model.
        model.train(false)
    }

    /// The quantization of a module that quantizes, at `bits` bits in groups of `groupSize`.
    private static func uniform(bits: Int, groupSize: Int) -> (String, Module) -> (
        groupSize: Int, bits: Int, mode: QuantizationMode
    )? {
        { _, module in
            guard module is Quantizable, !(module is Quantized) else { return nil }
            return (groupSize, bits, .affine)
        }
    }

    /// The text configuration of one process of two of Qwen3.8-27B: half of the attention
    /// heads, of the key-value heads, of the gated delta heads and of the MLP width, at the
    /// depth of the checkpoint.
    private static let qwen38ConfigurationJSON = """
        {
          "model_type": "qwen3_5_text", "hidden_size": 5120, "num_hidden_layers": 64,
          "intermediate_size": 8704, "num_attention_heads": 12, "num_key_value_heads": 2,
          "head_dim": 256, "linear_num_key_heads": 8, "linear_num_value_heads": 24,
          "linear_key_head_dim": 128, "linear_value_head_dim": 128,
          "linear_conv_kernel_dim": 4, "full_attention_interval": 4, "rms_norm_eps": 1e-6,
          "vocab_size": 248320, "max_position_embeddings": 262144,
          "tie_word_embeddings": false, "attention_bias": false,
          "mtp_num_hidden_layers": 0, "partial_rotary_factor": 0.25,
          "rope_parameters": {
            "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25
          }
        }
        """

    /// The vocabulary of both models, from which the prompts draw their tokens.
    private static let vocabularySize = 248_320

    /// The path of the decoder layers of both models.
    private static let layersPath = "model.layers."

    /// One process of two of Qwen3.8-27B-4bit on random weights.
    private static func makeQwen38() throws -> Qwen35TextModel {
        MLXRandom.seed(seed)
        let configuration = try JSONDecoder().decode(
            Qwen35TextConfiguration.self, from: Data(qwen38ConfigurationJSON.utf8))
        let model = Qwen35TextModel(configuration)
        try quantizeLayerByLayer(
            model, layers: model.model.layers, layersPath: layersPath,
            quantization: uniform(bits: 4, groupSize: qwen38GroupSize))
        return model
    }

    /// The configuration of one process of two of Qwen3.8-Flash-Next over four decoder layers
    /// (three gated delta net layers, then one QSA attention layer, a PLE on the third): half
    /// of the attention heads, of the key-value heads, of the gated delta heads, of the
    /// expert width and of the shared expert width. The router stays whole.
    private static let qwen4ExpConfigurationJSON = """
        {
          "model_type": "qwen4_exp",
          "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560, "num_hidden_layers": 4, "full_attention_interval": 4,
            "num_attention_heads": 12, "num_key_value_heads": 1, "head_dim": 256,
            "vocab_size": 248320, "rms_norm_eps": 1e-6, "eos_token_id": 248044,
            "rope_parameters": {
              "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25
            },
            "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 320,
            "shared_expert_intermediate_size": 320,
            "linear_num_key_heads": 8, "linear_num_value_heads": 24,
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

    /// The modules that the Qwen3.8-Flash-Next checkpoint keeps at 8 bits in groups of 64, by
    /// the last part of their path; every other module is 4-bit in groups of 32.
    private static let qwen4ExpEightBitModules: Set<String> = ["gate", "shared_expert_gate"]

    /// One process of two of Qwen3.8-Flash-Next-4bit on random weights, four layers deep.
    private static func makeQwen4Exp() throws -> Qwen4ExpModel {
        MLXRandom.seed(seed)
        let configuration = try JSONDecoder().decode(
            Qwen4ExpConfiguration.self, from: Data(qwen4ExpConfigurationJSON.utf8))
        let model = Qwen4ExpModel(configuration)
        try quantizeLayerByLayer(
            model, layers: model.model.layers, layersPath: layersPath
        ) { path, module in
            guard module is Quantizable, !(module is Quantized) else { return nil }
            let name = path.split(separator: ".").last.map(String.init) ?? path
            return qwen4ExpEightBitModules.contains(name) ? (64, 8, .affine) : (32, 4, .affine)
        }
        return model
    }

    /// Prefills `tokens`, `[1, T]`, on `cache` in steps of ``prefillStepSize``, as
    /// `prepareInChunks` does, and returns the float32 logits of the last token, `[V]`.
    private static func prefill(
        _ model: any LanguageModel, _ tokens: MLXArray, cache: [KVCache]
    ) -> MLXArray {
        // The last step holds the last 1 to `prefillStepSize` tokens.
        let lastStart = (tokens.dim(1) - 1) / prefillStepSize * prefillStepSize
        for start in stride(from: 0, to: lastStart, by: prefillStepSize) {
            _ = model(
                LMInput.Text(tokens: tokens[0..., start ..< start + prefillStepSize]),
                cache: cache, state: nil)
            eval(cache)
        }
        let logits = model.nextTokenLogits(
            LMInput.Text(tokens: tokens[0..., lastStart...]), cache: cache, state: nil
        ).logits[0, -1].asType(.float32)
        eval(logits, cache)
        return logits
    }

    /// The largest absolute difference of two logit vectors, the KL divergence of the
    /// distribution of `second` from that of `first`, in nats, and whether the argmax agrees.
    private static func compare(_ first: MLXArray, _ second: MLXArray) -> String {
        let largest = abs(first - second).max().item(Float.self)
        let p = logSoftmax(first)
        let q = logSoftmax(second)
        let divergence = sum(exp(p) * (p - q)).item(Float.self)
        let agrees = argMax(first).item(Int.self) == argMax(second).item(Int.self)
        return "max |diff| \(formatSmall(Double(largest))), "
            + "KL \(formatSmall(Double(divergence))), argmax \(agrees ? "agrees" : "DIFFERS")"
    }

    /// The prefill profile of `model`: the time of each prompt of ``prefillPromptTokens``
    /// with int8 on and off, the logits of its last token with int8 on against off, and the
    /// cache reuse of each continuation of ``continuationTokens``.
    private static func profilePrefill(_ name: String, _ model: any LanguageModel) throws {
        for promptTokens in prefillPromptTokens {
            let prompt = MLXRandom.randInt(
                low: 0, high: vocabularySize, [1, promptTokens], key: MLXRandom.key(seed))
            let medians = try interleavedMedians(
                samples: prefillSamples, warmUps: prefillWarmUps
            ) {
                _ = prefill(model, prompt, cache: try model.newCache(parameters: nil))
            }
            let logits = try settings.map { enabled in
                try setInt8(enabled)
                return prefill(model, prompt, cache: try model.newCache(parameters: nil))
            }
            log(
                "\(name) prefill \(promptTokens) tokens: on \(format(medians.on)) ms "
                    + "(\(format(Double(promptTokens) / medians.on * millisecondsPerSecond)) "
                    + "tok/s), off \(format(medians.off)) ms "
                    + "(\(format(Double(promptTokens) / medians.off * millisecondsPerSecond)) "
                    + "tok/s), off/on \(format(medians.off / medians.on)); "
                    + "last logits on vs off: \(compare(logits[1], logits[0]))")
            #expect(medians.on > 0 && medians.off > 0)
            Memory.clearCache()
        }
        for continuation in continuationTokens {
            let tokens = MLXRandom.randInt(
                low: 0, high: vocabularySize, [1, reusePrefixTokens + continuation],
                key: MLXRandom.key(seed &+ UInt64(continuation)))
            let results = try settings.map { enabled in
                try setInt8(enabled)
                let cold = prefill(model, tokens, cache: try model.newCache(parameters: nil))
                let cache = try model.newCache(parameters: nil)
                _ = prefill(model, tokens[0..., ..<reusePrefixTokens], cache: cache)
                let warm = prefill(model, tokens[0..., reusePrefixTokens...], cache: cache)
                return (cold: cold, warm: warm)
            }
            log(
                "\(name) reuse \(reusePrefixTokens)+\(continuation) tokens: "
                    + "warm vs cold, int8 off: \(compare(results[1].cold, results[1].warm)); "
                    + "warm vs cold, int8 on: \(compare(results[0].cold, results[0].warm)); "
                    + "cold on vs cold off: \(compare(results[1].cold, results[0].cold)); "
                    + "warm on vs cold off: \(compare(results[1].cold, results[0].warm))")
            Memory.clearCache()
        }
    }

    @Test func qwen38Prefill() throws {
        try Self.profilePrefill("Qwen3.8-27B-4bit rank", try Self.makeQwen38())
    }

    @Test func qwen4ExpPrefill() throws {
        try Self.profilePrefill("Qwen3.8-Flash-Next-4bit rank (4 layers)", try Self.makeQwen4Exp())
    }
}
