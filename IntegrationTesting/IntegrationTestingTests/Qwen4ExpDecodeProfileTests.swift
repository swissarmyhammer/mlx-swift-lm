// Copyright © 2026 Apple Inc.
//
// A profile of one greedy decode step, of one MTP verify forward of each length, and of a
// prompt prefill of a `qwen4_exp` (Qwen3.8-Flash-Next) model on random weights: four decoder layers (three gated delta net layers, then one QSA attention layer, a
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
// Each measurement line starts with `QWEN4EXP DECODE PROFILE:`, `QWEN4EXP VERIFY PROFILE:` or
// `QWEN4EXP PREFILL PROFILE:`. The decode profile times the step after the prompt, and again
// over a cache of 1500 keys, below the indexer budget, where the decode attention of the full
// layer reads a cache of more than `DecodeAttentionKernel.fewestKeys` keys.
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

    /// The keys of each full-attention cache at the first timed step of the decode profile
    /// below the indexer budget: past `DecodeAttentionKernel.fewestKeys`, and below the budget
    /// of 2048 keys after the timed steps too.
    private static let belowBudgetKeys = 1500

    /// The random seed of the weights and of the prompt.
    private static let seed: UInt64 = 2026_12_01

    /// The milliseconds of one second.
    private static let millisecondsPerSecond = 1e3

    /// The prefix of each measurement line.
    private static let prefix = "QWEN4EXP DECODE PROFILE:"

    /// The prefix of each verify measurement line.
    private static let verifyPrefix = "QWEN4EXP VERIFY PROFILE:"

    /// The prefix of each prefill measurement line.
    private static let prefillPrefix = "QWEN4EXP PREFILL PROFILE:"

    /// The tokens of each timed verify: the bonus token and one to five drafts, up to the most
    /// tokens the gated delta kernel holds in one run.
    private static let verifyTokenCounts = 2 ... GatedDeltaDecodeKernel.mostTokens

    /// The tokens of a verify that its rewind keeps: the bonus token, which no rollback rejects.
    private static let keptVerifyTokens = 1

    /// The untimed verifies of each length before its timed ones.
    private static let verifyWarmUps = 4

    /// The timed verifies of one verify measurement.
    private static let timedVerifies = 16

    /// The prompt lengths of the prefill profile: a typical agent follow-up turn, below the
    /// indexer budget of 2048 keys, and a prompt past it.
    private static let prefillPromptTokens = [1536, 8192]

    /// The prefill steps of the prefill profile: the generic step and the step of Qwen 3.5.
    private static let prefillStepSizes = [512, 2048]

    /// The measurements of each prefill; the median counts.
    private static let prefillMeasurements = 3

    /// The bytes of one gibibyte.
    private static let bytesPerGiB = Double(1 << 30)

    /// The attoseconds of one millisecond.
    private static let attosecondsPerMillisecond = 1e15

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
        let warmed = try warmedUpCache(model, context: context)
        var token = warmed.token
        return milliseconds {
            for _ in 0 ..< timedSteps {
                token = step(model, token, cache: warmed.cache)
            }
        }
    }

    /// A cache that holds the prompt, `context` random keys and values, and `warmUpSteps`
    /// greedy decode steps, and the token the last of those steps chose, `[1, 1]`.
    ///
    /// - Parameters:
    ///   - model: The model.
    ///   - context: The random keys and values ``fillContext(_:cache:tokens:)`` appends after
    ///     the prompt.
    /// - Returns: The cache and the last token.
    private static func warmedUpCache(_ model: Qwen4ExpModel, context: Int = 0) throws -> (
        cache: [KVCache], token: MLXArray
    ) {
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
        return (cache, token)
    }

    /// The milliseconds that `body` takes.
    private static func milliseconds(_ body: () throws -> Void) rethrows -> Double {
        let clock = ContinuousClock()
        let start = clock.now
        try body()
        let elapsed = (clock.now - start).components
        return Double(elapsed.seconds) * millisecondsPerSecond
            + Double(elapsed.attoseconds) / attosecondsPerMillisecond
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

    /// Times ``measurements`` runs of ``timedSteps`` greedy decode steps after a context of
    /// `context` tokens, and prints the median milliseconds of one step, after `label`.
    ///
    /// - Parameters:
    ///   - label: The text after the prefix of the line, or nothing.
    ///   - context: The random keys and values ``fillContext(_:cache:tokens:)`` appends after
    ///     the prompt.
    private static func profileGreedyDecodeStep(label: String, context: Int) throws {
        let model = try makeModel()
        let times = try (0 ..< measurements).map { _ in
            try decodeMilliseconds(model, context: context) / Double(timedSteps)
        }.sorted()
        let median = times[times.count / 2]
        print(
            "\(prefix)\(label) \(String(format: "%.3f", median)) ms/token median, "
                + "\(String(format: "%.1f", millisecondsPerSecond / median)) tok/s, "
                + "runs \(times.map { String(format: "%.3f", $0) }.joined(separator: " "))")
        #expect(median > 0)
    }

    @Test func greedyDecodeStep() throws {
        try Self.profileGreedyDecodeStep(label: "", context: 0)
    }

    /// The decode step over a cache of ``belowBudgetKeys`` keys: the prompt, the context and
    /// the warm-up steps.
    @Test func greedyDecodeStepBelowTheBudget() throws {
        try Self.profileGreedyDecodeStep(
            label: " \(Self.belowBudgetKeys) keys:",
            context: Self.belowBudgetKeys - Self.promptTokens - Self.warmUpSteps)
    }

    /// The model state of an MTP verify that keeps the recurrent snapshots of an in-place
    /// rewind, as the MTP iterator asks for it.
    private static var verifyState: LMOutput.State {
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpVerifyKeepsSnapshotsKey] = true
        return state
    }

    /// One verify forward of `tokens`, `[1, T]`, evaluated with its hyper streams, then the
    /// rewind of its `T - 1` drafts.
    ///
    /// No rollback rejects the bonus token at the head of a verify, so the rewind leaves the
    /// cache one token past where the verify found it, as a round that rejects every draft.
    ///
    /// - Returns: The milliseconds of the forward and its evaluation, without the rewind, and
    ///   whether the rewind left each layer cache one token past its offset before the verify.
    private static func verify(_ model: Qwen4ExpModel, _ tokens: MLXArray, cache: [KVCache])
        throws -> (milliseconds: Double, keptBonusToken: Bool)
    {
        let offsets = cache.map(\.offset)
        let drafts = tokens.dim(1) - keptVerifyTokens
        let elapsed = try milliseconds {
            let output = model(LMInput.Text(tokens: tokens), cache: cache, state: verifyState)
            let streams = try #require(output.state?[mtpLastHiddenStatesKey])
            eval(output.logits, streams)
        }
        let rewound = rewindSpeculativePromptCache(cache, numTokens: drafts)
        eval(cache)
        let kept = cache.map(\.offset) == offsets.map { $0 + keptVerifyTokens }
        return (elapsed, rewound == drafts && kept)
    }

    /// The mean milliseconds of `timedVerifies` verifies of `tokenCount` tokens after
    /// `verifyWarmUps` untimed ones, and whether each of them kept the bonus token only.
    private static func verifyMilliseconds(
        _ model: Qwen4ExpModel, tokenCount: Int, cache: [KVCache]
    ) throws -> (milliseconds: Double, keptBonusToken: Bool) {
        let tokens = MLXRandom.randInt(
            low: 0, high: model.vocabularySize, [1, tokenCount], key: MLXRandom.key(seed))
        let runs = try (0 ..< verifyWarmUps + timedVerifies).map { _ in
            try verify(model, tokens, cache: cache)
        }
        let timed = runs.dropFirst(verifyWarmUps).map(\.milliseconds)
        return (timed.reduce(0, +) / Double(timedVerifies), runs.allSatisfy(\.keptBonusToken))
    }

    @Test func verifyForward() throws {
        let model = try Self.makeModel()
        let (cache, _) = try Self.warmedUpCache(model)
        for tokenCount in Self.verifyTokenCounts {
            let runs = try (0 ..< Self.measurements).map { _ in
                try Self.verifyMilliseconds(model, tokenCount: tokenCount, cache: cache)
            }
            let times = runs.map(\.milliseconds).sorted()
            let median = times[times.count / 2]
            print(
                "\(Self.verifyPrefix) T=\(tokenCount) \(String(format: "%.3f", median)) ms median, "
                    + "runs \(times.map { String(format: "%.3f", $0) }.joined(separator: " "))")
            #expect(
                runs.allSatisfy { $0.keptBonusToken },
                "each verify of \(tokenCount) tokens and its rewind keep the bonus token only")
        }
    }

    /// One prefill of a random prompt of `promptTokens` tokens into a new cache, through
    /// `prepare(_:cache:state:prefill:)` in steps of `stepSize`, then `nextTokenLogits` over the
    /// tokens it leaves, as `TokenIterator` runs them, with the argmax of the last row evaluated.
    ///
    /// - Returns: The milliseconds of the prefill, the peak bytes of the memory it used, and the
    ///   offset of each layer cache after it.
    private static func prefill(_ model: Qwen4ExpModel, promptTokens: Int, stepSize: Int)
        throws -> (milliseconds: Double, peakBytes: Int, offsets: [Int])
    {
        let cache = try model.newCache(parameters: nil)
        let prompt = MLXRandom.randInt(
            low: 0, high: model.vocabularySize, [promptTokens], key: MLXRandom.key(seed))
        eval(prompt)
        Memory.clearCache()
        Memory.peakMemory = 0
        let elapsed = try milliseconds {
            let prepared = try model.prepare(
                LMInput(tokens: prompt), cache: cache, state: nil,
                prefill: PrefillParameters(stepSize: stepSize))
            let output: LMOutput
            switch prepared {
            case .tokens(let remainder):
                output = model.nextTokenLogits(
                    remainder[text: .newAxis], cache: cache, state: nil)
            case .logits(let logits):
                output = logits
            }
            eval(argMax(output.logits[0..., -1, 0...], axis: -1), cache)
        }
        return (elapsed, Memory.peakMemory, cache.map(\.offset))
    }

    @Test func prefill() throws {
        let model = try Self.makeModel()
        for promptTokens in Self.prefillPromptTokens {
            for stepSize in Self.prefillStepSizes {
                let runs = try (0 ..< Self.prefillMeasurements).map { _ in
                    try Self.prefill(model, promptTokens: promptTokens, stepSize: stepSize)
                }
                let times = runs.map(\.milliseconds).sorted()
                let median = times[times.count / 2]
                let peakBytes = runs.map(\.peakBytes).max() ?? 0
                let tokensPerSecond = Double(promptTokens) * Self.millisecondsPerSecond / median
                print(
                    "\(Self.prefillPrefix) prompt \(promptTokens) step \(stepSize): "
                        + "\(String(format: "%.1f", tokensPerSecond)) tok/s, "
                        + "\(String(format: "%.1f", median)) ms median, peak \(peakBytes) bytes "
                        + "(\(String(format: "%.2f", Double(peakBytes) / Self.bytesPerGiB)) GiB), "
                        + "runs \(times.map { String(format: "%.1f", $0) }.joined(separator: " "))")
                for run in runs {
                    #expect(
                        run.offsets.allSatisfy { $0 == promptTokens },
                        "prompt \(promptTokens) step \(stepSize): offsets \(run.offsets)")
                }
            }
        }
    }
}
