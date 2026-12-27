// Copyright © 2026 Apple Inc.
//
// Where the time of Muse Glimmer 1.5 goes: a decode, plain and with its DFlash 2 draft, and the
// prefill of a long prompt.
//
// The suite holds nothing of the times: it prints them. Build for Release and run the suite by
// itself, as `Qwen4EngineComparisonTests` says.
//
// Each line starts with `GLIMMER PROFILE:`.

import BenchmarkHelpers
import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXNN
import MLXVLM
import Testing
import Tokenizers

@testable import MLXLMCommon

/// Muse Glimmer 1.5 as our products run it: the oQ4e target and the DFlash 2 draft of Meta.
enum MuseGlimmerPair {
    static let target = ModelConfiguration(
        id: "mlx-community/Muse-Glimmer-1.5-30B-oQ4e",
        revision: "a1db109ecb5c61a0d95db69aa093311d5c7a0165")

    static let draft = ModelConfiguration(
        id: "meta-models/Muse-Glimmer-1.5-30B-assistant",
        revision: "f8417c127ef82fd30337acd210ea2a89c9f9f65c")

    /// The target and its draft, which the suites of one test run share.
    static func load() async throws -> (target: ModelContext, draft: DFlash2DraftModel) {
        try await TestModelManager.shared.load(
            TestModelManager.key("vlm-context", target) + "+dflash2"
        ) {
            await DFlash2DraftRegistration.register()
            let context = try await VLMModelFactory.shared.load(
                from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
                configuration: target)
            let drafter = try await MTPDrafterModelFactory.shared.load(
                from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
                configuration: draft)
            return (context, try #require(drafter.model as? DFlash2DraftModel))
        }
    }
}

extension ModelLoadingSuite {
    @Suite(.serialized)
    struct MuseGlimmerDecodeProfileTests {

        /// The timed passes of each width; the median counts.
        private static let timedPasses = 24

        /// The tokens each decode writes.
        private static let decodedTokens = 256

        /// The largest gap of the two best logits that a verify pass may round the other way.
        private static let nearTieGap: Float = 1

        /// The tokens of the answer ``draftConfidence(workload:)`` traces.
        private static let tracedTokens = 512

        /// The characters of the benchmark text before the question of ``longContext()``.
        private static let longTextCharacters = 20_000

        /// The tokens of the prompt of ``promptCosts()``.
        private static let longPrompt = 32_768

        /// The characters of the benchmark text that give ``longPrompt`` tokens.
        private static let promptTextCharacters = 200_000

        private static let bench = DecodeSpeedBench(
            label: "GLIMMER PROFILE", decodedTokens: decodedTokens)

        /// The token ids of `workload` as one user turn.
        private func promptTokens(_ workload: Qwen4Workload, _ context: ModelContext) async throws
            -> [Int]
        {
            try await context.processor.prepare(
                input: UserInput(chat: [.user(workload.text)])
            ).text.tokens.reshaped(-1).asArray(Int.self)
        }

        @Test("Plain decode speed, and the drafted speed at the block size of our products")
        func decodeSpeed() async throws {
            let (context, draft) = try await MuseGlimmerPair.load()
            for workload in Qwen4Workload.all {
                let prompt = try await promptTokens(workload, context)
                try await Self.bench.measureGeneration("plain \(workload.name)", prompt: prompt) {
                    try generateTokens(input: $0, parameters: $1, context: context)
                }
                try await measureDrafted(
                    workload, prompt: prompt, blockSize: try #require(draft.preferredBlockSize),
                    context: context, draft: draft)
            }
            try Self.bench.measureStepSplit(
                context.model, prompt: try await promptTokens(.code, context))
        }

        @Test("Drafted decode speed at each block size")
        func blockSweep() async throws {
            let (context, draft) = try await MuseGlimmerPair.load()
            for workload in Qwen4Workload.all {
                let prompt = try await promptTokens(workload, context)
                for blockSize in [4, 6, 8, 10, 12, 16] {
                    try await measureDrafted(
                        workload, prompt: prompt, blockSize: blockSize, context: context,
                        draft: draft)
                }
            }
        }

        /// The full-attention layers and the verify pass take other kernels past 1024 keys, and an
        /// agent turn of our products has thousands of tokens.
        @Test("Plain and drafted decode speed after a long text")
        func longContext() async throws {
            let (context, draft) = try await MuseGlimmerPair.load()
            let workload = Qwen4Workload(
                name: "long text",
                text: try await Benchmark.loadText(characterCount: Self.longTextCharacters)
                    + "\n\nSummarize this text, then describe each person in it.")
            let prompt = try await promptTokens(workload, context)
            try await Self.bench.measureGeneration("plain \(workload.name)", prompt: prompt) {
                try generateTokens(input: $0, parameters: $1, context: context)
            }
            for blockSize in [8, 12, 16] {
                try await measureDrafted(
                    workload, prompt: prompt, blockSize: blockSize, context: context, draft: draft)
            }
        }

        /// A verify pass sums its rows in another order than a decode step, so the two decodes can
        /// round a near tie apart. They are not always the same: this holds that the first token
        /// where they part is such a tie.
        @Test("Drafted and plain decode part only at a near tie")
        func draftedAndPlainPartOnlyAtANearTie() async throws {
            let (context, draft) = try await MuseGlimmerPair.load()
            for workload in Qwen4Workload.all {
                let prompt = try await promptTokens(workload, context)
                let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
                let parameters = GenerateParameters(maxTokens: Self.decodedTokens, temperature: 0)
                let plain = try await generateTokens(
                    input: input, parameters: parameters, context: context
                ).collected()
                let drafted = try await generateTokens(
                    input: input, parameters: parameters, context: context, mtpDrafter: draft,
                    blockSize: draft.preferredBlockSize
                ).collected()
                let info = try #require(drafted.info)
                #expect((info.proposedDraftTokens ?? 0) > 0)
                #expect(info.passthroughReason == nil)
                let divergence = try await MTPDivergence.find(
                    mtp: drafted.tokens, plain: plain.tokens, context: prompt
                ) { tokens in
                    let ids = MLXArray(tokens.map(Int32.init))[.newAxis]
                    let cache = try context.model.newCache(parameters: nil)
                    return MTPDivergence.topCandidates(
                        of: context.model(ids, cache: cache)[0, -1])
                }
                print(
                    "GLIMMER PROFILE: \(workload.name) drafted against plain: "
                        + "\(divergence.map(String.init) ?? "the same tokens")")
                #expect(divergence?.isNearTie(within: Self.nearTieGap) ?? true)
            }
        }

        private func measureDrafted(
            _ workload: Qwen4Workload, prompt: [Int], blockSize: Int, context: ModelContext,
            draft: DFlash2DraftModel
        ) async throws {
            try await Self.bench.measureGeneration(
                "block \(blockSize) \(workload.name)", prompt: prompt, drafts: true
            ) {
                try generateTokens(
                    input: $0, parameters: $1, context: context, mtpDrafter: draft,
                    blockSize: blockSize)
            }
        }

        /// The time of one target pass over 1 to 16 tokens, with the layers the draft reads, and
        /// the time of one draft block: the two costs that decide which block size pays.
        @Test("Build, submit and wait times of a verify pass and a draft block")
        func roundCosts() async throws {
            let (context, draft) = try await MuseGlimmerPair.load()
            let prompt = MLXArray(try await promptTokens(.code, context).map(Int32.init))[.newAxis]
            var emitting = LMOutput.State()
            emitting[mtpEmitFlagKey] = true
            emitting[mtpTargetLayerIdsKey] = draft.targetLayerIds
            let block = draft.configuration.blockSize

            for width in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16] {
                let cache = try context.model.newCache(parameters: nil)
                eval(context.model(prompt, cache: cache))
                var split = StepSplit()
                for _ in 0 ..< Self.timedPasses {
                    split.time {
                        let output = context.model(
                            LMInput.Text(tokens: prompt[0..., ..<width]), cache: cache,
                            state: emitting)
                        return [argMax(output.logits, axis: -1)]
                    }
                    // Each pass follows the same prompt.
                    try #require(trimPromptCache(cache, numTokens: width) == width)
                }
                print("GLIMMER PROFILE: verify of \(width) tokens: \(split)")
            }

            let cache = try context.model.newCache(parameters: nil)
            let output = context.model(
                LMInput.Text(tokens: prompt), cache: cache, state: emitting)
            let hidden = try #require(output.state?[mtpLastHiddenStatesKey])
            var state = draft.makeState(parameters: nil)
            let anchor = prompt[0..., (-1)...]
            draft.prepareDrafterState(
                target: context.model, promptTokens: prompt, targetHidden: hidden,
                firstBonus: anchor, positionDeltas: nil, state: &state, sampler: ArgMaxSampler())
            eval(state.cache.flatMap { $0.innerState() })
            for width in [4, 8, block] {
                var split = StepSplit()
                for _ in 0 ..< Self.timedPasses {
                    split.time {
                        [
                            draft.draftBlock(
                                target: context.model, lastToken: anchor, lastHidden: hidden,
                                sharedKV: [:], positionDeltas: nil, queryOffset: 0,
                                blockSize: width, state: &state, sampler: ArgMaxSampler())
                        ]
                    }
                }
                print("GLIMMER PROFILE: draft block of \(width) tokens: \(split)")
            }
        }

        /// The time of the quantized projections of one pass alone, one after another as the layers
        /// force them, beside the time the GPU takes to only read their weights. The first is the
        /// share of a pass that no fusion of the other operations can win; the second is the
        /// limit of the memory.
        @Test("The projections of a pass alone, and a read of their weights")
        func projectionCosts() async throws {
            let (context, _) = try await MuseGlimmerPair.load()
            let projections = context.model.leafModules().flattened().compactMap {
                name, module in
                name.hasPrefix("language_model") ? module as? QuantizedLinear : nil
            }
            for rows in [1, 2, 4, 8, 16, PrefillParameters.defaultStepSize] {
                time(projections, rows: rows, name: "projections of \(rows) rows")
            }
            let kinds = Dictionary(grouping: projections) {
                "\($0.shape.1) to \($0.shape.0) at \($0.bits) bits"
            }
            for (kind, members) in kinds.sorted(by: { $0.key < $1.key }) {
                for rows in [1, 8, PrefillParameters.defaultStepSize] {
                    time(members, rows: rows, name: "\(members.count) x \(kind), \(rows) rows")
                }
            }

            // Each threadgroup reads one run of the weights, the lanes side by side.
            let run = 1 << 16
            let read = MLXFast.metalKernel(
                name: "read_weights", inputNames: ["weights"], outputNames: ["sums"],
                source: """
                    const device uint4* rows = (const device uint4*)weights
                        + size_t(threadgroup_position_in_grid.x) * (RUN / 16);
                    uint4 sum = 0;
                    for (uint i = thread_position_in_threadgroup.x; i < RUN / 16;
                        i += threads_per_threadgroup.x) {
                        sum ^= rows[i];
                    }
                    sums[thread_position_in_grid.x] = sum.x ^ sum.y ^ sum.z ^ sum.w;
                    """)
            let weights = projections.map(\.weight).filter { $0.nbytes >= run * 256 }
            var split = StepSplit()
            for _ in 0 ..< Self.timedPasses {
                split.time {
                    weights.map {
                        let threads = $0.nbytes / run * 64
                        return read(
                            [$0], template: [("RUN", run)], grid: (threads, 1, 1),
                            threadGroup: (64, 1, 1), outputShapes: [[threads]],
                            outputDTypes: [.uint32])[0]
                    }
                }
            }
            report("read of the large weights", split, bytes: weights.map(\.nbytes).reduce(0, +))
        }

        /// Beside ``projectionCosts()``, what is left of a prefill step: the attention of its layers.
        @Test("The steps of a long prompt, and the attention of their layers alone")
        func promptCosts() async throws {
            let (context, _) = try await MuseGlimmerPair.load()
            let step = PrefillParameters.defaultStepSize
            let layers = try #require(context.model as? MuseGlimmer).config.textConfiguration
            let sliding = layers.layerTypes.count { $0 == "sliding_attention" }

            let text = try await Benchmark.loadText(characterCount: Self.promptTextCharacters)
            let tokens = context.tokenizer.encode(text: text)
            try #require(tokens.count >= Self.longPrompt)
            let cache = try context.model.newCache(parameters: nil)
            var times = [Double]()
            for start in stride(from: 0, to: Self.longPrompt, by: step) {
                let chunk = MLXArray(tokens[start ..< start + step].map(Int32.init))[.newAxis]
                var split = StepSplit()
                split.time {
                    _ = context.model(chunk, cache: cache)
                    return cache.flatMap { $0.innerState() }
                }
                times.append(split.total)
            }
            for (start, steps) in [0, 2048, 4096, 7168, 15_360, 31_744].map({
                ($0, times[($0 / step) ..< ($0 / step + 2)])
            }) {
                print("GLIMMER PROFILE: prompt steps at \(start): \(Array(steps)) ms")
            }
            for length in [1024, 8192, Self.longPrompt] {
                let sum = times[..<(length / step)].reduce(0, +)
                print("GLIMMER PROFILE: prompt steps of \(length) tokens: \(sum) ms")
            }

            let ring = layers.slidingWindow - 1 + step
            timeAttention(
                layers: sliding, keys: ring, config: layers,
                mask: .array(
                    createCausalMask(
                        n: step, offset: layers.slidingWindow - 1, windowSize: layers.slidingWindow)
                ))
            for keys in [1024, 4096, 8192, 16_384, Self.longPrompt] {
                timeAttention(
                    layers: layers.hiddenLayers - sliding, keys: keys, config: layers, mask: .causal
                )
            }
        }

        /// Prints the time of the attention of `layers` layers in one prefill step, one after
        /// another.
        private func timeAttention(
            layers: Int, keys keyCount: Int, config: MuseGlimmerTextConfiguration,
            mask: MLXFast.ScaledDotProductAttentionMaskMode
        ) {
            func random(_ heads: Int, _ rows: Int) -> MLXArray {
                MLXRandom.normal([1, heads, rows, config.headDimensions]).asType(.bfloat16)
            }
            let queries = random(config.attentionHeads, PrefillParameters.defaultStepSize)
            let keys = random(config.kvHeads, keyCount)
            let values = random(config.kvHeads, keyCount)
            eval(queries, keys, values)
            var split = StepSplit()
            for _ in 0 ..< Self.timedPasses {
                split.time {
                    var link = MLXArray(0, dtype: .bfloat16)
                    for _ in 0 ..< layers {
                        let output = MLXFast.scaledDotProductAttention(
                            queries: queries + link, keys: keys, values: values,
                            scale: 1 / Float(config.headDimensions).squareRoot(), mask: mask)
                        link = output[0, 0, 0, 0] * 0
                    }
                    return [link]
                }
            }
            print("GLIMMER PROFILE: attention of \(layers) layers over \(keyCount) keys: \(split)")
        }

        /// Prints the time of `projections` over `rows` input rows, each after the one before it.
        private func time(_ projections: [QuantizedLinear], rows: Int, name: String) {
            var inputs = [Int: MLXArray]()
            for width in Set(projections.map(\.shape.1)) {
                inputs[width] = MLXRandom.normal([1, rows, width]).asType(.bfloat16)
            }
            eval(Array(inputs.values))
            var split = StepSplit()
            for _ in 0 ..< Self.timedPasses {
                split.time {
                    var link = MLXArray(0, dtype: .bfloat16)
                    for projection in projections {
                        let output = projection(inputs[projection.shape.1]! + link)
                        link = output[0, 0, 0] * 0
                    }
                    return [link]
                }
            }
            report(
                name, split,
                bytes: projections.map { $0.weight.nbytes + $0.scales.nbytes * 2 }.reduce(0, +))
        }

        private func report(_ name: String, _ split: StepSplit, bytes: Int) {
            let rate = Double(bytes) / split.total / 1_000_000
            print("GLIMMER PROFILE: \(name): \(split), \(bytes) bytes at \(rate) GB/s")
        }

        /// With ``roundCosts()``, the trace gives the speed of any rule for the draft length.
        @Test("Draft confidence and accepted length at each position", arguments: Qwen4Workload.all)
        func draftConfidence(workload: Qwen4Workload) async throws {
            let (context, draft) = try await MuseGlimmerPair.load()
            try DraftProfile(label: "GLIMMER PROFILE", target: context.model, drafter: draft)
                .traceConfidence(
                    workload.name, prompt: try await promptTokens(workload, context),
                    drafts: draft.configuration.blockSize - 1, tokens: Self.tracedTokens)
        }

        /// The share of misses in which the second candidate of a slot is right decides whether a
        /// tree of drafts can pay: a verify pass of 16 tokens costs little more than one of 8.
        @Test("Rank of the target's token among the candidates of each draft slot")
        func candidateRanks() async throws {
            let (context, draft) = try await MuseGlimmerPair.load()
            let shell = Inkling2BankFixture.spec(
                "run_shell", "Run a command in the shell of the user, and read its output",
                argument: "command")
            let drafting = [
                (name: "code", texts: Self.codeTexts, tools: nil as [ToolSpec]?),
                (name: "prose", texts: Self.proseTexts, tools: nil),
                (name: "tool", texts: Self.toolTexts, tools: [shell]),
            ]
            let profile = DraftProfile(
                label: "GLIMMER PROFILE", target: context.model, drafter: draft)
            for (name, texts, tools) in drafting {
                for (index, text) in texts.enumerated() {
                    let input = try await context.processor.prepare(
                        input: UserInput(chat: [.user(text)], tools: tools))
                    try profile.traceCandidateRanks(
                        "\(name)-\(index)",
                        prompt: input.text.tokens.reshaped(-1).asArray(Int.self),
                        drafts: draft.configuration.blockSize - 1, tokens: Self.tracedTokens)
                }
            }
        }

        private static let codeTexts =
            [Qwen4Workload.code.text] + heldOutTexts(of: "code")
        private static let proseTexts =
            [Qwen4Workload.chat.text] + heldOutTexts(of: "chat")

        /// Tasks whose answers are calls of a shell.
        private static let toolTexts = [
            "Create a Swift package named Greeter in /tmp/greeter with one library target, one "
                + "test target and a README. Write each file with a here document.",
            "The tests of the Python project in /srv/app fail after the last commit. Find out why. "
                + "Run the commands you need in one turn: the log, the diff, the failing tests.",
            "Write a script /tmp/backup.sh that keeps the last seven daily archives of ~/Documents, "
                + "make it executable, and run it one time.",
        ]

        private static func heldOutTexts(of kind: String) -> [String] {
            Qwen4Workload.heldOut.filter { $0.name.hasPrefix(kind) }.map(\.text)
        }
    }
}
