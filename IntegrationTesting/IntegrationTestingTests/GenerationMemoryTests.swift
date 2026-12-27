// Copyright © 2026 Apple Inc.
//
// What a generation adds to the memory a loaded model holds: the KV cache, the arrays of its
// largest step, and the buffers MLX keeps for reuse. Only the last of the three yields to a limit.
//
// One process measures one checkpoint, because its settings hold for the whole process. Build for
// Release, run the suite by itself, and give it the settings in the environment, with the prefix
// `TEST_RUNNER_` for `xcodebuild`:
//
//   GENERATION_MEMORY_CHECKPOINT  a name of `GenerationMemoryCheckpoint.all`, or a repository;
//                                 without it the suite does not run
//   GENERATION_MEMORY_MAC_GIB     the memory of the Mac to stand in for; without it, this Mac
//   GENERATION_MEMORY_CACHE_MIB   the most bytes MLX keeps for reuse
//   GENERATION_MEMORY_STEP        the tokens of a prefill chunk; without it, the model's own
//   GENERATION_MEMORY_PROMPTS     the prompt lengths, such as "8192,32768,65536"
//   GENERATION_MEMORY_REPEATS     the prompts of the first length, one after the other
//   GENERATION_MEMORY_KV_BITS     the bits of the KV cache, 16 for a full one; without it, 16 and 8
//   GENERATION_MEMORY_FOLLOW_UP   the tokens of a second turn over the cache of each prompt, which
//                                 a quantized cache then holds packed; without the drafter
//   GENERATION_MEMORY_DRAFTER     0 or 1, whether the drafter drafts; without it, both
//   GENERATION_MEMORY_TEMPERATURE the sampling temperature; without it, greedy
//
// Each line starts with `GENERATION MEMORY:`.

import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing
import Tokenizers

/// A checkpoint whose generations the suite measures, with the drafter its product use pairs.
struct GenerationMemoryCheckpoint: Sendable {
    let name: String
    let target: ModelConfiguration
    let drafter: ModelConfiguration?

    /// A checkpoint that carries its own MTP head.
    private static func embedded(_ name: String, _ target: ModelConfiguration) -> Self {
        Self(name: name, target: target, drafter: target)
    }

    static let all = [
        Self(name: "qwen4-4bit", target: qwen4MoEFourBit, drafter: nil),
        embedded("qwen4-oQ4e", Qwen4MoEMTPCheckpoint.oQ4e.configuration),
        embedded("qwen4-affine8", Qwen4MoEMTPCheckpoint.affine8.configuration),
        Self(
            name: "qwen3.5-9b-4bit",
            target: ModelConfiguration(id: "mlx-community/Qwen3.5-9B-4bit"),
            drafter: ModelConfiguration(id: "mlx-community/Qwen3.5-9B-MTP-4bit")),
        embedded("nemochonk-oQ4e", NemoChonkWorkload.checkpoint),
        Self(
            name: "muse-glimmer-1.5-oQ4e", target: MuseGlimmerPair.target,
            drafter: MuseGlimmerPair.draft),
    ]

    init(name: String, target: ModelConfiguration, drafter: ModelConfiguration?) {
        self.name = name
        self.target = target
        self.drafter = drafter
    }

    /// The checkpoint of ``all`` with a name, or the repository of that name without a drafter.
    init(named name: String) {
        self =
            Self.all.first { $0.name == name }
            ?? Self(name: name, target: ModelConfiguration(id: name), drafter: nil)
    }

    /// The drafter families of ``all``.
    private static let drafters = MTPDrafterRegistration.matchingTarget(
        .qwen4Exp, .qwen35Text, .qwen35VLM, .mistralLarge5, .dflash2)

    /// Loads the target with the first factory that takes it, as an app does: a Qwen3.5 or
    /// Qwen3.8 with a vision tower is the model of `MLXVLM`.
    func load() async throws -> (target: ModelContext, drafter: MTPDrafterContext?) {
        let target = try await loadModel(
            from: #hubDownloader(), using: #huggingFaceTokenizerLoader(), configuration: target)
        guard let drafter else { return (target, nil) }
        let family = Self.drafters.registration(for: target.model)
        await family.registerDrafterTypes()
        return (
            target,
            try await family.factory.load(
                from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
                configuration: drafter)
        )
    }
}

/// The settings of one process of the suite.
private enum GenerationMemorySetting: String {
    case checkpoint = "CHECKPOINT"
    case macGiB = "MAC_GIB"
    case cacheMiB = "CACHE_MIB"
    case step = "STEP"
    case prompts = "PROMPTS"
    case repeats = "REPEATS"
    case kvBits = "KV_BITS"
    case drafter = "DRAFTER"
    case followUp = "FOLLOW_UP"
    case temperature = "TEMPERATURE"

    var text: String? {
        ProcessInfo.processInfo.environment["GENERATION_MEMORY_\(rawValue)"]
    }

    var number: Int? { text.flatMap(Int.init) }
}

/// The most memory in use at one time while a generation runs, read from a thread of its own:
/// MLX keeps the peak of its arrays, and not that of the buffers it holds for reuse.
private final class MemoryPeaks: @unchecked Sendable {
    /// The seconds between two readings.
    private static let interval = 0.001

    private let lock = NSLock()
    private let finished = DispatchSemaphore(value: 0)
    private var running = true
    private var cache = 0
    private var held = 0
    private var footprint: UInt64 = 0

    init() {
        Memory.peakMemory = 0
        Thread.detachNewThread { [self] in
            while lock.withLock({ read() }) { Thread.sleep(forTimeInterval: Self.interval) }
            finished.signal()
        }
    }

    /// Takes one reading, and says whether to take another.
    private func read() -> Bool {
        let cached = Memory.cacheMemory
        cache = max(cache, cached)
        held = max(held, Memory.activeMemory + cached)
        footprint = max(footprint, ProcessFootprint.current)
        return running
    }

    /// Ends the readings and gives the peaks: of the arrays in use, of the buffers kept for reuse,
    /// of both together, and of the footprint.
    func stop() -> (active: Int, cache: Int, both: Int, footprint: Int) {
        lock.withLock { running = false }
        finished.wait()
        return (Memory.peakMemory, cache, held, Int(footprint))
    }
}

extension ModelLoadingSuite {
    @Suite(
        .serialized,
        .enabled(if: GenerationMemorySetting.checkpoint.text != nil, "needs its settings"))
    struct GenerationMemoryTests {
        /// The tokens each generation decodes: past the interval at which decoding clears the
        /// buffers kept for reuse.
        private static let decodedTokens = 320

        /// The part of a Mac's memory that MLX fills with arrays and kept buffers before it frees
        /// the kept ones: 95% of the working set Metal recommends, which is three quarters of the
        /// memory.
        private static let usableShareOfMac = 0.95 * 0.75

        /// The sources of this folder, one text of code and prose, in name order.
        private static func text() throws -> String {
            let folder = URL(filePath: #filePath).deletingLastPathComponent()
            return try FileManager.default.contentsOfDirectory(
                at: folder, includingPropertiesForKeys: nil
            )
            .filter { $0.pathExtension == "swift" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .map { try String(contentsOf: $0, encoding: .utf8) }
            .joined(separator: "\n")
        }

        private static func report(_ line: String) {
            print("GENERATION MEMORY: \(line)")
        }

        private static func mebibytes(_ bytes: Int) -> String {
            (Double(bytes) / 1_048_576).formatted(
                .number.precision(.fractionLength(0)).grouping(.never))
        }

        /// The limits MLX sets by itself on a Mac of the size asked for, and the cache limit.
        private static func limitMemory() {
            if let gibibytes = GenerationMemorySetting.macGiB.number {
                Memory.memoryLimit = Int(Double(gibibytes) * bytesPerGiB * usableShareOfMac)
                Memory.cacheLimit = Memory.memoryLimit
            }
            if let mebibytes = GenerationMemorySetting.cacheMiB.number {
                Memory.cacheLimit = mebibytes << 20
            }
        }

        /// Measures each prompt with and without the drafter, and with a full and an 8-bit KV
        /// cache.
        @Test func memoryOfAGeneration() async throws {
            let checkpoint = try #require(
                GenerationMemorySetting.checkpoint.text.map(GenerationMemoryCheckpoint.init(named:))
            )
            let lengths = (GenerationMemorySetting.prompts.text ?? "8192,32768,65536")
                .split(separator: ",").compactMap { Int($0) }
            let repeats = GenerationMemorySetting.repeats.number ?? 1
            let prompts =
                Array(repeating: try #require(lengths.first), count: repeats) + lengths.dropFirst()

            Self.limitMemory()
            let loading = MemoryPeaks()
            let (target, drafter) = try await checkpoint.load()
            let peak = loading.stop()
            Self.report(
                "\(checkpoint.name) load: active peak \(Self.mebibytes(peak.active)) kept buffers "
                    + "peak \(Self.mebibytes(peak.cache)) both \(Self.mebibytes(peak.both)) "
                    + "footprint peak \(Self.mebibytes(peak.footprint)) MiB")
            Memory.clearCache()
            let held = Memory.activeMemory
            let model = try target.model.memory()
            Self.report(
                "\(checkpoint.name) mac \(GenerationMemorySetting.macGiB.text ?? "this") limit "
                    + "\(Self.mebibytes(Memory.memoryLimit)) cache limit "
                    + "\(Self.mebibytes(Memory.cacheLimit)) MiB, held: active "
                    + "\(Self.mebibytes(held)) footprint "
                    + "\(Self.mebibytes(Int(ProcessFootprint.current))) model "
                    + "\(Self.mebibytes(model.model)) backed \(Self.mebibytes(model.backed)) MiB")

            let tokens = target.tokenizer.encode(text: try Self.text(), addSpecialTokens: false)
            try #require(tokens.count >= prompts.reduce(0, +))
            let drafting = GenerationMemorySetting.drafter.number.map { [$0 != 0] }
            for speculates in drafting ?? (drafter == nil ? [false] : [false, true]) {
                for bits in GenerationMemorySetting.kvBits.number.map({ [$0] }) ?? [16, 8] {
                    let kvCache =
                        bits == 16
                        ? nil
                        : KVCacheConfiguration(
                            strategy: .affine(try AffineKVCacheConfiguration(bits: bits)))
                    var start = 0
                    for (index, length) in prompts.enumerated() {
                        let prompt = Array(tokens[start ..< start + length])
                        start += length
                        try await Self.measure(
                            "\(checkpoint.name) drafter \(speculates ? "on" : "off") kv "
                                + "\(bits)-bit prompt \(index) of "
                                + "\(length)",
                            prompt: prompt, kvCache: kvCache, target: target,
                            drafter: speculates ? drafter : nil, held: held)
                        if let followUp = GenerationMemorySetting.followUp.number {
                            try Self.measureFollowUp(
                                "\(checkpoint.name) kv \(bits)-bit follow-up of \(followUp) "
                                    + "after \(length)",
                                prompt: prompt, followUp: Array(tokens.prefix(followUp)),
                                kvCache: kvCache, target: target, held: held)
                        }
                    }
                    Memory.clearCache()
                }
            }
        }

        /// Prints the memory of a second turn over the cache of a first one.
        private static func measureFollowUp(
            _ name: String, prompt: [Int], followUp: [Int], kvCache: KVCacheConfiguration?,
            target: ModelContext, held: Int
        ) throws {
            let parameters = GenerateParameters(maxTokens: 1, kvCache: kvCache, temperature: 0)
            let cache = try target.model.newCache(parameters: parameters)
            /// Generates one token after `tokens`, and returns the state of the model.
            func turn(_ tokens: [Int], after state: LMOutput.State?) throws -> LMOutput.State? {
                var iterator = try TokenIterator(
                    input: LMInput(tokens: MLXArray(tokens.map(Int32.init))), model: target.model,
                    cache: cache, state: state, parameters: parameters)
                _ = iterator.next()
                return iterator.state
            }
            let state = try turn(prompt, after: nil)
            Stream().synchronize()
            Memory.clearCache()
            let kept = Memory.activeMemory
            let peaks = MemoryPeaks()
            _ = try turn(followUp, after: state)
            let peak = peaks.stop()
            report(
                "\(name): over held: kept \(mebibytes(kept - held)) active peak "
                    + "\(mebibytes(peak.active - held)) MiB")
        }

        /// Prints the memory and the speed of one generation, over what the models hold.
        private static func measure(
            _ name: String, prompt: [Int], kvCache: KVCacheConfiguration?, target: ModelContext,
            drafter: MTPDrafterContext?, held: Int
        ) async throws {
            var parameters = GenerateParameters(
                maxTokens: decodedTokens, kvCache: kvCache,
                temperature: GenerationMemorySetting.temperature.text.flatMap(Float.init) ?? 0)
            parameters.prefill.stepSize = GenerationMemorySetting.step.number
            let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))

            let peaks = MemoryPeaks()
            let events =
                if let drafter {
                    try generateTokens(
                        input: input, parameters: parameters, context: target,
                        mtpDrafter: drafter.model)
                } else {
                    try generateTokens(input: input, parameters: parameters, context: target)
                }
            var prefillPeak = 0
            var afterPrefill = 0
            var info: GenerateCompletionInfo?
            for await event in events {
                switch event {
                case .token where prefillPeak == 0:
                    prefillPeak = Memory.peakMemory
                    afterPrefill = Memory.activeMemory
                case .token: break
                case .info(let completion): info = completion
                }
            }
            let peak = peaks.stop()
            let completion = try #require(info)
            report(
                "\(name): over held: active peak \(mebibytes(peak.active - held)) in prefill "
                    + "\(mebibytes(prefillPeak - held)) kept after prefill "
                    + "\(mebibytes(afterPrefill - held)), kept buffers peak "
                    + "\(mebibytes(peak.cache)), both \(mebibytes(peak.both - held)), footprint "
                    + "peak \(mebibytes(peak.footprint)) MiB; prefill "
                    + "\(Int(completion.promptTokensPerSecond)) tok/s, decode "
                    + "\(completion.tokensPerSecond.formatted(.number.precision(.fractionLength(1)))) "
                    + "tok/s of \(completion.generationTokenCount), drafts "
                    + "\(completion.acceptedDraftTokens ?? 0)/\(completion.proposedDraftTokens ?? 0)"
            )
        }
    }
}
