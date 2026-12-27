// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXLMTestSupport
import MLXVLM

/// Runs a prefill and greedy decode steps, and writes the last-position logits of each step.
///
/// Launched with `MLX_RANK` (plus `MLX_HOSTFILE` for ring, or `MLX_IBV_DEVICES` and
/// `MLX_JACCL_COORDINATOR` for JACCL), it joins that group and loads its share of the model
/// layer by layer (``loadShardedModelContext(from:using:group:willShardLayer:)``); otherwise it
/// runs the whole model. Each process prints the peak memory of its load. `scripts/shard-check.sh` compares the two.
///
/// With `--teacher-forcing <reference.json>` it feeds the greedy tokens of that reference run
/// as the next inputs instead of its own argmax, so one flipped near tie cannot change every
/// later context. It still records its own logits and argmax at each step.
///
/// With `--announce` it runs a greedy generation instead, and writes only the report. In a
/// group, rank 0 drives a ``ClusterLanguageModel`` whose transport announces each op to every
/// rank and runs it on its ``RemoteModelExecutor``; every other rank applies the announced ops
/// to its own shard, as a cluster worker does.
///
/// Without `--tokens` the prompt is the one of ``DefaultPrompt``, or the prompt of the reference
/// run.
///
/// `ShardCheck tiny-families` and `ShardCheck tiny-checkpoint <family> <directory>` write tiny
/// checkpoints instead; see ``TinyCheckpointCommand``.
///
/// With `--kv-bits <bits>` (and `--kv-group-size <size>`, 64 by default) every run quantizes
/// its attention KV caches from the first position, as a generation with `kvBits` does: each
/// rank quantizes the caches of its own heads.
///
/// With `--prefill-chunks 381,1,1` a logits run feeds the prompt in forwards of those lengths, then
/// the rest in one: the way a session with a prompt cache built it. Two whole-model runs that
/// differ in nothing else show how far rounding alone moves the logits, the measure for what a
/// split may move them.
///
/// Usage: `ShardCheck <model-directory> <output.npy> [--tokens 1,2,3] [--decode-steps 8]
/// [--kv-bits 8 [--kv-group-size 64]] [--prefill-chunks 381,1,1]
/// [--teacher-forcing reference.json | --announce]`
@main
struct ShardCheck {

    /// Runs the check, or the command that writes tiny checkpoints, and exits with status 1 on
    /// any error.
    static func main() async {
        do {
            let commandLine = CommandLine.arguments.dropFirst()
            if let command = try TinyCheckpointCommand(commandLine) {
                try await command.run()
                return
            }
            try await run(try Arguments(commandLine))
        } catch {
            FileHandle.standardError.write(Data("ShardCheck: \(error)\n".utf8))
            exit(1)
        }
    }

    private static func run(_ arguments: Arguments) async throws {
        let group = try joinGroup()
        let rank = try group?.rank ?? 0
        let clock = ContinuousClock()

        let loadStart = clock.now
        let context =
            if let group {
                try await loadShardedModelContext(
                    from: arguments.modelDirectory, using: PseudoWordTokenizerLoader(),
                    group: group)
            } else {
                try await loadContext(arguments.modelDirectory)
            }
        // The load is the first allocation of the process, so the peak so far is its peak.
        let load = LoadMeasure(
            seconds: (clock.now - loadStart).seconds, peakBytes: Memory.peakMemory)
        Console.write("rank \(rank): load peak \(load.peakBytes.formattedGiB)")

        let reference: ReferenceRun?
        switch arguments.mode {
        case .announce:
            let prompt = try resolvePrompt(arguments, reference: nil)
            try runGeneration(
                arguments, prompt: prompt, model: context.model, group: group, load: load)
            return
        case .freeRunning:
            reference = nil
        case .teacherForced(let url):
            reference = try ReferenceRun(contentsOf: url)
        }
        let prompt = try resolvePrompt(arguments, reference: reference)
        let forcedTokens = try reference?.forcedTokens(decodeSteps: arguments.decodeSteps)
        let run = try GreedyRun.run(
            model: context.model, prompt: prompt, decodeSteps: arguments.decodeSteps,
            forcedTokens: forcedTokens, kvCache: arguments.kvCacheParameters,
            prefillChunks: arguments.prefillChunks)
        guard rank == 0 else { return }

        try NumpyFile.write(run.logits, to: arguments.output)
        try writeReport(
            arguments, groupSize: try group?.size ?? 1, prompt: prompt, tokens: run.tokens,
            forcedTokens: forcedTokens, load: load, prefillTime: run.prefillTime,
            decodeTime: run.decodeTime)
    }

    /// Writes the report of a run beside the output, and prints its summary.
    ///
    /// - Parameters:
    ///   - arguments: The command line, for the output and the decode steps.
    ///   - groupSize: The processes the model ran across.
    ///   - prompt: The prompt token ids.
    ///   - tokens: The greedy token after each step.
    ///   - forcedTokens: The inputs of a teacher-forced run, or nil.
    ///   - load: The time and peak memory of the load.
    ///   - prefillTime: The time of the prefill.
    ///   - decodeTime: The time of every decode step together.
    private static func writeReport(
        _ arguments: Arguments, groupSize: Int, prompt: [Int], tokens: [Int],
        forcedTokens: [Int]?, load: LoadMeasure, prefillTime: Duration, decodeTime: Duration
    ) throws {
        let report = Report(
            groupSize: groupSize, prompt: prompt, tokens: tokens, forcedTokens: forcedTokens,
            loadSeconds: load.seconds, loadPeakBytes: load.peakBytes,
            prefillSeconds: prefillTime.seconds,
            decodeSecondsPerToken: decodeTime.seconds / Double(arguments.decodeSteps))
        try report.write(besides: arguments.output)
        Console.write(report.summary)
    }

    /// The prompt of the command line; else that of the reference run, so a teacher-forced run
    /// sees the contexts of its reference; else the default prompt of the model family.
    private static func resolvePrompt(
        _ arguments: Arguments, reference: ReferenceRun?
    ) throws -> [Int] {
        if let reference, let tokens = arguments.tokens, tokens != reference.prompt {
            throw ShardCheckError.promptDiffersFromReference
        }
        if let tokens = arguments.tokens ?? reference?.prompt {
            return tokens
        }
        return try DefaultPrompt.tokens(forModelIn: arguments.modelDirectory)
    }

    /// Runs a greedy generation: through the announce loop in a group, else on the whole model.
    /// Rank 0, or the single process, writes the report.
    private static func runGeneration(
        _ arguments: Arguments, prompt: [Int], model: any LanguageModel,
        group: MLXDistributed.Group?, load: LoadMeasure
    ) throws {
        let rankCount = try group?.size ?? 1
        let run: GenerationRun
        if let group {
            let executor = RemoteModelExecutor(
                model: model,
                configuration: try .init(
                    modelDirectory: arguments.modelDirectory, rankCount: rankCount))
            guard try group.rank == 0 else {
                let summary = try AnnounceFollower.follow(executor, group: group)
                Console.write(
                    "rank \(try group.rank): \(summary.opCount) ops, \(summary.parkCount) parks, "
                        + "\(summary.failedOpCount) failed")
                return
            }
            let transport = AnnouncingTransport(executor: executor, group: group)
            run = try GenerationRun(
                model: ClusterLanguageModel.connect(over: transport), prompt: prompt,
                decodeSteps: arguments.decodeSteps, kvCache: arguments.kvCacheParameters)
            try transport.endRun()
        } else {
            run = try GenerationRun(
                model: model, prompt: prompt, decodeSteps: arguments.decodeSteps,
                kvCache: arguments.kvCacheParameters)
        }
        try writeReport(
            arguments, groupSize: rankCount, prompt: prompt, tokens: run.tokens,
            forcedTokens: nil, load: load, prefillTime: run.prefillTime,
            decodeTime: run.decodeTime)
    }

    /// The model of `directory` from the LLM factory, or from the VLM factory for a model type
    /// only it knows, such as Inkling 2. The check feeds token ids, so it runs text only.
    private static func loadContext(_ directory: URL) async throws -> ModelContext {
        do {
            return try await LLMModelFactory.shared.load(
                from: directory, using: PseudoWordTokenizerLoader())
        } catch ModelFactoryError.unsupportedModelType {
            return try await VLMModelFactory.shared.load(
                from: directory, using: PseudoWordTokenizerLoader())
        }
    }

    /// The group named by the environment, or nil when `MLX_RANK` is not set: JACCL when
    /// `MLX_IBV_DEVICES` is set (with `MLX_JACCL_COORDINATOR`), otherwise ring (`MLX_HOSTFILE`).
    private static func joinGroup() throws -> MLXDistributed.Group? {
        let environment = ProcessInfo.processInfo.environment
        guard environment["MLX_RANK"] != nil || environment["MLX_HOSTFILE"] != nil else {
            return nil
        }
        let backend: MLXDistributed.Backend =
            environment["MLX_IBV_DEVICES"] != nil ? .jaccl : .ring
        return try MLXDistributed.initialize(backend: backend, strict: true)
    }
}

/// The console of the check: the lines that `scripts/shard-check.sh` shows, on standard output.
enum Console {
    /// Writes `line` and a newline to standard output.
    static func write(_ line: String) {
        FileHandle.standardOutput.write(Data("\(line)\n".utf8))
    }
}

/// The time and the peak memory of a load.
struct LoadMeasure {
    /// The time of the load, in seconds.
    let seconds: Double
    /// The peak memory of the load, in bytes.
    let peakBytes: Int
}

extension Int {
    /// This byte count in GiB with two decimals, for the console.
    var formattedGiB: String {
        String(format: "%.2f GiB", Double(self) / Double(1 << 30))
    }
}

/// The command line of ``ShardCheck``.
struct Arguments {

    /// The greedy decode steps when the command line gives none.
    static let defaultDecodeSteps = 8

    /// The positional arguments: the model directory and the output.
    static let positionalCount = 2

    /// The local Hugging Face snapshot to load.
    let modelDirectory: URL
    /// The `.npy` file of the logits; the report goes beside it as `.json`.
    let output: URL
    /// The prompt token ids, or nil for the prompt of the reference run or of the model family.
    let tokens: [Int]?
    /// The greedy decode steps after the prefill.
    let decodeSteps: Int
    /// What the run feeds and records.
    let mode: Mode
    /// The bits of the quantized KV caches, or nil for full precision.
    let kvBits: Int?
    /// The elements that share one scale of the quantized KV caches.
    let kvGroupSize: Int
    /// The prompt tokens of each prefill forward of a logits run but the last, which takes the rest.
    let prefillChunks: [Int]

    /// The KV-cache fields of the generate parameters of every run: the quantization of
    /// ``kvBits`` in groups of ``kvGroupSize`` from the first position, or none.
    var kvCacheParameters: GenerateParameters {
        GenerateParameters(kvBits: kvBits, kvGroupSize: kvGroupSize, quantizedKVStart: 0)
    }

    /// What a ``ShardCheck`` run feeds and records.
    enum Mode {
        /// The logits check, feeding the run's own argmax.
        case freeRunning
        /// The logits check, feeding the greedy tokens of the reference report at the URL.
        case teacherForced(reference: URL)
        /// A greedy generation through the announce loop; only the report is written.
        case announce
    }

    /// Parses the command line, without the program name.
    init(_ arguments: ArraySlice<String>) throws {
        var positional: [String] = []
        var tokens: [Int]?
        var decodeSteps = Self.defaultDecodeSteps
        var mode = Mode.freeRunning
        var kvBits: Int?
        var kvGroupSize = GenerateParameters().kvGroupSize
        var prefillChunks: [Int] = []
        var remaining = arguments[...]
        while let argument = remaining.popFirst() {
            switch argument {
            case "--tokens":
                tokens = try Self.parseTokens(remaining.popFirst())
            case "--decode-steps":
                decodeSteps = try Self.parsePositive(remaining.popFirst())
            case "--teacher-forcing":
                guard let path = remaining.popFirst() else { throw ShardCheckError.usage }
                try mode.choose(.teacherForced(reference: URL(fileURLWithPath: path)))
            case "--announce":
                try mode.choose(.announce)
            case "--kv-bits":
                kvBits = try Self.parsePositive(remaining.popFirst())
            case "--kv-group-size":
                kvGroupSize = try Self.parsePositive(remaining.popFirst())
            case "--prefill-chunks":
                prefillChunks = try (remaining.popFirst() ?? "")
                    .split(separator: ",", omittingEmptySubsequences: false)
                    .map { try Self.parsePositive(String($0)) }
            default:
                positional.append(argument)
            }
        }
        guard positional.count == Self.positionalCount else { throw ShardCheckError.usage }
        modelDirectory = URL(fileURLWithPath: positional[0])
        output = URL(fileURLWithPath: positional[1])
        self.tokens = tokens
        self.decodeSteps = decodeSteps
        self.mode = mode
        self.kvBits = kvBits
        self.kvGroupSize = kvGroupSize
        self.prefillChunks = prefillChunks
    }

    /// The positive integer of `value`.
    ///
    /// - Throws: ``ShardCheckError/usage`` for a missing value or one that is not positive.
    private static func parsePositive(_ value: String?) throws -> Int {
        guard let number = value.flatMap(Int.init), number > 0 else {
            throw ShardCheckError.usage
        }
        return number
    }

    private static func parseTokens(_ value: String?) throws -> [Int] {
        let tokens = (value ?? "").split(separator: ",").compactMap { Int($0) }
        guard !tokens.isEmpty else { throw ShardCheckError.usage }
        return tokens
    }
}

extension Arguments.Mode {
    /// Takes `mode` when no flag chose a mode yet: a generation feeds its own tokens, so it
    /// cannot be teacher-forced.
    ///
    /// - Throws: ``ShardCheckError/usage`` when a mode was already chosen.
    mutating func choose(_ mode: Self) throws {
        guard case .freeRunning = self else { throw ShardCheckError.usage }
        self = mode
    }
}

/// A failure of ``ShardCheck``.
enum ShardCheckError: Error, CustomStringConvertible {
    /// The command line is wrong.
    case usage
    /// No default prompt is known for the tokenizer of this model type.
    case noDefaultPrompt(modelType: String)
    /// The prompt of the command line is not the prompt of the reference run.
    case promptDiffersFromReference
    /// The reference run has fewer tokens than the decode steps need.
    case referenceTooShort(tokenCount: Int, decodeSteps: Int)
    /// The prefill chunks leave no prompt token for the forward that gives the first logits.
    case chunksTooLong(chunks: Int, prompt: Int)
    /// A file the build copies beside the binary is not there.
    case missingResource(String)

    var description: String {
        switch self {
        case .usage:
            "usage: ShardCheck <model-directory> <output.npy> [--tokens 1,2,3] [--decode-steps 8] "
                + "[--kv-bits 8 [--kv-group-size 64]] [--prefill-chunks 381,1,1] "
                + "[--teacher-forcing reference.json | --announce]\n"
                + "       ShardCheck tiny-families\n"
                + "       ShardCheck tiny-checkpoint <family> <directory>"
        case .noDefaultPrompt(let modelType):
            "no default prompt for model type \(modelType); pass --tokens"
        case .promptDiffersFromReference:
            "--tokens differs from the prompt of the --teacher-forcing reference"
        case .referenceTooShort(let tokenCount, let decodeSteps):
            "the reference has \(tokenCount) tokens; \(decodeSteps) decode steps need that many"
        case .chunksTooLong(let chunks, let prompt):
            "the prefill chunks hold \(chunks) tokens; they must leave one of the prompt's \(prompt)"
        case .missingResource(let name):
            "the resource \(name) is missing from the build of ShardCheck"
        }
    }
}

/// One prefill and greedy decode steps through the cache of the model.
struct GreedyRun {

    /// The last-position logits of each step, as float32, shape `(steps, vocabulary)`.
    let logits: MLXArray

    /// The greedy token after each step.
    let tokens: [Int]

    /// The time of the prefill step.
    let prefillTime: Duration
    /// The time of every decode step together.
    let decodeTime: Duration

    /// Runs the prefill of `prompt`, then `decodeSteps` greedy steps, through the model.
    ///
    /// - Parameters:
    ///   - model: The model, sharded or whole.
    ///   - prompt: The prompt token ids.
    ///   - decodeSteps: The decode steps after the prefill.
    ///   - forcedTokens: The input after each step but the last, or nil to feed the argmax.
    ///   - kvCache: The KV-cache fields of the run: the caches quantize under their plan after
    ///     each step, as a generation quantizes them.
    ///   - prefillChunks: The prompt tokens of each prefill forward but the last, which takes
    ///     the rest.
    /// - Returns: The logits, the tokens and the times of the steps.
    /// - Throws: ``ShardCheckError/chunksTooLong(chunks:prompt:)`` when the chunks leave nothing
    ///   for the last prefill forward.
    static func run(
        model: any LanguageModel, prompt: [Int], decodeSteps: Int, forcedTokens: [Int]?,
        kvCache: GenerateParameters, prefillChunks: [Int]
    ) throws -> GreedyRun {
        let clock = ContinuousClock()
        var cache = try model.newCache(parameters: kvCache)
        let plan = try kvCache.kvCachePlan()
        var rows: [MLXArray] = []
        var tokens: [Int] = []
        var input = prompt
        var prefillTime = Duration.zero

        /// Feeds `tokens` through the cache, and returns the logits of the last one.
        func forward(_ tokens: [Int]) throws -> MLXArray {
            let text = LMInput.Text(tokens: MLXArray(tokens).expandedDimensions(axis: 0))
            let row = model(text, cache: cache, state: nil).logits[0, -1].asType(.float32)
            eval(row)
            try plan.applyAndValidate(to: &cache)
            return row
        }

        let chunked = prefillChunks.reduce(0, +)
        guard chunked < prompt.count else {
            throw ShardCheckError.chunksTooLong(chunks: chunked, prompt: prompt.count)
        }
        let start = clock.now
        for chunk in prefillChunks {
            _ = try forward(Array(input.prefix(chunk)))
            input.removeFirst(chunk)
        }
        for step in 0 ... decodeSteps {
            let row = try forward(input)
            let next = argMax(row)
            rows.append(row)
            tokens.append(next.item(Int.self))
            // After the last step the input goes unused, and the forced tokens have ended.
            if let forcedTokens, step < forcedTokens.count {
                input = [forcedTokens[step]]
            } else {
                input = [tokens[step]]
            }
            if step == 0 {
                prefillTime = clock.now - start
            }
        }
        return GreedyRun(
            logits: stacked(rows), tokens: tokens, prefillTime: prefillTime,
            decodeTime: clock.now - start - prefillTime)
    }
}

/// The run summary written beside the logits, as JSON.
struct Report: Encodable {
    /// The processes the model ran across.
    let groupSize: Int
    /// The prompt token ids.
    let prompt: [Int]
    /// The greedy token after each step.
    let tokens: [Int]
    /// The input fed after each step but the last when teacher-forced; absent when the run fed
    /// its own argmax.
    let forcedTokens: [Int]?
    /// The time to load the model, and in a group to split it.
    let loadSeconds: Double
    /// The peak memory of the load, in bytes.
    let loadPeakBytes: Int
    /// The time of the prefill step.
    let prefillSeconds: Double
    /// The mean time of one decode step.
    let decodeSecondsPerToken: Double

    /// The milliseconds of one second, for the decode time of the summary.
    private static let millisecondsPerSecond = 1000.0

    /// One line for the console.
    var summary: String {
        String(
            format:
                "group %d: load %.2fs (peak %@), prefill %.3fs, decode %.1f ms/token, tokens %@",
            groupSize, loadSeconds, loadPeakBytes.formattedGiB, prefillSeconds,
            decodeSecondsPerToken * Self.millisecondsPerSecond,
            tokens.map(String.init).joined(separator: ","))
    }

    /// Writes the report to the path of `logits` with a `.json` extension.
    func write(besides logits: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(self).write(
            to: logits.deletingPathExtension().appendingPathExtension("json"))
    }
}

/// The report of a reference run, read to teacher-force another run.
struct ReferenceRun: Decodable {
    /// The prompt token ids of the reference.
    let prompt: [Int]
    /// The greedy token after each step of the reference.
    let tokens: [Int]

    /// Reads the report at `url`.
    init(contentsOf url: URL) throws {
        self = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
    }

    /// The inputs after each of the first `decodeSteps` steps.
    ///
    /// - Throws: ``ShardCheckError/referenceTooShort(tokenCount:decodeSteps:)`` when the
    ///   reference ran fewer steps.
    func forcedTokens(decodeSteps: Int) throws -> [Int] {
        guard tokens.count >= decodeSteps else {
            throw ShardCheckError.referenceTooShort(
                tokenCount: tokens.count, decodeSteps: decodeSteps)
        }
        return Array(tokens.prefix(decodeSteps))
    }
}

/// The default prompt: one English sentence, pre-tokenized for the tokenizer of each model
/// family that can shard. Real text keeps the greedy distributions peaked; made-up ids invite
/// near ties that bf16 noise flips.
///
/// `DefaultPrompts.json` holds the sentence and its ids as the `tokenizer.json` of each model
/// type encodes it, without special tokens.
enum DefaultPrompt {

    /// The fields of `DefaultPrompts.json` that the check reads.
    private struct Table: Decodable {
        /// The ids of the sentence for each model type.
        let tokensByModelType: [String: [Int]]
    }

    /// The ids of the sentence for the model type in the `config.json` of `directory`.
    ///
    /// - Throws: ``ShardCheckError/noDefaultPrompt(modelType:)`` for a model type whose
    ///   tokenizer has no ids in the table, or the error of reading a file.
    static func tokens(forModelIn directory: URL) throws -> [Int] {
        let configuration = try JSONDecoder().decode(
            BaseConfiguration.self,
            from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        guard let url = Bundle.module.url(forResource: "DefaultPrompts", withExtension: "json")
        else {
            throw ShardCheckError.missingResource("DefaultPrompts.json")
        }
        let table = try JSONDecoder().decode(Table.self, from: Data(contentsOf: url))
        guard let tokens = table.tokensByModelType[configuration.modelType] else {
            throw ShardCheckError.noDefaultPrompt(modelType: configuration.modelType)
        }
        return tokens
    }
}

/// Writes a float32 array in the `.npy` format of NumPy, version 1.0.
enum NumpyFile {

    /// The bytes the header and its length field align to.
    private static let headerAlignment = 64

    /// The first byte of the magic string.
    private static let magicByte: UInt8 = 0x93

    /// Version 1.0 of the format: its major and minor bytes.
    private static let version: [UInt8] = [1, 0]

    /// The magic string and the version.
    private static let magic: [UInt8] = [magicByte] + Array("NUMPY".utf8) + version

    /// The bytes of the little-endian header length after the magic and the version.
    private static let headerLengthBytes = 2

    /// The low byte of a 16-bit value.
    private static let lowByteMask: UInt16 = 0xff

    /// Writes `array`, which must be float32, to `url`.
    static func write(_ array: MLXArray, to url: URL) throws {
        let shape = array.shape.map(String.init).joined(separator: ", ")
        var header =
            "{'descr': '<f4', 'fortran_order': False, 'shape': (\(shape)\(array.ndim == 1 ? "," : "")), }"
        // The magic, version and 2-byte length come first; the header ends with a newline.
        let prefixLength = magic.count + headerLengthBytes
        let padding =
            (headerAlignment - (prefixLength + header.utf8.count + 1) % headerAlignment)
            % headerAlignment
        header += String(repeating: " ", count: padding) + "\n"

        var data = Data(magic)
        let headerLength = UInt16(header.utf8.count)
        data.append(UInt8(headerLength & lowByteMask))
        data.append(UInt8(headerLength >> 8))
        data.append(Data(header.utf8))
        array.asArray(Float.self).withUnsafeBufferPointer { data.append(Data(buffer: $0)) }
        try data.write(to: url)
    }
}

extension Duration {
    /// The attoseconds of one second.
    private static let attosecondsPerSecond = 1e18

    /// The duration in seconds.
    var seconds: Double {
        let (seconds, attoseconds) = components
        return Double(seconds) + Double(attoseconds) / Self.attosecondsPerSecond
    }
}
