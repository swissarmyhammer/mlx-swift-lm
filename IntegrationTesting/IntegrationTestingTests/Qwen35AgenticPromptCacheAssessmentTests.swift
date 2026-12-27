// Copyright © 2026 Apple Inc.
//
// Real-weights measurement of the executor prompt cache across TOOL ROUNDS on
// two hybrid checkpoints, `mlx-community/Qwen3.5-9B-4bit` and
// `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, in the shape an agent uses: one long
// user turn, then one tool call and one tool result for each round, with
// thinking on and tools enabled on every round.
//
// Each tool round must give one tool call. The control model is too small to
// choose the call every time, and its choice is no property of the prompt
// cache, thus its rounds require the call (`GenerationOptions.toolCallingMode`).
// The hybrid models run both ways: a required call takes a reasoning phase and
// a grammar phase, and the model then writes the call as JSON, which its chat
// template renders as XML.
//
// The last round has a cold control: the same tokens the model read in that
// round, fed to a new cache. The control takes them from the ledger and not
// from a render of the transcript, because the two differ wherever the
// template writes a turn otherwise than the model did. A control that read the
// render would compare two prompts, not a cache with no cache.
//
// The path under measurement is `MLXLanguageModel.Executor.respond`, thus the
// numbers come from the CHANNEL (`updateUsage`) and from the executor's test
// mirror (`GenerationEvent.completion`, which carries the prefill seconds the
// channel has no event for). The session's ledger comes from
// `ExecutorPromptCacheStore.current.peek`, which lets each round name the first
// token where its render parts from the ledger the round before it left.
//
// A second hybrid test runs the same rounds two times, each time with its own
// store. The first store keeps no entry in memory (a memory budget of zero),
// thus each round spills its cache to disk, and each round after the first
// restores the cache from the file. The file must hold the ledger and the
// render of the round for `QwenCommittedTurnRule`, the `MambaCache` offsets,
// and the Qwen VL state `qwen35.ropeDeltas`. The second store keeps every
// entry in memory. Under greedy sampling, the two runs must give the same
// reasoning, the same text and the same tool calls.
//
// A unit test cannot answer this question. Three things stand between a hybrid
// model and a carried cache, and each shows only on real weights:
//
//   (a) Does every recurrent layer report the position the attention layers
//       report? A `MambaCache` that stays at offset 0 leaves the session cold.
//   (b) Does the next render extend the ledger, or does the Qwen committed-turn
//       rule have to splice past the `<|im_end|>` the model wrote? The chat
//       template trims reasoning and reorders tool-call arguments, thus only a
//       real tokenizer render says where the two part.
//   (c) Given a good splice, does the round feed the new tail alone, and does
//       the prefill time stop growing with the transcript?
//
// The control is a pure-attention model, `mlx-community/Qwen3-4B-4bit`, which
// takes the standard prefix rules alone. It shows what the same driver reads on
// a model that has no recurrent layer and no committed-turn rule.
//
// Every measurement line goes to the unified log, in the subsystem
// `com.apple.FoundationModels-MLX` under the category
// `Qwen35AgenticPromptCacheAssessment`, with the `QWEN35 CACHE:` prefix. Read
// the numbers after a run with:
// `log show --info --start <time> --predicate 'subsystem == "com.apple.FoundationModels-MLX"'`
// The executor's own `ExecutorPromptCache` lines stand beside them there, one
// plan line and one commit line for each round.
//
// Run explicitly via:
// `xcodebuild test -project IntegrationTesting/IntegrationTesting.xcodeproj -scheme IntegrationTesting -destination 'platform=macOS' -only-testing:IntegrationTestingTests/Qwen35AgenticPromptCacheAssessmentTests`
//
// `swift test` is BLIND to this file. No SwiftPM target holds
// `IntegrationTesting/`, thus `swift build --build-tests` stays at exit 0 with
// a type error in it. Use `xcodebuild build-for-testing` as the compile
// evidence for any change.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import BenchmarkHelpers
import Foundation
import FoundationModels
import IntegrationTestHelpers
import MLX
import MLXLLM
@testable import MLXLMCommon
import Testing
import os

@testable import MLXFoundationModels

// MARK: - Constants

/// Prefix that makes every measurement line greppable in the log.
private let measurementPrefix = "QWEN35 CACHE:"

/// The log every measurement line of this suite goes to.
private let measurementLog = Logger(
    subsystem: "com.apple.FoundationModels-MLX", category: "Qwen35AgenticPromptCacheAssessment")

/// The hybrid checkpoints under measurement. Each must already stand in the
/// local Hugging Face cache; this suite downloads nothing.
private enum HybridModel: CaseIterable, Sendable {
    /// `mlx-community/Qwen3.5-9B-4bit`, whose template drops the reasoning
    /// before the last user message.
    case qwen35NineBillion
    /// `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, whose template keeps it.
    case qwen4MoE

    /// The checkpoint.
    var configuration: ModelConfiguration {
        switch self {
        case .qwen35NineBillion: qwen35NineBillionFourBit
        case .qwen4MoE: qwen4MoEOQ4eMTP
        }
    }
}

/// How the tool rounds of a hybrid run come to their calls.
private enum HybridCalls: CaseIterable, Sendable {
    case allowed
    case required

    /// The mode each tool round requests.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    var toolCallingMode: GenerationOptions.ToolCallingMode {
        switch self {
        case .allowed: .allowed
        case .required: .required
        }
    }
}

/// The pure-attention control.
private let controlModelID = TestFixtures.qwen3ModelID

/// The per-test time limit, in minutes. One measurement runs five rounds of
/// a 9B model over a prompt of twenty thousand tokens, and then one cold
/// control of the last round. The disk test runs the five rounds two times,
/// and each prefill after round 1 feeds the new tail alone.
private let suiteTimeLimitMinutes = 90

/// Rows in the stock report the agent reads. Sized so the first render alone
/// stands near twenty thousand tokens, thus every later round measures a
/// cache that carries a long transcript, not a short one.
private let stockReportRowCount = 800

/// How many bays the agent is told to look up, one for each tool call.
private let queriedBayCount = 4

/// The first bay the agent is told to look up.
private let firstQueriedBay = 3

/// The distance from one queried bay to the next.
private let queriedBayStride = 4

/// The bays the agent is told to look up, one for each tool call: every
/// `queriedBayStride`th bay from `firstQueriedBay`.
private let queriedBays = (0 ..< queriedBayCount).map { firstQueriedBay + queriedBayStride * $0 }

/// How many rounds the driver runs: one tool round for each queried bay, and
/// the round that answers from the last tool result.
private let roundCount = queriedBayCount + 1

/// Tokens the transcript must reach by the last round.
private let minimumTranscriptTokenCount = 20_000

/// Tokens a round after round 1 may feed. A carried cache feeds the new tail
/// alone: the tool result, its markup and the generation prompt.
private let maximumFedTokensAfterRoundOne = 2_000

/// Tokens the cached count of a round may fall below the rendered prompt of
/// the round before it. The seam between the tokens the model wrote and the
/// tokens the template writes for them is a few tokens wide at most.
private let cacheSeamSlack = 16

/// How much the prefill of round 4 may grow over the prefill of round 2. A
/// prefill that grows with the transcript fails this; one that feeds the new
/// tail alone stays flat.
private let prefillGrowthLimit = 2.0

/// Leading generated tokens a cached round and a cold round must share at
/// temperature 0.
private let comparedTokenCount = 32

/// Tokens each round may generate. Thinking mode reasons before it writes a
/// tool call, thus the budget must hold both.
private let generatedTokenBudget = 2_048

/// Divergent tokens decoded from each side of a ledger seam.
private let divergenceReportTokenCount = 12

/// The markup that opens a tool call of a Qwen model.
private let toolCallOpener = "<tool_call>"

/// Greedy decoding keeps a cached round and its cold control comparable.
private let greedyTemperature = 0.0

/// The round whose prompt the cold control reads again. Zero-based: the
/// last round.
private let coldControlRoundIndex = roundCount - 1

/// The pallet count the tool gives for every bay. The report does not name
/// it, thus the tool is its only source.
private let palletCount = 4172

/// The memory budget of the disk run: zero keeps no entry in memory, thus
/// each round spills its cache to disk.
private let diskOnlyMemoryBudgetBytes = 0

/// The memory budget of the memory run: no entry is too large for it, thus
/// no round spills its cache to disk.
private let unlimitedMemoryBudgetBytes = Int.max

/// The system turn of the agent. The tool name is `stockToolName`, which
/// `DeepseekV4IntegrationTests.swift` declares for the whole target.
private let agentInstructions =
    "You are an inventory agent. You read a bay with the get_stock_level tool. "
    + "Look up ONE bay for each tool call, and call the tool again for the next bay "
    + "after each result. Keep your thinking brief."

// MARK: - The tool

/// The one argument of the stock tool.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct StockArguments {
    @Guide(description: "The bay to read, for example bay 7")
    var bay: String
}

/// The tool definition the transcript carries.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private func makeStockTool() -> Transcript.ToolDefinition {
    Transcript.ToolDefinition(
        name: stockToolName,
        description: "Read the recorded stock level of one warehouse bay",
        parameters: StockArguments.generationSchema)
}

/// The answer the fake tool gives back for the bay of `roundIndex`.
///
/// - Parameter roundIndex: the zero-based round the call came from.
/// - Returns: the tool result as JSON text.
private func stockToolResult(roundIndex: Int) -> String {
    let bay = queriedBays[roundIndex]
    return #"{"bay":"bay \#(bay)","pallets":\#(palletCount),"status":"sealed"}"#
}

// MARK: - The conversation

/// The stock report the agent reads, which is what makes the first render
/// long enough for a real prefill. It names no pallet count: a model that
/// finds the answer in the report has no reason to call the tool.
///
/// - Returns: the report rows, one on each line.
private func makeStockReportRows() -> String {
    (1 ... stockReportRowCount).map { index in
        "Row \(index): warehouse bay \(index) was audited last week, its seals "
            + "were intact, and no damage was recorded against its pallets."
    }.joined(separator: "\n")
}

/// The user turn that asks the agent to call the tool for each bay.
private func makeStockReportPrompt() -> String {
    let bays = queriedBays.map(String.init).joined(separator: ", ")
    return "Read the stock report below. Then look up bays \(bays) with the "
        + "get_stock_level tool, one bay for each call, in that order. After the last "
        + "result, list the four stock levels in one sentence.\n"
        + makeStockReportRows()
}

/// A text segment entry helper.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private func textSegment(_ content: String) -> Transcript.Segment {
    .text(Transcript.TextSegment(content: content))
}

/// A prompt entry.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private func promptEntry(_ content: String) -> Transcript.Entry {
    .prompt(Transcript.Prompt(segments: [textSegment(content)], responseFormat: nil))
}

/// The instructions entry, which is the first entry of the session and thus
/// the identity the executor keys the session's cache on.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private func instructionsEntry() -> Transcript.Entry {
    .instructions(
        Transcript.Instructions(
            segments: [textSegment(agentInstructions)],
            toolDefinitions: [makeStockTool()]))
}

// MARK: - One measured round

/// The tool call one round emitted.
private struct EmittedToolCall {
    /// The call identifier the executor assigned.
    let id: String
    /// The tool the model named.
    let name: String
    /// The arguments as JSON text.
    let arguments: String
}

/// What one round of the executor reported.
private struct RoundMeasurement {
    /// The one-based round number.
    let number: Int
    /// The reasoning the round streamed.
    let reasoning: String
    /// The response text the round streamed.
    let text: String
    /// The first tool call the round emitted, if any.
    let toolCall: EmittedToolCall?
    /// Tokens the whole prompt rendered to.
    let renderedTokenCount: Int
    /// Tokens the round fed to the model after the cache narrowed the input.
    let fedTokenCount: Int
    /// Tokens the channel reported as cached.
    let cachedTokenCount: Int
    /// Seconds the prefill took.
    let prefillSeconds: TimeInterval
    /// Tokens the round generated.
    let generatedTokenCount: Int
    /// Seconds the whole round took.
    let roundSeconds: TimeInterval
    /// Where this round's render parted from the ledger before it.
    let seam: LedgerSeam
    /// Whether the store held the session's cache in memory after the round
    /// and after its spills ended.
    let isInMemoryAfterRound: Bool
    /// The bytes of the store's spill files after the round and after its
    /// spills ended.
    let diskByteCountAfterRound: Int
    /// The tokens the model read as its prompt: what the caches held of the
    /// rounds before, and what the round fed.
    let promptTokens: [Int]
    /// The tokens the model wrote after ``promptTokens``, as the caches hold
    /// them.
    let generatedTokens: [Int]

    /// The generated stream as one text, to compare two runs by.
    var generatedText: String {
        reasoning + "\n" + text + "\n" + (toolCall?.arguments ?? "")
    }
}

/// The token streams the store keeps of a session, in memory or in its file.
private struct SessionLedger {
    /// The tokens the caches hold.
    let tokens: [Int]
    /// The prompt the last round rendered.
    let renderTokens: [Int]
    /// The tokens the last round wrote that the caches do not hold.
    let uncommittedTokens: [Int]

    /// The streams of `entry`, all empty for a session the store has never seen.
    init(_ entry: ExecutorPromptCacheEntry?) {
        tokens = entry?.tokens ?? []
        renderTokens = entry?.renderTokens ?? []
        uncommittedTokens = entry?.uncommittedTokens ?? []
    }
}

/// Where a round's render parts from the ledger the round before it left.
private struct LedgerSeam {
    /// Tokens the ledger held before the round.
    let ledgerLength: Int
    /// Tokens the round rendered.
    let renderLength: Int
    /// Leading tokens the two share.
    let sharedPrefixLength: Int
    /// The render's text from the first divergent token, or empty when the
    /// render extends the ledger whole.
    let renderTail: String
    /// The ledger's text from the same position.
    let ledgerTail: String

    /// Whether the render extends the ledger whole.
    var isExtension: Bool { sharedPrefixLength == ledgerLength }

    /// One line that names the first divergent token.
    var summary: String {
        guard ledgerLength > 0 else { return "no ledger before this round" }
        guard !isExtension else {
            return "none, the render extends the \(ledgerLength)-token ledger whole"
        }
        return "render <<<\(renderTail)>>> at index \(sharedPrefixLength) of "
            + "\(ledgerLength), where the ledger holds <<<\(ledgerTail)>>>"
    }
}

/// The collected events of one round, before the seam joins them.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private struct RoundEvents {
    var reasoning = ""
    var text = ""
    var toolCall: EmittedToolCall?
    var renderedTokenCount = 0
    var cachedTokenCount = 0
    var generatedTokenCount = 0
    var completion: GenerateCompletionInfo?

    /// Reads one executor event into the collection.
    mutating func consume(_ event: MLXLanguageModel.Executor.GenerationEvent) {
        switch event {
        case .appendText(let chunk, _, .reasoning):
            reasoning += chunk
        case .appendText(let chunk, _, .response):
            text += chunk
        case .toolCall(let id, let name, let arguments):
            if toolCall == nil {
                toolCall = EmittedToolCall(id: id, name: name, arguments: arguments)
            }
        case .updateUsage(let input, let output, _):
            renderedTokenCount = input.totalTokenCount
            cachedTokenCount = input.cachedTokenCount
            generatedTokenCount = output.totalTokenCount
        case .completion(let info):
            completion = info
        case .updateMetadata:
            break
        }
    }
}

// MARK: - The driver

/// Drives one session of the executor round by round and measures each round.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private struct SessionDriver {
    /// The model under measurement.
    let model: MLXLanguageModel
    /// The executor of the model.
    let executor: MLXLanguageModel.Executor
    /// The loaded container, for token decoding.
    let container: ModelContainer
    /// The greppable label of every line.
    let label: String
    /// How a tool round comes to its call.
    let toolCallingMode: GenerationOptions.ToolCallingMode
    /// The spool folder of the store, or nil for a store that spills nothing.
    var spoolDirectory: URL?

    /// The ledger the store keeps for `key`: that of the entry in memory, or
    /// that of the one file in ``spoolDirectory``.
    private func ledger(of key: ExecutorPromptCacheKey) async throws -> SessionLedger {
        if let entry = await ExecutorPromptCacheStore.current.peek(key) {
            return SessionLedger(entry)
        }
        guard let spoolDirectory,
            let files = FileManager.default.enumerator(
                at: spoolDirectory, includingPropertiesForKeys: nil),
            let file = files.lazy.compactMap({ $0 as? URL })
                .first(where: { $0.pathExtension == "safetensors" })
        else { return SessionLedger(nil) }
        return try await container.perform { context in
            SessionLedger(
                try ExecutorPromptCacheFile.read(
                    from: file, key: key, templates: try context.model.newCache(parameters: nil)))
        }
    }

    /// Greedy options with the round budget. A tool round calls in
    /// `toolCallingMode`; the last round answers from the results.
    ///
    /// - Parameter roundIndex: the zero-based index of the round.
    /// - Returns: the options.
    private func options(roundIndex: Int) -> GenerationOptions {
        var options = GenerationOptions(
            samplingMode: .greedy, temperature: greedyTemperature,
            maximumResponseTokens: generatedTokenBudget)
        if queriedBays.indices.contains(roundIndex) {
            options.toolCallingMode = toolCallingMode
        }
        return options
    }

    /// Runs one round on `entries` and measures it.
    ///
    /// - Parameters:
    ///   - entries: the transcript of the round.
    ///   - roundIndex: the zero-based index of the round.
    /// - Returns: the measurement.
    func runRound(entries: [Transcript.Entry], roundIndex: Int) async throws -> RoundMeasurement {
        let number = roundIndex + 1
        let request = makeExecutorRequest(
            transcript: Transcript(entries: entries),
            enabledTools: [makeStockTool()],
            generationOptions: options(roundIndex: roundIndex),
            contextOptions: ContextOptions(reasoningLevel: .moderate))
        let key = try #require(
            MLXLanguageModel.Executor.sessionCacheKey(
                for: request, modelID: model.modelID, kvCache: model.kvCache))
        let store = ExecutorPromptCacheStore.current
        let ledgerBefore = try await ledger(of: key)

        let start = Date()
        var events = RoundEvents()
        let stream = try await executeResponse(executor, request: request, model: model)
        for try await event in stream {
            events.consume(event)
        }
        let roundSeconds = Date().timeIntervalSince(start)

        await store.waitForSpills()
        let isInMemory = await store.peek(key) != nil
        let ledgerAfter = try await ledger(of: key)
        let diskByteCountAfterRound = await store.diskByteCount
        let seam = try await describeLedgerSeam(
            ledger: ledgerBefore.tokens, render: ledgerAfter.renderTokens)
        let completion = try #require(
            events.completion, "round \(number) ended without a completion report")
        let fedTokenCount = events.renderedTokenCount - events.cachedTokenCount
        // A round that goes on from the whole ledger reads that ledger, the
        // tokens it still missed, and what the round fed. Any other round reads
        // its render.
        let promptTokenCount =
            ledgerAfter.tokens.starts(with: ledgerBefore.tokens)
            ? ledgerBefore.tokens.count + ledgerBefore.uncommittedTokens.count + fedTokenCount
            : events.renderedTokenCount
        return RoundMeasurement(
            number: number,
            reasoning: events.reasoning,
            text: events.text,
            toolCall: events.toolCall,
            renderedTokenCount: events.renderedTokenCount,
            fedTokenCount: fedTokenCount,
            cachedTokenCount: events.cachedTokenCount,
            prefillSeconds: completion.promptTime,
            generatedTokenCount: events.generatedTokenCount,
            roundSeconds: roundSeconds,
            seam: seam,
            isInMemoryAfterRound: isInMemory,
            diskByteCountAfterRound: diskByteCountAfterRound,
            promptTokens: Array(ledgerAfter.tokens.prefix(promptTokenCount)),
            generatedTokens: Array(ledgerAfter.tokens.dropFirst(promptTokenCount)))
    }

    /// Measures where `render` parts from `ledger`, and decodes both sides.
    private func describeLedgerSeam(ledger: [Int], render: [Int]) async throws -> LedgerSeam {
        let shared = commonPrefixLength(ledger, render)
        let renderTail = try await decodeTokens(
            container,
            tokens: divergentTail(of: render, from: shared, limit: divergenceReportTokenCount))
        let ledgerTail = try await decodeTokens(
            container,
            tokens: divergentTail(of: ledger, from: shared, limit: divergenceReportTokenCount))
        return LedgerSeam(
            ledgerLength: ledger.count, renderLength: render.count,
            sharedPrefixLength: shared, renderTail: renderTail, ledgerTail: ledgerTail)
    }

    /// The entries a tool round adds to the transcript, as the framework adds
    /// them: its reasoning, the text before its call, the call and the tool's
    /// answer.
    ///
    /// - Parameters:
    ///   - round: the finished round.
    ///   - roundIndex: the zero-based index of the round.
    /// - Returns: the entries to append.
    func entriesAdded(by round: RoundMeasurement, roundIndex: Int) throws -> [Transcript.Entry] {
        let call = try #require(
            round.toolCall, "\(label): round \(round.number) gave no tool call")
        let reasoning: [Transcript.Entry] =
            round.reasoning.isEmpty
            ? [] : [.reasoning(Transcript.Reasoning(segments: [textSegment(round.reasoning)]))]
        let toolCall = Transcript.ToolCall(
            id: call.id, toolName: call.name, arguments: try GeneratedContent(json: call.arguments))
        let isBlank = round.text.allSatisfy(\.isWhitespace)
        let text: [Transcript.Entry] =
            isBlank
            ? []
            : [.response(Transcript.Response(assetIDs: [], segments: [textSegment(round.text)]))]
        return reasoning + text + [
            .toolCalls(Transcript.ToolCalls(id: "toolcalls_\(roundIndex)", [toolCall])),
            .toolOutput(
                Transcript.ToolOutput(
                    id: call.id, toolName: call.name,
                    segments: [textSegment(stockToolResult(roundIndex: roundIndex))])),
        ]
    }

    /// Runs every round of one session.
    ///
    /// - Returns: the measurements.
    func runSession() async throws -> [RoundMeasurement] {
        var entries = [instructionsEntry(), promptEntry(makeStockReportPrompt())]
        var rounds: [RoundMeasurement] = []
        for roundIndex in 0 ..< roundCount {
            let round = try await runRound(entries: entries, roundIndex: roundIndex)
            report(round)
            rounds.append(round)
            if queriedBays.indices.contains(roundIndex) {
                entries += try entriesAdded(by: round, roundIndex: roundIndex)
            }
        }
        return rounds
    }

    /// Feeds `promptTokens` to a new cache of the model and generates from
    /// there, greedily, as each round does.
    ///
    /// - Parameter promptTokens: the tokens a cached round read.
    /// - Returns: the first `comparedTokenCount` tokens the model writes.
    func leadingColdTokens(after promptTokens: [Int]) async throws -> [Int] {
        try await container.perform { context in
            let iterator = try TokenIterator(
                input: LMInput(tokens: MLXArray(promptTokens)), model: context.model,
                parameters: GenerateParameters(
                    maxTokens: comparedTokenCount, temperature: Float(greedyTemperature)))
            return Array(iterator)
        }
    }

    /// Logs every number of one round under the measurement prefix.
    private func report(_ round: RoundMeasurement) {
        let line = "\(measurementPrefix) \(label) round \(round.number)"
        let emitted = round.toolCall.map { "tool call \($0.name) \($0.arguments)" } ?? "text"
        let lines = [
            "rendered prompt tokens = \(round.renderedTokenCount)",
            "fed prompt tokens = \(round.fedTokenCount)",
            "cachedTokenCount = \(round.cachedTokenCount)",
            "prefill seconds = \(round.prefillSeconds)",
            "generated tokens = \(round.generatedTokenCount)",
            "round seconds = \(round.roundSeconds)",
            "emitted = \(emitted)",
            "first divergent token = \(round.seam.summary)",
        ]
        for measurement in lines {
            measurementLog.info("\(line, privacy: .public) \(measurement, privacy: .public)")
        }
    }
}

// MARK: - The suite

/// Measures the executor prompt cache across tool rounds on a Qwen 3.5
/// hybrid checkpoint, with a pure-attention control.
@Suite(.serialized, .timeLimit(.minutes(suiteTimeLimitMinutes)))
struct Qwen35AgenticPromptCacheAssessmentTests {

    /// Five rounds on each hybrid model: the cache carries, the fed tokens
    /// stay small, the prefill stays flat, and a cached round decodes the
    /// same tokens as a cold one.
    @Test(arguments: HybridModel.allCases, HybridCalls.allCases)
    fileprivate func hybridModelCarriesThePromptCacheAcrossToolRounds(
        hybrid: HybridModel, calls: HybridCalls
    ) async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        try await measure(label: "\(hybrid) \(calls)", toolCallingMode: calls.toolCallingMode) {
            makeReasoningTestModel(hybrid.configuration)
        }
    }

    /// Five rounds on the Qwen 3.5 hybrid model with a spill to disk after each round:
    /// each round after the first restores the render of the round before it
    /// from disk, and the disk run gives the output of a memory run.
    @Test(arguments: HybridCalls.allCases)
    fileprivate func hybridModelRestoresEachToolRoundFromDisk(calls: HybridCalls) async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            try await compareDiskRunWithMemoryRun(calls)
        } else {
            Issue.record(.unsupportedSystem)
        }
    }

    /// The same driver on the pure-attention control.
    @Test func controlModelCarriesThePromptCacheAcrossToolRounds() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        try await measure(label: "qwen3-4b", toolCallingMode: .required) {
            // Built from the registry configuration, the way
            // `MultiTurnToolCallingTests` builds it, thus it carries the
            // family's `extraEOSTokens`. The configuration names
            // `controlModelID`.
            MLXLanguageModel(
                configuration: LLMRegistry.qwen3_4b_4bit,
                capabilities: [.reasoning, .guidedGeneration, .toolCalling],
                weightsLocation: testWeightsLocation(modelID:),
                load: testLoad())
        }
    }

    /// Runs the whole measurement on one model and holds every requirement.
    ///
    /// - Parameters:
    ///   - label: the greppable label of every line.
    ///   - toolCallingMode: how a tool round comes to its call.
    ///   - makeModel: builds the model under measurement.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func measure(
        label: String, toolCallingMode: GenerationOptions.ToolCallingMode,
        makeModel: () -> MLXLanguageModel
    ) async throws {
        await releaseAllGPUMemory()
        let model = makeModel()
        let driver = SessionDriver(
            model: model, executor: try makeMLXExecutor(for: model),
            container: try await model.loadContainer(), label: label,
            toolCallingMode: toolCallingMode)

        let rounds = try await driver.runSession()
        let cachedRound = rounds[coldControlRoundIndex]
        let coldTokens = try await driver.leadingColdTokens(after: cachedRound.promptTokens)
        let sharedGenerated = commonPrefixLength(cachedRound.generatedTokens, coldTokens)
        let comparison =
            "\(measurementPrefix) \(label) cached round \(cachedRound.number) and cold control "
            + "share \(sharedGenerated) of the first \(comparedTokenCount) generated tokens"
        measurementLog.info("\(comparison, privacy: .public)")

        expectRounds(rounds, label: label)
        #expect(
            rounds.first?.cachedTokenCount == 0,
            "\(label): a session the store has never seen must reuse nothing")
        try await expectPartsOnlyAsRoundingParts(
            Array(cachedRound.generatedTokens.prefix(comparedTokenCount)),
            from: Array(coldTokens.prefix(cachedRound.generatedTokens.count)),
            after: cachedRound.promptTokens, driver: driver)
        await releaseAllGPUMemory()
    }

    /// Holds that two runs over one prompt wrote the same tokens, or part as
    /// ``MTPChatTokenMatch`` lets rounding part them. A restored cache holds the
    /// bits a straight run holds (`PromptCacheCheckpointExactnessTests`), but a
    /// prompt fed in other chunks rounds otherwise.
    ///
    /// - Parameters:
    ///   - tokens: the tokens of the run under test.
    ///   - reference: the tokens of the run it must agree with.
    ///   - promptTokens: the prompt both runs went on from.
    ///   - driver: the driver that names the runs and holds their model.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func expectPartsOnlyAsRoundingParts(
        _ tokens: [Int], from reference: [Int], after promptTokens: [Int], driver: SessionDriver
    ) async throws {
        guard
            let parting = try await MTPReplayedDivergence.find(
                driver.container, render: promptTokens, mtp: tokens, plain: reference)
        else { return }
        let comparison = "\(measurementPrefix) \(driver.label) \(parting.match.summary)"
        measurementLog.info("\(comparison, privacy: .public)")
        #expect(parting.match.holds, "\(driver.label): \(parting.summary)")
    }

    /// Runs the rounds of the hybrid model one time with a spill to disk
    /// after each round, and one time in memory, and holds the requirements
    /// of both runs.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func compareDiskRunWithMemoryRun(_ calls: HybridCalls) async throws {
        await releaseAllGPUMemory()
        let hybrid = HybridModel.qwen35NineBillion
        let model = makeReasoningTestModel(hybrid.configuration)
        try model.requireLocalWeights()
        let executor = try makeMLXExecutor(for: model)
        let container = try await model.loadContainer()
        let diskDriver = SessionDriver(
            model: model, executor: executor, container: container,
            label: "\(hybrid) \(calls) disk", toolCallingMode: calls.toolCallingMode)
        let memoryDriver = SessionDriver(
            model: model, executor: executor, container: container,
            label: "\(hybrid) \(calls) memory", toolCallingMode: calls.toolCallingMode)

        let diskRounds = try await runSession(
            diskDriver, memoryBudgetBytes: diskOnlyMemoryBudgetBytes)
        let memoryRounds = try await runSession(
            memoryDriver, memoryBudgetBytes: unlimitedMemoryBudgetBytes)

        expectToolRounds(diskRounds, label: diskDriver.label)
        expectEachRoundReusesThePreviousRender(diskRounds, label: diskDriver.label)
        expectEachRoundSpilledToDisk(diskRounds, label: diskDriver.label)
        expectEachRoundStayedInMemory(memoryRounds, label: memoryDriver.label)
        try await expectSameOutput(disk: diskRounds, memory: memoryRounds, driver: memoryDriver)
        await releaseAllGPUMemory()
    }

    /// Runs every round of one session with its own store, in a temporary
    /// folder that the function deletes after the session.
    ///
    /// - Parameters:
    ///   - driver: the driver of the session.
    ///   - memoryBudgetBytes: the memory budget of the store.
    /// - Returns: the measurements of the rounds.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func runSession(
        _ driver: SessionDriver, memoryBudgetBytes: Int
    ) async throws -> [RoundMeasurement] {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("Qwen35AgenticPromptCacheAssessmentTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ExecutorPromptCacheStore(directory: directory)
        await store.configure(memoryBudgetBytes: memoryBudgetBytes)
        var driver = driver
        driver.spoolDirectory = directory
        return try await ExecutorPromptCacheStore.$current.withValue(store) { [driver] in
            try await driver.runSession()
        }
    }

    /// Holds that each round spilled its cache: after the round and its
    /// spills, the store holds no entry in memory and holds a file on disk.
    private func expectEachRoundSpilledToDisk(_ rounds: [RoundMeasurement], label: String) {
        for round in rounds {
            #expect(
                !round.isInMemoryAfterRound,
                "\(label): round \(round.number) left its cache in memory, not on disk")
            #expect(
                round.diskByteCountAfterRound > 0,
                "\(label): round \(round.number) left no spill file on disk")
        }
    }

    /// Holds that each round kept its cache in memory and wrote no file, thus
    /// the memory run is a true control of the disk run.
    private func expectEachRoundStayedInMemory(_ rounds: [RoundMeasurement], label: String) {
        for round in rounds {
            #expect(
                round.isInMemoryAfterRound,
                "\(label): round \(round.number) did not keep its cache in memory")
            #expect(
                round.diskByteCountAfterRound == 0,
                """
                \(label): round \(round.number) left \(round.diskByteCountAfterRound) bytes \
                on disk
                """)
        }
    }

    /// Holds that the disk run and the memory run gave the same reasoning,
    /// the same text and the same tool call in each tool round, and the same
    /// answer in the last round up to rounding.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func expectSameOutput(
        disk: [RoundMeasurement], memory: [RoundMeasurement], driver: SessionDriver
    ) async throws {
        #expect(
            disk.count == memory.count,
            "the disk run ran \(disk.count) rounds and the memory run ran \(memory.count)")
        let diskAnswer = try #require(disk.last)
        let memoryAnswer = try #require(memory.last)
        #expect(diskAnswer.promptTokens == memoryAnswer.promptTokens)
        try await expectPartsOnlyAsRoundingParts(
            diskAnswer.generatedTokens, from: memoryAnswer.generatedTokens,
            after: memoryAnswer.promptTokens, driver: driver)
        for (diskRound, memoryRound) in zip(disk, memory).prefix(queriedBays.count) {
            #expect(
                diskRound.toolCall?.name == memoryRound.toolCall?.name,
                """
                round \(diskRound.number): the disk run called \
                \(diskRound.toolCall?.name ?? "no tool") and the memory run called \
                \(memoryRound.toolCall?.name ?? "no tool")
                """)
            #expect(
                diskRound.generatedText == memoryRound.generatedText,
                """
                round \(diskRound.number): the disk run and the memory run gave different \
                output. Disk: <<<\(diskRound.generatedText)>>> \
                Memory: <<<\(memoryRound.generatedText)>>>
                """)
        }
    }

    /// Holds the per-round requirements of the card.
    private func expectRounds(_ rounds: [RoundMeasurement], label: String) {
        let last = rounds[rounds.count - 1]
        #expect(
            last.renderedTokenCount >= minimumTranscriptTokenCount,
            """
            \(label): the last round rendered \(last.renderedTokenCount) tokens, under \
            \(minimumTranscriptTokenCount)
            """)
        expectToolRounds(rounds, label: label)
        expectEachRoundReusesThePreviousRender(rounds, label: label)
        for round in rounds.dropFirst() {
            #expect(
                round.fedTokenCount < maximumFedTokensAfterRoundOne,
                """
                \(label): round \(round.number) fed \(round.fedTokenCount) tokens, not under \
                \(maximumFedTokensAfterRoundOne)
                """)
        }
        let roundTwo = rounds[1]
        let roundFour = rounds[3]
        #expect(
            roundFour.prefillSeconds < roundTwo.prefillSeconds * prefillGrowthLimit,
            """
            \(label): round 4 prefill \(roundFour.prefillSeconds) s is not under \
            \(prefillGrowthLimit) times round 2 prefill \(roundTwo.prefillSeconds) s
            """)
    }

    /// Holds that each tool round gave a call of the stock tool, with none of
    /// its markup left in the text.
    private func expectToolRounds(_ rounds: [RoundMeasurement], label: String) {
        for round in rounds.prefix(queriedBays.count) {
            #expect(round.toolCall?.name == stockToolName, "\(label): round \(round.number)")
            #expect(
                !round.text.contains(toolCallOpener),
                "\(label): round \(round.number) left <<<\(round.text)>>> beside its call")
        }
    }

    /// Holds that each round after the first found the cache of the round
    /// before it: the round cached the whole render of that round, less the
    /// seam of the committed turn.
    private func expectEachRoundReusesThePreviousRender(
        _ rounds: [RoundMeasurement], label: String
    ) {
        for (previous, round) in zip(rounds, rounds.dropFirst()) {
            #expect(
                round.cachedTokenCount >= previous.renderedTokenCount - cacheSeamSlack,
                """
                \(label): round \(round.number) cached \(round.cachedTokenCount) tokens, under the \
                \(previous.renderedTokenCount) tokens round \(previous.number) rendered minus \
                \(cacheSeamSlack). First divergent token: \(round.seam.summary)
                """)
        }
    }
}

#endif  // FoundationModelsIntegration
