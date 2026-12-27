// Copyright © 2026 Apple Inc.
//
// Real-weights proof that the prompt cache carries across the turns of a
// `LanguageModelSession` -- the framework's own session, not a hand-built
// transcript -- on hybrid checkpoints, whose caches cannot rewind. This is the shape
// `FoundationModelsRouter` drives in `secondTurnReusesFirstTurnsKVCache`:
// instructions, one turn, one more turn, and the usage the session reports.
//
// `Qwen35AgenticPromptCacheAssessmentTests` builds every transcript by hand,
// thus it cannot see what the framework does between two turns: which entries
// it appends, in which order, and whether the first entry keeps its identity.
// The executor keys the session's cache on that identity.
//
// One test drives a `ChatSession` of `MLXLMCommon` through the same turns, with the
// thinking switch of the session (`ChatSession.thinkingEnabled`, card `^2fm0eaq`).
//
// The suite runs on Qwen4, whose chat template keeps the thinking of a past turn, thus the next
// render extends the tokens of the turn. The template of Qwen 3.5 drops that thinking, and the
// tests that name Qwen 3.5 state what is right for such a template.
//
// Every measurement line goes to the unified log, in the subsystem
// `com.apple.FoundationModels-MLX` under the category
// `HybridSessionPromptCache`, with the `HYBRID SESSION:` prefix. Read the
// numbers after a run with:
// `log show --info --start <time> --predicate 'subsystem == "com.apple.FoundationModels-MLX"'`
//
// Run explicitly via:
// `xcodebuild test -project IntegrationTesting/IntegrationTesting.xcodeproj -scheme IntegrationTesting -destination 'platform=macOS' -only-testing:IntegrationTestingTests/HybridSessionPromptCacheTests`

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import IntegrationTestHelpers
import MLX
import MLXLMCommon
import Testing
import os

@testable import MLXFoundationModels

/// Prefix that makes every measurement line greppable in the log.
private let measurementPrefix = "HYBRID SESSION:"

/// The log every measurement line of this suite goes to.
private let measurementLog = Logger(
    subsystem: "com.apple.FoundationModels-MLX", category: "HybridSessionPromptCache")

/// The hybrid checkpoint under measurement. Its template keeps the thinking of a past turn.
private let hybridModel = qwen4MoEOQ4eMTP

/// The hybrid checkpoint whose template drops the thinking of a past turn.
private let thinkingDroppingModel = qwen35NineBillionFourBit

/// The per-test time limit, in minutes.
private let suiteTimeLimitMinutes = 30

/// Tokens each turn may generate. Thinking mode reasons before it answers.
private let generatedTokenBudget = 1_024

/// Divergent tokens decoded from each side of a ledger seam.
private let divergenceReportTokenCount = 12

/// The instructions of the session, the same words the Router test uses.
private let sessionInstructions = "You are a terse, literal assistant."

/// The two turns, the same words the Router test uses.
private let firstPrompt = "My favorite color is teal. Reply with just \"OK\"."
private let secondPrompt = "What is my favorite color? Answer with just the color, lowercase."

/// The third turn of the recovery sequence, with thinking on again.
private let thirdPrompt = "Name one fruit with that color. Answer with one word."

/// The reasoning level that turns thinking off for one turn, as the recovery after a
/// repeat stop asks for it.
private let thinkingOffLevelName = "no_think"

/// One turn of a `ChatSession` that sets the thinking switch of the session.
private struct SwitchedTurn: Sendable {
    /// The name of the turn in the log line.
    let name: String
    /// The user prompt of the turn.
    let prompt: String
    /// The value of `ChatSession.thinkingEnabled` for the turn.
    let thinking: Bool
}

/// The recovery sequence of a `ChatSession` with its thinking switch: thinking on, a turn
/// with the switch off, and a turn with the switch on again.
private let switchedTurns = [
    SwitchedTurn(name: "chat session turn 1 (thinking on)", prompt: firstPrompt, thinking: true),
    SwitchedTurn(name: "chat session turn 2 (switch off)", prompt: secondPrompt, thinking: false),
    SwitchedTurn(
        name: "chat session turn 3 (switch on again)", prompt: thirdPrompt, thinking: true),
]

/// The model state key under which Qwen 3.5 keeps its M-RoPE anchor. The key in
/// `Libraries/MLXVLM/Models/Qwen35.swift` is private, thus the suite names it again.
private let ropeDeltasKey = LMOutput.Key<MLXArray>("qwen35.ropeDeltas")

/// What the spilled file of one turn holds, read into fresh caches of the model.
private struct SpilledTurn: Sendable {
    /// Tokens in the token ledger of the file.
    let tokenCount: Int
    /// Tokens in the render ledger of the file.
    let renderTokenCount: Int
    /// The offset of each restored cache.
    let offsets: [Int]
    /// Whether the restored model state holds ``ropeDeltasKey``.
    let holdsRopeDeltas: Bool

    /// Reads the counts of `entry`.
    ///
    /// - Parameter entry: the entry that the file gave.
    init(_ entry: ExecutorPromptCacheEntry) {
        tokenCount = entry.tokens.count
        renderTokenCount = entry.renderTokens.count
        offsets = entry.caches.map(\.offset)
        holdsRopeDeltas = entry.state?[ropeDeltasKey] != nil
    }
}

/// Measures a `LanguageModelSession` across two turns on the hybrid model.
@Suite(.serialized, .timeLimit(.minutes(suiteTimeLimitMinutes)))
struct HybridSessionPromptCacheTests {

    /// The second turn of a framework session reuses the whole first turn:
    /// its prompt and the tokens the model wrote.
    @Test func aSecondTurnOfAFrameworkSessionReusesTheFirstTurn() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        await releaseAllGPUMemory()

        let model = makeReasoningTestModel(hybridModel)
        let container = try await model.loadContainer()
        let session = LanguageModelSession(
            model: model, tools: [], instructions: sessionInstructions)
        let options = GenerationOptions(
            samplingMode: .greedy, temperature: 0, maximumResponseTokens: generatedTokenBudget)

        let first = try await session.respond(to: firstPrompt, options: options)
        let firstEntryID = try #require(session.transcript.first?.id)
        let key = ExecutorPromptCacheKey(
            modelID: .init(model.modelID), sessionID: .init(firstEntryID))
        let ledger = await ExecutorPromptCacheStore.shared.peek(key)?.tokens ?? []
        report(turn: 1, usage: first.usage, transcript: session.transcript)

        let second = try await session.respond(to: secondPrompt, options: options)
        let render = await ExecutorPromptCacheStore.shared.peek(key)?.renderTokens ?? []
        report(turn: 2, usage: second.usage, transcript: session.transcript)
        let shared = commonPrefixLength(ledger, render)
        let renderTail = try await decodeTokens(
            container,
            tokens: divergentTail(of: render, from: shared, limit: divergenceReportTokenCount))
        let ledgerTail = try await decodeTokens(
            container,
            tokens: divergentTail(of: ledger, from: shared, limit: divergenceReportTokenCount))
        let seam =
            "\(measurementPrefix) turn 2 render shares \(shared) of the \(ledger.count)-token "
            + "ledger; render <<<\(renderTail)>>> where the ledger holds <<<\(ledgerTail)>>>"
        let secondEntryID = session.transcript.first?.id ?? "-"
        measurementLog.info("\(seam, privacy: .public)")
        measurementLog.info(
            "\(measurementPrefix, privacy: .public) turn 2 first entry id = \(secondEntryID, privacy: .public)"
        )
        measurementLog.info(
            "\(measurementPrefix, privacy: .public) turn 1 first entry id = \(firstEntryID, privacy: .public)"
        )

        #expect(first.usage.input.cachedTokenCount == 0)
        #expect(
            second.usage.input.cachedTokenCount >= first.usage.input.totalTokenCount,
            """
            turn 2 cached \(second.usage.input.cachedTokenCount) tokens, under the \
            \(first.usage.input.totalTokenCount) tokens turn 1 rendered
            """)
        #expect(second.content.lowercased().contains("teal"))
        await releaseAllGPUMemory()
    }

    /// The second turn of a framework session on a template that drops the thinking of a past
    /// turn reuses the first turn up to the end of its last message, and no more.
    ///
    /// The generation prompt of Qwen 3.5 opens a think block, and the render of the next turn
    /// writes the past answer with no such block. The two part after the last message, where
    /// the executor took its checkpoint, and the hybrid caches cannot rewind to any later token.
    @Test func aTemplateThatDropsPastThinkingReusesTheTurnUpToItsLastMessage() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            try await expectASecondTurnReusesTheTurnUpToItsLastMessage()
        } else {
            Issue.record("The executor needs iOS 27, macOS 27 or visionOS 27.")
        }
    }

    /// Runs two turns of one framework session on ``thinkingDroppingModel``, and records an
    /// issue unless the second turn reuses exactly the checkpoint of the first.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func expectASecondTurnReusesTheTurnUpToItsLastMessage() async throws {
        await releaseAllGPUMemory()
        let model = makeReasoningTestModel(thinkingDroppingModel)
        try model.requireLocalWeights()
        let session = LanguageModelSession(
            model: model, tools: [], instructions: sessionInstructions)
        let options = GenerationOptions(
            samplingMode: .greedy, temperature: 0, maximumResponseTokens: generatedTokenBudget)

        let first = try await session.respond(to: firstPrompt, options: options)
        report(turn: 1, usage: first.usage, transcript: session.transcript)
        let key = ExecutorPromptCacheKey(
            modelID: .init(model.modelID),
            sessionID: .init(try #require(session.transcript.first?.id)))
        let checkpoint = try #require(
            await ExecutorPromptCacheStore.shared.peek(key)?.checkpointPosition)
        let second = try await session.respond(to: secondPrompt, options: options)
        report(turn: 2, usage: second.usage, transcript: session.transcript)

        #expect(checkpoint < first.usage.input.totalTokenCount)
        #expect(second.usage.input.cachedTokenCount == checkpoint)
        #expect(second.content.lowercased().contains("teal"))
        await releaseAllGPUMemory()
    }

    /// A turn with thinking off after a turn with thinking on, and a turn with thinking on
    /// after the turn with thinking off, each reuse the whole render of the turn before it.
    ///
    /// This is the sequence of a recovery after a repeat stop: thinking on, a recovery turn
    /// with thinking off, and thinking on again (card `^v3dt28p`). The hybrid caches cannot
    /// rewind, thus a turn reuses tokens only by the rules `extend` and `splice`, and a turn
    /// that reuses nothing is the rule `rebuild`. The rule of each turn is in the unified
    /// log, category `ExecutorPromptCache`.
    @Test func turnsWithThinkingOffAndOnAgainReuseTheTurnBefore() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            try await expectTurnsWithThinkingOffAndOnAgainReuseTheTurnBefore()
        } else {
            Issue.record("The executor needs iOS 27, macOS 27 or visionOS 27.")
        }
    }

    /// Runs the three turns of a recovery in one framework session, and records an issue
    /// unless the turn with thinking off (on to off) and the turn after it (off to on) each
    /// reuse the whole render of the turn before it.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func expectTurnsWithThinkingOffAndOnAgainReuseTheTurnBefore() async throws {
        await releaseAllGPUMemory()
        let model = makeReasoningTestModel(hybridModel)
        try model.requireLocalWeights()
        let session = LanguageModelSession(
            model: model, tools: [], instructions: sessionInstructions)
        let options = GenerationOptions(
            samplingMode: .greedy, temperature: 0, maximumResponseTokens: generatedTokenBudget)
        var thinkingOff = ContextOptions()
        thinkingOff.reasoningLevel = .custom(thinkingOffLevelName)

        let first = try await session.respond(to: firstPrompt, options: options)
        report(turn: 1, usage: first.usage, transcript: session.transcript)
        let recovery = try await session.respond(
            to: secondPrompt, options: options, contextOptions: thinkingOff)
        report(turn: 2, usage: recovery.usage, transcript: session.transcript)
        let third = try await session.respond(to: thirdPrompt, options: options)
        report(turn: 3, usage: third.usage, transcript: session.transcript)

        #expect(first.usage.input.cachedTokenCount == 0)
        expectTheTurnReusesTheTurnBefore(
            "turn 2 (thinking on to off)", usage: recovery.usage, before: first.usage)
        expectTheTurnReusesTheTurnBefore(
            "turn 3 (thinking off to on)", usage: third.usage, before: recovery.usage)
        #expect(recovery.content.lowercased().contains("teal"))
        await releaseAllGPUMemory()
    }

    /// The thinking switch of a `ChatSession` (card `^2fm0eaq`) on the same recovery sequence:
    /// thinking on, a turn with the switch off, and a turn with the switch on again. Each turn
    /// reuses the whole render of the turn before it.
    ///
    /// The switch applies the prompt strategy of the Qwen protocol, as the executor does:
    /// with thinking off, the template flag stays on and the prompt ends with the closed think
    /// block. Thus the system block does not change, and the hybrid caches extend or splice.
    @Test func aChatSessionTurnWithTheThinkingSwitchOffAndOnAgainReusesTheTurnBefore()
        async throws
    {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            try await expectChatSessionTurnsWithTheThinkingSwitchReuseTheTurnBefore()
        } else {
            Issue.record("The test model needs iOS 27, macOS 27 or visionOS 27.")
        }
    }

    /// Runs ``switchedTurns`` in one `ChatSession`, and records an issue unless each turn after
    /// the first reuses the whole render of the turn before it.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func expectChatSessionTurnsWithTheThinkingSwitchReuseTheTurnBefore() async throws {
        await releaseAllGPUMemory()
        let model = makeReasoningTestModel(hybridModel)
        try model.requireLocalWeights()
        let session = ChatSession(
            try await model.loadContainer(), instructions: sessionInstructions,
            generateParameters: GenerateParameters(maxTokens: generatedTokenBudget, temperature: 0))

        var outcomes: [PassOutcome] = []
        for turn in switchedTurns {
            session.thinkingEnabled = turn.thinking
            outcomes.append(try await collect(session.streamDetails(to: turn.prompt)))
        }

        let first = try #require(outcomes.first)
        #expect(first.completionInfo.cachedPromptTokenCount == 0)
        let pairs = zip(outcomes, outcomes.dropFirst())
        for (turn, (before, outcome)) in zip(switchedTurns.dropFirst(), pairs) {
            expectTheTurnReusesTheTurnBefore(
                turn.name, cached: outcome.completionInfo.cachedPromptTokenCount,
                rendered: outcome.completionInfo.totalPromptTokenCount,
                renderedBefore: before.completionInfo.totalPromptTokenCount)
        }
        let recovery = try #require(outcomes.dropFirst().first)
        #expect(recovery.text.lowercased().contains("teal"), "turn 2 <<<\(recovery.text)>>>")
        await releaseAllGPUMemory()
    }

    /// Logs the rule that the reuse of one turn of a framework session shows, and records an
    /// issue unless the turn reuses at least the whole render of the turn before it.
    ///
    /// - Parameters:
    ///   - turn: the name of the turn in the log line.
    ///   - usage: the usage of the turn.
    ///   - before: the usage of the turn before it.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func expectTheTurnReusesTheTurnBefore(
        _ turn: String, usage: LanguageModelSession.Usage, before: LanguageModelSession.Usage
    ) {
        expectTheTurnReusesTheTurnBefore(
            turn, cached: usage.input.cachedTokenCount, rendered: usage.input.totalTokenCount,
            renderedBefore: before.input.totalTokenCount)
    }

    /// Logs the rule that the reuse of one turn shows, and records an issue unless the turn
    /// reuses at least the whole render of the turn before it.
    ///
    /// - Parameters:
    ///   - turn: the name of the turn in the log line.
    ///   - cached: the prompt tokens that the turn reused.
    ///   - rendered: the prompt tokens that the turn rendered.
    ///   - renderedBefore: the prompt tokens that the turn before it rendered.
    private func expectTheTurnReusesTheTurnBefore(
        _ turn: String, cached: Int, rendered: Int, renderedBefore: Int
    ) {
        let rule = cached > 0 ? "extend or splice" : "rebuild"
        let line =
            "\(measurementPrefix) \(turn) cached \(cached) of \(rendered); "
            + "the turn before rendered \(renderedBefore); rule \(rule)"
        measurementLog.info("\(line, privacy: .public)")
        #expect(cached >= renderedBefore, "\(line)")
    }

    /// A turn whose transcript drops the turn the model generated, and adds a user message in
    /// its place, reuses the first turn up to the checkpoint the executor took at the end of its
    /// last message (card `^8qkdk0b`). Router writes this shape when it rejects a repeated tool
    /// call. The hybrid caches cannot rewind into the generation prompt, thus without the
    /// checkpoint the turn is the rule `rebuild` and reuses nothing.
    @Test func aTurnThatDropsTheGeneratedTurnRestoresTheCheckpoint() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            try await expectATurnThatDropsTheGeneratedTurnRestoresTheCheckpoint()
        } else {
            Issue.record("The executor needs iOS 27, macOS 27 or visionOS 27.")
        }
    }

    /// Runs one turn, then a turn over the same transcript without the entries the model wrote,
    /// and records an issue unless the second turn reuses exactly the checkpoint of the first.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func expectATurnThatDropsTheGeneratedTurnRestoresTheCheckpoint() async throws {
        await releaseAllGPUMemory()
        let model = makeReasoningTestModel(hybridModel)
        try model.requireLocalWeights()
        let session = LanguageModelSession(
            model: model, tools: [], instructions: sessionInstructions)
        let options = GenerationOptions(
            samplingMode: .greedy, temperature: 0, maximumResponseTokens: generatedTokenBudget)

        let first = try await session.respond(to: firstPrompt, options: options)
        report(turn: 1, usage: first.usage, transcript: session.transcript)
        let firstEntryID = try #require(session.transcript.first?.id)
        let key = ExecutorPromptCacheKey(
            modelID: .init(model.modelID), sessionID: .init(firstEntryID))
        let checkpoint = try #require(
            await ExecutorPromptCacheStore.shared.peek(key)?.checkpointPosition)

        let entries = Array(session.transcript)
        let lastPrompt = try #require(
            entries.lastIndex { entry in
                if case .prompt = entry { return true }
                return false
            })
        let dropped = LanguageModelSession(
            model: model, tools: [], transcript: Transcript(entries: Array(entries[...lastPrompt])))
        let second = try await dropped.respond(to: secondPrompt, options: options)
        report(turn: 2, usage: second.usage, transcript: dropped.transcript)
        let line =
            "\(measurementPrefix) dropped turn cached \(second.usage.input.cachedTokenCount) of "
            + "\(second.usage.input.totalTokenCount); checkpoint \(checkpoint); turn 1 rendered "
            + "\(first.usage.input.totalTokenCount)"
        measurementLog.info("\(line, privacy: .public)")

        #expect(first.usage.input.cachedTokenCount == 0)
        #expect(second.usage.input.cachedTokenCount == checkpoint, "\(line)")
        #expect(second.content.lowercased().contains("teal"))
        await releaseAllGPUMemory()
    }

    /// A framework session whose cache went to disk between its turns comes back warm: the
    /// hybrid caches (`MambaCache` and `KVCacheSimple`) read back from the file, and the second
    /// turn reuses the whole first turn.
    ///
    /// The test binds its own store, whose memory budget is zero, thus the check-in of the
    /// first turn goes to disk at once.
    @Test func aSecondTurnOfAFrameworkSessionComesBackWarmFromDisk() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            try await expectASecondTurnComesBackWarmFromDisk()
        } else {
            Issue.record("The executor needs iOS 27, macOS 27 or visionOS 27.")
        }
    }

    /// Runs two turns of one framework session inside a store that spills each check-in, and
    /// records an issue unless the second turn restores the first turn from disk.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func expectASecondTurnComesBackWarmFromDisk() async throws {
        await releaseAllGPUMemory()
        let model = makeReasoningTestModel(hybridModel)
        let options = GenerationOptions(
            samplingMode: .greedy, temperature: 0, maximumResponseTokens: generatedTokenBudget)

        try await withSpillingStore { store, _ in
            let session = LanguageModelSession(
                model: model, tools: [], instructions: sessionInstructions)
            let first = try await session.respond(to: firstPrompt, options: options)
            await store.waitForSpills()
            let firstEntryID = try #require(session.transcript.first?.id)
            let key = ExecutorPromptCacheKey(
                modelID: .init(model.modelID), sessionID: .init(firstEntryID))
            let wasInMemory = await store.peek(key) != nil
            let diskBytes = await store.diskByteCount
            report(turn: 1, usage: first.usage, transcript: session.transcript)

            let second = try await session.respond(to: secondPrompt, options: options)
            report(turn: 2, usage: second.usage, transcript: session.transcript)
            let line =
                "\(measurementPrefix) disk restore: disk bytes after turn 1 = \(diskBytes), "
                + "turn 2 cached \(second.usage.input.cachedTokenCount) of "
                + "\(second.usage.input.totalTokenCount), turn 1 rendered "
                + "\(first.usage.input.totalTokenCount)"
            measurementLog.info("\(line, privacy: .public)")

            #expect(!wasInMemory, "The cache of turn 1 must leave memory. \(line)")
            #expect(diskBytes > 0, "The cache of turn 1 must be on disk. \(line)")
            #expect(
                second.usage.input.cachedTokenCount >= first.usage.input.totalTokenCount,
                "Turn 2 must reuse the whole render of turn 1. \(line)")
            #expect(second.content.lowercased().contains("teal"))
        }
        await releaseAllGPUMemory()
    }

    /// The file of a spilled turn of Qwen 3.5 holds the M-RoPE state of the model, the render
    /// ledger, and caches that stand at the end of the token ledger.
    @Test func theSpilledFileOfQwen35HoldsTheRopeState() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            try await expectTheSpilledFileHoldsTheRopeState()
        } else {
            Issue.record("The executor needs iOS 27, macOS 27 or visionOS 27.")
        }
    }

    /// Runs turn 1 on ``thinkingDroppingModel`` inside a store that spills each check-in, and
    /// records an issue unless the file holds the M-RoPE state and the ledgers of the turn.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func expectTheSpilledFileHoldsTheRopeState() async throws {
        await releaseAllGPUMemory()
        let model = makeReasoningTestModel(thinkingDroppingModel)
        try model.requireLocalWeights()
        let container = try await model.loadContainer()
        try await withSpillingStore { store, directory in
            let session = LanguageModelSession(
                model: model, tools: [], instructions: sessionInstructions)
            _ = try await session.respond(
                to: firstPrompt,
                options: GenerationOptions(
                    samplingMode: .greedy, temperature: 0,
                    maximumResponseTokens: generatedTokenBudget))
            await store.waitForSpills()
            let key = ExecutorPromptCacheKey(
                modelID: .init(model.modelID),
                sessionID: .init(try #require(session.transcript.first?.id)))
            let file = try await readTheSpilledFile(in: directory, key: key, container: container)
            expectTheFileHoldsTheTurn(file)
            #expect(file.holdsRopeDeltas, "The file must hold \(ropeDeltasKey.id).")
        }
        await releaseAllGPUMemory()
    }

    /// The file of a spilled turn holds the render ledger, and caches that stand at the end of
    /// the token ledger. The second turn that the store restores from that file gives the text
    /// of an uncached second turn.
    @Test func aTurnRestoredFromDiskGivesTheUncachedText() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            try await expectARestoredTurnMatchesAnUncachedTurn()
        } else {
            Issue.record("The executor needs iOS 27, macOS 27 or visionOS 27.")
        }
    }

    /// Runs turn 1 inside a store that spills each check-in, reads the spilled file, and then
    /// runs turn 2 two times: warm from the file, and uncached from a copy of the transcript of
    /// turn 1. Records an issue unless the file holds the state and the ledgers of the turn, and
    /// the two runs of turn 2 give the same text.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func expectARestoredTurnMatchesAnUncachedTurn() async throws {
        await releaseAllGPUMemory()
        let model = makeReasoningTestModel(hybridModel)
        try model.requireLocalWeights()
        let container = try await model.loadContainer()
        let options = GenerationOptions(
            samplingMode: .greedy, temperature: 0, maximumResponseTokens: generatedTokenBudget)

        try await withSpillingStore { store, directory in
            let session = LanguageModelSession(
                model: model, tools: [], instructions: sessionInstructions)
            _ = try await session.respond(to: firstPrompt, options: options)
            await store.waitForSpills()
            let firstTranscript = session.transcript
            let key = ExecutorPromptCacheKey(
                modelID: .init(model.modelID),
                sessionID: .init(try #require(firstTranscript.first?.id)))
            let file = try await readTheSpilledFile(in: directory, key: key, container: container)
            expectTheFileHoldsTheTurn(file)

            let warm = try await session.respond(to: secondPrompt, options: options)
            let uncached = try await MLXLanguageModel.$promptCacheScope.withValue(.uncached) {
                try await LanguageModelSession(model: model, tools: [], transcript: firstTranscript)
                    .respond(to: secondPrompt, options: options)
            }
            let line =
                "\(measurementPrefix) restored turn 2 cached \(warm.usage.input.cachedTokenCount) "
                + "of \(warm.usage.input.totalTokenCount); uncached turn 2 cached "
                + "\(uncached.usage.input.cachedTokenCount); warm <<<\(warm.content)>>> "
                + "uncached <<<\(uncached.content)>>>"
            measurementLog.info("\(line, privacy: .public)")

            #expect(
                warm.usage.input.cachedTokenCount >= file.renderTokenCount,
                "The restored turn 2 must reuse the whole render of turn 1. \(line)")
            #expect(
                uncached.usage.input.cachedTokenCount == 0,
                "The uncached turn 2 must reuse nothing. \(line)")
            #expect(
                warm.content == uncached.content,
                "A turn restored from disk must give the text of an uncached turn. \(line)")
        }
        await releaseAllGPUMemory()
    }

    /// A fork that copies the prompt cache of its parent reads only the tokens after the
    /// history of the parent, gives the text of an uncached fork, and leaves the cache of the
    /// parent as it was (D205 (f)).
    @Test func aForkWithACopyOfTheParentCacheGivesTheUncachedText() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            try await expectAForkWithACopyGivesTheUncachedText()
        } else {
            Issue.record("The executor needs iOS 27, macOS 27 or visionOS 27.")
        }
    }

    /// Runs turn 1 of a parent session, copies its cache to a fork, and runs turn 2 two times
    /// over the transcript of the parent: in the fork, warm from the copy, and uncached.
    /// Records an issue unless the fork reuses the render of turn 1, the two runs give the same
    /// text, and the cache of the parent does not change.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func expectAForkWithACopyGivesTheUncachedText() async throws {
        await releaseAllGPUMemory()
        let model = makeReasoningTestModel(hybridModel)
        try model.requireLocalWeights()
        _ = try await model.loadContainer()
        let options = GenerationOptions(
            samplingMode: .greedy, temperature: 0, maximumResponseTokens: generatedTokenBudget)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("HybridSessionPromptCacheTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ExecutorPromptCacheStore(directory: directory)
        let parentID = "parent-\(UUID().uuidString)"
        let forkID = "fork-\(UUID().uuidString)"
        let parentKey = ExecutorPromptCacheKey(
            modelID: .init(model.modelID), sessionID: .init(parentID))

        try await ExecutorPromptCacheStore.$current.withValue(store) {
            let parent = LanguageModelSession(
                model: model, tools: [], instructions: sessionInstructions)
            let first = try await MLXLanguageModel.$promptCacheScope.withValue(.session(parentID)) {
                try await parent.respond(to: firstPrompt, options: options)
            }
            let parentEntry = try #require(await store.peek(parentKey))
            let parentTokens = parentEntry.tokens
            let parentOffsets = parentEntry.caches.map(\.offset)

            let copy = await model.copyPromptCache(fromSession: parentID, toSession: forkID)
            let warm = try await MLXLanguageModel.$promptCacheScope.withValue(.session(forkID)) {
                try await LanguageModelSession(
                    model: model, tools: [], transcript: parent.transcript
                )
                .respond(to: secondPrompt, options: options)
            }
            let uncached = try await MLXLanguageModel.$promptCacheScope.withValue(.uncached) {
                try await LanguageModelSession(
                    model: model, tools: [], transcript: parent.transcript
                )
                .respond(to: secondPrompt, options: options)
            }
            let line =
                "\(measurementPrefix) fork copy \(copy); fork turn 2 cached "
                + "\(warm.usage.input.cachedTokenCount) of \(warm.usage.input.totalTokenCount); "
                + "uncached cached \(uncached.usage.input.cachedTokenCount); "
                + "warm <<<\(warm.content)>>> uncached <<<\(uncached.content)>>>"
            measurementLog.info("\(line, privacy: .public)")

            #expect(copy == .copied(tokenCount: parentTokens.count), "\(line)")
            #expect(
                warm.usage.input.cachedTokenCount >= first.usage.input.totalTokenCount,
                "The fork must reuse the whole render of turn 1 of the parent. \(line)")
            #expect(uncached.usage.input.cachedTokenCount == 0, "\(line)")
            #expect(
                warm.content == uncached.content,
                "A fork warm from the copy must give the text of an uncached fork. \(line)")
            let parentAfter = try #require(await store.peek(parentKey))
            #expect(parentAfter === parentEntry)
            #expect(parentAfter.tokens == parentTokens)
            #expect(parentAfter.caches.map(\.offset) == parentOffsets)
        }
        await releaseAllGPUMemory()
    }

    /// Binds a new store to the task for `body`. The memory budget of the store is zero, thus
    /// each check-in goes to disk at once. The spill folder is new, and the function removes it
    /// after `body`.
    ///
    /// - Parameter body: the work that runs with the store. It gets the store and the spill
    ///   folder.
    /// - Throws: the error of `body`.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func withSpillingStore(
        _ body: (ExecutorPromptCacheStore, URL) async throws -> Void
    ) async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("HybridSessionPromptCacheTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ExecutorPromptCacheStore(directory: directory)
        await store.configure(memoryBudgetBytes: 0)
        try await ExecutorPromptCacheStore.$current.withValue(store) {
            try await body(store, directory)
        }
    }

    /// Reads the one spilled file of `directory` into fresh caches of the model.
    ///
    /// - Parameters:
    ///   - directory: the folder of the spill files.
    ///   - key: the session that the file must belong to.
    ///   - container: the loaded model.
    /// - Returns: what the file holds.
    /// - Throws: when the folder does not hold exactly one spill file, or the error of the read.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func readTheSpilledFile(
        in directory: URL, key: ExecutorPromptCacheKey, container: ModelContainer
    ) async throws -> SpilledTurn {
        let partialSuffix =
            ".\(ExecutorPromptCacheFile.partialMarker).\(ExecutorPromptCacheFile.fileExtension)"
        let files = try FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil
        ).filter { url in
            url.pathExtension == ExecutorPromptCacheFile.fileExtension
                && !url.lastPathComponent.hasSuffix(partialSuffix)
        }
        #expect(files.count == 1, "The store must spill one file for turn 1, not \(files).")
        let url = try #require(files.first)
        return try await container.perform { context in
            SpilledTurn(
                try ExecutorPromptCacheFile.read(
                    from: url, key: key, templates: try context.model.newCache(parameters: nil)))
        }
    }

    /// Records an issue unless `file` holds a render ledger, and caches that stand at the end of the token ledger.
    ///
    /// - Parameter file: what the spilled file of turn 1 holds.
    private func expectTheFileHoldsTheTurn(_ file: SpilledTurn) {
        let line =
            "\(measurementPrefix) spilled file: ledger \(file.tokenCount) tokens, render "
            + "\(file.renderTokenCount) tokens, offsets \(file.offsets), "
            + "ropeDeltas \(file.holdsRopeDeltas)"
        measurementLog.info("\(line, privacy: .public)")
        #expect(file.renderTokenCount > 0, "The file must hold the render ledger. \(line)")
        #expect(!file.offsets.isEmpty, "The file must hold the caches. \(line)")
        #expect(
            file.offsets.allSatisfy { $0 == file.tokenCount },
            "Each cache offset must be the length of the token ledger. \(line)")
    }

    /// Logs the usage of one turn and the entries the transcript holds.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func report(turn: Int, usage: LanguageModelSession.Usage, transcript: Transcript) {
        let line = "\(measurementPrefix) turn \(turn)"
        let kinds = transcript.map { entry -> String in
            switch entry {
            case .instructions: return "instructions"
            case .prompt: return "prompt"
            case .reasoning: return "reasoning"
            case .response: return "response"
            case .toolCalls: return "toolCalls"
            case .toolOutput: return "toolOutput"
            default: return "other"
            }
        }
        let lines = [
            "rendered prompt tokens = \(usage.input.totalTokenCount)",
            "cachedTokenCount = \(usage.input.cachedTokenCount)",
            "generated tokens = \(usage.output.totalTokenCount)",
            "transcript = \(kinds.joined(separator: " "))",
        ]
        for measurement in lines {
            measurementLog.info("\(line, privacy: .public) \(measurement, privacy: .public)")
        }
    }
}

#endif  // FoundationModelsIntegration
