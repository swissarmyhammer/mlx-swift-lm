// Copyright © 2026 Apple Inc.
//
// Whether each target drafts in the turns after a tool result, through the FoundationModels
// executor. Such a turn renders the reply before it again, so it goes back to an earlier position
// of the prompt cache, where no drafter state stands, and the drafter starts on the new tokens.
//
// Each line starts with `WARM DRAFTER:`. The rates count in a Release build that runs by itself.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import BenchmarkHelpers
import Foundation
import FoundationModels
import HuggingFace
import IntegrationTestHelpers
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing
import Tokenizers

@testable import MLXFoundationModels

/// A target and the drafter our products run it with.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
enum DraftedAgentModel: String, CaseIterable, Sendable {
    case museGlimmer
    case qwen4
    case qwen4DFlash
    case nemoChonk

    private var target: ModelConfiguration {
        switch self {
        case .museGlimmer: MuseGlimmerPair.target
        case .qwen4, .qwen4DFlash: qwen4MoEOQ4eMTP
        case .nemoChonk: NemoChonkWorkload.checkpoint
        }
    }

    /// The MTP heads are in the checkpoints of their targets.
    private var drafter: ModelConfiguration {
        switch self {
        case .museGlimmer: MuseGlimmerPair.draft
        case .qwen4DFlash: qwen4MoEDFlash2
        case .qwen4, .nemoChonk: target
        }
    }

    private var registration: MTPDrafterRegistration {
        switch self {
        case .museGlimmer, .qwen4DFlash: .dflash2
        case .qwen4: .qwen4Exp
        case .nemoChonk: .mistralLarge5
        }
    }

    /// The model that `WARM_DRAFTER_MODEL` names, or every model, whose checkpoints are local; the
    /// suite downloads nothing.
    static let local = allCases.filter {
        let name = ProcessInfo.processInfo.environment["WARM_DRAFTER_MODEL"]
        return (name ?? $0.rawValue) == $0.rawValue && $0.target.isLocal && $0.drafter.isLocal
    }

    /// The target with its drafter or without it. Both share the one loaded container.
    func model(speculates: Bool = true) throws -> MLXLanguageModel {
        let target = target
        return MLXLanguageModel(
            configuration: target, capabilities: [.reasoning, .guidedGeneration, .toolCalling],
            speculativeDecoding: speculates
                ? try MLXSpeculativeDecoding(
                    drafterConfiguration: drafter, from: #hubDownloader(),
                    using: #huggingFaceTokenizerLoader(), registration: registration)
                : nil,
            weightsLocation: {
                testWeightsLocation(modelID: $0, revision: target.pinnedRevision)
            },
            load: testLoad())
    }
}

@Suite(.serialized, .timeLimit(.minutes(30)))
struct DrafterAfterToolResultTests {

    /// The exchanges of an agent's transcript before the question.
    private static let historyExchanges = 0 ..< 12

    /// The turn whose drafts ``aWarmTurnDraftsBesideAWholePrefill(agent:withHistory:)`` counts.
    private static let followUp =
        "Write a Python script that reads a CSV file of customers with their balances and prints "
        + "the ten largest balances, with argument parsing and error messages."

    /// The tokens of the counted turns: the first rounds, and more.
    private static let countedTokens = [32, 128, 384]

    private static func report(_ line: String) {
        print("WARM DRAFTER: \(line)")
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func question(withHistory: Bool) -> String {
        let history = withHistory ? historyExchanges.map(SWEBenchTranscript.exchangeText) : []
        return (history + [Inkling2BankFixture.question]).joined(separator: "\n\n")
    }

    /// One greedy turn of `session`: its reply, the reasoning and the reply together, and what each
    /// of its model calls drafted.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func turn(
        _ prompt: String, in session: LanguageModelSession, tokens: Int? = nil
    ) async throws -> (text: String, written: String, calls: [Inkling2MTPCall]) {
        let calls = Inkling2MTPCallLog()
        let response = try await MLXLanguageModel.Executor.$generationObserver.withValue(
            calls.record
        ) {
            try await session.respond(
                to: prompt,
                options: GenerationOptions(samplingMode: .greedy, maximumResponseTokens: tokens))
        }
        let reasoning = response.transcriptEntries.flatMap { entry -> [Transcript.Segment] in
            if case .reasoning(let reasoning) = entry { reasoning.segments } else { [] }
        }.compactMap { segment -> String? in
            if case .text(let text) = segment { text.content } else { nil }
        }
        return (response.content, reasoning.joined() + response.content, calls.finished)
    }

    /// The model finds a customer, reads the balance with the id of the first result, and answers
    /// from the second: three model calls, and the last two come after a tool result.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(arguments: DraftedAgentModel.local, [false, true])
    func everyCallOfAToolLoopDrafts(agent: DraftedAgentModel, withHistory: Bool) async throws {
        await releaseAllGPUMemory()
        let model = try agent.model()
        let log = Inkling2ToolCallLog()
        let session = LanguageModelSession(
            model: model, tools: [FindCustomerTool(log: log), GetBalanceTool(log: log)],
            instructions: Inkling2BankFixture.instructions)

        let (text, _, calls) = try await Self.turn(
            Self.question(withHistory: withHistory), in: session)

        for (index, call) in calls.enumerated() {
            Self.report("\(agent) loop, history \(withHistory), call \(index): \(call.summary)")
        }
        #expect(log.isTheTwoStepLoop)
        #expect(Inkling2BankFixture.namesTheBalance(text))
        #expect(calls.count > Inkling2ToolCallLog.twoStepCallCount)
        #expect(calls.allSatisfy { $0.draftedTokenCount > 0 && $0.fallbackReason == nil })
        await model.evict()
        await releaseAllGPUMemory()
    }

    /// The same turn from the prompt cache of the tool loop, whose drafter starts on the new
    /// tokens alone, and from a whole prefill, whose drafter sees every token.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(arguments: DraftedAgentModel.local, [false, true])
    func aWarmTurnDraftsBesideAWholePrefill(
        agent: DraftedAgentModel, withHistory: Bool
    ) async throws {
        await releaseAllGPUMemory()
        let model = try agent.model()
        let log = Inkling2ToolCallLog()
        let tools: [any FoundationModels.Tool] = [
            FindCustomerTool(log: log), GetBalanceTool(log: log),
        ]
        let session = LanguageModelSession(
            model: model, tools: tools, instructions: Inkling2BankFixture.instructions)
        _ = try await Self.turn(Self.question(withHistory: withHistory), in: session)
        let transcript = session.transcript

        for tokens in Self.countedTokens {
            let warm = try await Self.turn(
                Self.followUp,
                in: LanguageModelSession(model: model, tools: tools, transcript: transcript),
                tokens: tokens)
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("DrafterAfterToolResultTests-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: directory) }
            let whole = try await ExecutorPromptCacheStore.$current.withValue(
                ExecutorPromptCacheStore(directory: directory)
            ) {
                try await Self.turn(
                    Self.followUp,
                    in: LanguageModelSession(model: model, tools: tools, transcript: transcript),
                    tokens: tokens)
            }
            // The two counts compare only as far as both turns write one text.
            let shared = zip(warm.written, whole.written).prefix { $0 == $1 }.count
            Self.report(
                "\(agent) follow-up, history \(withHistory), \(tokens) tokens: the turns share "
                    + "\(shared) of \(warm.written.count) and \(whole.written.count) characters")
            for (name, turn) in [("warm", warm), ("whole", whole)] {
                for call in turn.calls {
                    Self.report(
                        "\(agent) follow-up, history \(withHistory), \(tokens) tokens, \(name): "
                            + call.summary)
                }
                #expect(turn.calls.allSatisfy { $0.draftedTokenCount > 0 })
            }
        }
        await model.evict()
        await releaseAllGPUMemory()
    }
}

#endif
