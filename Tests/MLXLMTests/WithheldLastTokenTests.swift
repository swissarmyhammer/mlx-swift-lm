// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import MLXVLM
import Testing

@testable import MLXLMCommon

/// A generation that withholds its last token leaves caches that end before that token, however
/// deep into a speculative round or a decode op it stands. A generation that feeds that token
/// into those caches writes what the first would have written.
@Suite(.serialized)
struct WithheldLastTokenTests {

    /// The model of a generation, and how it decodes.
    enum Target: CaseIterable, Sendable {

        /// A Qwen 3.5 target with a recurrent layer.
        case recurrent

        /// ``recurrent`` with its MTP drafter.
        case drafted

        /// The tiny Inkling 2 target: sliding windows, which the prompt fills, and convolutions.
        case sliding
    }

    /// Where the target runs.
    enum Placement: CaseIterable, Sendable {
        case local
        case clustered
    }

    /// Ends a generation after a number of tokens.
    private struct CountingHandler: TokenLoopHandler {
        /// The tokens left before the generation ends.
        var remaining: Int

        mutating func onToken(
            _: Int, logProbabilities _: DeferredTokenLogProbabilities?,
            emit _: (sending GenerateCompletionInfo) -> Bool
        ) -> TokenLoopDisposition {
            remaining -= 1
            return remaining > 0 ? .more : .stop
        }

        mutating func onStopToken(
            _: Int, logProbabilities _: DeferredTokenLogProbabilities?,
            emit _: (sending GenerateCompletionInfo) -> Bool
        ) -> TokenLoopDisposition { .more }

        mutating func onGenerationEnd(
            emit _: (sending GenerateCompletionInfo) -> Bool
        ) -> TokenLoopDisposition { .more }

        func infoEvent(_ info: GenerateCompletionInfo) -> GenerateCompletionInfo { info }
    }

    /// What a generation left.
    private struct Run {
        let tokens: [Int]
        let info: GenerateCompletionInfo
        let cache: [KVCache]
        let continuation: MTPDrafterContinuation?
    }

    /// The tokens of the prompt: more than the window of eight of the sliding layers.
    private static let prompt = [3, 14, 15, 9, 2, 6, 5, 35, 8, 21, 40, 12]

    /// The tokens a whole generation writes.
    private static let wholeTokenCount = 24

    /// The tokens after which a generation stops: each place of the first rounds and ops.
    private static let stops = 1 ... 14

    /// The context of `target` at `placement`, and its speculation, or nil for plain decode.
    private static func makeContext(
        _ target: Target, _ placement: Placement
    ) throws -> (context: ModelContext, speculation: MTPSpeculation?) {
        let fixture = try Qwen35MTPFixture()
        var context = fixture.makeModelContext()
        if target == .sliding {
            context.model = try Inkling2TinyModels.target(
                json: Inkling2TinyModels.draftJSON(
                    vocabularySize: Qwen35MTPFixture.vocabularySize,
                    unpaddedVocabularySize: Qwen35MTPFixture.vocabularySize))
        }
        var drafter: (any MTPDrafterModel)? = target == .drafted ? fixture.drafter : nil
        if placement == .clustered {
            let cluster = try ClusterLanguageModel.connect(
                over: InProcessRemoteModelWorker(
                    model: context.model, vocabularySize: Qwen35MTPFixture.vocabularySize,
                    drafter: target == .drafted ? fixture.drafter : nil))
            context.model = cluster
            drafter = cluster.mtpDrafter
        }
        return (
            context,
            drafter.map {
                MTPSpeculation(
                    drafter: $0, blockSize: Qwen35MTPFixture.blockSize, minimumDraftProbability: 0)
            }
        )
    }

    /// Generates `count` tokens after `tokens` into `cache`.
    private static func run(
        _ tokens: [Int], count: Int, withholdsLastToken: Bool = false, cache: [KVCache],
        state: LMOutput.State? = nil, continuation: MTPDrafterContinuation? = nil,
        context: ModelContext, speculation: MTPSpeculation?
    ) async throws -> Run {
        let recorder = GenerationHandOffRecorder()
        let (stream, task) = try generateProtocolTokensTask(
            input: LMInput(tokens: MLXArray(tokens.map(Int32.init))), cache: cache, state: state,
            parameters: GenerateParameters(temperature: 0), context: context,
            handler: CountingHandler(remaining: count), withholdsLastToken: withholdsLastToken,
            speculation: speculation, mtpContinuation: continuation, handOff: recorder.handOff)
        var info: GenerateCompletionInfo?
        for await completion in stream { info = completion }
        let generated = await task.value
        return Run(
            tokens: generated, info: try #require(info),
            cache: try #require(recorder.takeCaches()),
            continuation: recorder.takeContinuation())
    }

    @Test(arguments: Target.allCases, Placement.allCases)
    func theNextGenerationFeedsTheWithheldTokenAlone(target: Target, placement: Placement)
        async throws
    {
        let (context, speculation) = try Self.makeContext(target, placement)
        let whole = try await Self.run(
            Self.prompt, count: Self.wholeTokenCount,
            cache: try context.model.newCache(parameters: nil), context: context,
            speculation: nil)

        for stop in Self.stops {
            let first = try await Self.run(
                Self.prompt, count: stop, withholdsLastToken: true,
                cache: try context.model.newCache(parameters: nil), context: context,
                speculation: speculation)
            let heldTokenCount = Self.prompt.count + stop - 1
            try #require(first.tokens == Array(whole.tokens.prefix(stop)))
            #expect(first.cache.allSatisfy { $0.offset == heldTokenCount }, "stop \(stop)")
            if target == .drafted, placement == .local {
                let continuation = try #require(first.continuation, "stop \(stop)")
                #expect(
                    continuation.isAligned(
                        withMainTokenCount: heldTokenCount, drafterID: continuation.drafterID))
            }

            let rest = try await Self.run(
                [try #require(first.tokens.last)], count: Self.wholeTokenCount - stop,
                cache: first.cache, continuation: first.continuation, context: context,
                speculation: speculation)
            #expect(rest.info.promptTokenCount == 1)
            #expect(rest.tokens == Array(whole.tokens.dropFirst(stop)), "stop \(stop)")
        }
    }

    /// Stops within a round are what the test above is about, thus the drafter must write some.
    @Test
    func theDraftedTargetAcceptsDrafts() async throws {
        let (context, speculation) = try Self.makeContext(.drafted, .local)
        let run = try await Self.run(
            Self.prompt, count: Self.stops.upperBound,
            cache: try context.model.newCache(parameters: nil), context: context,
            speculation: speculation)

        #expect((run.info.acceptedDraftTokens ?? 0) > 0)
    }
}
