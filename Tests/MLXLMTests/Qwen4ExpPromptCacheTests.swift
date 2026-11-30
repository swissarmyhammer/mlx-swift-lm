// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Multi-turn prompt-cache reuse of the `qwen4_exp` model on the tiny checkpoint of
/// ``Qwen4ExpTinyFixture``.
///
/// Both linear layers of the tiny model have a PLE, thus each holds the four slots of
/// ``Qwen4ExpPLECacheSlot``: the gated delta conv and recurrent states, the PLE conv state and
/// the n-gram context. A warm turn is only right when all four slots carry the previous turn.
@Suite(.serialized)
struct Qwen4ExpPromptCacheTests {
    /// The renders of the chat template of one session, in order.
    struct RecordingTokenizer: Tokenizer {
        /// The template of the recurrent checkpoint tests, which keeps the generation prompt
        /// of a past turn, so the next render starts with the whole previous render.
        let template = ChatSessionRecurrentCheckpointTests.CheckpointTemplateTokenizer(
            historyShape: .keepsTheGenerationPrompt)

        /// Receives the tokens of each render.
        let renders: AsyncStream<[Int]>.Continuation

        var bosToken: String? { template.bosToken }
        var eosToken: String? { template.eosToken }
        var unknownToken: String? { template.unknownToken }
        var eosTokenId: Int? { template.eosTokenId }
        var unknownTokenId: Int? { template.unknownTokenId }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            template.encode(text: text, addSpecialTokens: addSpecialTokens)
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            template.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
        }

        func convertTokenToId(_ token: String) -> Int? { template.convertTokenToId(token) }

        func convertIdToToken(_ id: Int) -> String? { template.convertIdToToken(id) }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            let tokens = try template.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
            renders.yield(tokens)
            return tokens
        }
    }

    /// The number of tokens each turn generates.
    private static let generatedTokenCount = 3

    /// Greedy generation of ``generatedTokenCount`` tokens.
    private static let parameters = GenerateParameters(
        maxTokens: generatedTokenCount, temperature: 0)

    /// The largest difference between the logits of a warm continuation and of a cold
    /// prefill: the two sum in another order.
    private static let logitTolerance: Float = 1e-4

    /// The tokens of an MTP verify round: three drafts and the bonus.
    private static let mtpBlockSize = 4

    /// The text of the first user turn.
    private static let firstTurn = "first question"

    /// The text of the second user turn.
    private static let secondTurn = "second"

    /// The tokens a checkpoint stands after: more than the indexer budget of the tiny model,
    /// so its full-attention layers take the sparse path.
    private static let checkpointTokens = [1, 7, 3, 9, 2, 11, 5, 13, 4, 8, 7, 7]

    /// The tokens fed after the checkpoint and then dropped.
    private static let droppedTokens = [6, 10]

    /// The tokens the next prompt adds after the checkpoint.
    private static let nextTokens = [12, 7, 14]

    /// The first scalar the template decodes a token to.
    private static let decodedScalarBase =
        ChatSessionRecurrentCheckpointTests.TemplateToken.decodedScalarBase

    /// The text and the completion information of one turn.
    private struct Turn {
        var text = ""
        var info: GenerateCompletionInfo?

        /// The generated token ids, read back from the text.
        var tokens: [Int] {
            text.unicodeScalars.map { Int($0.value) - Qwen4ExpPromptCacheTests.decodedScalarBase }
        }
    }

    /// Runs one turn of `session`.
    private func respond(_ session: ChatSession, to prompt: String) async throws -> Turn {
        var turn = Turn()
        for try await item in session.streamDetails(to: prompt) {
            turn.text += item.chunk ?? ""
            turn.info = item.info ?? turn.info
        }
        return turn
    }

    /// A model context of the tiny model with a recording template.
    private func context(
        model: Qwen4ExpModel, renders: AsyncStream<[Int]>.Continuation
    ) -> ModelContext {
        let tokenizer = RecordingTokenizer(renders: renders)
        let configuration = ModelConfiguration(id: "qwen4-exp-tiny")
        return ModelContext(
            configuration: configuration, model: model,
            processor: TestInputProcessor(
                tokenizer: tokenizer, configuration: configuration,
                messageGenerator: DefaultMessageGenerator()),
            tokenizer: tokenizer)
    }

    /// Greedy tokens after a cold prefill of `prompt`, as many as a turn generates, up to the
    /// end-of-sequence token.
    private func coldGreedyTokens(_ model: Qwen4ExpModel, prompt: [Int]) throws -> [Int] {
        let caches = try model.newCache(parameters: nil)
        let endOfSequence = ChatSessionRecurrentCheckpointTests.TemplateToken.endOfSequence
        var input = MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0)
        var tokens: [Int] = []
        while tokens.count < Self.generatedTokenCount {
            let logits = model(LMInput.Text(tokens: input), cache: caches, state: nil).logits
            let token = argMax(logits[0..., -1, 0...], axis: -1).item(Int.self)
            if token == endOfSequence { break }
            tokens.append(token)
            input = MLXArray([Int32(token)]).reshaped(1, 1)
        }
        return tokens
    }

    @Test("a second ChatSession turn reuses the first prompt and matches a cold run")
    func secondTurnReusesTheCacheAndMatchesAColdRun() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let (renders, continuation) = AsyncStream<[Int]>.makeStream()
        let session = ChatSession(
            context(model: model, renders: continuation), generateParameters: Self.parameters)

        let first = try await respond(session, to: Self.firstTurn)
        let second = try await respond(session, to: Self.secondTurn)
        continuation.finish()
        var prompts: [[Int]] = []
        for await render in renders { prompts.append(render) }

        let firstInfo = try #require(first.info)
        let secondInfo = try #require(second.info)
        // The session also renders probes of the conversation to find the end of the last
        // message; the prompt of the second turn is the longest render.
        let secondPrompt = try #require(prompts.max { $0.count < $1.count })
        #expect(secondInfo.cachedPromptTokenCount == firstInfo.totalPromptTokenCount)
        #expect(second.tokens == (try coldGreedyTokens(model, prompt: secondPrompt)))
    }

    @Test("a second ChatSession turn with MTP reuses the first prompt and matches a cold run")
    func secondMTPTurnReusesTheCacheAndMatchesAColdRun() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let drafter = MTPDrafterContainer(
            context: MTPDrafterContext(
                configuration: ModelConfiguration(id: "qwen4-exp-tiny-mtp"),
                model: Qwen4ExpMTPDraftModel(try Qwen4ExpTinyFixture.configuration())))
        let (renders, continuation) = AsyncStream<[Int]>.makeStream()
        let session = ChatSession(
            context(model: model, renders: continuation),
            speculativeDecoding: try SpeculativeDecodingConfig(
                mtpDrafter: drafter, blockSize: Self.mtpBlockSize),
            generateParameters: Self.parameters)

        let first = try await respond(session, to: Self.firstTurn)
        let second = try await respond(session, to: Self.secondTurn)
        continuation.finish()
        var prompts: [[Int]] = []
        for await render in renders { prompts.append(render) }

        let firstInfo = try #require(first.info)
        let secondInfo = try #require(second.info)
        let secondPrompt = try #require(prompts.max { $0.count < $1.count })
        #expect(secondInfo.cachedPromptTokenCount == firstInfo.totalPromptTokenCount)
        #expect(secondInfo.passthroughReason == nil)
        #expect((secondInfo.proposedDraftTokens ?? 0) > 0)
        #expect(second.tokens == (try coldGreedyTokens(model, prompt: secondPrompt)))
    }

    @Test("a restored checkpoint continues as a cold prefill of the same tokens")
    func restoredCheckpointContinuesAsAColdPrefill() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let caches = try model.newCache(parameters: nil)
        _ = try PromptCacheCheckpoint.prefill(
            Self.checkpointTokens, into: caches, state: nil, model: model, prefill: .init())
        let checkpoint = try #require(
            PromptCacheCheckpoint(caches: caches, tokens: Self.checkpointTokens, state: nil))
        _ = try PromptCacheCheckpoint.prefill(
            Self.droppedTokens, into: caches, state: nil, model: model, prefill: .init())

        let restored = try #require(checkpoint.restored(onto: caches))
        #expect(restored.allSatisfy { $0.offset == Self.checkpointTokens.count })
        let warm = model(
            LMInput.Text(tokens: MLXArray(Self.nextTokens).expandedDimensions(axis: 0)),
            cache: restored, state: nil
        ).logits
        let cold = model(
            LMInput.Text(
                tokens: MLXArray(Self.checkpointTokens + Self.nextTokens)
                    .expandedDimensions(axis: 0)),
            cache: try model.newCache(parameters: nil), state: nil
        ).logits[0..., Self.checkpointTokens.count..., 0...]

        #expect(qwen4ExpMaxDifference(warm, cold) <= Self.logitTolerance)
    }
}
