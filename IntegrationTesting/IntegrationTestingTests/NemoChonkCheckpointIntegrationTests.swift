// Copyright © 2026 Apple Inc.

// NemoChonk-Nano-95B-A7B-Preview (`model_type` `mistral_large5`, Mistral 5 Nano Preview), oQ4e
// with its MTP head, through the `mistral_large5` text model on one Mac.
//
// `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` is an oMLX checkpoint: the text model
// under `language_model.`, the MTP head under `language_model.mtp.`, a Pixtral vision encoder
// that the text model does not load, routed experts in MXFP4 and the other projections in
// affine 8-bit or 4-bit.

import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXLMCommon
import Testing
import Tokenizers

@testable import MLXLLM

/// The revision of `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` the tests pin.
private let nemoChonkRevision = "764746fac552478b10594a3bd6989e3b6e26b608"

/// `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`, pinned.
private let nemoChonk = ModelConfiguration(
    id: "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp", revision: nemoChonkRevision)

/// The most tokens of the plain greedy answer.
private let nemoChonkMaxTokens = 48

/// The most tokens of the MTP comparison.
private let nemoChonkMTPMaxTokens = 96

/// The drafts of one MTP round: the `depth` of the checkpoint's `mtp_config`.
private let nemoChonkMTPBlockSize = 3

/// The largest gap of the two best logits at which MTP may write a token other than plain
/// greedy decoding: the verify pass scores several tokens at once, and its bfloat16 rounding
/// can break a near tie the other way.
private let nemoChonkNearTieLogitGap: Float = 1.0

/// The golden values of the pure-MLX Python reference (a port of the reference paths of oMLX
/// 0.8.6, `omlx/patches/mistral_large5`, with no custom kernel) over the same checkpoint.
private enum NemoChonkReference {
    /// The token ids of the prompt: "What is the capital of France? Answer in one word." in the
    /// chat template of the checkpoint, with thinking off (`reasoning_effort` low).
    static let prompt: [Int32] = [
        1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 14603, 1460,
        1327, 9056, 1398, 10188, 1063, 7639, 1320, 2906, 2828, 1046, 4,
    ]

    /// The greedy continuation of ``prompt``:
    /// `[THINK]I need to respond one word capital France Paris. Respond just Paris.[/THINK]`.
    static let greedy: [Int] = [
        34, 1073, 2731, 1376, 14852, 2906, 2828, 9056, 10188, 13125, 1046, 94573, 3827, 13125,
        1046, 35,
    ]
}

extension ModelLoadingSuite {
    @Suite(.serialized) struct NemoChonkCheckpointIntegrationTests {
        private let downloader = #hubDownloader()
        private let tokenizerLoader = #huggingFaceTokenizerLoader()
    }
}

extension ModelLoadingSuite.NemoChonkCheckpointIntegrationTests {
    /// The text model of the checkpoint.
    private func loadContext() async throws -> ModelContext {
        try await TestModelManager.shared.load(
            TestModelManager.key("llm-context", nemoChonk)
        ) {
            try await LLMModelFactory.shared.load(
                from: downloader, using: tokenizerLoader, configuration: nemoChonk)
        }
    }

    @Test("The greedy continuation matches the Python reference")
    func greedyMatchesTheReference() async throws {
        let context = try await loadContext()
        #expect(context.model is MistralLarge5Model)
        let model = try #require(context.model as? MistralLarge5Model)
        let cache = try model.newCache(parameters: nil)
        var logits = model(MLXArray(NemoChonkReference.prompt)[.newAxis], cache: cache)
        var greedy: [Int] = []
        for _ in NemoChonkReference.greedy {
            let token = logits[0, -1].argMax().item(Int.self)
            greedy.append(token)
            logits = model(MLXArray([Int32(token)])[.newAxis], cache: cache)
        }
        print("NemoChonk greedy: \(greedy)")
        #expect(greedy == NemoChonkReference.greedy)
    }

    @Test("The checkpoint loads as the mistral_large5 text model and answers greedily")
    func answersGreedily() async throws {
        let context = try await loadContext()
        let input = try await context.processor.prepare(input: Self.capitalQuestion)
        let result = await Self.collect(
            try generateTokens(
                input: input,
                parameters: GenerateParameters(maxTokens: nemoChonkMaxTokens, temperature: 0),
                context: context))
        let text = context.tokenizer.decode(tokenIds: result.tokens)
        let completion = try #require(result.info)
        print(
            "NemoChonk oQ4e: prompt \(completion.promptTokensPerSecond) tok/s, "
                + "decode \(completion.tokensPerSecond) tok/s: \(text.debugDescription)")
        #expect(text.contains("Paris"))
    }

    /// MTP decodes the tokens of plain greedy decoding, or parts from them only at a bfloat16
    /// near tie.
    @Test("The MTP head drafts tokens the greedy target accepts")
    func mtpMatchesTheGreedyTarget() async throws {
        let (target, drafter) = try await TestModelManager.shared.load(
            TestModelManager.key("llm-context", nemoChonk) + "+mtp"
        ) {
            await MistralLarge5MTPRegistration.register()
            let target = try await LLMModelFactory.shared.load(
                from: downloader, using: tokenizerLoader, configuration: nemoChonk)
            let drafter = try await MTPDrafterModelFactory.shared.load(
                from: downloader, using: tokenizerLoader, configuration: nemoChonk)
            return (target, drafter)
        }
        #expect(target.model is MistralLarge5Model)
        #expect(drafter.model is MistralLarge5MTPDraftModel)

        let input = try await target.processor.prepare(
            input: UserInput(
                chat: [.user("Write a Swift function that returns the n-th Fibonacci number.")],
                additionalContext: ["enable_thinking": false]))
        let parameters = GenerateParameters(maxTokens: nemoChonkMTPMaxTokens, temperature: 0)
        let plain = await Self.collect(
            try generateTokens(input: input, parameters: parameters, context: target))
        let speculative = await Self.collect(
            try generateTokens(
                input: input, parameters: parameters, context: target,
                mtpDrafter: drafter.model, blockSize: nemoChonkMTPBlockSize))

        let plainInfo = try #require(plain.info)
        let info = try #require(speculative.info)
        print(
            "NemoChonk oQ4e: plain \(plainInfo.tokensPerSecond) tok/s, "
                + "MTP \(info.tokensPerSecond) tok/s, accepted \(info.acceptedDraftTokens ?? 0) "
                + "of \(info.proposedDraftTokens ?? 0): "
                + target.tokenizer.decode(tokenIds: plain.tokens).debugDescription)
        let divergence = await MTPDivergence.find(
            mtp: speculative.tokens, plain: plain.tokens,
            context: input.text.tokens.reshaped(-1).asArray(Int.self)
        ) { tokens in
            MTPDivergence.topCandidates(
                of: target.model(MLXArray(tokens.map(Int32.init))[.newAxis, 0...], cache: nil)[
                    0, -1])
        }
        print("NemoChonk MTP vs plain: \(divergence.map(String.init) ?? "equal")")
        #expect(!plain.tokens.isEmpty)
        #expect(
            divergence.map { $0.isNearTie(within: nemoChonkNearTieLogitGap) } ?? true,
            "\(divergence.map(String.init) ?? "")")
        #expect((info.acceptedDraftTokens ?? 0) > 0)
        #expect(info.passthroughReason == nil)
    }

    /// A one-word question with thinking off.
    private static let capitalQuestion = UserInput(
        chat: [.user("What is the capital of France? Answer in one word.")],
        additionalContext: ["enable_thinking": false])

    /// The tokens and the completion of a generation stream.
    private static func collect(_ stream: AsyncStream<TokenGeneration>) async -> (
        tokens: [Int], info: GenerateCompletionInfo?
    ) {
        var tokens = [Int]()
        var info: GenerateCompletionInfo?
        for await event in stream {
            switch event {
            case .token(let token): tokens.append(token)
            case .info(let completion): info = completion
            }
        }
        return (tokens, info)
    }
}
