// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The tiny `qwen4_exp` model of ``Qwen4ExpTinyFixture`` behind an
/// ``InProcessRemoteModelWorker``, as a cluster runs it, beside the same model run locally.
///
/// The target is the tiny checkpoint; the drafter is an MTP head of its configuration on random
/// weights, so it proposes drafts that the target rejects. The tokenizer spells each token as
/// one scalar (``ScalarTokenizer``), so a chat turn renders its reply back to the tokens that
/// wrote it.
struct Qwen4ExpClusterFixture {

    /// The `model_type` the worker reports.
    static let modelType = "qwen4_exp"

    /// The affine group size of the KV quantization of the tiny model: its head width of 32,
    /// which the default group size of 64 does not divide.
    static let kvGroupSize = 32

    /// The target, which the worker and the local context share.
    let target: Qwen4ExpModel

    /// The MTP head of rank 0 of a drafting worker.
    let drafter: Qwen4ExpMTPDraftModel

    /// The tokenizer of the contexts.
    let tokenizer: ScalarTokenizer

    /// The configuration of the contexts.
    let configuration = ModelConfiguration(id: "tiny-qwen4-exp")

    /// Loads the tiny target and makes a drafter of its configuration.
    ///
    /// - Returns: The fixture.
    /// - Throws: The error of the checkpoint load.
    static func make() async throws -> Self {
        let target = try await Qwen4ExpTinyFixture.loadModel()
        let drafter = Qwen4ExpMTPDraftModel(try Qwen4ExpTinyFixture.configuration())
        eval(drafter)
        return Self(
            target: target, drafter: drafter,
            tokenizer: ScalarTokenizer(vocabularySize: target.vocabularySize))
    }

    /// Greedy parameters of `maxTokens` tokens whose KV cache quantizes to `kvBits` bits in
    /// groups of ``kvGroupSize`` from the first position, or stays in full precision for nil.
    static func parameters(maxTokens: Int, kvBits: Int?) -> GenerateParameters {
        GenerateParameters(
            maxTokens: maxTokens, kvBits: kvBits, kvGroupSize: kvGroupSize, quantizedKVStart: 0,
            temperature: 0)
    }

    /// A worker that runs the target.
    ///
    /// - Parameters:
    ///   - drafting: Whether rank 0 of the worker holds the drafter.
    ///   - followerCount: The ranks other than 0 the worker stands for.
    /// - Returns: The worker.
    func makeWorker(drafting: Bool = false, followerCount: Int = 0)
        -> InProcessRemoteModelWorker
    {
        InProcessRemoteModelWorker(
            model: target, vocabularySize: target.vocabularySize, modelType: Self.modelType,
            drafter: drafting ? drafter : nil, followerCount: followerCount)
    }

    /// The context of the local target.
    func makeModelContext() -> ModelContext {
        ModelContext(
            configuration: configuration, model: target,
            processor: ScalarTokenizerInputProcessor(
                tokenizer: tokenizer, configuration: configuration),
            tokenizer: tokenizer)
    }

    /// The context of ``makeModelContext()`` with a cluster model over `worker` in the place of
    /// the target.
    ///
    /// - Parameter worker: The worker that runs the target.
    /// - Returns: The context.
    /// - Throws: The error of the worker handshake.
    func makeClusteredModelContext(worker: InProcessRemoteModelWorker) throws -> ModelContext {
        var context = makeModelContext()
        context.model = try ClusterLanguageModel.connect(over: worker)
        return context
    }

    /// The text of `tokens`, which the tokenizer renders back to them.
    func text(for tokens: [Int]) -> String {
        tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
    }

    /// The input of `tokens`.
    static func input(_ tokens: [Int]) -> LMInput {
        LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }

    /// The attention child of each full-attention cache of `caches`.
    static func attentionCaches(_ caches: [KVCache]) -> [KVCache] {
        caches.compactMap { ($0 as? CacheList)?[Qwen4ExpAttentionCacheChild.attention] }
    }

    /// The indexer child of each full-attention cache of `caches`.
    static func indexerCaches(_ caches: [KVCache]) -> [KVCache] {
        caches.compactMap { ($0 as? CacheList)?[Qwen4ExpAttentionCacheChild.indexer] }
    }

    /// The cache of each gated delta layer of `caches`.
    static func gatedDeltaCaches(_ caches: [KVCache]) -> [KVCache] {
        caches.filter { !($0 is CacheList) }
    }
}
