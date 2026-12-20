// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// A plain cache that also keeps state no token reads, as the compressor rows of the DeepSeek-V4
/// cache or the block storage of the qwen4_exp indexer: each update chains a lazy sum of its keys
/// onto that state, so each step's keys stay alive until something evaluates the state.
private final class UnreadStateCache: KVCacheSimple {
    private var unread = MLXArray(Float(0))

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        unread = unread + keys.sum()
        return super.update(keys: keys, values: values)
    }

    override var evaluationState: [MLXArray] {
        super.evaluationState + [unread]
    }
}

/// A draft-model stream holds as many Metal buffers after many calls as after a few, when its
/// caches keep state that no token reads.
///
/// ``SpeculativeTokenIterator`` must evaluate the ``KVCache/evaluationState`` of the main and the
/// draft cache each round, as ``TokenIterator`` does each step; else the unread state chains
/// every step's arrays until MLX runs out of Metal buffers. The suite counts the live buffers with
/// ``MetalBufferCensus``, which each test starts anew, so a buffer an earlier test releases late
/// does not move the count; it is an XCTest case, so it runs alone and no other test runs beside it.
final class SpeculativeTokenIteratorBufferGrowthTests: XCTestCase {

    /// The prompt of the first call.
    private static let prompt = [1, 7, 3, 9, 2, 11, 5, 13]

    /// The tokens each later call feeds after the cache, as the next turn of a session.
    private static let turn = [12, 6, 10, 3]

    /// The calls of a short session and of a long one.
    private static let shortSessionCalls = 2
    private static let longSessionCalls = 12

    private static let parameters = GenerateParameters(maxTokens: 16, temperature: 0)

    /// A tiny Llama. A main and a draft model of different seeds disagree, so rounds reject drafts
    /// and rewind both caches.
    private static func makeModel(seed: UInt64) -> LlamaModel {
        MLXRandom.seed(seed)
        let model = LlamaModel(
            LlamaConfiguration(
                hiddenSize: 32, hiddenLayers: 1, intermediateSize: 32, attentionHeads: 4,
                rmsNormEps: 1e-5, vocabularySize: 32, kvHeads: 4))
        eval(model)
        return model
    }

    /// The live buffers once the GPU finished its work and MLX's buffer cache is empty.
    private static func liveBuffers() -> Int {
        Stream.defaultStream.synchronize()
        Memory.clearCache()
        return MetalBufferCensus.liveBufferCount
    }

    /// The buffers the caches of a session hold after `calls` calls.
    private static func buffersHeld(
        afterCalls calls: Int, context: ModelContext, draftModel: LlamaModel
    ) async throws -> Int {
        let withCache = try await { () async throws -> Int in
            let cache: [KVCache] = [UnreadStateCache()]
            let draftCache: [KVCache] = [UnreadStateCache()]
            for call in 0 ..< calls {
                let tokens = call == 0 ? prompt : turn
                _ = try await Qwen35MTPFixture.collect(
                    try generateTokens(
                        input: LMInput(tokens: MLXArray(tokens.map(Int32.init))),
                        cache: cache, parameters: parameters, context: context,
                        draftModel: draftModel, draftCache: draftCache))
            }
            return liveBuffers()
        }()
        return withCache - liveBuffers()
    }

    func testDraftModelStreamOverCachesWithUnreadStateHoldsAsManyBuffersAfterManyCalls()
        async throws
    {
        MetalBufferCensus.start()
        let main = Self.makeModel(seed: 1)
        let draftModel = Self.makeModel(seed: 2)
        let tokenizer = ScalarTokenizer(vocabularySize: 32)
        let configuration = ModelConfiguration(id: "tiny-llama")
        let context = ModelContext(
            configuration: configuration, model: main,
            processor: ScalarTokenizerInputProcessor(
                tokenizer: tokenizer, configuration: configuration),
            tokenizer: tokenizer)

        _ = try await Self.buffersHeld(
            afterCalls: Self.shortSessionCalls, context: context, draftModel: draftModel)
        let short = try await Self.buffersHeld(
            afterCalls: Self.shortSessionCalls, context: context, draftModel: draftModel)
        let long = try await Self.buffersHeld(
            afterCalls: Self.longSessionCalls, context: context, draftModel: draftModel)

        XCTAssertEqual(long, short)
    }
}
