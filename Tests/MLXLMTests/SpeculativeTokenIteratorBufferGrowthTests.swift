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
/// every step's arrays until MLX runs out of Metal buffers. The suite counts the live buffers on
/// the test's own thread with ``SessionBufferCensus``; it is an XCTest case, so it runs alone and
/// no other test runs beside it.
final class SpeculativeTokenIteratorBufferGrowthTests: XCTestCase {

    /// The prompt of the first call.
    private static let prompt = [1, 7, 3, 9, 2, 11, 5, 13]

    /// The tokens each later call feeds after the cache, as the next turn of a session.
    private static let turn = [12, 6, 10, 3]

    /// The tokens the draft model proposes per round.
    private static let draftTokens = 2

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

    func testDraftModelStreamOverCachesWithUnreadStateHoldsAsManyBuffersAfterManyCalls()
        throws
    {
        let main = Self.makeModel(seed: 1)
        let draftModel = Self.makeModel(seed: 2)
        let tokenizer = ScalarTokenizer(vocabularySize: 32)
        let configuration = ModelConfiguration(id: "tiny-llama")
        let context = ModelContext(
            configuration: configuration, model: main,
            processor: ScalarTokenizerInputProcessor(
                tokenizer: tokenizer, configuration: configuration),
            tokenizer: tokenizer)

        let held = try SessionBufferCensus(
            context: context, prompt: Self.prompt, turn: Self.turn,
            makeCaches: { (main: [UnreadStateCache()], draft: [UnreadStateCache()]) },
            makeIterator: { input, caches in
                try SpeculativeTokenIterator(
                    input: input, mainModel: main, draftModel: draftModel,
                    mainCache: caches.main, draftCache: caches.draft,
                    parameters: Self.parameters, numDraftTokens: Self.draftTokens)
            }
        ).buffersHeldByShortAndLongSessions()

        XCTAssertEqual(held.long, held.short)
    }
}
