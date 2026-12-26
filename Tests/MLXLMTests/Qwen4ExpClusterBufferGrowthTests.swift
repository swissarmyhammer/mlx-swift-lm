// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// A qwen4_exp cache holds as many Metal buffers after many calls as after a few: on a cluster
/// worker with MTP and an 8-bit KV cache, on a cluster worker without MTP, through the model
/// alone, and over a long prefix with the indexer geometry of Qwen3.8-Flash-Next across its
/// 16,384th key block.
///
/// A cluster worker keeps the cache of a session for hundreds of calls, as the prompt cache
/// extends it call after call, and the MLX Metal allocator stops the process at the device's
/// limit of live buffers (`[metal::malloc] Resource limit (499000) exceeded`). A cache that
/// gains even one buffer every few tokens reaches the limit, whatever the bytes. The suite
/// counts the live buffers on the test's own thread with ``SessionBufferCensus`` and
/// ``MetalBufferCensus``, so each count is exact and two counts of equal caches are equal; it is
/// an XCTest case, so it runs alone and no other test runs beside it.
final class Qwen4ExpClusterBufferGrowthTests: XCTestCase {

    /// The prompt of the first call, past the indexer budget of the tiny model, so the indexer
    /// pools and caches its key blocks.
    private static let prompt = [1, 7, 3, 9, 2, 11, 5, 13, 4, 8, 7, 7]

    /// The tokens each later call feeds after the cache, as the next turn of a session.
    private static let turn = [12, 6, 10, 3]

    /// The tokens each call generates.
    private static let maxTokens = 8

    /// The decode steps of the model-alone case before its first count.
    private static let warmUpSteps = 8

    /// The decode steps of the model-alone case between its two counts.
    private static let measuredSteps = 64

    /// The seed of the drafter's random weights, which decide the drafts and thus the rounds of
    /// each call, so every run counts the same work.
    private static let drafterSeed: UInt64 = 1

    /// The bits of the KV cache of each case.
    private static let kvBits = 8

    /// Greedy parameters whose KV cache quantizes to 8 bits from the first position.
    private static let parameters = Qwen4ExpClusterFixture.parameters(
        maxTokens: maxTokens, kvBits: kvBits)

    /// The buffers a short session on the model of `context` holds and those a long one holds.
    ///
    /// - Parameters:
    ///   - context: The context of the model.
    ///   - drafter: The MTP drafter of the calls, or nil for plain decoding.
    /// - Returns: The two counts.
    /// - Throws: The error of a cache or of an iterator.
    private static func buffersHeldByShortAndLongSessions(
        on context: ModelContext, drafter: (any MTPDrafterModel)? = nil
    ) throws -> (short: Int, long: Int) {
        try SessionBufferCensus(
            context: context, prompt: prompt, turn: turn,
            makeCaches: { try context.model.newCache(parameters: parameters) },
            makeIterator: { input, cache in
                guard let drafter else {
                    return try MTPSpeculation.makeTokenIterator(
                        speculation: nil, input: input, cache: cache, state: nil,
                        parameters: parameters, model: context.model, components: .init())
                }
                // A floor of 0 drafts in every round, so the call verifies drafts and rewinds
                // them.
                return try MTPSpeculation.makeMTPIterator(
                    input: input, mainModel: context.model, drafter: drafter, mainCache: cache,
                    mainState: nil, mtpContinuation: nil, parameters: parameters, blockSize: nil,
                    minimumDraftProbability: 0, components: .init())
            }
        ).buffersHeldByShortAndLongSessions()
    }

    func testClusterMTPWithAnEightBitKVCacheHoldsAsManyBuffersAfterManyCalls() async throws {
        MLXRandom.seed(Self.drafterSeed)
        let fixture = try await Qwen4ExpClusterFixture.make()
        let context = try fixture.makeClusteredModelContext(
            worker: fixture.makeWorker(drafting: true, followerCount: 1))
        let model = try XCTUnwrap(context.model as? ClusterLanguageModel)
        let drafter = try XCTUnwrap(model.mtpDrafter)

        let held = try Self.buffersHeldByShortAndLongSessions(on: context, drafter: drafter)

        XCTAssertEqual(held.long, held.short)
    }

    /// MTP in the process, as one Mac runs it: the iterator verifies drafts, rewinds them, and
    /// steps the drafter's own cache, and each round must evaluate the state both caches keep.
    /// Without that evaluation the caches of the long session hold 378 buffers against 88.
    func testInProcessMTPWithAnEightBitKVCacheHoldsAsManyBuffersAfterManyCalls() async throws {
        MLXRandom.seed(Self.drafterSeed)
        let fixture = try await Qwen4ExpClusterFixture.make()

        let held = try Self.buffersHeldByShortAndLongSessions(
            on: fixture.makeModelContext(), drafter: fixture.drafter)

        XCTAssertEqual(held.long, held.short)
    }

    func testClusterPlainDecodingWithAnEightBitKVCacheHoldsAsManyBuffersAfterManyCalls()
        async throws
    {
        let fixture = try await Qwen4ExpClusterFixture.make()
        let context = try fixture.makeClusteredModelContext(
            worker: fixture.makeWorker(followerCount: 1))

        let held = try Self.buffersHeldByShortAndLongSessions(on: context)

        XCTAssertEqual(held.long, held.short)
    }

    /// The model alone, stepped as a cluster worker steps it.
    func testModelStepsThatEvaluateTheEvaluationStateHoldAsManyBuffersAfterManySteps()
        async throws
    {
        let target = try await Qwen4ExpTinyFixture.loadModel()
        let stepper = WorkerStepper(model: target, cache: try target.newCache(parameters: nil))

        MetalBufferCensus.countingEveryBuffer {
            stepper.decode(Self.prompt)
            for token in Self.turn.cycled(count: Self.warmUpSteps) {
                stepper.decode([token])
            }

            let warm = MetalBufferCensus.settledBufferCount
            for token in Self.turn.cycled(count: Self.measuredSteps) {
                stepper.decode([token])
            }

            XCTAssertEqual(MetalBufferCensus.settledBufferCount, warm)
        }
    }

    // MARK: - A long prefix across the 16,384th key block

    /// The indexer budget of Qwen3.8-Flash-Next: 512 blocks of 4 keys.
    private static let realIndexerBudget = 2048

    /// The keys of 16,384 indexer blocks of 4 keys, the boundary the long-prefix case crosses.
    private static let blockBoundary = 65_536

    /// The tokens the long-prefix case holds before its rounds, short of ``blockBoundary``.
    private static let longPrefix = blockBoundary - 128

    /// The tokens of each prefill call of the long prefix.
    private static let prefillStep = 2048

    /// The tokens each verify of the long-prefix case feeds: a token and two drafts.
    private static let verifiedTokens = 3

    /// The drafts each verify of the long-prefix case rejects.
    private static let rejectedDrafts = 2

    /// The rounds of the long-prefix case before its first count.
    private static let warmUpRounds = 8

    /// The rounds of the long-prefix case between its two counts. Each round adds two tokens,
    /// the verified token and a decode step, so the rounds cross ``blockBoundary``.
    private static let measuredRounds = 96

    /// A cache that already holds a long prefix, with the indexer geometry of Qwen3.8-Flash-Next
    /// and an 8-bit KV cache, through MTP verifies that rewind their rejected drafts and decode
    /// steps across the 16,384th key block (65,536 keys), near the cluster crash at 63,360
    /// tokens with 62,117 cached.
    func testLongPrefixVerifiesAndDecodeStepsAcrossTheBlockBoundaryHoldAsManyBuffers()
        async throws
    {
        let target = try await Qwen4ExpTinyFixture.loadModel {
            $0.indexerBudget = Self.realIndexerBudget
        }
        let cache = try target.newCache(parameters: Self.parameters)
        let stepper = WorkerStepper(model: target, cache: cache)
        let prefix = Self.turn.cycled(count: Self.longPrefix)
        func round(_ index: Int) {
            let token = Self.turn[index % Self.turn.count]
            stepper.verify(
                Array(repeating: token, count: Self.verifiedTokens),
                rejecting: Self.rejectedDrafts)
            stepper.decode([token])
        }

        MetalBufferCensus.countingEveryBuffer {
            for start in stride(from: 0, to: prefix.count, by: Self.prefillStep) {
                stepper.decode(Array(prefix[start ..< min(start + Self.prefillStep, prefix.count)]))
            }
            for index in 0 ..< Self.warmUpRounds {
                round(index)
            }

            let warm = MetalBufferCensus.settledBufferCount
            for index in 0 ..< Self.measuredRounds {
                round(Self.warmUpRounds + index)
            }

            XCTAssertGreaterThan(cache[0].offset, Self.blockBoundary)
            XCTAssertEqual(MetalBufferCensus.settledBufferCount, warm)
        }
    }
}

/// Steps a model over its cache as a cluster worker does: each call evaluates the logits and the
/// ``KVCache/evaluationState`` of each cache, and nothing else.
private struct WorkerStepper {
    /// The model.
    let model: Qwen4ExpModel

    /// The cache of each layer.
    let cache: [KVCache]

    /// The input of `tokens`, one row.
    private static func input(_ tokens: [Int]) -> LMInput.Text {
        LMInput.Text(tokens: MLXArray(tokens.map(Int32.init))[.newAxis])
    }

    /// Feeds `tokens` as a prefill chunk or a decode step, and evaluates.
    ///
    /// - Parameter tokens: The tokens.
    func decode(_ tokens: [Int]) {
        discardSpeculativePromptCacheCheckpoints(cache)
        let output = model.nextTokenLogits(Self.input(tokens), cache: cache, state: nil)
        eval([output.logits] + cache.flatMap(\.evaluationState))
    }

    /// Feeds `tokens` as an MTP verify that keeps the snapshots of its recurrent layers,
    /// evaluates, and rewinds the last `rejected` of them, as the next round of a worker does.
    ///
    /// - Parameters:
    ///   - tokens: The token of the round and its drafts.
    ///   - rejected: The drafts the round rejects.
    func verify(_ tokens: [Int], rejecting rejected: Int) {
        discardSpeculativePromptCacheCheckpoints(cache)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpVerifyKeepsSnapshotsKey] = true
        let output = model(Self.input(tokens), cache: cache, state: state)
        eval([output.logits] + cache.flatMap(\.evaluationState))
        XCTAssertEqual(rewindSpeculativePromptCache(cache, numTokens: rejected), rejected)
    }
}

extension Array {
    /// The elements repeated in order until there are `count` of them.
    fileprivate func cycled(count: Int) -> [Element] {
        (0 ..< count).map { self[$0 % self.count] }
    }
}
