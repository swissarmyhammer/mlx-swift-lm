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
/// counts the live buffers with ``MetalBufferCensus``, which each test starts anew, so a buffer
/// an earlier test releases late does not move the count; it is an XCTest case, so it runs alone
/// and no other test runs beside it.
final class Qwen4ExpClusterBufferGrowthTests: XCTestCase {

    /// The prompt of the first call, past the indexer budget of the tiny model, so the indexer
    /// pools and caches its key blocks.
    private static let prompt = [1, 7, 3, 9, 2, 11, 5, 13, 4, 8, 7, 7]

    /// The tokens each later call feeds after the cache, as the next turn of a session.
    private static let turn = [12, 6, 10, 3]

    /// The tokens each call generates.
    private static let maxTokens = 8

    /// The calls of a short session on a cluster worker: the prompt and one turn.
    private static let shortSessionCalls = 2

    /// The calls of a long session on a cluster worker.
    private static let longSessionCalls = 12

    /// The decode steps of the model-alone case before its first count.
    private static let warmUpSteps = 8

    /// The decode steps of the model-alone case between its two counts.
    private static let measuredSteps = 64

    /// The arrays a pending verify keeps in the drafter state of rank 0 of a cluster worker: the
    /// hidden row before the round, the hidden rows of the round, and its drafts.
    private static let pendingVerifyArrays = 3

    /// The buffers by which the live count of a case moves from run to run: up to 2 seen, alone
    /// and in the whole bundle. A leak adds hundreds (382 against 95), far past this margin.
    private static let bundleCountNoise = 4

    /// The bits of the KV cache of each case.
    private static let kvBits = 8

    /// Greedy parameters whose KV cache quantizes to 8 bits from the first position.
    private static let parameters = Qwen4ExpClusterFixture.parameters(
        maxTokens: maxTokens, kvBits: kvBits)

    /// The live buffers: the buffers MLX holds once the GPU finished its work, whose completion
    /// releases the temporaries of each kernel, and once its buffer cache is empty.
    private static func liveBuffers() -> Int {
        Stream.defaultStream.synchronize()
        Memory.clearCache()
        return MetalBufferCensus.liveBufferCount
    }

    /// The buffers that a session's cache holds after `calls` calls: the live buffers with the
    /// cache, less the live buffers once the cache, and its handle on the worker, is released.
    ///
    /// The difference leaves out what the process keeps beside the cache, such as the compiled
    /// traces of each shape a call meets, which the first calls of a process make.
    ///
    /// - Parameters:
    ///   - calls: The calls of the session: the prompt, then a turn after each call.
    ///   - makeCache: Makes the cache of the session.
    ///   - generate: Runs one call of the given tokens on the cache.
    /// - Returns: The buffers the cache holds.
    private static func buffersHeld(
        afterCalls calls: Int, makeCache: () throws -> [KVCache],
        generate: ([Int], [KVCache]) async throws -> Void
    ) async throws -> Int {
        let withCache = try await { () async throws -> Int in
            let cache = try makeCache()
            for call in 0 ..< calls {
                try await generate(call == 0 ? prompt : turn, cache)
            }
            return liveBuffers()
        }()
        return withCache - liveBuffers()
    }

    /// The buffers a short session's cache holds and those a long session's cache holds, after
    /// a short session that warms the process.
    ///
    /// - Parameters:
    ///   - makeCache: Makes the cache of a session.
    ///   - generate: Runs one call of the given tokens on a cache.
    /// - Returns: The two counts.
    private static func buffersHeldByShortAndLongSessions(
        makeCache: () throws -> [KVCache], generate: ([Int], [KVCache]) async throws -> Void
    ) async throws -> (short: Int, long: Int) {
        _ = try await buffersHeld(
            afterCalls: shortSessionCalls, makeCache: makeCache, generate: generate)
        let short = try await buffersHeld(
            afterCalls: shortSessionCalls, makeCache: makeCache, generate: generate)
        let long = try await buffersHeld(
            afterCalls: longSessionCalls, makeCache: makeCache, generate: generate)
        return (short, long)
    }

    func testClusterMTPWithAnEightBitKVCacheHoldsAsManyBuffersAfterManyCalls() async throws {
        MetalBufferCensus.start()
        let fixture = try await Qwen4ExpClusterFixture.make()
        let context = try fixture.makeClusteredModelContext(
            worker: fixture.makeWorker(drafting: true, followerCount: 1))
        let model = try XCTUnwrap(context.model as? ClusterLanguageModel)
        let drafter = try XCTUnwrap(model.mtpDrafter)

        // A floor of 0 drafts in every round, so the worker verifies drafts and rewinds them.
        let held = try await Self.buffersHeldByShortAndLongSessions(
            makeCache: { try model.newCache(parameters: Self.parameters) },
            generate: { tokens, cache in
                _ = try await Qwen35MTPFixture.collect(
                    try generateTokens(
                        input: Qwen4ExpClusterFixture.input(tokens), cache: cache,
                        parameters: Self.parameters, context: context, mtpDrafter: drafter,
                        minimumDraftProbability: 0))
            })

        // The drafter state of rank 0 may end a call with the verify of its last round pending,
        // or not, whatever the length of the session.
        XCTAssertLessThanOrEqual(abs(held.long - held.short), Self.pendingVerifyArrays)
    }

    /// MTP in the process, as one Mac runs it: the iterator verifies drafts, rewinds them, and
    /// steps the drafter's own cache, and each round must evaluate the state both caches keep.
    func testInProcessMTPWithAnEightBitKVCacheHoldsAsManyBuffersAfterManyCalls() async throws {
        MetalBufferCensus.start()
        let fixture = try await Qwen4ExpClusterFixture.make()
        let context = fixture.makeModelContext()

        // A floor of 0 drafts in every round, so the iterator verifies drafts and rewinds them.
        let held = try await Self.buffersHeldByShortAndLongSessions(
            makeCache: { try context.model.newCache(parameters: Self.parameters) },
            generate: { tokens, cache in
                _ = try await Qwen35MTPFixture.collect(
                    try generateTokens(
                        input: Qwen4ExpClusterFixture.input(tokens), cache: cache,
                        parameters: Self.parameters, context: context,
                        mtpDrafter: fixture.drafter, minimumDraftProbability: 0))
            })

        // The count moves by a few buffers either way from run to run. A leak adds hundreds:
        // 382 against 95 before the iterator evaluated the caches' state.
        XCTAssertLessThanOrEqual(abs(held.long - held.short), Self.bundleCountNoise)
    }

    func testClusterPlainDecodingWithAnEightBitKVCacheHoldsAsManyBuffersAfterManyCalls()
        async throws
    {
        MetalBufferCensus.start()
        let fixture = try await Qwen4ExpClusterFixture.make()
        let context = try fixture.makeClusteredModelContext(
            worker: fixture.makeWorker(followerCount: 1))

        let held = try await Self.buffersHeldByShortAndLongSessions(
            makeCache: { try context.model.newCache(parameters: Self.parameters) },
            generate: { tokens, cache in
                _ = try await Qwen35MTPFixture.collect(
                    try generateTokens(
                        input: Qwen4ExpClusterFixture.input(tokens), cache: cache,
                        parameters: Self.parameters, context: context))
            })

        XCTAssertEqual(held.long, held.short)
    }

    /// The model alone, stepped as a cluster worker steps it.
    func testModelStepsThatEvaluateTheEvaluationStateHoldAsManyBuffersAfterManySteps()
        async throws
    {
        MetalBufferCensus.start()
        let target = try await Qwen4ExpTinyFixture.loadModel()
        let stepper = WorkerStepper(model: target, cache: try target.newCache(parameters: nil))
        stepper.decode(Self.prompt)
        for token in Self.turn.cycled(count: Self.warmUpSteps) {
            stepper.decode([token])
        }

        let warm = Self.liveBuffers()
        for token in Self.turn.cycled(count: Self.measuredSteps) {
            stepper.decode([token])
        }

        XCTAssertEqual(Self.liveBuffers(), warm)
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
        MetalBufferCensus.start()
        let target = try await Qwen4ExpTinyFixture.loadModel {
            $0.indexerBudget = Self.realIndexerBudget
        }
        let cache = try target.newCache(parameters: Self.parameters)
        let stepper = WorkerStepper(model: target, cache: cache)
        let prefix = Self.turn.cycled(count: Self.longPrefix)
        for start in stride(from: 0, to: prefix.count, by: Self.prefillStep) {
            stepper.decode(Array(prefix[start ..< min(start + Self.prefillStep, prefix.count)]))
        }
        func round(_ index: Int) {
            let token = Self.turn[index % Self.turn.count]
            stepper.verify(
                Array(repeating: token, count: Self.verifiedTokens),
                rejecting: Self.rejectedDrafts)
            stepper.decode([token])
        }
        for index in 0 ..< Self.warmUpRounds {
            round(index)
        }

        let warm = Self.liveBuffers()
        for index in 0 ..< Self.measuredRounds {
            round(Self.warmUpRounds + index)
        }

        XCTAssertGreaterThan(cache[0].offset, Self.blockBoundary)
        XCTAssertEqual(Self.liveBuffers(), warm)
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
