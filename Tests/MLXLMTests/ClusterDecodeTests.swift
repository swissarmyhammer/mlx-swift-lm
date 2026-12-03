// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMTestSupport
import MLXVLM
import Testing

@testable import MLXLMCommon

/// A cluster stream whose sampler a worker can run samples on rank 0 and reads token ids, and
/// writes the tokens a stream that reads the logits writes.
///
/// Each test compares a worker of ``RemoteModelProtocol/version``, which runs
/// ``RemoteModelOp/decode(_:)``, with a worker of ``RemoteModelProtocol/oldestSupportedVersion``,
/// to which the app sends no decode and whose logits it samples itself. Both run the target of
/// the tiny Qwen 3.5 fixture in this process.
@Suite("A cluster stream samples on rank 0", .serialized)
struct ClusterDecodeTests {

    /// The tokens of the prompt of each generation.
    private static let prompt = [3, 14, 15, 9, 2, 6, 5, 35]

    /// The tokens each generation decodes: more than one op of
    /// ``ClusterDecodeTokenIterator/defaultStepsPerOp`` steps, and not a multiple of it.
    private static let maxTokens = 21

    /// The tokens a consumer takes before it stops a stream early.
    private static let takenBeforeStop = 5

    /// The seed of a sampled stream.
    private static let seed: UInt64 = 11

    /// The temperature of a sampled stream.
    private static let temperature: Float = 0.9

    /// The nucleus of a filtered sampled stream.
    private static let topP: Float = 0.9

    /// The top-k of a filtered sampled stream.
    private static let topK = 20

    /// The cache handle of an executor test.
    private static let cache = RemoteCacheID(rawValue: 7)

    /// The request of an executor test.
    private static let request = RemoteRequestID(rawValue: 1)

    /// The steps of a decode of an executor test.
    private static let executorStepCount = 2

    /// The steps of a decode of an executor test whose steps run as one pipelined graph: the
    /// steps of the longest op.
    private static let pipelinedStepCount = RemoteModelProtocol.maximumDecodeStepCount

    /// The ranks other than 0 of a cluster of two ranks.
    private static let followerCount = 1

    /// How a stream samples.
    enum Sampling: CaseIterable, Sendable {

        /// The argmax.
        case greedy

        /// A seeded categorical draw.
        case seeded

        /// A seeded draw after the nucleus and the top-k.
        case seededFiltered

        /// The parameters of ``ClusterDecodeTests/maxTokens`` tokens.
        var parameters: GenerateParameters {
            var parameters = GenerateParameters(
                maxTokens: ClusterDecodeTests.maxTokens, temperature: 0)
            switch self {
            case .greedy:
                break
            case .seeded:
                parameters.temperature = ClusterDecodeTests.temperature
                parameters.seed = ClusterDecodeTests.seed
            case .seededFiltered:
                parameters.temperature = ClusterDecodeTests.temperature
                parameters.seed = ClusterDecodeTests.seed
                parameters.topP = ClusterDecodeTests.topP
                parameters.topK = ClusterDecodeTests.topK
            }
            return parameters
        }
    }

    /// A worker over the target of `fixture` that reports `version`.
    private static func worker(
        _ fixture: Qwen35MTPFixture, version: Int32 = RemoteModelProtocol.version,
        drafting: Bool = false, followerCount: Int = 0
    ) -> InProcessRemoteModelWorker {
        InProcessRemoteModelWorker(
            model: fixture.target, vocabularySize: Qwen35MTPFixture.vocabularySize,
            protocolVersion: version, drafter: drafting ? fixture.drafter : nil,
            followerCount: followerCount)
    }

    /// The tokens of one plain generation of `parameters` after `tokens` on `worker`.
    private static func decode(
        _ tokens: [Int], parameters: GenerateParameters, worker: InProcessRemoteModelWorker,
        fixture: Qwen35MTPFixture, components: GenerationComponents = .init()
    ) async throws -> [Int] {
        try await decode(
            tokens, parameters: parameters,
            context: fixture.makeClusteredModelContext(worker: worker), components: components)
    }

    /// The tokens of one plain generation of `parameters` after `tokens` on `context`.
    private static func decode(
        _ tokens: [Int], parameters: GenerateParameters, context: ModelContext,
        components: GenerationComponents = .init(), cache: [KVCache]? = nil
    ) async throws -> [Int] {
        try await Qwen35MTPFixture.collect(
            try generateTokens(
                input: LMInput(tokens: MLXArray(tokens.map(Int32.init))), cache: cache,
                parameters: parameters, context: context, components: components)
        ).tokens
    }

    /// The tokens and the accepted drafts of one MTP generation of `parameters` on `worker`.
    private static func speculate(
        parameters: GenerateParameters, worker: InProcessRemoteModelWorker,
        fixture: Qwen35MTPFixture
    ) async throws -> Qwen35MTPFixture.GreedyDecode {
        let context = try fixture.makeClusteredModelContext(worker: worker)
        let model = try #require(context.model as? ClusterLanguageModel)
        return try await Qwen35MTPFixture.collect(
            try generateTokens(
                input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
                parameters: parameters, context: context,
                mtpDrafter: try #require(model.mtpDrafter)))
    }

    /// Whether `worker` received a decode op.
    private static func receivedDecode(_ worker: InProcessRemoteModelWorker) -> Bool {
        worker.requests.contains {
            if case .decode = $0.op { true } else { false }
        }
    }

    /// The step counts of the decode ops `worker` received, in order.
    private static func decodeStepCounts(_ worker: InProcessRemoteModelWorker) -> [Int] {
        worker.requests.compactMap {
            if case .decode(let step) = $0.op { step.stepCount } else { nil }
        }
    }

    // MARK: - Plain decode

    @Test("a cluster decode writes the tokens of the logits path", arguments: Sampling.allCases)
    func aClusterDecodeWritesTheTokensOfTheLogitsPath(sampling: Sampling) async throws {
        let fixture = try Qwen35MTPFixture()
        let logitsPath = try await Self.decode(
            Self.prompt, parameters: sampling.parameters,
            worker: Self.worker(fixture, version: RemoteModelProtocol.oldestSupportedVersion),
            fixture: fixture)

        let idsPath = try await Self.decode(
            Self.prompt, parameters: sampling.parameters, worker: Self.worker(fixture),
            fixture: fixture)

        #expect(idsPath == logitsPath)
    }

    @Test("a cluster decode samples on rank 0")
    func aClusterDecodeSamplesOnRankZero() async throws {
        let fixture = try Qwen35MTPFixture()
        let worker = Self.worker(fixture)

        _ = try await Self.decode(
            Self.prompt, parameters: Sampling.greedy.parameters, worker: worker, fixture: fixture)

        #expect(Self.receivedDecode(worker))
    }

    @Test("a cluster decode on a worker of the oldest version reads the logits")
    func aClusterDecodeOnAWorkerOfTheOldestVersionReadsTheLogits() async throws {
        let fixture = try Qwen35MTPFixture()
        let worker = Self.worker(fixture, version: RemoteModelProtocol.oldestSupportedVersion)

        _ = try await Self.decode(
            Self.prompt, parameters: Sampling.greedy.parameters, worker: worker, fixture: fixture)

        #expect(!Self.receivedDecode(worker))
    }

    @Test("a stream that asks for log probabilities reads the logits")
    func aStreamThatAsksForLogProbabilitiesReadsTheLogits() async throws {
        let fixture = try Qwen35MTPFixture()
        let worker = Self.worker(fixture)
        var parameters = Sampling.greedy.parameters
        parameters.logProbabilities = 0

        _ = try await Self.decode(
            Self.prompt, parameters: parameters, worker: worker, fixture: fixture)

        #expect(!Self.receivedDecode(worker))
    }

    @Test("a stream with a logit processor of the app reads the logits")
    func aStreamWithALogitProcessorOfTheAppReadsTheLogits() async throws {
        let fixture = try Qwen35MTPFixture()
        let worker = Self.worker(fixture)

        _ = try await Self.decode(
            Self.prompt, parameters: Sampling.greedy.parameters, worker: worker, fixture: fixture,
            components: GenerationComponents().appendingLogitProcessor { PassThroughProcessor() })

        #expect(!Self.receivedDecode(worker))
    }

    // MARK: - Several steps an op

    /// The model of a ledger test: one whose cache holds a recurrent layer, which rewinds the
    /// steps of an op through its decode-step checkpoints, or one of attention layers alone,
    /// which trims them.
    enum TargetKind: CaseIterable, Sendable {

        /// The target of the tiny Qwen 3.5 fixture: a recurrent and an attention layer.
        case hybrid

        /// A Qwen 3.5 target of attention layers alone.
        case attentionOnly

        /// The tiny Inkling 2 target: each layer a cache list of an attention cache and a
        /// ``SpeculativeConvolutionCache``, which rewinds the steps of an op through its
        /// checkpoints too, under a trim.
        case speculativeConvolution
    }

    /// The window of the sliding layers of the Inkling 2 target: that of Inkling-2-Mini, so the
    /// window does not limit the steps of an op, as it does not on that model.
    private static let inklingSlidingWindow = 1024

    /// The window the `config.json` of the tiny Inkling 2 target states.
    private static let tinyInklingSlidingWindowKey = #""sliding_window_size": 8"#

    /// The unpadded vocabulary of the tiny Inkling 2 target: the last dimension of its logits.
    private static let inklingVocabularySize = 48

    /// The model of `kind`.
    private static func target(_ kind: TargetKind) throws -> any LanguageModel {
        switch kind {
        case .hybrid: return try Qwen35MTPFixture().target
        case .attentionOnly: return try Qwen35AttentionOnlyTarget.make()
        case .speculativeConvolution:
            let json = Inkling2TinyModels.targetJSON.replacingOccurrences(
                of: tinyInklingSlidingWindowKey,
                with: #""sliding_window_size": \#(inklingSlidingWindow)"#)
            try #require(json != Inkling2TinyModels.targetJSON)
            return try Inkling2ModelTests.makeModel(bfloat16: true, json: json)
        }
    }

    /// The last dimension of the logits of the model of `kind`.
    private static func vocabularySize(_ kind: TargetKind) -> Int {
        switch kind {
        case .hybrid, .attentionOnly: Qwen35MTPFixture.vocabularySize
        case .speculativeConvolution: inklingVocabularySize
        }
    }

    @Test(
        "a decode of several steps an op writes the tokens of the logits path",
        arguments: Sampling.allCases)
    func aDecodeOfSeveralStepsAnOpWritesTheTokensOfTheLogitsPath(sampling: Sampling)
        async throws
    {
        let fixture = try Qwen35MTPFixture()
        let model = try Qwen35AttentionOnlyTarget.make()
        let logitsPath = try await Self.decode(
            Self.prompt, parameters: sampling.parameters,
            worker: InProcessRemoteModelWorker(
                model: model, vocabularySize: Qwen35MTPFixture.vocabularySize,
                protocolVersion: RemoteModelProtocol.oldestSupportedVersion, followerCount: 1),
            fixture: fixture)

        let idsPath = try await Self.decode(
            Self.prompt, parameters: sampling.parameters,
            worker: InProcessRemoteModelWorker(
                model: model, vocabularySize: Qwen35MTPFixture.vocabularySize, followerCount: 1),
            fixture: fixture)

        #expect(idsPath == logitsPath)
    }

    @Test(
        "a decode of several steps an op on a hybrid cache writes the tokens of the logits path",
        arguments: Sampling.allCases)
    func aDecodeOfSeveralStepsAnOpOnAHybridCacheWritesTheTokensOfTheLogitsPath(
        sampling: Sampling
    ) async throws {
        let fixture = try Qwen35MTPFixture()
        let logitsPath = try await Self.decode(
            Self.prompt, parameters: sampling.parameters,
            worker: Self.worker(
                fixture, version: RemoteModelProtocol.oldestSupportedVersion,
                followerCount: Self.followerCount),
            fixture: fixture)

        let idsPath = try await Self.decode(
            Self.prompt, parameters: sampling.parameters,
            worker: Self.worker(fixture, followerCount: Self.followerCount), fixture: fixture)

        #expect(idsPath == logitsPath)
    }

    @Test("a decode on a hybrid cache runs several steps an op")
    func aDecodeOnAHybridCacheRunsSeveralStepsAnOp() async throws {
        let fixture = try Qwen35MTPFixture()
        let worker = Self.worker(fixture, followerCount: Self.followerCount)

        _ = try await Self.decode(
            Self.prompt, parameters: Sampling.greedy.parameters, worker: worker, fixture: fixture)

        #expect(Self.decodeStepCounts(worker).contains { $0 > 1 })
    }

    /// The step counts of the op that carries the prompt and of the op that feeds the first
    /// token: one step each, so the first token waits on one decode step only.
    private static let promptAndFirstTokenStepCounts = [1, 1]

    @Test(
        "the op that gives the first token runs one step, so the first token waits on one step",
        arguments: TargetKind.allCases)
    func theOpThatGivesTheFirstTokenRunsOneStep(kind: TargetKind) throws {
        let stream = try Self.stoppedStream(kind)

        #expect(
            Array(
                Self.decodeStepCounts(stream.worker).prefix(
                    Self.promptAndFirstTokenStepCounts.count))
                == Self.promptAndFirstTokenStepCounts)
    }

    @Test("the op after the first token on a hybrid cache runs every step its checkpoints rewind")
    func theOpAfterTheFirstTokenOnAHybridCacheRunsEveryStepItsCheckpointsRewind() throws {
        let stream = try Self.stoppedStream(.hybrid)

        #expect(
            Self.decodeStepCounts(stream.worker).dropFirst(Self.promptAndFirstTokenStepCounts.count)
                .first == MambaCache.mostStepCheckpoints + 1)
    }

    @Test("a decode on a hybrid cache of a worker of the decode version runs one step an op")
    func aDecodeOnAHybridCacheOfAWorkerOfTheDecodeVersionRunsOneStepAnOp() async throws {
        let fixture = try Qwen35MTPFixture()
        let worker = Self.worker(
            fixture, version: RemoteModelProtocol.decodeVersion, followerCount: Self.followerCount)

        _ = try await Self.decode(
            Self.prompt, parameters: Sampling.greedy.parameters, worker: worker, fixture: fixture)

        #expect(Set(Self.decodeStepCounts(worker)) == [1])
    }

    // MARK: - The token ledger

    /// A greedy stream of `kind` on a cluster of two ranks that the consumer stops after
    /// ``takenBeforeStop`` tokens, and finalizes, as the generation loop does.
    ///
    /// - Parameter kind: The model of the stream.
    /// - Returns: The finalized iterator, the tokens it returned, its cache and its worker.
    private static func stoppedStream(_ kind: TargetKind) throws -> (
        iterator: ClusterDecodeTokenIterator, tokens: [Int], cache: RemoteKVCache,
        worker: InProcessRemoteModelWorker
    ) {
        try stoppedStream(model: try Self.target(kind), vocabularySize: Self.vocabularySize(kind))
    }

    /// A greedy stream of `model` on a cluster of two ranks that the consumer stops after
    /// ``takenBeforeStop`` tokens, and finalizes, as the generation loop does.
    ///
    /// - Parameters:
    ///   - target: The model of the stream.
    ///   - vocabularySize: The last dimension of the logits of `target`.
    /// - Returns: The finalized iterator, the tokens it returned, its cache and its worker.
    private static func stoppedStream(
        model target: any LanguageModel, vocabularySize: Int = Qwen35MTPFixture.vocabularySize
    ) throws -> (
        iterator: ClusterDecodeTokenIterator, tokens: [Int], cache: RemoteKVCache,
        worker: InProcessRemoteModelWorker
    ) {
        let worker = InProcessRemoteModelWorker(
            model: target, vocabularySize: vocabularySize,
            followerCount: Self.followerCount)
        let model = try ClusterLanguageModel.connect(over: worker)
        let cache = try model.newCache(parameters: nil)
        var iterator = try #require(
            try ClusterDecodeTokenIterator.make(
                input: LMInput(tokens: MLXArray(Self.prompt.map(Int32.init))), model: model,
                cacheStorage: { KVCacheStorage(cache, plan: .disabled) },
                parameters: Sampling.greedy.parameters, components: .init()))
        var tokens: [Int] = []
        while tokens.count < Self.takenBeforeStop, let token = iterator.next() {
            tokens.append(token)
        }
        iterator.finalizeGeneration()
        return (iterator, tokens, try #require(cache.first as? RemoteKVCache), worker)
    }

    @Test(
        "after an early stop the cache holds the prompt and each taken token a forward fed",
        arguments: TargetKind.allCases)
    func afterAnEarlyStopTheCacheHoldsEachFedToken(kind: TargetKind) throws {
        let stream = try Self.stoppedStream(kind)

        let unfed = stream.iterator.hasCachedLastToken ? 0 : 1
        #expect(stream.cache.offset == Self.prompt.count + stream.tokens.count - unfed)
    }

    @Test(
        "after an early stop every rank holds the offset of rank 0", arguments: TargetKind.allCases)
    func afterAnEarlyStopEveryRankHoldsTheOffsetOfRankZero(kind: TargetKind) throws {
        let stream = try Self.stoppedStream(kind)

        #expect(
            stream.worker.followerStatuses(of: stream.cache.id).map(\.offset)
                == [stream.cache.offset])
    }

    @Test("after an early stop no rank failed an op", arguments: TargetKind.allCases)
    func afterAnEarlyStopNoRankFailedAnOp(kind: TargetKind) throws {
        let stream = try Self.stoppedStream(kind)

        #expect(stream.worker.followerFailures.isEmpty)
    }

    @Test(
        "before an early stop the stream ran ops of several steps", arguments: TargetKind.allCases)
    func beforeAnEarlyStopTheStreamRanOpsOfSeveralSteps(kind: TargetKind) throws {
        let stream = try Self.stoppedStream(kind)

        #expect(Self.decodeStepCounts(stream.worker).contains { $0 > 1 })
    }

    @Test(
        "after an early stop the recurrent states of every rank are those of the fed tokens alone",
        arguments: [TargetKind.hybrid, .speculativeConvolution])
    func afterAnEarlyStopTheRecurrentStatesOfEveryRankAreThoseOfTheFedTokensAlone(
        kind: TargetKind
    ) throws {
        let model = try Self.target(kind)
        let stream = try Self.stoppedStream(model: model, vocabularySize: Self.vocabularySize(kind))
        let unfed = stream.iterator.hasCachedLastToken ? 0 : 1
        let fed = stream.tokens.dropLast(unfed).map { [Int32($0)] }

        let expected = try Self.recurrentStates(
            fed: Self.promptForwards(of: stream.worker) + fed, model: model,
            vocabularySize: Self.vocabularySize(kind))

        #expect(
            stream.worker.rankLayerCaches(of: stream.cache.id).map { Self.recurrentStates($0) }
                == Array(repeating: expected, count: Self.followerCount + 1))
    }

    @Test("a follow-up decode on the kept cache writes the tokens of the logits path")
    func aFollowUpDecodeOnTheKeptCacheWritesTheTokensOfTheLogitsPath() async throws {
        let fixture = try Qwen35MTPFixture()
        let context = try fixture.makeClusteredModelContext(
            worker: Self.worker(fixture, followerCount: 1))
        let cache = try context.model.newCache(parameters: nil)
        let first = try await Self.decode(
            Self.prompt, parameters: Sampling.greedy.parameters, context: context, cache: cache)
        let fed = try #require(cache.first).offset - Self.prompt.count
        let followUp = [12, 7, 30]

        let second = try await Self.decode(
            followUp, parameters: Sampling.greedy.parameters, context: context, cache: cache)

        let logitsPath = try await Self.decode(
            Self.prompt + first.prefix(fed) + followUp, parameters: Sampling.greedy.parameters,
            worker: Self.worker(fixture, version: RemoteModelProtocol.oldestSupportedVersion),
            fixture: fixture)
        #expect(second == logitsPath)
    }

    /// The tokens of each forward that fed the prompt on `worker`: the forwards before its
    /// first decode, then the tokens of that decode.
    private static func promptForwards(of worker: InProcessRemoteModelWorker) -> [[Int32]] {
        let ops = worker.requests.map(\.op)
        let firstDecode =
            ops.firstIndex { if case .decode = $0 { true } else { false } } ?? ops.endIndex
        let forwards = ops[..<firstDecode].compactMap {
            if case .forward(let tokens, _, _) = $0 { tokens } else { nil }
        }
        let decoded = ops[firstDecode...].first.flatMap {
            if case .decode(let step) = $0 { step.tokens } else { nil }
        }
        return forwards + (decoded.map { [$0] } ?? [])
    }

    /// The values of every slot of each recurrent or convolution cache of `caches`, a cache in a
    /// ``CacheList`` too, in layer order.
    private static func recurrentStates(_ caches: [any KVCache]) -> [[Float]] {
        KVCacheTree.leaves(in: caches).compactMap { $0.cache as? ArraysCache }.flatMap(\.state)
            .map { $0.asType(.float32).asArray(Float.self) }
    }

    /// The recurrent states of a new executor over `model` after it ran a forward of each of
    /// `fed` in turn, as a worker runs the forwards and the decode steps of a stream.
    private static func recurrentStates(
        fed: [[Int32]], model: any LanguageModel, vocabularySize: Int
    ) throws -> [[Float]] {
        let executor = RemoteModelExecutor(
            model: model, configuration: .init(vocabularySize: vocabularySize))
        let ops =
            [RemoteModelOp.begin, .newCache(cache)]
            + fed.map { RemoteModelOp.forward(tokens: $0, cache: cache, logits: .none) }
        for (index, op) in ops.enumerated() {
            _ = try executor.handle(
                RemoteModelRequest(requestID: request, sequence: UInt64(index + 1), op: op))
        }
        return recurrentStates(try #require(executor.layerCaches(of: cache)))
    }

    // MARK: - MTP

    @Test(
        "an MTP generation that verifies on rank 0 writes the tokens of the logits path",
        arguments: Sampling.allCases)
    func anMTPGenerationThatVerifiesOnRankZeroWritesTheTokensOfTheLogitsPath(
        sampling: Sampling
    ) async throws {
        let fixture = try Qwen35MTPFixture()
        let logitsPath = try await Self.speculate(
            parameters: sampling.parameters,
            worker: Self.worker(
                fixture, version: RemoteModelProtocol.oldestSupportedVersion, drafting: true),
            fixture: fixture)

        let idsPath = try await Self.speculate(
            parameters: sampling.parameters, worker: Self.worker(fixture, drafting: true),
            fixture: fixture)

        #expect(idsPath.tokens == logitsPath.tokens)
    }

    @Test(
        "an MTP generation that verifies on rank 0 accepts the drafts of the logits path",
        arguments: Sampling.allCases)
    func anMTPGenerationThatVerifiesOnRankZeroAcceptsTheDraftsOfTheLogitsPath(
        sampling: Sampling
    ) async throws {
        let fixture = try Qwen35MTPFixture()
        let logitsPath = try await Self.speculate(
            parameters: sampling.parameters,
            worker: Self.worker(
                fixture, version: RemoteModelProtocol.oldestSupportedVersion, drafting: true),
            fixture: fixture)

        let idsPath = try await Self.speculate(
            parameters: sampling.parameters, worker: Self.worker(fixture, drafting: true),
            fixture: fixture)

        #expect(idsPath.info.acceptedDraftTokens == logitsPath.info.acceptedDraftTokens)
    }

    // MARK: - The executor and the announce

    /// The sampling of a seeded stream at draw `drawIndex`.
    private static func seededSampling(drawIndex: UInt64) -> RemoteSampling {
        RemoteSampling(
            parameters: Sampling.seeded.parameters, suppressedTokens: [], drawIndex: drawIndex)
    }

    /// The tokens of the decodes of `stepCounts` steps in turn, each fed the last token the one
    /// before sampled, on a new executor over `model` (the target of the tiny Qwen 3.5 fixture
    /// when nil) with `exchange` after the prompt.
    private static func decodedTokens(
        stepCounts: [Int], model: (any LanguageModel)? = nil,
        exchange: RemoteDraftExchange = .alone
    ) throws -> [Int32] {
        let executor = RemoteModelExecutor(
            model: try model ?? Qwen35MTPFixture().target,
            configuration: .init(vocabularySize: Qwen35MTPFixture.vocabularySize),
            draftExchange: exchange)
        var sequence: UInt64 = 0
        func run(_ op: RemoteModelOp) throws -> RemoteModelReply {
            sequence += 1
            return try executor.handle(
                RemoteModelRequest(requestID: request, sequence: sequence, op: op))
        }
        _ = try run(.begin)
        _ = try run(.newCache(cache))
        var feed = prompt.map(Int32.init)
        var sampled: [Int32] = []
        for stepCount in stepCounts {
            let reply = try run(
                .decode(
                    RemoteDecodeStep(
                        cache: cache, tokens: feed, stepCount: stepCount,
                        sampling: seededSampling(drawIndex: UInt64(sampled.count)))))
            guard case .decoded(_, let tokens) = reply else {
                Issue.record("A decode answered \(reply)")
                return sampled
            }
            sampled += tokens
            feed = [try #require(tokens.last)]
        }
        return sampled
    }

    @Test("a decode of two steps samples what two decodes of one step sample")
    func aDecodeOfTwoStepsSamplesWhatTwoDecodesOfOneStepSample() throws {
        let oneOp = try Self.decodedTokens(stepCounts: [Self.executorStepCount])

        let twoOps = try Self.decodedTokens(
            stepCounts: Array(repeating: 1, count: Self.executorStepCount))

        #expect(oneOp == twoOps)
    }

    @Test("a decode of several steps samples what decodes of one step sample on qwen4_exp")
    func aDecodeOfSeveralStepsSamplesWhatDecodesOfOneStepSampleOnQwen4Exp() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()

        let oneOp = try Self.decodedTokens(stepCounts: [Self.pipelinedStepCount], model: model)

        let ops = try Self.decodedTokens(
            stepCounts: Array(repeating: 1, count: Self.pipelinedStepCount), model: model)
        #expect(oneOp == ops)
    }

    @Test("a decode over an exchange that reads its words on the host samples the same tokens")
    func aDecodeOverAnExchangeThatReadsItsWordsOnTheHostSamplesTheSameTokens() throws {
        let arrays = try Self.decodedTokens(stepCounts: [Self.pipelinedStepCount])

        let host = try Self.decodedTokens(
            stepCounts: [Self.pipelinedStepCount],
            exchange: RemoteDraftExchange { words, wordCount in
                words ?? RemoteDraftExchange.zeroWordValues(wordCount)
            })

        #expect(host == arrays)
    }

    @Test("a decode step hands the sampled token to every rank as words of one token")
    func aDecodeStepHandsTheSampledTokenToEveryRankAsWordsOfOneToken() throws {
        let token: Int32 = 42
        let words = try RemoteDraftExchange.alone.sampledTokenWords(MLXArray([token]))

        #expect(words.asArray(Int32.self) == [1, token])
        #expect(RemoteDraftExchange.sampledToken(in: words).asArray(Int32.self) == [token])
        #expect(throws: Never.self) { try RemoteDraftExchange.checkSampledToken(words: words) }
    }

    @Test("words of no token fail the decode step that reads them")
    func wordsOfNoTokenFailTheDecodeStepThatReadsThem() throws {
        let words = try RemoteDraftExchange.alone.sampledTokenWords(nil)

        #expect(throws: RemoteModelExecutorError.self) {
            try RemoteDraftExchange.checkSampledToken(words: words)
        }
    }

    @Test("a decode announce reads back as the decode")
    func aDecodeAnnounceReadsBackAsTheDecode() throws {
        let request = RemoteModelRequest(
            requestID: Self.request, sequence: 1,
            op: .decode(
                RemoteDecodeStep(
                    cache: Self.cache, tokens: [4, 6], stepCount: Self.executorStepCount,
                    sampling: RemoteSampling(
                        temperature: Self.temperature, topP: Self.topP, topK: Self.topK,
                        minP: 0, seed: Self.seed, suppressedTokens: [1, 2], drawIndex: 3))))

        #expect(try RemoteOpAnnouncement.decode(RemoteOpAnnouncement.encode(request)) == request)
    }

    @Test("a round announce with a sampler reads back as the round")
    func aRoundAnnounceWithASamplerReadsBackAsTheRound() throws {
        let request = RemoteModelRequest(
            requestID: Self.request, sequence: 1,
            op: .speculate(
                RemoteDraftRound(
                    cache: Self.cache, token: 4, rejectedCount: 1, draftLimit: 3,
                    minimumDraftProbability: 0, sampling: Self.seededSampling(drawIndex: 2))))

        #expect(try RemoteOpAnnouncement.decode(RemoteOpAnnouncement.encode(request)) == request)
    }
}

/// A logit processor of the app that changes nothing, which keeps a stream on the logits path.
private struct PassThroughProcessor: LogitProcessor {

    mutating func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray { logits }

    mutating func didSample(token: MLXArray) {}
}
