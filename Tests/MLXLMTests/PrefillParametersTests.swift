// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXLMTestSupport
import MLXNN
import Testing

/// Unit tests for ``PrefillParameters``: the chunk-length arithmetic, the
/// chunk schedule the default `LLMModel.prepare` derives from it, and the
/// progress-callback sequence observed through a real `TokenIterator`.
struct PrefillParametersTests {

    // MARK: - chunkLength arithmetic

    @Test("balanced chunk length: minimal equal chunks under the ceiling")
    func balancedArithmetic() {
        let prefill = PrefillParameters(stepSize: nil, chunking: .balanced)
        for (count, step) in [(31884, 1024), (5000, 512), (1025, 1024), (7, 3), (100, 100)] {
            let chunk = prefill.chunkLength(forChunking: count, defaultStepSize: step)!
            #expect(chunk <= step)
            // the chunk count the ceiling dictates is not exceeded
            let minimalCount = (count + step - 1) / step
            #expect((count + chunk - 1) / chunk == minimalCount)
            // near-equal: the smallest chunk is within chunkCount-1 of the largest
            let lastChunk = count - (minimalCount - 1) * chunk
            #expect(lastChunk > chunk - minimalCount)
            #expect(lastChunk <= chunk)
        }
    }

    @Test("balanced degenerates safely: fits-in-one, empty, non-positive step")
    func balancedDegenerates() {
        let prefill = PrefillParameters(chunking: .balanced)
        // count at or under the step: one chunk of exactly count
        #expect(prefill.chunkLength(forChunking: 24, defaultStepSize: 128) == 24)
        #expect(prefill.chunkLength(forChunking: 512, defaultStepSize: 512) == 512)
        // empty and non-positive floor to 1
        #expect(prefill.chunkLength(forChunking: 0, defaultStepSize: 512) == 1)
        #expect(
            PrefillParameters(stepSize: 0).chunkLength(forChunking: 10, defaultStepSize: 512) == 1)
    }

    @Test("stepSize overrides the default; maximumStepSize caps both")
    func stepResolution() {
        // explicit stepSize wins over the model default
        #expect(
            PrefillParameters(stepSize: 8, chunking: .remainder)
                .chunkLength(forChunking: 100, defaultStepSize: 512) == 8)
        // the cap clamps an explicit stepSize
        #expect(
            PrefillParameters(stepSize: 512, chunking: .remainder)
                .chunkLength(forChunking: 100, defaultStepSize: 128, maximumStepSize: 64) == 64)
        // and clamps the default too
        #expect(
            PrefillParameters(chunking: .remainder)
                .chunkLength(forChunking: 100, defaultStepSize: 128, maximumStepSize: 64) == 64)
    }

    @Test("unchunked resolves to nil at any length")
    func unchunkedIsNil() {
        let prefill = PrefillParameters(chunking: .unchunked)
        #expect(prefill.chunkLength(forChunking: 5) == nil)
        #expect(prefill.chunkLength(forChunking: 31884) == nil)
    }

    // MARK: - forEachChunk schedule

    /// Collects the chunk ranges `forEachChunk` drives: the schedule the
    /// shipping code produces, plus the positions left for the caller's final
    /// forward.
    private static func schedule(
        total: Int, reserving: Int = 1, prefill: PrefillParameters
    ) throws -> (chunks: [Range<Int>], tail: Int) {
        var chunks: [Range<Int>] = []
        let processed = try prefill.forEachChunk(total: total, reserving: reserving) {
            chunks.append($0)
        }
        return (chunks, total - processed)
    }

    /// Pins the exact schedule of the banked measurement (31,885 tokens at a
    /// 1024 ceiling on Qwen3.6-35B-A3B): balanced runs 32 near-equal chunks
    /// and hands the iterator one token, where the legacy stride ran 31 full
    /// chunks and left a degenerate 141-token remainder. `reserving` values
    /// mirror `LLMModel.prepare`'s calls.
    @Test("schedule pin: 31,885 tokens @ 1024")
    func schedulePin() throws {
        let balanced = try Self.schedule(
            total: 31885, prefill: .init(stepSize: 1024, chunking: .balanced))
        #expect(balanced.chunks.map(\.count) == Array(repeating: 997, count: 31) + [977])
        #expect(balanced.chunks.first?.lowerBound == 0)
        #expect(balanced.chunks.last?.upperBound == 31884)
        #expect(balanced.tail == 1)

        let legacy = try Self.schedule(
            total: 31885, reserving: 1024, prefill: .init(stepSize: 1024, chunking: .remainder))
        #expect(legacy.chunks.map(\.count) == Array(repeating: 1024, count: 31))
        #expect(legacy.tail == 141)
    }

    @Test("schedule: fits-in-one-chunk totals become a single chunk; unchunked, none")
    func scheduleShortPrompt() throws {
        let balanced = try Self.schedule(
            total: 300, prefill: .init(stepSize: 512, chunking: .balanced))
        #expect(balanced.chunks.map(\.count) == [299])
        #expect(balanced.tail == 1)

        let unchunked = try Self.schedule(
            total: 300, prefill: .init(stepSize: 512, chunking: .unchunked))
        #expect(unchunked.chunks.isEmpty)
        #expect(unchunked.tail == 300)
    }

    // MARK: - progress through a real TokenIterator

    private final class ProgressLog: @unchecked Sendable {
        var events: [[Int]] = []
    }

    private static func makeModel() -> LlamaModel {
        let config = LlamaConfiguration(
            hiddenSize: 32, hiddenLayers: 2, intermediateSize: 64, attentionHeads: 4,
            rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 2)
        return LlamaModel(config)
    }

    private static func prefillEvents(
        promptTokens: Int, prefill: PrefillParameters
    ) throws -> (events: [[Int]], cacheOffsets: [Int]) {
        let model = makeModel()
        let log = ProgressLog()
        var parameters = GenerateParameters(temperature: 0)
        parameters.prefill = prefill
        parameters.prefill.progress = { processed, total in
            log.events.append([processed, total])
        }
        let prompt = MLXArray((0 ..< promptTokens).map { Int32($0 % 100) })
        let cache = try model.newCache(parameters: parameters)
        _ = try TokenIterator(
            input: LMInput(tokens: prompt), model: model, cache: cache, parameters: parameters)
        return (log.events, cache.map { $0.offset })
    }

    @Test("balanced progress: equal chunk boundaries, then the terminal call")
    func progressBalanced() throws {
        let result = try Self.prefillEvents(
            promptTokens: 25, prefill: .init(stepSize: 8, chunking: .balanced))
        #expect(result.events == [[8, 25], [16, 25], [24, 25], [25, 25]])
        #expect(result.cacheOffsets.allSatisfy { $0 == 25 })

        // a non-divisible count balances below the ceiling: ceil(24/4) = 6 per chunk
        let uneven = try Self.prefillEvents(
            promptTokens: 25, prefill: .init(stepSize: 7, chunking: .balanced))
        #expect(uneven.events == [[6, 25], [12, 25], [18, 25], [24, 25], [25, 25]])
    }

    @Test("remainder progress: stride boundaries, remainder finishes at the terminal")
    func progressRemainder() throws {
        let result = try Self.prefillEvents(
            promptTokens: 26, prefill: .init(stepSize: 8, chunking: .remainder))
        #expect(result.events == [[8, 26], [16, 26], [24, 26], [26, 26]])
        #expect(result.cacheOffsets.allSatisfy { $0 == 26 })
    }

    @Test("unchunked and fits-in-one-chunk prompts report only the terminal call")
    func progressSingleForward() throws {
        let unchunked = try Self.prefillEvents(
            promptTokens: 25, prefill: .init(stepSize: 8, chunking: .unchunked))
        #expect(unchunked.events == [[25, 25]])
        #expect(unchunked.cacheOffsets.allSatisfy { $0 == 25 })

        let short = try Self.prefillEvents(
            promptTokens: 5, prefill: .init(stepSize: 512, chunking: .balanced))
        #expect(short.events == [[5, 5]])
        #expect(short.cacheOffsets.allSatisfy { $0 == 5 })
    }

    // MARK: - the shape of a prompt

    /// The first tokens of a greedy decode of `prompt`, and the positions its caches then hold.
    private static func decode(
        _ prompt: MLXArray, of model: LlamaModel
    ) throws -> (tokens: [Int], cacheOffsets: [Int]) {
        var parameters = GenerateParameters(maxTokens: 4, temperature: 0)
        parameters.prefill = .init(stepSize: 8)
        let cache = try model.newCache(parameters: parameters)
        let iterator = try TokenIterator(
            input: LMInput(tokens: prompt), model: model, cache: cache, parameters: parameters)
        return (Array(iterator), cache.map(\.offset))
    }

    @Test("a prompt with a batch axis of one decodes as the prompt without it", arguments: [5, 25])
    func promptWithABatchAxis(count: Int) throws {
        let model = Self.makeModel()
        let prompt = Self.prompt(count).text.tokens
        let plain = try Self.decode(prompt, of: model)
        let batched = try Self.decode(prompt[.newAxis], of: model)
        #expect(plain.tokens.count == 4)
        #expect(batched.tokens == plain.tokens)
        #expect(batched.cacheOffsets == plain.cacheOffsets)
    }

    @Test("a prompt of two rows is refused, and the error names its shape")
    func promptOfTwoRows() throws {
        let rows = Self.prompt(24).text.tokens.reshaped([2, 12])
        let error = try #require(throws: GenerateError.self) {
            try Self.decode(rows, of: Self.makeModel())
        }
        #expect(error.localizedDescription.contains("[2, 12]"))
    }

    // MARK: - prefix through a real TokenIterator

    private static func prompt(_ count: Int) -> LMInput {
        LMInput(tokens: MLXArray((0 ..< count).map { Int32($0 % 100) }))
    }

    /// Builds a model and a cache over parameters that log prefill reports in
    /// delivery order: a prefix as `[positions]`, a chunk as `[processed, total]`.
    private static func recordingPrefill(
        _ log: ProgressLog
    ) throws -> (model: LlamaModel, parameters: GenerateParameters, cache: [KVCache]) {
        var parameters = GenerateParameters(temperature: 0)
        parameters.prefill = PrefillParameters(
            stepSize: 8,
            progress: { processed, total in log.events.append([processed, total]) },
            prefix: { positions in log.events.append([positions]) })
        let model = makeModel()
        return (model, parameters, try model.newCache(parameters: parameters))
    }

    @Test("prefix precedes progress, and reports what a reused cache holds")
    func prefixReportsTheReusedCache() throws {
        let log = ProgressLog()
        let (model, parameters, cache) = try Self.recordingPrefill(log)

        _ = try TokenIterator(
            input: Self.prompt(20), model: model, cache: cache, parameters: parameters)
        #expect(log.events.first == [0])
        #expect(log.events.dropFirst().allSatisfy { $0.count == 2 })
        #expect(log.events.last == [20, 20])

        log.events.removeAll()
        _ = try TokenIterator(
            input: Self.prompt(6), model: model, cache: cache, parameters: parameters)
        #expect(log.events.first == [20])
        #expect(log.events.dropFirst().allSatisfy { $0.count == 2 })
        #expect(log.events.last == [6, 6])
    }

    @Test("a checkpoint pauses prefill, which still reports as one")
    func checkpointKeepsOnePrefillReport() throws {
        let log = ProgressLog()
        let (model, parameters, cache) = try Self.recordingPrefill(log)
        let storage = KVCacheStorage(cache, plan: try parameters.kvCachePlan())

        let iterator = try TokenIterator(
            input: Self.prompt(20), model: model, cacheStorage: storage,
            parameters: parameters, checkpointAt: 14)

        #expect(log.events == [[0], [7, 20], [13, 20], [14, 20], [20, 20]])
        #expect(iterator.prefillCheckpoint?.cache.processedTokenCount == 14)
        #expect(storage.processedTokenCount == 20)
    }

    @Test(
        "reference prefill schedules ignore checkpoint splitting",
        arguments: [
            PrefillParameters.Chunking.unchunked, .remainder,
        ])
    func checkpointPreservesReferencePrefill(_ chunking: PrefillParameters.Chunking) throws {
        let log = ProgressLog()
        var (model, parameters, cache) = try Self.recordingPrefill(log)
        parameters.prefill.chunking = chunking
        let storage = KVCacheStorage(cache, plan: try parameters.kvCachePlan())
        let iterator = try TokenIterator(
            input: Self.prompt(20), model: model, cacheStorage: storage,
            parameters: parameters, checkpointAt: 14)
        #expect(iterator.prefillCheckpoint == nil)
        #expect(
            log.events
                == (chunking == .unchunked
                    ? [[0], [20, 20]] : [[0], [8, 20], [16, 20], [20, 20]]))
        #expect(storage.processedTokenCount == 20)
    }

    @Test("speculative prefill reports the main cache's prefix once")
    func prefixOfSpeculativePrefill() throws {
        let log = ProgressLog()
        let (mainModel, parameters, mainCache) = try Self.recordingPrefill(log)
        let draftModel = Self.makeModel()
        let draftCache = try draftModel.newCache(parameters: parameters)

        _ = try TokenIterator(
            input: Self.prompt(20), model: mainModel, cache: mainCache, parameters: parameters)
        _ = try TokenIterator(
            input: Self.prompt(20), model: draftModel, cache: draftCache, parameters: parameters)

        log.events.removeAll()
        _ = try SpeculativeTokenIterator(
            input: Self.prompt(6), mainModel: mainModel, draftModel: draftModel,
            mainCache: mainCache, draftCache: draftCache, parameters: parameters,
            numDraftTokens: 2)
        #expect(log.events.filter { $0.count == 1 } == [[20]])
    }

    // MARK: - The prefill step of a model

    @Test("a model without a prefill step of its own takes the generic step")
    func aModelWithoutItsOwnStepTakesTheGenericStep() {
        #expect(Self.makeModel().defaultPrefillStepSize == PrefillParameters.defaultStepSize)
    }

    @Test("a model without a cap of its own caps no prefill step")
    func aModelWithoutItsOwnCapCapsNoStep() {
        #expect(Self.makeModel().maximumPrefillStepSize == nil)
    }

    @Test("the default prepare caps the step of the caller at the cap of the model")
    func theDefaultPrepareCapsTheStepOfTheCaller() throws {
        let model = CappedPrefillLlama(Self.makeModel())
        let promptTokens = 3 * CappedPrefillLlama.maximumStep + 1
        let log = PrefillProgressLog()
        _ = try model.prepare(
            LMInput(tokens: MLXArray((0 ..< promptTokens).map { Int32($0) })),
            cache: try model.newCache(parameters: nil), state: nil,
            prefill: log.recordingPrefill(stepSize: PrefillParameters.defaultStepSize))
        let capped = stride(
            from: CappedPrefillLlama.maximumStep, through: promptTokens - 1,
            by: CappedPrefillLlama.maximumStep)
        #expect(log.processed == Array(capped))
    }
}

/// A Llama model with a cap on its prefill step, which keeps the default
/// `LLMModel.prepare`.
private final class CappedPrefillLlama: Module, LLMModel {
    /// The cap on every prefill step of the model.
    static let maximumStep = 4

    /// The model that runs every forward pass.
    let wrapped: LlamaModel
    var loraLayers: [Module] { wrapped.loraLayers }
    var vocabularySize: Int { wrapped.vocabularySize }
    var maximumPrefillStepSize: Int? { Self.maximumStep }

    /// - Parameter wrapped: the model that runs every forward pass.
    init(_ wrapped: LlamaModel) { self.wrapped = wrapped }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try wrapped.newCache(parameters: parameters)
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        wrapped(input, cache: cache, state: state)
    }
}
