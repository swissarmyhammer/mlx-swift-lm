// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// The caches of `Qwen4ExpModel.newCache(parameters:)` under the parameters of a generation —
/// a window (`maxKVSize`) and KV quantization — and a left-padded batch through the model, on
/// the tiny checkpoint of ``Qwen4ExpTinyFixture``.
final class Qwen4ExpCacheParametersTests: XCTestCase {
    /// The largest difference between the logits of a padded row and of the same row alone.
    /// Both compute in float32 over the same weights; the difference is the order of the sums.
    private static let rowTolerance: Float = 1e-4

    /// The window of the windowed tests: shorter than the prompt, so the window wraps.
    private static let window = 16

    /// The tokens of the long row of the padded batch: past the indexer budget of the tiny
    /// checkpoint, so its full-attention layers take the sparse mask.
    private static let longRow = 0 ..< 13

    /// The tokens of the short row of the padded batch: inside the budget.
    private static let shortRow = 7 ..< 13

    /// The id that pads the short row. Any id: the padding is masked.
    private static let paddingID: Int32 = 0

    /// The decode steps after the padded prefill.
    private static let decodeSteps = 3

    /// The KV quantizations whose dynamic conversion must leave the indexer cache alone.
    private static let quantizations: [GenerateParameters] = [
        GenerateParameters(kvBits: 4, quantizedKVStart: 0),
        GenerateParameters(kvBits: 8, quantizedKVStart: 0),
        GenerateParameters(quantizedKVStart: 0, kvScheme: "turbo4"),
    ]

    // MARK: - Fixtures

    /// The child at `child` of each full-attention cache of `caches`.
    private static func children(_ caches: [KVCache], _ child: Int) -> [KVCache] {
        caches.compactMap { ($0 as? CacheList)?[child] }
    }

    /// The logits of `ids` fed into `caches` in one call.
    ///
    /// - Parameters:
    ///   - model: The model.
    ///   - ids: The token ids, `[B, S]`.
    ///   - caches: The cache of each layer.
    ///   - prepared: Whether the call runs inside `withPreparedCache`, as a generation runs
    ///     it, which finalizes every cache after the call.
    /// - Returns: The logits, `[B, S, vocab]`.
    private static func logits(
        _ model: Qwen4ExpModel, _ ids: MLXArray, caches: [KVCache], prepared: Bool = false
    ) -> MLXArray {
        let text = LMInput.Text(tokens: ids)
        guard prepared else { return model(text, cache: caches, state: nil).logits }
        return withPreparedCache(caches, lengths: text.sequenceLengths) {
            model(text, cache: caches, state: nil).logits
        }
    }

    /// The prompt of the reference, `[1, 20]`.
    private static func prompt() throws -> MLXArray {
        try Qwen4ExpTinyFixture.golden("ids").asType(.int32)
    }

    /// The prompt fed into new caches of `parameters`, and the caches after it.
    private static func prefilled(_ model: Qwen4ExpModel, parameters: GenerateParameters?)
        throws -> [KVCache]
    {
        let caches = try model.newCache(parameters: parameters)
        eval(logits(model, try prompt(), caches: caches))
        return caches
    }

    /// New caches for a batch whose rows carry `leftPadding`, set on each linear cache as a
    /// batch generator sets it.
    ///
    /// - Parameters:
    ///   - model: The model.
    ///   - leftPadding: The left padding of each row.
    /// - Returns: The cache of each layer.
    private static func newPaddedCaches(_ model: Qwen4ExpModel, leftPadding: [Int]) throws
        -> [KVCache]
    {
        let caches = try model.newCache(parameters: nil)
        for case let cache as ArraysCache in caches {
            cache.leftPadding = MLXArray(leftPadding.map(Int32.init))
        }
        return caches
    }

    /// The logits of each row of a left-padded batch, and of the same rows each alone.
    private struct PaddedRun {
        /// The prefill logits of the batch at the real tokens of each row, one array per row.
        let paddedPrefill: [MLXArray]
        /// The prefill logits of each row alone.
        let alonePrefill: [MLXArray]
        /// The decode logits of the batch, one array per row, `[1, steps, vocab]`.
        let paddedDecode: [MLXArray]
        /// The decode logits of each row alone.
        let aloneDecode: [MLXArray]
    }

    /// Runs the long and the short row as one left-padded batch, then each alone, and decodes
    /// the same tokens after each.
    ///
    /// - Parameter prepared: Whether each call runs inside `withPreparedCache`, which
    ///   finalizes the caches, and so clears the left padding of each `ArraysCache`, after
    ///   each call.
    private static func paddedRun(prepared: Bool = false) async throws -> PaddedRun {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = try prompt()
        let rows = [ids[0..., longRow], ids[0..., shortRow]]
        let width = longRow.count
        let paddings = rows.map { width - $0.dim(1) }
        let batch = concatenated(
            zip(rows, paddings).map { row, padding in
                concatenated(
                    [MLXArray.full([1, padding], values: MLXArray(paddingID)), row], axis: 1)
            }, axis: 0)
        let decode = try Qwen4ExpTinyFixture.golden("decodeTokens").asType(.int32)[
            0..., ..<decodeSteps]

        let batchCaches = try newPaddedCaches(model, leftPadding: paddings)
        let batchPrefill = logits(model, batch, caches: batchCaches, prepared: prepared)
        let batchDecode = concatenated(
            (0 ..< decodeSteps).map { step in
                let token = decode[0..., step ..< step + 1]
                return logits(
                    model, concatenated([token, token], axis: 0), caches: batchCaches,
                    prepared: prepared)
            }, axis: 1)

        let alone = try rows.map { row in
            let caches = try model.newCache(parameters: nil)
            let prefill = logits(model, row, caches: caches, prepared: prepared)
            let decoded = concatenated(
                (0 ..< decodeSteps).map {
                    logits(model, decode[0..., $0 ..< $0 + 1], caches: caches, prepared: prepared)
                }, axis: 1)
            return (prefill: prefill, decode: decoded)
        }
        return PaddedRun(
            paddedPrefill: zip(rows.indices, paddings).map { index, padding in
                batchPrefill[index ..< index + 1, padding...]
            },
            alonePrefill: alone.map(\.prefill),
            paddedDecode: rows.indices.map { batchDecode[$0 ..< $0 + 1] },
            aloneDecode: alone.map(\.decode))
    }

    /// The largest difference between the padded and the lone logits of every row.
    private static func worstDifference(_ padded: [MLXArray], _ alone: [MLXArray]) -> Float {
        zip(padded, alone).map { qwen4ExpMaxDifference($0, $1) }.max() ?? .infinity
    }

    // MARK: - maxKVSize

    /// maxKVSize gives each full-attention layer a rotating attention cache of the window.
    func testMaxKVSizeGivesARotatingAttentionCache() throws {
        let model = Qwen4ExpModel(try Qwen4ExpTinyFixture.configuration())

        let caches = try model.newCache(parameters: GenerateParameters(maxKVSize: Self.window))

        let windows = Self.children(caches, Qwen4ExpAttentionCacheChild.attention).map {
            ($0 as? RotatingKVCache)?.maxSize
        }
        XCTAssertEqual(windows, [Self.window, Self.window])
    }

    /// Beside a window the indexer cache keeps no keys.
    func testWindowedIndexerCacheKeepsNoKeys() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()

        let caches = try Self.prefilled(
            model, parameters: GenerateParameters(maxKVSize: Self.window))

        let indexers = Self.children(caches, Qwen4ExpAttentionCacheChild.indexer)
        XCTAssertEqual(indexers.map(\.state.count), [0, 0])
    }

    /// A windowed decode past the window keeps the indexer cache in step with the attention.
    func testWindowedDecodeKeepsTheIndexerInStep() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let caches = try Self.prefilled(
            model, parameters: GenerateParameters(maxKVSize: Self.window))
        let token = try Self.prompt()[0..., ..<1]

        eval(Self.logits(model, token, caches: caches))

        let offsets = caches.compactMap { $0 as? CacheList }.map { list in
            list.children.map(\.offset)
        }
        let expected = try Self.prompt().dim(1) + 1
        XCTAssertEqual(offsets, [[expected, expected], [expected, expected]])
    }

    /// A windowed cache restored from its saved values counts the tokens it counted.
    func testWindowedIndexerCacheRestoresItsCount() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let caches = try Self.prefilled(
            model, parameters: GenerateParameters(maxKVSize: Self.window))
        let saved = try XCTUnwrap(
            Self.children(caches, Qwen4ExpAttentionCacheChild.indexer).first)

        let restored = try Qwen4ExpIndexerKeyCache.restore(
            state: saved.state, metaState: saved.metaState)

        XCTAssertEqual(restored.metaState, saved.metaState)
    }

    // MARK: - KV quantization

    /// KV quantization leaves the indexer cache out of cache policy: after the plan converts
    /// the attention caches, no layer of the status is one it skipped.
    func testQuantizedCacheStatusSkipsNoLayer() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        for parameters in Self.quantizations {
            var caches = try Self.prefilled(model, parameters: parameters)
            let plan = try parameters.kvCachePlan()

            try plan.applyAndValidate(to: &caches)

            let status = KVCacheStatus(cache: caches, configuration: plan.configuration)
            XCTAssertEqual(
                status.skippedLayerCount, 0, "\(String(describing: parameters.kvScheme))")
        }
    }

    // MARK: - Left padding

    /// A left-padded prefill gives each row the logits of the row alone.
    func testLeftPaddedPrefillMatchesTheRowsAlone() async throws {
        let run = try await Self.paddedRun()

        XCTAssertLessThanOrEqual(
            Self.worstDifference(run.paddedPrefill, run.alonePrefill), Self.rowTolerance)
    }

    /// A decode after a left-padded prefill gives each row the logits of the row alone.
    func testLeftPaddedDecodeMatchesTheRowsAlone() async throws {
        let run = try await Self.paddedRun()

        XCTAssertLessThanOrEqual(
            Self.worstDifference(run.paddedDecode, run.aloneDecode), Self.rowTolerance)
    }

    /// A decode after a left-padded prefill gives each row the logits of the row alone when
    /// each call runs inside `withPreparedCache`, whose finalize clears the left padding of
    /// the linear caches after the prefill: the attention side keeps the padding.
    func testPreparedLeftPaddedDecodeMatchesTheRowsAlone() async throws {
        let run = try await Self.paddedRun(prepared: true)

        XCTAssertLessThanOrEqual(
            Self.worstDifference(run.paddedPrefill, run.alonePrefill), Self.rowTolerance)
        XCTAssertLessThanOrEqual(
            Self.worstDifference(run.paddedDecode, run.aloneDecode), Self.rowTolerance)
    }

    /// The left padding of the carrier tests.
    private static let carriedPadding = [0, 7]

    /// The left padding that an indexer cache carries, as ints.
    private static func carried(_ cache: KVCache?) -> [Int]? {
        (cache as? Qwen4ExpIndexerKeyCache)?.leftPadding?.asArray(Int.self)
    }

    /// The indexer cache of the first full-attention layer keeps the left padding of the batch
    /// through the finalize that clears it from the linear caches.
    func testFinalizeKeepsTheLeftPaddingOnTheAttentionSide() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = try Self.prompt()[0..., Self.longRow]
        let caches = try Self.newPaddedCaches(model, leftPadding: Self.carriedPadding)

        eval(
            Self.logits(
                model, concatenated([ids, ids], axis: 0), caches: caches, prepared: true))

        let linear = caches.compactMap { $0 as? ArraysCache }
        XCTAssertTrue(linear.allSatisfy { $0.sequenceLeftPadding == nil })
        let indexer = Self.children(caches, Qwen4ExpAttentionCacheChild.indexer).first
        XCTAssertEqual(Self.carried(indexer), Self.carriedPadding)
    }

    /// A copy of an indexer cache carries its left padding.
    func testIndexerCacheCopyKeepsTheLeftPadding() {
        let cache = Qwen4ExpIndexerKeyCache()
        cache.leftPadding = MLXArray(Self.carriedPadding)

        XCTAssertEqual(Self.carried(cache.copy()), Self.carriedPadding)
    }

    /// A trim that leaves tokens keeps the left padding; one that empties the cache drops it.
    func testIndexerCacheTrimDropsTheLeftPaddingWhenItEmptiesTheCache() {
        let cache = Qwen4ExpIndexerKeyCache(storesKeys: false)
        cache.leftPadding = MLXArray(Self.carriedPadding)
        cache.count(Self.longRow.count)

        cache.trim(1)
        XCTAssertEqual(Self.carried(cache), Self.carriedPadding)
        cache.trim(Self.longRow.count)
        XCTAssertNil(Self.carried(cache))
    }

    /// A prompt cache file saves the left padding of an indexer cache, and restores it.
    func testIndexerCacheRestoresItsLeftPadding() throws {
        let cache = Qwen4ExpIndexerKeyCache(storesKeys: false)
        cache.leftPadding = MLXArray(Self.carriedPadding)
        cache.count(Self.longRow.count)

        let restored = try Qwen4ExpIndexerKeyCache.restore(
            state: cache.state, metaState: cache.metaState)

        XCTAssertEqual(Self.carried(restored), Self.carriedPadding)
        XCTAssertEqual(restored.metaState, cache.metaState)
    }

    /// A prompt cache file that an earlier version saved, with no left padding, restores a
    /// cache without padding.
    func testIndexerCacheRestoresAFileWithoutLeftPadding() throws {
        let restored = try Qwen4ExpIndexerKeyCache.restore(
            state: [], metaState: ["count", String(Self.longRow.count)])

        XCTAssertNil(Self.carried(restored))
        XCTAssertEqual(restored.offset, Self.longRow.count)
    }

    /// A saved left padding that is not a list of counts is refused.
    func testIndexerCacheRefusesAMalformedLeftPadding() {
        XCTAssertThrowsError(
            try Qwen4ExpIndexerKeyCache.restore(
                state: [], metaState: ["count", String(Self.longRow.count), "0,x"]))
    }

    /// An indexer cache that keeps the keys of `tokens` tokens for each of `rows` rows, beside
    /// the left padding of the carrier tests.
    private static func keyedPaddedIndexerCache(rows: Int, tokens: Int) -> Qwen4ExpIndexerKeyCache {
        let cache = Qwen4ExpIndexerKeyCache()
        let keys = MLXArray.zeros([rows, 1, tokens, carrierKeyWidth])
        _ = cache.update(keys: keys, values: Qwen4ExpIndexerKeyCache.placeholderValues(for: keys))
        cache.leftPadding = MLXArray(carriedPadding)
        return cache
    }

    /// The width of the keys of the carrier tests. Any width: the restore reads the shape only.
    private static let carrierKeyWidth = 4

    /// A cache that keeps keys restores the left padding of its rows.
    func testIndexerCacheWithKeysRestoresItsLeftPadding() throws {
        let cache = Self.keyedPaddedIndexerCache(
            rows: Self.carriedPadding.count, tokens: Self.longRow.count)

        let restored = try Qwen4ExpIndexerKeyCache.restore(
            state: cache.state, metaState: cache.metaState)

        XCTAssertEqual(Self.carried(restored), Self.carriedPadding)
    }

    /// A saved left padding whose rows are not the rows of the saved keys is refused.
    func testIndexerCacheRefusesALeftPaddingOfOtherRows() {
        let cache = Self.keyedPaddedIndexerCache(
            rows: Self.carriedPadding.count + 1, tokens: Self.longRow.count)

        XCTAssertThrowsError(
            try Qwen4ExpIndexerKeyCache.restore(state: cache.state, metaState: cache.metaState))
    }
}
