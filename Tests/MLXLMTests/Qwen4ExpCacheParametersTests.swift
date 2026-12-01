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
    private static func logits(
        _ model: Qwen4ExpModel, _ ids: MLXArray, caches: [KVCache]
    ) -> MLXArray {
        model(LMInput.Text(tokens: ids), cache: caches, state: nil).logits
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
    private static func paddedRun() async throws -> PaddedRun {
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

        let batchCaches = try model.newCache(parameters: nil)
        for case let cache as ArraysCache in batchCaches {
            cache.leftPadding = MLXArray(paddings.map(Int32.init))
        }
        let batchPrefill = logits(model, batch, caches: batchCaches)
        let batchDecode = concatenated(
            (0 ..< decodeSteps).map { step in
                let token = decode[0..., step ..< step + 1]
                return logits(model, concatenated([token, token], axis: 0), caches: batchCaches)
            }, axis: 1)

        var alonePrefill: [MLXArray] = []
        var aloneDecode: [MLXArray] = []
        for row in rows {
            let caches = try model.newCache(parameters: nil)
            alonePrefill.append(logits(model, row, caches: caches))
            aloneDecode.append(
                concatenated(
                    (0 ..< decodeSteps).map {
                        logits(model, decode[0..., $0 ..< $0 + 1], caches: caches)
                    }, axis: 1))
        }
        return PaddedRun(
            paddedPrefill: zip(rows.indices, paddings).map { index, padding in
                batchPrefill[index ..< index + 1, padding...]
            },
            alonePrefill: alonePrefill,
            paddedDecode: rows.indices.map { batchDecode[$0 ..< $0 + 1] },
            aloneDecode: aloneDecode)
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
}
