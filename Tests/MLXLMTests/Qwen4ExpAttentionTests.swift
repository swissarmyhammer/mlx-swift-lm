// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest
import os

@testable import MLXLLM
@testable import MLXLMCommon

/// The qwen4_exp QSA attention against the mlx-lm reference
/// (``Qwen4ExpAttentionReferenceValues``), and its cache through trim, checkpoint, copy and
/// serialization.
final class Qwen4ExpAttentionTests: XCTestCase {
    private typealias Reference = Qwen4ExpAttentionReferenceValues

    /// The largest difference of a float32 output from the reference.
    private static let referenceTolerance: Float = 1e-4

    /// The largest difference of two Swift paths that read the same cache contents.
    private static let samePathTolerance: Float = 1e-6

    /// The chunks of the 16-token prefix that the cache tests decode after.
    private static let prefixChunks = [3, 1, 1, 6, 5]

    /// The number of decode steps that the cache tests take after the prefix.
    private static let decodeSteps = 4

    /// The number of detour tokens that a cache test decodes and then takes back.
    private static let detourTokens = 2

    /// The seed of the detour tokens.
    private static let detourSeed: UInt64 = 3000

    /// The center of the hash range, which the reference subtracts to give [-0.5, 0.5).
    private static let hashCenter = 0.5

    /// The output of one attention call and the mask its indexer gave.
    private struct StepResult {
        let output: MLXArray
        let mask: MLXArray?
    }

    // MARK: - Fixtures

    /// The values of the reference run.
    private static var reference: Reference {
        get throws { try Reference.load() }
    }

    /// Floats in [-0.5, 0.5) from the integer hash of the reference generator, bit for bit.
    private static func hashed(seed: UInt64, count: Int) throws -> [Float] {
        let constants = try reference.hash
        return (0 ..< count).map { index in
            let hash =
                (UInt64(index) &* constants.hashMultiplier &+ seed &* constants.seedMultiplier)
                & UInt64(UInt32.max)
            return Float(
                Double(hash >> constants.mantissaShift) / constants.mantissaScale - hashCenter)
        }
    }

    /// The attention of the reference configuration, with the weights of the reference run.
    private func makeAttention() throws -> Qwen4ExpAttention {
        let reference = try Self.reference
        let attention = Qwen4ExpAttention(reference.configuration)
        let shapes = Dictionary(
            uniqueKeysWithValues: attention.parameters().flattened().map { ($0.0, $0.1.shape) })
        let weights = Dictionary(
            uniqueKeysWithValues: try reference.parameterNames.enumerated().map { index, name in
                let shape = try XCTUnwrap(shapes[name], name)
                let values = try Self.hashed(seed: UInt64(index + 1), count: shape.reduce(1, *))
                let array = MLXArray(values, shape)
                let weight =
                    name.hasSuffix("norm.weight")
                    ? array * reference.hash.normScale + 1 : array * reference.hash.weightScale
                return (name, weight)
            })
        try attention.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(attention)
        return attention
    }

    /// The hidden states of `rows` rows of `tokens` tokens from `seed`.
    private static func inputs(seed: UInt64, rows: Int, tokens: Int) throws -> MLXArray {
        let reference = try Self.reference
        let hidden = reference.configuration.hiddenSize
        let values = try hashed(seed: seed, count: rows * tokens * hidden)
        return MLXArray(values, [rows, tokens, hidden]) * reference.hash.inputScale
    }

    /// The single row of the reference prompt.
    private static var prompt: MLXArray {
        get throws {
            let reference = try Self.reference
            return try inputs(seed: reference.hash.inputSeed, rows: 1, tokens: reference.tokens)
        }
    }

    /// The first token of each of `chunks`, which follow one another from token `start`.
    private static func chunkStarts(_ chunks: [Int], from start: Int = 0) -> [Int] {
        chunks.indices.map { index in start + chunks[..<index].reduce(0, +) }
    }

    /// Runs `chunks` of `x` through `attention` and `cache`, one call per chunk. Each step also
    /// records the mask that the indexer gives on a copy of its cache before the call.
    private func run(
        _ attention: Qwen4ExpAttention, _ x: MLXArray, chunks: [Int], from start: Int = 0,
        cache: CacheList, leftPadding: MLXArray? = nil
    ) -> [StepResult] {
        zip(Self.chunkStarts(chunks, from: start), chunks).map { position, size in
            let chunk = x[0..., position ..< position + size]
            let mask = attention.indexer(
                chunk, cache: cache[Qwen4ExpAttentionCacheChild.indexer].copy(),
                leftPadding: leftPadding)
            let output = attention(
                chunk, mask: size > 1 ? .causal : .none, cache: cache, leftPadding: leftPadding)
            eval(output)
            return StepResult(output: output, mask: mask)
        }
    }

    /// The rows of a `[batch, 1, queries, keys]` mask, one string of `0`/`1` per query.
    private static func maskRows(_ mask: MLXArray) -> [String] {
        let keys = mask.dim(-1)
        let flags = mask.asType(.int32).asArray(Int32.self)
        return stride(from: 0, to: flags.count, by: keys).map { start in
            String(flags[start ..< start + keys].map { $0 == 0 ? "0" : "1" })
        }
    }

    /// The largest difference of `actual` from `expected` over the entries `valid` keeps.
    private static func maxDifference(
        _ actual: MLXArray, _ expected: [Float], valid: MLXArray? = nil
    ) -> Float {
        let difference = abs(actual - MLXArray(expected, actual.shape))
        let kept = valid.map { which($0, difference, MLXArray(Float(0))) } ?? difference
        return kept.max().item(Float.self)
    }

    /// Whether each (row, query) of a padded step holds a real token: its position in the
    /// buffer is at least the left padding of its row, from `leftPadding`. Shape
    /// `[rows, tokens, 1]`.
    private static func realTokens(start: Int, tokens: Int, leftPadding: [Int32]) -> MLXArray {
        let positions = MLXArray(Int32(start) ..< Int32(start + tokens)).reshaped(1, tokens, 1)
        let padding = MLXArray(leftPadding).reshaped(-1, 1, 1)
        return positions .>= padding
    }

    private func masks(_ results: [StepResult]) -> [[String]?] {
        results.map { $0.mask.map(Self.maskRows) }
    }

    // MARK: - Reference parity

    func testParameterNamesMatchTheReference() throws {
        let reference = try Self.reference
        let attention = Qwen4ExpAttention(reference.configuration)
        let names = attention.parameters().flattened().map(\.0).sorted()
        XCTAssertEqual(names, reference.parameterNames)
    }

    func testChunkedIndexerMasksMatchTheReference() throws {
        let reference = try Self.reference
        let attention = try makeAttention()
        let results = run(
            attention, try Self.prompt, chunks: reference.chunked.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache())
        XCTAssertEqual(masks(results), reference.chunked.map(\.mask))
    }

    func testOneShotIndexerMaskMatchesTheReference() throws {
        let reference = try Self.reference
        let attention = try makeAttention()
        let results = run(
            attention, try Self.prompt, chunks: [reference.tokens],
            cache: Qwen4ExpAttention.makeCache())
        XCTAssertEqual(masks(results), reference.oneShot.map(\.mask))
    }

    func testLeftPaddedIndexerMasksMatchTheReference() throws {
        let reference = try Self.reference
        let attention = try makeAttention()
        let x = try Self.inputs(
            seed: reference.hash.paddedInputSeed, rows: reference.leftPadding.count,
            tokens: reference.paddedTokens)
        let results = run(
            attention, x, chunks: reference.padded.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache(), leftPadding: MLXArray(reference.leftPadding))
        XCTAssertEqual(masks(results), reference.padded.map(\.mask))
    }

    func testDenseAttentionMatchesTheReference() throws {
        let reference = try Self.reference
        let attention = try makeAttention()
        let results = run(
            attention, try Self.prompt, chunks: reference.chunked.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache())
        let dense = zip(results, reference.chunked).filter { $0.1.mask == nil }
        XCTAssertFalse(dense.isEmpty)
        let worst = dense.map { Self.maxDifference($0.0.output, $0.1.output) }.max() ?? .infinity
        XCTAssertLessThan(worst, Self.referenceTolerance)
    }

    func testSparseChunkedAttentionMatchesTheReference() throws {
        let reference = try Self.reference
        let attention = try makeAttention()
        let results = run(
            attention, try Self.prompt, chunks: reference.chunked.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache())
        let sparse = zip(results, reference.chunked).filter { $0.1.mask != nil }
        XCTAssertFalse(sparse.isEmpty)
        let worst = sparse.map { Self.maxDifference($0.0.output, $0.1.output) }.max() ?? .infinity
        XCTAssertLessThan(worst, Self.referenceTolerance)
    }

    func testSparseOneShotAttentionMatchesTheReference() throws {
        let reference = try Self.reference
        let attention = try makeAttention()
        let results = run(
            attention, try Self.prompt, chunks: [reference.tokens],
            cache: Qwen4ExpAttention.makeCache())
        let output = try XCTUnwrap(results.first).output
        let expected = try XCTUnwrap(reference.oneShot.first).output
        XCTAssertLessThan(Self.maxDifference(output, expected), Self.referenceTolerance)
    }

    func testLeftPaddedAttentionMatchesTheReferenceOnRealTokens() throws {
        let reference = try Self.reference
        let attention = try makeAttention()
        let x = try Self.inputs(
            seed: reference.hash.paddedInputSeed, rows: reference.leftPadding.count,
            tokens: reference.paddedTokens)
        let results = run(
            attention, x, chunks: reference.padded.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache(), leftPadding: MLXArray(reference.leftPadding))
        let starts = Self.chunkStarts(reference.padded.map(\.tokens))
        let worst =
            zip(zip(results, reference.padded), starts).map { pair, start in
                let valid = Self.realTokens(
                    start: start, tokens: pair.1.tokens, leftPadding: reference.leftPadding)
                return Self.maxDifference(pair.0.output, pair.1.output, valid: valid)
            }.max() ?? .infinity
        XCTAssertLessThan(worst, Self.referenceTolerance)
    }

    func testUncachedAttentionMatchesTheOneShotReference() throws {
        let reference = try Self.reference
        let attention = try makeAttention()
        let output = attention(try Self.prompt, mask: .causal, cache: nil)
        let expected = try XCTUnwrap(reference.oneShot.first).output
        XCTAssertLessThan(Self.maxDifference(output, expected), Self.referenceTolerance)
    }

    // MARK: - Paths and cache

    func testChunkedPrefillAndDecodeEqualsOneShot() throws {
        let reference = try Self.reference
        let attention = try makeAttention()
        let chunked = run(
            attention, try Self.prompt, chunks: reference.chunked.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache())
        let oneShot = run(
            attention, try Self.prompt, chunks: [reference.tokens],
            cache: Qwen4ExpAttention.makeCache())
        let joined = concatenated(chunked.map(\.output), axis: 1)
        let whole = try XCTUnwrap(oneShot.first).output
        let difference = abs(joined - whole).max().item(Float.self)
        XCTAssertLessThan(difference, Self.referenceTolerance)
    }

    /// The last ``decodeSteps`` outputs of a fresh run of the reference prompt.
    private func freshDecodeOutputs(_ attention: Qwen4ExpAttention) throws -> [MLXArray] {
        let decode = Array(repeating: 1, count: Self.decodeSteps)
        return run(
            attention, try Self.prompt, chunks: Self.prefixChunks + decode,
            cache: Qwen4ExpAttention.makeCache()
        ).suffix(Self.decodeSteps).map(\.output)
    }

    /// Decodes the last ``decodeSteps`` tokens of the reference prompt into `cache`, which
    /// holds the prefix.
    private func decodeTail(_ attention: Qwen4ExpAttention, cache: CacheList) throws -> [MLXArray] {
        let start = Self.prefixChunks.reduce(0, +)
        let decode = Array(repeating: 1, count: Self.decodeSteps)
        return run(attention, try Self.prompt, chunks: decode, from: start, cache: cache).map(
            \.output)
    }

    /// A cache that holds the 16-token prefix of the reference prompt.
    private func prefixCache(_ attention: Qwen4ExpAttention) throws -> CacheList {
        let cache = Qwen4ExpAttention.makeCache()
        _ = run(attention, try Self.prompt, chunks: Self.prefixChunks, cache: cache)
        return cache
    }

    /// Decodes ``detourTokens`` tokens that the reference prompt does not hold into `cache`.
    private func decodeDetour(_ attention: Qwen4ExpAttention, cache: CacheList) throws {
        let detour = try Self.inputs(seed: Self.detourSeed, rows: 1, tokens: Self.detourTokens)
        _ = run(
            attention, detour, chunks: Array(repeating: 1, count: Self.detourTokens),
            cache: cache)
    }

    private static func largestDifference(_ actual: [MLXArray], _ expected: [MLXArray]) -> Float {
        zip(actual, expected).map { abs($0 - $1).max().item(Float.self) }.max() ?? .infinity
    }

    func testTrimmingBothCachesAndRedecodingMatchesNeverDecoding() throws {
        let attention = try makeAttention()
        let cache = try prefixCache(attention)
        try decodeDetour(attention, cache: cache)
        XCTAssertEqual(cache.trim(Self.detourTokens), Self.detourTokens)
        let redecoded = try decodeTail(attention, cache: cache)
        XCTAssertLessThan(
            Self.largestDifference(redecoded, try freshDecodeOutputs(attention)),
            Self.samePathTolerance)
    }

    func testTrimMovesBothCachesTogether() throws {
        let attention = try makeAttention()
        let cache = try prefixCache(attention)
        try decodeDetour(attention, cache: cache)
        cache.trim(Self.detourTokens)
        let prefix = Self.prefixChunks.reduce(0, +)
        XCTAssertEqual([cache[0].offset, cache[1].offset], [prefix, prefix])
    }

    func testCheckpointRestoreRewindsBothCachesAndRedecodesLikeNeverDecoding() throws {
        let attention = try makeAttention()
        let prefix = Self.prefixChunks.reduce(0, +)
        let storage = KVCacheStorage(
            [try prefixCache(attention)], plan: .disabled, processedTokenCount: prefix)
        let checkpoint = try XCTUnwrap(storage.checkpoint())
        let live = try XCTUnwrap(storage.cache.first as? CacheList)
        try decodeDetour(attention, cache: live)
        storage.commitProcessedTokens(Self.detourTokens)
        XCTAssertTrue(storage.restore(checkpoint))
        let restored = try XCTUnwrap(storage.cache.first as? CacheList)
        let redecoded = try decodeTail(attention, cache: restored)
        XCTAssertLessThan(
            Self.largestDifference(redecoded, try freshDecodeOutputs(attention)),
            Self.samePathTolerance)
    }

    func testCopiedCacheDecodesLikeNeverCopying() throws {
        let attention = try makeAttention()
        let copy = try XCTUnwrap(try prefixCache(attention).copy() as? CacheList)
        let decoded = try decodeTail(attention, cache: copy)
        XCTAssertLessThan(
            Self.largestDifference(decoded, try freshDecodeOutputs(attention)),
            Self.samePathTolerance)
    }

    func testCacheRestoredFromItsStateDecodesLikeNeverSaving() throws {
        let attention = try makeAttention()
        let saved = try prefixCache(attention)
        let restored = try XCTUnwrap(
            try CacheList.restore(state: saved.state, metaState: saved.metaState) as? CacheList)
        let decoded = try decodeTail(attention, cache: restored)
        XCTAssertLessThan(
            Self.largestDifference(decoded, try freshDecodeOutputs(attention)),
            Self.samePathTolerance)
    }

    /// Meta states that no indexer cache writes: too short, too long, an offset that is not a
    /// number, a negative offset, and a mode that no cache has.
    private static let malformedMetaStates = [
        ["keys"], ["keys", "0", "extra"], ["keys", "many"], ["keys", "-1"], ["window", "0"],
    ]

    /// The meta state of an empty cache that keeps the keys.
    private static let emptyKeysMetaState = ["keys", "0"]

    /// The meta state of an empty cache that counts the tokens only.
    private static let emptyCountMetaState = ["count", "0"]

    func testRestoringAMalformedMetaStateThrowsAKVCacheError() {
        for metaState in Self.malformedMetaStates {
            XCTAssertThrowsError(
                try Qwen4ExpIndexerKeyCache.restore(state: [], metaState: metaState),
                "\(metaState)"
            ) { error in
                XCTAssertTrue(error is KVCacheError, "\(metaState): \(error)")
            }
        }
    }

    func testSettingAMalformedMetaStateKeepsTheCache() throws {
        let attention = try makeAttention()
        let cache = try XCTUnwrap(
            try prefixCache(attention)[Qwen4ExpAttentionCacheChild.indexer]
                as? Qwen4ExpIndexerKeyCache)
        let saved = cache.metaState
        for metaState in Self.malformedMetaStates {
            cache.metaState = metaState
            XCTAssertEqual(cache.metaState, saved, "\(metaState)")
        }
    }

    func testSettingAMalformedMetaStateLogsAWarning() throws {
        let attention = try makeAttention()
        let cache = try XCTUnwrap(
            try prefixCache(attention)[Qwen4ExpAttentionCacheChild.indexer]
                as? Qwen4ExpIndexerKeyCache)
        let recorder = Qwen4ExpLogRecorder(label: Qwen4ExpIndexerKeyCache.logLabel)
        let previous = MLXLogger.factory
        MLXLogger.factory = { label in
            Qwen4ExpRecordingLogHandler(next: previous(label), label: label, recorder: recorder)
        }
        defer { MLXLogger.factory = previous }
        for metaState in Self.malformedMetaStates {
            cache.metaState = metaState
        }
        XCTAssertEqual(
            recorder.levels,
            Array(repeating: LogLevel.warning, count: Self.malformedMetaStates.count))
    }

    func testSettingTheMetaStateOfTheOtherModeKeepsTheCache() throws {
        let attention = try makeAttention()
        let keysCache = try XCTUnwrap(
            try prefixCache(attention)[Qwen4ExpAttentionCacheChild.indexer]
                as? Qwen4ExpIndexerKeyCache)
        let countCache = Qwen4ExpIndexerKeyCache(storesKeys: false)
        countCache.count(Self.detourTokens)
        for (cache, otherMode) in [
            (keysCache, Self.emptyCountMetaState), (countCache, Self.emptyKeysMetaState),
        ] {
            let saved = cache.metaState
            cache.metaState = otherMode
            XCTAssertEqual(cache.metaState, saved, "\(otherMode)")
        }
    }

    func testIndexerCacheStoresOneWidePlaceholderValues() throws {
        let attention = try makeAttention()
        let values = try XCTUnwrap(try prefixCache(attention)[1].state.last)
        XCTAssertEqual(values.dim(-1), 1)
    }
}

/// The levels of the messages that loggers of one label wrote.
private final class Qwen4ExpLogRecorder: Sendable {
    /// The label whose messages the recorder keeps.
    let label: String

    /// The recorded levels, in order, behind a lock.
    private let recorded = OSAllocatedUnfairLock(initialState: [LogLevel]())

    init(label: String) {
        self.label = label
    }

    /// The levels of the recorded messages, in order.
    var levels: [LogLevel] {
        recorded.withLock { $0 }
    }

    /// Records one message of `level`.
    func record(_ level: LogLevel) {
        recorded.withLock { $0.append(level) }
    }
}

/// A log handler that records the messages of the label of its recorder, and passes every
/// message on to the handler it wraps, so that a logger that binds to it while a test runs
/// still logs as before.
private struct Qwen4ExpRecordingLogHandler: MLXLogHandler {
    /// The handler that writes every message.
    let next: any MLXLogHandler
    /// The label of the logger this handler backs.
    let label: String
    /// The recorder of the messages of the label under test.
    let recorder: Qwen4ExpLogRecorder

    func log(
        level: LogLevel, message: () -> String, metadata: () -> [String: String]?,
        file: StaticString, function: StaticString, line: UInt
    ) {
        if label == recorder.label {
            recorder.record(level)
        }
        next.log(
            level: level, message: message, metadata: metadata, file: file,
            function: function, line: line)
    }
}
