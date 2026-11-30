// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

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

    /// Floats in [-0.5, 0.5) from the integer hash of the reference generator, bit for bit.
    private static func hashed(seed: UInt64, count: Int) -> [Float] {
        (0 ..< count).map { index in
            let hash =
                (UInt64(index) &* Reference.hashMultiplier &+ seed &* Reference.seedMultiplier)
                & UInt64(UInt32.max)
            return Float(
                Double(hash >> Reference.mantissaShift) / Reference.mantissaScale - hashCenter)
        }
    }

    /// The attention of the reference configuration, with the weights of the reference run.
    private func makeAttention() throws -> Qwen4ExpAttention {
        let attention = Qwen4ExpAttention(Reference.configuration)
        let shapes = Dictionary(
            uniqueKeysWithValues: attention.parameters().flattened().map { ($0.0, $0.1.shape) })
        var weights: [String: MLXArray] = [:]
        for (index, name) in Reference.parameterNames.enumerated() {
            let shape = try XCTUnwrap(shapes[name], name)
            let values = Self.hashed(seed: UInt64(index + 1), count: shape.reduce(1, *))
            let array = MLXArray(values, shape)
            weights[name] =
                name.hasSuffix("norm.weight")
                ? array * Reference.normScale + 1 : array * Reference.weightScale
        }
        try attention.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(attention)
        return attention
    }

    /// The hidden states of `rows` rows of `tokens` tokens from `seed`.
    private static func inputs(seed: UInt64, rows: Int, tokens: Int) -> MLXArray {
        let hidden = Reference.configuration.hiddenSize
        let values = hashed(seed: seed, count: rows * tokens * hidden)
        return MLXArray(values, [rows, tokens, hidden]) * Reference.inputScale
    }

    /// The single row of the reference prompt.
    private static var prompt: MLXArray {
        inputs(seed: Reference.inputSeed, rows: 1, tokens: Reference.tokens)
    }

    /// Runs `chunks` of `x` through `attention` and `cache`, one call per chunk. Each step also
    /// records the mask that the indexer gives on a copy of its cache before the call.
    private func run(
        _ attention: Qwen4ExpAttention, _ x: MLXArray, chunks: [Int], from start: Int = 0,
        cache: CacheList, leftPadding: MLXArray? = nil
    ) -> [StepResult] {
        var position = start
        return chunks.map { size in
            let chunk = x[0..., position ..< position + size]
            position += size
            let mask = attention.indexer(chunk, cache: cache[1].copy(), leftPadding: leftPadding)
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
    /// buffer is at least the row's left padding. Shape `[rows, tokens, 1]`.
    private static func realTokens(start: Int, tokens: Int) -> MLXArray {
        let positions = MLXArray(Int32(start) ..< Int32(start + tokens)).reshaped(1, tokens, 1)
        let padding = MLXArray(Reference.leftPadding).reshaped(-1, 1, 1)
        return positions .>= padding
    }

    private func masks(_ results: [StepResult]) -> [[String]?] {
        results.map { $0.mask.map(Self.maskRows) }
    }

    // MARK: - Reference parity

    func testParameterNamesMatchTheReference() throws {
        let attention = Qwen4ExpAttention(Reference.configuration)
        let names = attention.parameters().flattened().map(\.0).sorted()
        XCTAssertEqual(names, Reference.parameterNames)
    }

    func testChunkedIndexerMasksMatchTheReference() throws {
        let attention = try makeAttention()
        let results = run(
            attention, Self.prompt, chunks: Reference.chunked.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache())
        XCTAssertEqual(masks(results), Reference.chunked.map(\.mask))
    }

    func testOneShotIndexerMaskMatchesTheReference() throws {
        let attention = try makeAttention()
        let results = run(
            attention, Self.prompt, chunks: [Reference.tokens],
            cache: Qwen4ExpAttention.makeCache())
        XCTAssertEqual(masks(results), Reference.oneShot.map(\.mask))
    }

    func testLeftPaddedIndexerMasksMatchTheReference() throws {
        let attention = try makeAttention()
        let x = Self.inputs(
            seed: Reference.paddedInputSeed, rows: Reference.leftPadding.count,
            tokens: Reference.paddedTokens)
        let results = run(
            attention, x, chunks: Reference.padded.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache(), leftPadding: MLXArray(Reference.leftPadding))
        XCTAssertEqual(masks(results), Reference.padded.map(\.mask))
    }

    func testDenseAttentionMatchesTheReference() throws {
        let attention = try makeAttention()
        let results = run(
            attention, Self.prompt, chunks: Reference.chunked.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache())
        let dense = zip(results, Reference.chunked).filter { $0.1.mask == nil }
        XCTAssertFalse(dense.isEmpty)
        let worst = dense.map { Self.maxDifference($0.0.output, $0.1.output) }.max() ?? .infinity
        XCTAssertLessThan(worst, Self.referenceTolerance)
    }

    func testSparseChunkedAttentionMatchesTheReference() throws {
        let attention = try makeAttention()
        let results = run(
            attention, Self.prompt, chunks: Reference.chunked.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache())
        let sparse = zip(results, Reference.chunked).filter { $0.1.mask != nil }
        XCTAssertFalse(sparse.isEmpty)
        let worst = sparse.map { Self.maxDifference($0.0.output, $0.1.output) }.max() ?? .infinity
        XCTAssertLessThan(worst, Self.referenceTolerance)
    }

    func testSparseOneShotAttentionMatchesTheReference() throws {
        let attention = try makeAttention()
        let results = run(
            attention, Self.prompt, chunks: [Reference.tokens],
            cache: Qwen4ExpAttention.makeCache())
        let output = try XCTUnwrap(results.first).output
        let expected = try XCTUnwrap(Reference.oneShot.first).output
        XCTAssertLessThan(Self.maxDifference(output, expected), Self.referenceTolerance)
    }

    func testLeftPaddedAttentionMatchesTheReferenceOnRealTokens() throws {
        let attention = try makeAttention()
        let x = Self.inputs(
            seed: Reference.paddedInputSeed, rows: Reference.leftPadding.count,
            tokens: Reference.paddedTokens)
        let results = run(
            attention, x, chunks: Reference.padded.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache(), leftPadding: MLXArray(Reference.leftPadding))
        let starts = Reference.padded.map(\.tokens).reduce(into: [0]) { $0.append($0.last! + $1) }
        let worst =
            zip(zip(results, Reference.padded), starts).map { pair, start in
                let valid = Self.realTokens(start: start, tokens: pair.1.tokens)
                return Self.maxDifference(pair.0.output, pair.1.output, valid: valid)
            }.max() ?? .infinity
        XCTAssertLessThan(worst, Self.referenceTolerance)
    }

    func testUncachedAttentionMatchesTheOneShotReference() throws {
        let attention = try makeAttention()
        let output = attention(Self.prompt, mask: .causal, cache: nil)
        let expected = try XCTUnwrap(Reference.oneShot.first).output
        XCTAssertLessThan(Self.maxDifference(output, expected), Self.referenceTolerance)
    }

    // MARK: - Paths and cache

    func testChunkedPrefillAndDecodeEqualsOneShot() throws {
        let attention = try makeAttention()
        let chunked = run(
            attention, Self.prompt, chunks: Reference.chunked.map(\.tokens),
            cache: Qwen4ExpAttention.makeCache())
        let oneShot = run(
            attention, Self.prompt, chunks: [Reference.tokens],
            cache: Qwen4ExpAttention.makeCache())
        let joined = concatenated(chunked.map(\.output), axis: 1)
        let whole = try XCTUnwrap(oneShot.first).output
        let difference = abs(joined - whole).max().item(Float.self)
        XCTAssertLessThan(difference, Self.referenceTolerance)
    }

    /// The last ``decodeSteps`` outputs of a fresh run of the reference prompt.
    private func freshDecodeOutputs(_ attention: Qwen4ExpAttention) -> [MLXArray] {
        let decode = Array(repeating: 1, count: Self.decodeSteps)
        return run(
            attention, Self.prompt, chunks: Self.prefixChunks + decode,
            cache: Qwen4ExpAttention.makeCache()
        ).suffix(Self.decodeSteps).map(\.output)
    }

    /// Decodes the last ``decodeSteps`` tokens of the reference prompt into `cache`, which
    /// holds the prefix.
    private func decodeTail(_ attention: Qwen4ExpAttention, cache: CacheList) -> [MLXArray] {
        let start = Self.prefixChunks.reduce(0, +)
        let decode = Array(repeating: 1, count: Self.decodeSteps)
        return run(attention, Self.prompt, chunks: decode, from: start, cache: cache).map(
            \.output)
    }

    /// A cache that holds the 16-token prefix of the reference prompt.
    private func prefixCache(_ attention: Qwen4ExpAttention) -> CacheList {
        let cache = Qwen4ExpAttention.makeCache()
        _ = run(attention, Self.prompt, chunks: Self.prefixChunks, cache: cache)
        return cache
    }

    /// Decodes ``detourTokens`` tokens that the reference prompt does not hold into `cache`.
    private func decodeDetour(_ attention: Qwen4ExpAttention, cache: CacheList) {
        let detour = Self.inputs(seed: Self.detourSeed, rows: 1, tokens: Self.detourTokens)
        _ = run(
            attention, detour, chunks: Array(repeating: 1, count: Self.detourTokens),
            cache: cache)
    }

    private static func largestDifference(_ actual: [MLXArray], _ expected: [MLXArray]) -> Float {
        zip(actual, expected).map { abs($0 - $1).max().item(Float.self) }.max() ?? .infinity
    }

    func testTrimmingBothCachesAndRedecodingMatchesNeverDecoding() throws {
        let attention = try makeAttention()
        let cache = prefixCache(attention)
        decodeDetour(attention, cache: cache)
        XCTAssertEqual(cache.trim(Self.detourTokens), Self.detourTokens)
        let redecoded = decodeTail(attention, cache: cache)
        XCTAssertLessThan(
            Self.largestDifference(redecoded, freshDecodeOutputs(attention)),
            Self.samePathTolerance)
    }

    func testTrimMovesBothCachesTogether() throws {
        let attention = try makeAttention()
        let cache = prefixCache(attention)
        decodeDetour(attention, cache: cache)
        cache.trim(Self.detourTokens)
        let prefix = Self.prefixChunks.reduce(0, +)
        XCTAssertEqual([cache[0].offset, cache[1].offset], [prefix, prefix])
    }

    func testCheckpointRestoreRewindsBothCachesAndRedecodesLikeNeverDecoding() throws {
        let attention = try makeAttention()
        let prefix = Self.prefixChunks.reduce(0, +)
        let storage = KVCacheStorage(
            [prefixCache(attention)], plan: .disabled, processedTokenCount: prefix)
        let checkpoint = try XCTUnwrap(storage.checkpoint())
        let live = try XCTUnwrap(storage.cache.first as? CacheList)
        decodeDetour(attention, cache: live)
        storage.commitProcessedTokens(Self.detourTokens)
        XCTAssertTrue(storage.restore(checkpoint))
        let restored = try XCTUnwrap(storage.cache.first as? CacheList)
        let redecoded = decodeTail(attention, cache: restored)
        XCTAssertLessThan(
            Self.largestDifference(redecoded, freshDecodeOutputs(attention)),
            Self.samePathTolerance)
    }

    func testCopiedCacheDecodesLikeNeverCopying() throws {
        let attention = try makeAttention()
        let copy = try XCTUnwrap(prefixCache(attention).copy() as? CacheList)
        let decoded = decodeTail(attention, cache: copy)
        XCTAssertLessThan(
            Self.largestDifference(decoded, freshDecodeOutputs(attention)),
            Self.samePathTolerance)
    }

    func testCacheRestoredFromItsStateDecodesLikeNeverSaving() throws {
        let attention = try makeAttention()
        let saved = prefixCache(attention)
        let restored = try XCTUnwrap(
            try CacheList.restore(state: saved.state, metaState: saved.metaState) as? CacheList)
        let decoded = decodeTail(attention, cache: restored)
        XCTAssertLessThan(
            Self.largestDifference(decoded, freshDecodeOutputs(attention)),
            Self.samePathTolerance)
    }

    func testIndexerCacheStoresOneWidePlaceholderValues() throws {
        let attention = try makeAttention()
        let values = try XCTUnwrap(prefixCache(attention)[1].state.last)
        XCTAssertEqual(values.dim(-1), 1)
    }
}
