// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// A checkpoint copies only the caches that cannot step back, and a prompt cache file keeps the
/// copies its main caches cannot give back.
@Suite("A checkpoint is as small as it can be, and goes to a file and back", .serialized)
struct PromptCacheCheckpointSerializationTests {

    /// The key and value heads, and the width of each.
    private static let (headCount, headDimension) = (2, 32)

    /// The tile of the variance-normalized cache.
    private static let tileSize = 32

    /// The tokens at the checkpoint: one tile and a part of the next.
    private static let position = 40

    /// The tokens after the checkpoint: the tile that was incomplete there completes.
    private static let laterCount = 30

    /// The ledger of the caches at the end.
    private static let ledger = Array(0 ..< position + laterCount)

    /// The name of the checkpoint in the file.
    private static let name = "message"

    /// A window that wraps before the checkpoint, and one that never wraps.
    private static let (narrowWindow, wideWindow) = (8, 256)

    /// Feeds `count` positions of random rows to an attention cache.
    private static func feed(_ cache: KVCache, count: Int) {
        let rows = MLXRandom.normal([1, headCount, count, headDimension])
        if let quantized = cache as? QuantizedKVCacheProtocol {
            _ = quantized.updateQuantized(keys: rows, values: rows + 1)
        } else {
            _ = cache.update(keys: rows, values: rows + 1)
        }
    }

    /// Feeds `count` positions to a convolution cache, whose states they replace.
    private static func feed(_ cache: ArraysCache, count: Int) {
        cache[0] = MLXRandom.normal([1, headCount, headDimension])
        cache.advance(count)
    }

    /// Caches at ``position`` as Inkling 2 lays them out, and one layer more whose second child
    /// the model never fed.
    ///
    /// - Parameters:
    ///   - window: the rows of the sliding window.
    ///   - quantized: whether the global layer holds 8-bit rows.
    private static func compositeCaches(window: Int, quantized: Bool) -> [KVCache] {
        let convolution = SpeculativeConvolutionCache(size: 1, maximumVerifyPositions: 1)
        return [
            CacheList(
                quantized ? QuantizedKVCache(groupSize: 32) : KVCacheSimple(), convolution),
            CacheList(RotatingKVCache(maxSize: window), KVCacheSimple()),
        ]
    }

    /// Feeds `count` positions to each child of ``compositeCaches(window:quantized:)`` but the last.
    private static func feed(_ caches: [KVCache], count: Int) throws {
        let leaves = PromptCacheCheckpoint.leaves(of: caches)
        feed(leaves[0], count: count)
        feed(try #require(leaves[1] as? ArraysCache), count: count)
        feed(leaves[2], count: count)
    }

    /// The arrays of `caches` after a trip of `caches` and `checkpoint` through a file, taken
    /// back to the checkpoint that the file gave.
    private static func arraysAtCheckpoint(
        _ checkpoint: PromptCacheCheckpoint, of caches: [KVCache], templates: [KVCache]
    ) throws -> [MLXArray]? {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let serialized = try SerializedPromptCacheCheckpoint(
            checkpoint, beside: caches, holding: ledger, drafterContinuation: nil)
        try writePromptCache(
            preparePromptCacheSave(cache: caches).adding([name: serialized]), url: url)
        let snapshot = try loadPromptCacheSnapshot(url: url, into: templates)
        let restored = try #require(snapshot.checkpoints[name]).restored(
            beside: snapshot.cache, holding: ledger, drafterContinuation: { _, _ in nil })
        #expect(restored.tokens == checkpoint.tokens)
        return restored.restored(onto: snapshot.cache)?.flatMap(\.state)
    }

    /// Expects two lists of arrays to be equal, value for value.
    private static func expectEqual(_ actual: [MLXArray]?, _ expected: [MLXArray]?) throws {
        let (actual, expected) = (try #require(actual), try #require(expected))
        #expect(actual.map(\.shape) == expected.map(\.shape))
        #expect(
            zip(actual, expected).allSatisfy {
                $0.shape == $1.shape && arrayEqual($0, $1).item(Bool.self)
            })
    }

    @Test("full attention beside a convolution costs a checkpoint nothing")
    func fullAttentionBesideAConvolutionCostsNothing() throws {
        let attention = KVCacheSimple()
        let convolution = SpeculativeConvolutionCache(size: 1, maximumVerifyPositions: 1)
        Self.feed(attention, count: Self.position)
        Self.feed(convolution, count: Self.position)

        let checkpoint = try #require(
            PromptCacheCheckpoint(
                caches: [CacheList(attention, convolution)],
                tokens: Array(Self.ledger.prefix(Self.position)), state: nil))

        #expect(checkpoint.byteCount == convolution.innerState().reduce(0) { $0 + $1.nbytes })
    }

    @Test(
        "a checkpoint of composite caches comes back equal, also one a sliding window can give",
        arguments: [narrowWindow, wideWindow], [false, true])
    func aCheckpointOfCompositeCachesComesBackEqual(window: Int, quantized: Bool) throws {
        let caches = Self.compositeCaches(window: window, quantized: quantized)
        try Self.feed(caches, count: Self.position)
        let checkpoint = try #require(
            PromptCacheCheckpoint(
                caches: caches, tokens: Array(Self.ledger.prefix(Self.position)), state: nil))
        try Self.feed(caches, count: Self.laterCount)

        let fromFile = try Self.arraysAtCheckpoint(
            checkpoint, of: caches,
            templates: Self.compositeCaches(window: window, quantized: quantized))

        try Self.expectEqual(fromFile, checkpoint.restored(onto: caches)?.flatMap(\.state))
    }

    @Test("the incomplete tile of a variance-normalized cache comes back equal")
    func theIncompleteTileComesBackEqual() throws {
        let make = { VarianceNormalizedKVCache(tileSize: Self.tileSize) }
        let cache = make()
        Self.feed(cache, count: Self.position)
        let checkpoint = try #require(
            PromptCacheCheckpoint(
                caches: [cache], tokens: Array(Self.ledger.prefix(Self.position)), state: nil))
        Self.feed(cache, count: Self.laterCount)

        let fromFile = try Self.arraysAtCheckpoint(checkpoint, of: [cache], templates: [make()])

        try Self.expectEqual(fromFile, checkpoint.restored(onto: [cache])?.flatMap(\.state))
    }

    @Test("a checkpoint does not come back beside other caches or a shorter ledger")
    func aCheckpointDoesNotComeBackBesideOtherCaches() throws {
        let caches = Self.compositeCaches(window: Self.narrowWindow, quantized: false)
        try Self.feed(caches, count: Self.position)
        let tokens = Array(Self.ledger.prefix(Self.position))
        let serialized = try SerializedPromptCacheCheckpoint(
            #require(PromptCacheCheckpoint(caches: caches, tokens: tokens, state: nil)),
            beside: caches, holding: tokens, drafterContinuation: nil)

        #expect(throws: KVCacheError.self) {
            try serialized.restored(
                beside: [KVCacheSimple()], holding: tokens, drafterContinuation: { _, _ in nil })
        }
        #expect(throws: KVCacheError.self) {
            try serialized.restored(
                beside: caches, holding: tokens.dropLast(), drafterContinuation: { _, _ in nil })
        }
    }
}
