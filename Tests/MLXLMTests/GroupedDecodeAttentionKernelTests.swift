// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("Grouped decode attention kernel and tail buffer KV cache", .serialized)
struct GroupedDecodeAttentionKernelTests {

    private static func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    /// `rows` split into the first `mainRows` and a tail buffer of `capacity` rows, whose rows
    /// after the rest of `rows` hold large random values that the kernel must not read.
    private static func split(_ rows: MLXArray, mainRows: Int, capacity: Int) -> (
        main: MLXArray, tail: MLXArray
    ) {
        let rest = rows[.ellipsis, mainRows..., 0...]
        var shape = rows.shape
        shape[2] = capacity - rest.dim(2)
        let unused = (MLXRandom.normal(shape) * 100).asType(rows.dtype)
        return (rows[.ellipsis, ..<mainRows, 0...], concatenated([rest, unused], axis: 2))
    }

    @Test(
        "The kernel gives the attention of the MLX SDPA, from one or two key buffers",
        arguments: [
            (16, 2, 128, 5003), (8, 1, 64, 1024), (32, 1, 128, 3001), (16, 2, 128, 70_001),
        ],
        [false, true])
    func kernelMatchesSDPA(shape: (group: Int, kvHeads: Int, width: Int, keys: Int), splits: Bool)
        throws
    {
        MLXRandom.seed(UInt64(shape.keys + shape.group))
        let heads = shape.group * shape.kvHeads
        // Large queries make each head attend to few keys, thus a key read from a wrong row or
        // left out changes the output.
        let queries = (MLXRandom.normal([2, heads, 1, shape.width]) * 3).asType(.bfloat16)
        let keys = MLXRandom.normal([2, shape.kvHeads, shape.keys, shape.width]).asType(.bfloat16)
        // The first key of the last tile of 8 gets the largest score of each head of its KV
        // head. A key count that is not a multiple of 8 leaves rows past the end in that tile,
        // and a kernel that gave them a weight would take this score again for each.
        let lastTile = shape.keys / 8 * 8
        if lastTile < shape.keys {
            let direction = queries.reshaped(2, shape.kvHeads, shape.group, shape.width)
                .mean(axis: 2)
            keys[0..., 0..., lastTile, 0...] = (direction * 2).asType(.bfloat16)
        }
        let values = MLXRandom.normal([2, shape.kvHeads, shape.keys, shape.width])
            .asType(.bfloat16)
        let scale = 1 / Float(shape.width).squareRoot()
        let wanted = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: .none)

        #expect(
            GroupedDecodeAttentionKernel.canRun(
                queries: queries, keys: keys, values: values, keyCount: shape.keys))
        let actual: MLXArray
        if splits {
            let mainRows = shape.keys - 37
            let keyParts = Self.split(keys, mainRows: mainRows, capacity: 64)
            let valueParts = Self.split(values, mainRows: mainRows, capacity: 64)
            actual = GroupedDecodeAttentionKernel.attention(
                queries: queries, keys: keyParts.main, values: valueParts.main,
                tailKeys: keyParts.tail, tailValues: valueParts.tail, keyCount: shape.keys,
                scale: scale)
        } else {
            actual = GroupedDecodeAttentionKernel.attention(
                queries: queries, keys: keys, values: values, keyCount: shape.keys, scale: scale)
        }
        #expect(actual.shape == wanted.shape)
        #expect(actual.dtype == .bfloat16)
        let top = abs(wanted.asType(.float32)).max().item(Float.self)
        #expect(top > 0.1)
        #expect(Self.maxDifference(actual, wanted) <= top * 2e-2)
    }

    @Test("The block count gives enough threadgroups for a short context and no more than 256")
    func blockCount() {
        #expect(GroupedDecodeAttentionKernel.blockCount(keys: 1024, kvHeads: 2) == 8)
        #expect(GroupedDecodeAttentionKernel.blockCount(keys: 10_000, kvHeads: 2) == 64)
        #expect(GroupedDecodeAttentionKernel.blockCount(keys: 16_384, kvHeads: 2) == 128)
        #expect(GroupedDecodeAttentionKernel.blockCount(keys: 100_000, kvHeads: 2) == 128)
        #expect(GroupedDecodeAttentionKernel.blockCount(keys: 100_000, kvHeads: 1) == 256)
        #expect(GroupedDecodeAttentionKernel.blockCount(keys: 100_000, kvHeads: 64) == 8)
    }

    @Test("The kernel refuses the calls it does not read")
    func kernelRefusesOtherShapes() {
        let keys = MLXArray.zeros([1, 2, 2048, 128], dtype: .bfloat16)
        func canRun(_ queries: MLXArray, keyCount: Int = 2048) -> Bool {
            GroupedDecodeAttentionKernel.canRun(
                queries: queries, keys: keys, values: keys, keyCount: keyCount)
        }
        #expect(canRun(MLXArray.zeros([1, 32, 1, 128], dtype: .bfloat16)))
        // Two query tokens, 6 heads for each KV head, float32, too few keys.
        #expect(!canRun(MLXArray.zeros([1, 32, 2, 128], dtype: .bfloat16)))
        #expect(!canRun(MLXArray.zeros([1, 12, 1, 128], dtype: .bfloat16)))
        #expect(!canRun(MLXArray.zeros([1, 32, 1, 128], dtype: .float32)))
        #expect(!canRun(MLXArray.zeros([1, 32, 1, 128], dtype: .bfloat16), keyCount: 1000))
    }

    @Test("The tail cache holds the keys and values of a KVCacheSimple through writes and trims")
    func tailCacheMatchesSimpleCache() throws {
        let cache = TailBufferKVCache()
        let simple = KVCacheSimple()
        MLXRandom.seed(41)
        func check() throws {
            #expect(cache.offset == simple.offset)
            let actual = try #require(cache.currentKeyValues())
            let wanted = try #require(simple.currentKeyValues())
            #expect(actual.keys.shape == wanted.keys.shape)
            #expect(Self.maxDifference(actual.keys, wanted.keys) == 0)
            #expect(Self.maxDifference(actual.values, wanted.values) == 0)
        }
        func write(_ rows: Int) throws {
            let keys = MLXRandom.normal([1, 2, rows, 8]).asType(.bfloat16)
            let values = MLXRandom.normal([1, 2, rows, 4]).asType(.bfloat16)
            let parts = cache.append(keys: keys, values: values)
            _ = simple.update(keys: keys, values: values)
            #expect(parts.count == simple.offset)
            let joined = parts.joined()
            let wanted = try #require(simple.currentKeyValues())
            #expect(Self.maxDifference(joined.keys, wanted.keys) == 0)
            #expect(Self.maxDifference(joined.values, wanted.values) == 0)
            try check()
        }
        // Short writes go to the tail; a long write and a full tail move rows to the main part.
        try write(3)
        try write(300)
        for _ in 0 ..< 260 { try write(1) }
        try write(4)
        #expect(cache.trim(2) == 2)
        #expect(simple.trim(2) == 2)
        try check()
        try write(8)
        // A trim past the tail cuts the main part.
        let tailRows = cache.offset - 300 - 3 - 256
        #expect(cache.trim(tailRows + 5) == tailRows + 5)
        simple.trim(tailRows + 5)
        try check()
        try write(1)

        // A copy takes no later write of the cache it copies.
        let copy = try #require(cache.copy() as? TailBufferKVCache)
        let before = try #require(copy.currentKeyValues())
        try write(2)
        let after = try #require(copy.currentKeyValues())
        #expect(copy.offset == before.keys.dim(2))
        #expect(Self.maxDifference(after.keys, before.keys) == 0)

        // The saved state is the state of a `KVCacheSimple`, and it restores.
        #expect(cache.metaState == simple.metaState)
        let restored = try TailBufferKVCache.restore(
            state: cache.state, metaState: cache.metaState)
        #expect(restored.offset == cache.offset)
        let restoredValues = try #require(restored.currentKeyValues())
        let wanted = try #require(simple.currentKeyValues())
        #expect(Self.maxDifference(restoredValues.keys, wanted.keys) == 0)
        #expect(throws: KVCacheError.self) {
            try TailBufferKVCache.restore(state: [wanted.keys], metaState: [""])
        }
    }
}
