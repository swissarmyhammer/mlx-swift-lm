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

    /// `rows` split into a main buffer and a tail buffer of `capacity` rows. The main buffer
    /// holds the first `mainRows` rows and then 40 spare rows, as a ``TailBufferKVCache`` keeps
    /// it. The spare rows and the tail rows after the rest of `rows` hold large random values
    /// that the kernel must not read.
    private static func split(_ rows: MLXArray, mainRows: Int, capacity: Int) -> (
        main: MLXArray, tail: MLXArray
    ) {
        func unused(_ count: Int) -> MLXArray {
            var shape = rows.shape
            shape[2] = count
            return (MLXRandom.normal(shape) * 100).asType(rows.dtype)
        }
        let rest = rows[.ellipsis, mainRows..., 0...]
        return (
            concatenated([rows[.ellipsis, ..<mainRows, 0...], unused(40)], axis: 2),
            concatenated([rest, unused(capacity - rest.dim(2))], axis: 2)
        )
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
                mainCount: mainRows, tailKeys: keyParts.tail, tailValues: valueParts.tail,
                keyCount: shape.keys, scale: scale)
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

    /// A verify pass of speculative decoding: the last `tokens` tokens of the keys attend with a
    /// causal mask. The last key has the largest score of every query row, but only the last
    /// query token sees it, thus a mask that let an earlier token see it changes that token's
    /// output.
    @Test(
        "The kernel gives the causal attention of the MLX SDPA for a few query tokens",
        arguments: [
            (16, 2, 128, 5003, 2), (16, 2, 128, 5003, 8), (16, 2, 128, 5003, 9),
            (16, 2, 128, 70_001, 16), (8, 1, 64, 1024, 3), (32, 1, 128, 3001, 8),
        ],
        [false, true])
    func causalKernelMatchesSDPA(
        shape: (group: Int, kvHeads: Int, width: Int, keys: Int, tokens: Int), splits: Bool
    ) throws {
        MLXRandom.seed(UInt64(shape.keys + shape.group + shape.tokens))
        let heads = shape.group * shape.kvHeads
        let queries = (MLXRandom.normal([2, heads, shape.tokens, shape.width]) * 3)
            .asType(.bfloat16)
        let keys = MLXRandom.normal([2, shape.kvHeads, shape.keys, shape.width]).asType(.bfloat16)
        let direction = queries.reshaped(2, shape.kvHeads, shape.group * shape.tokens, shape.width)
            .mean(axis: 2)
        keys[0..., 0..., shape.keys - 1, 0...] = (direction * 4).asType(.bfloat16)
        let values = MLXRandom.normal([2, shape.kvHeads, shape.keys, shape.width])
            .asType(.bfloat16)
        let scale = 1 / Float(shape.width).squareRoot()
        let mask = createCausalMask(n: shape.tokens, offset: shape.keys - shape.tokens)
        let wanted = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: .array(mask))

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
                mainCount: mainRows, tailKeys: keyParts.tail, tailValues: valueParts.tail,
                keyCount: shape.keys, scale: scale)
        } else {
            actual = GroupedDecodeAttentionKernel.attention(
                queries: queries, keys: keys, values: values, keyCount: shape.keys, scale: scale)
        }
        #expect(actual.shape == wanted.shape)
        #expect(actual.dtype == .bfloat16)
        let top = abs(wanted.asType(.float32)).max().item(Float.self)
        #expect(top > 0.1)
        // Each query token separately, so that an error in one token shows.
        for token in 0 ..< shape.tokens {
            #expect(
                Self.maxDifference(actual[0..., 0..., token], wanted[0..., 0..., token])
                    <= top * 2e-2, "query token \(token)")
        }
    }

    /// The verify pass of a sliding layer: the ring returns the last `window + tokens - 1` keys
    /// in time order, thus query token `l` sees keys `l` to `window + l - 1`. The first key has
    /// the largest score of every query row, and only query token 0 sees it.
    @Test(
        "The kernel gives the sliding-window attention of the MLX SDPA for a few query tokens",
        arguments: [(16, 2, 128, 2), (16, 2, 128, 8), (16, 2, 128, 16), (8, 1, 64, 5)])
    func windowedKernelMatchesSDPA(shape: (group: Int, kvHeads: Int, width: Int, tokens: Int))
        throws
    {
        MLXRandom.seed(UInt64(shape.group * 100 + shape.tokens))
        let window = 1100
        let keyCount = window + shape.tokens - 1
        let heads = shape.group * shape.kvHeads
        let queries = (MLXRandom.normal([1, heads, shape.tokens, shape.width]) * 3)
            .asType(.bfloat16)
        let keys = MLXRandom.normal([1, shape.kvHeads, keyCount, shape.width]).asType(.bfloat16)
        let direction = queries.reshaped(1, shape.kvHeads, shape.group * shape.tokens, shape.width)
            .mean(axis: 2)
        keys[0..., 0..., 0, 0...] = (direction * 4).asType(.bfloat16)
        let values = MLXRandom.normal([1, shape.kvHeads, keyCount, shape.width])
            .asType(.bfloat16)
        let scale = 1 / Float(shape.width).squareRoot()
        let mask = createCausalMask(
            n: shape.tokens, offset: keyCount - shape.tokens, windowSize: window)
        let wanted = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: .array(mask))

        #expect(
            GroupedDecodeAttentionKernel.canRun(
                queries: queries, keys: keys, values: values, keyCount: keyCount))
        let actual = GroupedDecodeAttentionKernel.attention(
            queries: queries, keys: keys, values: values, keyCount: keyCount, scale: scale,
            window: window)
        #expect(actual.shape == wanted.shape)
        let top = abs(wanted.asType(.float32)).max().item(Float.self)
        #expect(top > 0.1)
        for token in 0 ..< shape.tokens {
            #expect(
                Self.maxDifference(actual[0..., 0..., token], wanted[0..., 0..., token])
                    <= top * 2e-2, "query token \(token)")
        }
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

    @Test("A tail cache recovers a prefix by a trim, so a cache checkpoint takes it")
    func tailCacheCheckpointsByTrim() {
        let leaves = KVCacheTree.leaves(in: [TailBufferKVCache()], includingAuxiliary: true)
        #expect(leaves.count == 1)
        #expect(leaves.first?.checkpointStrategy == .trim)
    }

    /// A verify pass writes its rows and then trims the rejected ones. The rows go into the main
    /// buffer after the tail rows, so the SDPA of MLX reads all the keys as one view. A trim
    /// only lowers the row count: a slice of the main buffer would be a view that each later
    /// write and attention call copies whole.
    @Test("A verify write goes into the spare rows of the main buffer, and a trim keeps them")
    func verifyRowsGoIntoTheMainBuffer() throws {
        let cache = TailBufferKVCache()
        let simple = KVCacheSimple()
        MLXRandom.seed(7)
        func write(_ count: Int) -> TailBufferKVParts {
            let rows = MLXRandom.normal([1, 2, count, 8]).asType(.bfloat16)
            _ = simple.update(keys: rows, values: rows)
            return cache.append(keys: rows, values: rows)
        }
        _ = write(1000)
        for _ in 0 ..< 5 { _ = write(1) }
        let capacity = TailBufferKVCache.mainGrowthRows
        let parts = write(8)
        #expect(parts.tailCount == 0)
        #expect(parts.mainCount == 1013)
        #expect(parts.keys.dim(2) == capacity)
        let main = parts.mainRows
        let wanted = try #require(simple.currentKeyValues())
        #expect(main.keys.dim(2) == 1013)
        #expect(Self.maxDifference(main.keys, wanted.keys) == 0)

        #expect(cache.trim(7) == 7)
        #expect(simple.trim(7) == 7)
        let after = write(8)
        #expect(after.mainCount == 1014)
        #expect(after.keys.dim(2) == capacity)
        let afterWanted = try #require(simple.currentKeyValues())
        #expect(Self.maxDifference(after.mainRows.keys, afterWanted.keys) == 0)

        // A write past the capacity grows the main buffer to the next multiple.
        let grown = write(capacity)
        #expect(grown.mainCount == 1014 + capacity)
        #expect(grown.keys.dim(2) == 2 * capacity)
        let grownWanted = try #require(simple.currentKeyValues())
        #expect(Self.maxDifference(grown.mainRows.values, grownWanted.values) == 0)
    }

    @Test("The kernel refuses the calls it does not read")
    func kernelRefusesOtherShapes() {
        let keys = MLXArray.zeros([1, 2, 2048, 128], dtype: .bfloat16)
        func canRun(_ queries: MLXArray, keyCount: Int = 2048) -> Bool {
            GroupedDecodeAttentionKernel.canRun(
                queries: queries, keys: keys, values: keys, keyCount: keyCount)
        }
        #expect(canRun(MLXArray.zeros([1, 32, 1, 128], dtype: .bfloat16)))
        // 16 query tokens of 16 heads for each KV head: 256 query rows.
        #expect(canRun(MLXArray.zeros([1, 32, 16, 128], dtype: .bfloat16)))
        // 17 query tokens, 272 query rows, 6 query rows, float32, too few keys.
        #expect(!canRun(MLXArray.zeros([1, 32, 17, 128], dtype: .bfloat16)))
        #expect(
            !GroupedDecodeAttentionKernel.canRun(
                queries: MLXArray.zeros([1, 32, 9, 128], dtype: .bfloat16),
                keys: keys[0..., ..<1], values: keys[0..., ..<1], keyCount: 2048))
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
