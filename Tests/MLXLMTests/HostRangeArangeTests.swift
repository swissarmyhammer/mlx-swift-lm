// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

/// `MLXArray(a ..< b)` builds its array on the host, at about 50 ns per element, so the
/// index ranges that grow with the context (MiniMaxM3 indexer positions and blocks, GlmOcr
/// and Qwen-VL position ids, the causal and window masks of the quantized and rotating KV
/// caches, the ArraysCache padding mask) now come from `MLXArray.arange(_, _, dtype: .int32)`
/// (task ^w3rhteg). These tests pin that the two builds are bit-exact: the same dtype, the
/// same shape and the same values, for an `Int32` range and for an `Int` range (which
/// `MLXArray` stores as `int32`), at the shapes the call sites use, and through the
/// arithmetic the call sites apply to them.
@Suite
struct HostRangeArangeTests {

    /// `(start, stop)` pairs at the shapes of the call sites: empty, a decode step, an MTP
    /// verify, a prefill chunk at an offset, MiniMaxM3 block counts (128-token blocks) and key
    /// lengths up to 90k, and a rotating-cache window.
    static let ranges: [(Int, Int)] = [
        (0, 0), (0, 1), (17, 17), (89_999, 90_000), (90_000, 90_004),
        (0, 4), (0, 16), (32_768, 33_280), (4_093, 4_097),
        (0, 704), (0, 705), (0, 2_048), (0, 4_096), (0, 30_000), (0, 90_000),
    ]

    private func assertIdentical(_ actual: MLXArray, _ expected: MLXArray) {
        #expect(actual.dtype == expected.dtype)
        #expect(actual.shape == expected.shape)
        #expect(arrayEqual(actual, expected).item(Bool.self))
    }

    @Test("arange equals the host-built Int32 range: dtype, shape, values")
    func int32Ranges() {
        for (start, stop) in Self.ranges {
            let built = MLXArray(Int32(start) ..< Int32(stop))
            #expect(built.dtype == .int32)
            assertIdentical(MLXArray.arange(start, stop, dtype: .int32), built)
            if start == 0 {
                assertIdentical(MLXArray.arange(stop, dtype: .int32), built)
            }
        }
    }

    @Test("arange equals the host-built Int range, which MLXArray stores as int32")
    func intRanges() {
        for (start, stop) in Self.ranges {
            let built = MLXArray(start ..< stop)
            #expect(built.dtype == .int32)
            assertIdentical(MLXArray.arange(start, stop, dtype: .int32), built)
            assertIdentical(
                MLXArray.arange(stop - start, dtype: .int32),
                MLXArray(0 ..< (stop - start)).asType(.int32))
        }
    }

    @Test("MiniMaxM3 indexer: causal token and block masks are identical")
    func miniMaxIndexerMasks() {
        let blockSize = 128
        for (qStart, L, totalLen) in [(0, 1, 1), (4_095, 1, 4_096), (90_000, 4, 90_004)] {
            let numBlocks = (totalLen + blockSize - 1) / blockSize
            let qOld = MLXArray(Int32(qStart) ..< Int32(qStart + L))
            let kOld = MLXArray(Int32(0) ..< Int32(totalLen))
            let bOld = MLXArray(Int32(0) ..< Int32(numBlocks))
            let qNew = MLXArray.arange(qStart, qStart + L, dtype: .int32)
            let kNew = MLXArray.arange(totalLen, dtype: .int32)
            let bNew = MLXArray.arange(numBlocks, dtype: .int32)

            assertIdentical(
                kNew.reshaped(1, totalLen) .<= qNew.reshaped(L, 1),
                kOld.reshaped(1, totalLen) .<= qOld.reshaped(L, 1))
            assertIdentical(
                bNew.reshaped(1, numBlocks) .<= qNew.floorDivide(blockSize).reshaped(L, 1),
                bOld.reshaped(1, numBlocks) .<= qOld.floorDivide(blockSize).reshaped(L, 1))
            assertIdentical(kNew.floorDivide(blockSize), kOld.floorDivide(blockSize))
        }
    }

    @Test("KV-cache masks: quantized causal and rotating window masks are identical")
    func kvCacheMasks() {
        for (qL, kL) in [(1, 1), (4, 4_100), (512, 33_280)] {
            assertIdentical(
                MLXArray.arange(qL, dtype: .int32) + MLXArray(kL - qL),
                MLXArray(0 ..< qL) + MLXArray(kL - qL))
        }
        for (count, windowSize) in [(4_097, 4_096), (1_025, 512)] {
            assertIdentical(
                MLXArray.arange(count, dtype: .int32) .>= (count - windowSize),
                MLXArray(0 ..< count) .>= (count - windowSize))
            assertIdentical(
                MLXArray.arange(count, dtype: .int32) .>= Int32(count - windowSize),
                MLXArray(0 ..< Int32(count)) .>= Int32(count - windowSize))
        }
    }
}
