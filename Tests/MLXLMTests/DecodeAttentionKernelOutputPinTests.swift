// Copyright © 2026 Apple Inc.
//
// The output of ``DecodeAttentionKernel`` at the Qwen3.8 decode shape, pinned
// bit for bit.
//
// The kernel picks the number of head groups of each call from the head
// shape. The Qwen3.8 shape (24 query heads, 4 KV heads, a head width of 256)
// keeps the 2 head groups of the kernel that it had before that choice, thus
// its threadgroup layout, its order of sums and its output bits. These tests
// hold the SHA-256 digest of the output bytes that the kernel gave BEFORE the
// head group count became a choice.

import CryptoKit
import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite(.serialized)
struct DecodeAttentionKernelOutputPinTests {

    /// The pinned shape: one Qwen3.8 decode step over a cache slice whose
    /// last block is shorter than the others.
    private static let pinnedCase = AttentionKernelCase.qwen38(
        queries: 1, keys: 3001, capacity: 3072)

    /// The random operands of this suite, from its own seeds.
    private static let random = AttentionKernelRandomOperands(
        queries: 20_261_222, keys: 20_261_223, values: 20_261_224)

    /// The dtypes of the pinned outputs.
    static let dtypes = AttentionKernelTolerance.dtypes

    /// The digest (see ``digest(of:)``) of the kernel output of ``pinnedCase``
    /// in each dtype of ``dtypes``, as the kernel of 2 fixed head groups wrote
    /// it.
    static let pinnedDigests = [
        "16e1eb43cc88e893c66eb2be6e9d392af7d35671a3addc201c913e102fbbe901",
        "11831d10075a807e932d9c1989b90b397c094f21728ab9d8fc18bb6425ed6ed3",
        "4bdc9e9fbdd1d67fd399c2ec0a9966c734eade1659109495b14699a51962f98c",
    ]

    /// Gives the lowercase hexadecimal SHA-256 digest of the dtype, the shape
    /// and the bytes of an array.
    ///
    /// - Parameter array: The array to read.
    /// - Returns: The digest.
    private static func digest(of array: MLXArray) -> String {
        var hasher = SHA256()
        hasher.update(data: Data("\(array.dtype):\(array.shape)\n".utf8))
        hasher.update(data: array.asData(access: .copy).data)
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// The Qwen3.8 shape gives the output bytes of the kernel of 2 fixed head
    /// groups, in each dtype.
    @Test(arguments: zip(dtypes, pinnedDigests))
    func theQwen38ShapeKeepsItsOutputBits(dtype: DType, pinnedDigest: String) {
        let operands = Self.random.operands(Self.pinnedCase, dtype: dtype)

        let output = DecodeAttentionKernel.attention(
            queries: operands.queries, keys: operands.keys, values: operands.values,
            scale: operands.scale)

        #expect(Self.digest(of: output) == pinnedDigest)
    }
}
