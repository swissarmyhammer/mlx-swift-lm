// Copyright © 2026 Apple Inc.

import MLX
import Testing

@testable import MLXGuidedGeneration

/// The grammar mask array equals the per-token reference expansion, bit for bit.
@Suite
struct BitmaskExpansionTests {

    /// The token bits one packed mask word holds.
    private static let bitsPerWord = UInt32.bitWidth

    /// The logit width of Qwen4, the widest vocabulary in use.
    private static let qwen4LogitWidth = 248_320

    /// One mask shape to expand: the word pattern, the valid bits, and the logit width.
    struct Shape: CustomTestStringConvertible, Sendable {
        /// What the shape exercises.
        let name: String
        /// The packed mask words, enough for `maskBitCount` bits.
        let words: [UInt32]
        /// The number of valid bits in the mask (the grammar vocabulary).
        let maskBitCount: Int
        /// The logit width of the mask array.
        let totalCount: Int

        var testDescription: String { name }
    }

    /// Words with a varied bit pattern: a multiplicative hash of the word index.
    private static func scrambledWords(bitCount: Int) -> [UInt32] {
        let goldenRatioMultiplier: UInt32 = 0x9E37_79B9
        return (0 ..< wordCount(bitCount)).map { index in
            UInt32(truncatingIfNeeded: index + 1) &* goldenRatioMultiplier
        }
    }

    /// Words with every bit equal to `bit`.
    private static func uniformWords(bitCount: Int, bit: Bool) -> [UInt32] {
        [UInt32](repeating: bit ? .max : 0, count: wordCount(bitCount))
    }

    private static func wordCount(_ bitCount: Int) -> Int {
        (bitCount + bitsPerWord - 1) / bitsPerWord
    }

    static let shapes: [Shape] = [
        Shape(
            name: "scrambled, width not a multiple of 32",
            words: scrambledWords(bitCount: 1_001), maskBitCount: 1_001, totalCount: 1_001),
        Shape(
            name: "scrambled, width a multiple of 32",
            words: scrambledWords(bitCount: 256), maskBitCount: 256, totalCount: 256),
        Shape(
            name: "scrambled, logits wider than the vocabulary",
            words: scrambledWords(bitCount: 100), maskBitCount: 100, totalCount: 157),
        Shape(
            name: "scrambled, vocabulary wider than the logits",
            words: scrambledWords(bitCount: 157), maskBitCount: 157, totalCount: 100),
        Shape(
            name: "all ones, bits past the vocabulary set",
            words: uniformWords(bitCount: 70, bit: true), maskBitCount: 70, totalCount: 96),
        Shape(
            name: "all zeros",
            words: uniformWords(bitCount: 70, bit: false), maskBitCount: 70, totalCount: 96),
        Shape(
            name: "scrambled, Qwen4 width",
            words: scrambledWords(bitCount: qwen4LogitWidth), maskBitCount: qwen4LogitWidth,
            totalCount: qwen4LogitWidth),
    ]

    /// The per-token expansion `bitmaskToMLXArray` ran before it moved to the GPU.
    private static func referenceMask(_ shape: Shape) -> [Float] {
        var floats = [Float](repeating: -.infinity, count: shape.totalCount)
        for index in 0 ..< min(shape.maskBitCount, shape.totalCount) {
            let word = shape.words[index / bitsPerWord]
            if (word >> UInt32(index % bitsPerWord)) & 1 == 1 {
                floats[index] = 0
            }
        }
        return floats
    }

    @Test(arguments: shapes)
    func maskArrayEqualsReferenceExpansion(_ shape: Shape) {
        let mask = shape.words.withUnsafeBufferPointer { buffer in
            GuidedGenerationLoop.bitmaskToMLXArray(
                buffer.baseAddress!, maskBitCount: shape.maskBitCount,
                totalCount: shape.totalCount)
        }
        #expect(mask.asArray(Float.self) == Self.referenceMask(shape))
    }

    @Test
    func maskArrayIsOneDimensionalFloat32OfTheLogitWidth() {
        let shape = Self.shapes[0]
        let mask = shape.words.withUnsafeBufferPointer { buffer in
            GuidedGenerationLoop.bitmaskToMLXArray(
                buffer.baseAddress!, maskBitCount: shape.maskBitCount,
                totalCount: shape.totalCount)
        }
        #expect(mask.dtype == .float32 && mask.shape == [shape.totalCount])
    }
}
