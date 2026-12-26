// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// The level kernels against a decoder that follows the format one weight at a time.
@Suite(.serialized)
struct Inkling2LevelKernelTests {

    private static let rows = 64
    private static let columns = 512

    /// Random bytes and scales as a matrix of `format`, and its weights, decoded on the CPU.
    private static func matrix(
        _ format: Inkling2LevelFormat, using generator: inout SeededGenerator
    ) throws -> (matrix: Inkling2LevelMatrix, decoded: MLXArray) {
        let bytes: [UInt8] = (0 ..< rows * columns * format.bits / 8).map { _ in
            .random(in: .min ... .max, using: &generator)
        }
        let runs = columns / format.scaleColumns
        let scales = (0 ..< rows * runs).map { _ in
            Float16.random(in: 0.01 ... 0.05, using: &generator)
        }
        let low = format == .fourBit ? 4 : format.bits - 1
        let planeColumns = 128 / low
        // Two planes of 32 rows of 16 bytes, and one bit a weight for the split formats.
        let tileBytes = 32 * 2 * planeColumns * format.bits / 8
        var weights: [Float] = []
        for row in 0 ..< rows {
            let (band, line) = row.quotientAndRemainder(dividingBy: 32)
            for column in 0 ..< columns {
                let (tile, place) = column.quotientAndRemainder(dividingBy: 2 * planeColumns)
                let start = (band * columns / (2 * planeColumns) + tile) * tileBytes
                func bits(_ count: Int, at bit: Int, from byte: Int) -> Int {
                    Int(bytes[start + byte + bit / 8]) >> (bit % 8) & (1 << count - 1)
                }
                let (plane, weight) = place.quotientAndRemainder(dividingBy: planeColumns)
                var code = bits(low, at: weight * low, from: plane * 512 + line * 16)
                if format != .fourBit {
                    code |= bits(1, at: place, from: 1024 + line * planeColumns / 4) << low
                }
                let scale = scales[(band * runs + column / format.scaleColumns) * 32 + line]
                weights.append(format.levels[code] * Float(scale))
            }
        }
        let matrix = try #require(
            Inkling2LevelMatrix(
                columns: columns,
                payload: MLXArray(Data(bytes), [bytes.count / 4], dtype: .uint32),
                scales: MLXArray(scales)))
        return (matrix, MLXArray(weights, [rows, columns]))
    }

    @Test(
        "A product with a level matrix computes what its decoded weights compute",
        arguments: Inkling2LevelFormat.allCases)
    func products(format: Inkling2LevelFormat) throws {
        var generator = SeededGenerator(seed: 5)
        let (matrix, decoded) = try Self.matrix(format, using: &generator)
        #expect(matrix.format == format)
        #expect(matrix.rows == Self.rows)
        let x = randomArray([3, Self.columns], using: &generator)
        let factor = randomArray([Self.rows, 32], using: &generator).asType(.float16)
        let inputs = randomArray([3, 32], using: &generator)
        let plain = matmul(x, decoded.T)
        let corrected = plain + matmul(inputs, factor.asType(.float32).T)

        // The levels are 16 bits wide, so 32-bit sums keep their rounding.
        #expect(codedError(matrix.products(x, outputDType: .float32), plain) < 1e-3)
        #expect(
            codedError(matrix.products(x.asType(.float16), outputDType: .bfloat16), plain) < 1e-2)
        #expect(
            codedError(
                matrix.products(x, correction: (factor, inputs), outputDType: .float32), corrected)
                < 1e-3)
    }

    @Test("A level matrix unpacks to its decoded weights", arguments: Inkling2LevelFormat.allCases)
    func unpacked(format: Inkling2LevelFormat) throws {
        var generator = SeededGenerator(seed: 6)
        let (matrix, decoded) = try Self.matrix(format, using: &generator)
        #expect(matrix.unpacked().shape == decoded.shape)
        #expect(codedError(matrix.unpacked(), decoded) < 1e-3)
    }

    @Test(
        "Each level is the mean of a normal variable over the values that round to it",
        arguments: Inkling2LevelFormat.allCases)
    func levels(format: Inkling2LevelFormat) {
        let levels = format.levels.map(Double.init)
        let borders =
            [-Double.infinity] + zip(levels, levels.dropFirst()).map { ($0 + $1) / 2 }
            + [.infinity]
        func density(_ x: Double) -> Double { exp(-x * x / 2) / (2 * .pi).squareRoot() }
        func below(_ x: Double) -> Double { erfc(-x / 2.0.squareRoot()) / 2 }
        for (level, (low, high)) in zip(levels, zip(borders, borders.dropFirst())) {
            let mean = (density(low) - density(high)) / (below(high) - below(low))
            #expect(abs(mean - level) < 1e-6)
        }
        #expect(levels.count == 1 << format.bits)
    }

    @Test("A payload that no format has makes no matrix")
    func unknownPayload() {
        #expect(
            Inkling2LevelMatrix(
                columns: 256, payload: MLXArray.zeros([512], dtype: .uint32),
                scales: MLXArray.zeros([64], dtype: .float16)) == nil)
    }
}
