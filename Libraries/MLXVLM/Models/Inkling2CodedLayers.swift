// Copyright © 2026 Apple Inc.
//
// Layers whose weights stay in the packed form of the checkpoint: the projections and the head.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// How a layer multiplies its coded weights.
///
/// A coded kernel decodes the weights again for every input row. Past some rows it is faster to
/// decode a matrix one time into a buffer that lives for one product, and to multiply that.
enum Inkling2CodedPath {
    /// The most rows that multiply the packed bytes directly, where both ways take about the same
    /// time. Neural accelerators multiply the decoded matrices faster, so decoding pays earlier
    /// there.
    static let maximumDirectRows = inkling2HasNeuralAccelerators ? 160 : 192

    /// The experts whose matrices are decoded at a time. With fewer the GPU waits more often, and
    /// with more the matrices leave its cache before they are multiplied.
    static let unpackedExperts = 8

    /// `count` slots of a call of `rows` rows, filled up to a whole multiple of an eighth of the
    /// rows. The batches then take buffers of a few sizes, which MLX uses again: it keeps a freed
    /// buffer for a request of its size, and would otherwise keep gigabytes that nothing asks for.
    static func filled(_ count: Int, rows: Int) -> Int {
        let unit = max(rows / 8, 1)
        return (count + unit - 1) / unit * unit
    }

    static func unpacks(rows: Int) -> Bool { rows > maximumDirectRows }
}

/// A layer whose rows have the same bits whatever the other rows of the call are, up to the rows
/// of a speculative verify pass.
protocol Inkling2RowwiseLayer: UnaryLayer {}

// MARK: - Projections

/// A term `factor · inputs` added to a coded matrix, in the basis of the inputs: float16
/// `[rows, R]` and `[R, columns]`.
final class Inkling2LowRankTerm: Module {
    let factor: MLXArray
    let inputs: MLXArray

    init(factor: MLXArray, inputs: MLXArray) {
        self.factor = factor
        self.inputs = inputs
        super.init()
    }
}

/// A linear projection over an ``Inkling2LevelMatrix``. Its ``weight`` is the packed payload.
final class Inkling2CodedLinear: Linear, Inkling2RowwiseLayer {
    let matrix: Inkling2LevelMatrix
    let rotation: Inkling2CodedRotation
    let correction: Inkling2LowRankTerm?

    init(
        matrix: Inkling2LevelMatrix, rotation: Inkling2CodedRotation,
        correction: Inkling2LowRankTerm?
    ) {
        self.matrix = matrix
        self.rotation = rotation
        self.correction = correction
        super.init(weight: matrix.payload, bias: nil)
        freeze()
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        self(x, rotated: rotation(x))
    }

    /// The projection of `x`, whose rotation the caller shares with other projections of `x`.
    func callAsFunction(_ x: MLXArray, rotated: MLXArray) -> MLXArray {
        let rows = x.size / matrix.columns
        let correction = correction.map {
            (
                factor: $0.factor,
                inputs: rowwiseMatmul(
                    x.asType(rotated.dtype), $0.inputs.asType(rotated.dtype).T
                )
                .reshaped(rows, -1)
            )
        }
        let product: MLXArray
        if Inkling2CodedPath.unpacks(rows: rows) {
            let coded = matmul(
                rotated.reshaped(rows, matrix.columns), matrix.unpacked().T)
            product =
                correction.map { coded + matmul($0.inputs, $0.factor.T.asType(coded.dtype)) }
                ?? coded
        } else {
            product = matrix.products(rotated, correction: correction, outputDType: x.dtype)
        }
        return product.asType(x.dtype).reshaped(Array(x.shape.dropLast()) + [matrix.rows])
    }
}

/// The rotations of the inputs of one step, one for each distinct input.
struct Inkling2RotatedInputs {
    private var rotated: [(input: MLXArray, output: MLXArray)] = []

    /// The projection of `x` by `layer`, over a rotation of `x` that earlier projections share.
    /// The layers that read one input all have its basis.
    mutating func project(_ x: MLXArray, by layer: Inkling2CodedLinear) -> MLXArray {
        if let known = rotated.first(where: { $0.input === x }) {
            return layer(x, rotated: known.output)
        }
        let output = layer.rotation(x)
        rotated.append((x, output))
        return layer(x, rotated: output)
    }
}

// MARK: - Head

/// The vocabulary projection in tiers: frequent tokens in 4 and in 3 bits, the others
/// trellis-coded, and a few control tokens as plain rows.
///
/// It always multiplies the packed bytes: decoded, the head would take more memory than several
/// layers, and only the last position of a prompt reads it.
final class Inkling2CodedHead: Module, Inkling2RowwiseLayer {
    let rotation: Inkling2CodedRotation
    /// The tiers of coded rows with 4 and with 3 bits.
    let fourBit: Inkling2LevelMatrix
    let threeBit: Inkling2LevelMatrix
    let trellis: Inkling2TrellisMatrices
    /// Rows in the basis of the inputs, float16 `[rows, D]`.
    let plain: MLXArray
    /// uint32 `[V]`: the row of each token, counted through the tiers in the order above.
    let rowOfToken: MLXArray

    init(
        rotation: Inkling2CodedRotation, fourBit: Inkling2LevelMatrix,
        threeBit: Inkling2LevelMatrix, trellis: Inkling2TrellisMatrices, plain: MLXArray,
        rowOfToken: MLXArray
    ) {
        self.rotation = rotation
        self.fourBit = fourBit
        self.threeBit = threeBit
        self.trellis = trellis
        self.plain = plain
        self.rowOfToken = rowOfToken
        super.init()
        freeze()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let rows = x.reshaped(-1, x.dim(-1))
        let rotated = rotation(rows)
        let logits = concatenated(
            [
                fourBit.products(rotated, outputDType: x.dtype),
                threeBit.products(rotated, outputDType: x.dtype),
                trellis.products(rotated, outputDType: x.dtype),
                rowwiseMatmul(rows, plain.asType(x.dtype).T).squeezed(axis: 1),
            ], axis: -1)
        return logits.take(rowOfToken, axis: -1)
            .reshaped(Array(x.shape.dropLast()) + [rowOfToken.dim(0)])
    }
}
