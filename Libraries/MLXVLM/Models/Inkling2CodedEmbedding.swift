// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The token embeddings in tiers: rows of 4 or of 3 bits, trellis-coded rows, and a few plain rows.
///
/// Unlike the matrices, a row lies in one piece, so a lookup reads its own bytes only.
final class Inkling2CodedEmbedding: Module, UnaryLayer {
    /// The tier of a token.
    enum Tier: UInt8 {
        case fourBit = 0
        case threeBit = 1
        case trellis = 2
        case plain = 3
    }

    let rotation: Inkling2CodedRotation
    /// uint8 `[V]`: the ``Tier`` of each token, and uint32 `[V]`: its row there.
    let tierOfToken: MLXArray
    let rowOfToken: MLXArray
    /// uint8 `[rows, D / 2]`, the levels of two weights a byte, first weight in the low bits, and
    /// one float16 scale for each 128 weights.
    let fourBit: MLXArray
    let fourBitScales: MLXArray
    /// uint8 `[rows, 3 * D / 8]`, the levels as one little-endian bit stream, and the scales.
    let threeBit: MLXArray
    let threeBitScales: MLXArray
    /// uint8 `[rows, rings, 126]`: each ring 144 steps of 7 bits, first step in the highest bits,
    /// and float16 `[rows]`, one scale a row.
    let trellis: MLXArray
    let trellisScales: MLXArray
    let codewords: MLXArray
    /// float32 `[rows, D]`, in the basis of the outputs.
    let plain: MLXArray

    private let dtype: DType
    private static let levels = Inkling2ConstantBox(
        MLXArray(Inkling2LevelFormat.fourBit.levels + Inkling2LevelFormat.threeBit.levels))

    /// - Parameters:
    ///   - tokens: the tier and the row of each token.
    ///   - fourBit: the rows and the scales, as are `threeBit` and `trellis`.
    ///   - dtype: the type of the embeddings.
    init(
        rotation: Inkling2CodedRotation, tokens: (tier: MLXArray, row: MLXArray),
        fourBit: (rows: MLXArray, scales: MLXArray), threeBit: (rows: MLXArray, scales: MLXArray),
        trellis: (rows: MLXArray, scales: MLXArray), codewords: MLXArray, plain: MLXArray,
        dtype: DType
    ) {
        self.rotation = rotation
        (tierOfToken, rowOfToken) = tokens
        (self.fourBit, fourBitScales) = fourBit
        (self.threeBit, threeBitScales) = threeBit
        (self.trellis, trellisScales) = trellis
        self.codewords = codewords
        self.plain = plain
        self.dtype = dtype
        super.init()
        freeze()
    }

    func callAsFunction(_ tokens: MLXArray) -> MLXArray {
        let flat = tokens.reshaped(-1).asType(.uint32)
        let width = plain.dim(1)
        let coded = Self.kernel(
            [
                flat, tierOfToken, rowOfToken, fourBit, fourBitScales, threeBit, threeBitScales,
                trellis, trellisScales, codewords, Self.levels.value, inkling2TrellisUnit,
            ],
            template: [("D", width)],
            grid: (width / Inkling2TrellisFormat.codewordWidth, flat.size, 1),
            threadGroup: (metalSimdWidth, 1, 1),
            outputShapes: [[flat.size, width]], outputDTypes: [.float32])[0]
        let tier = tierOfToken.take(flat)
        let isPlain = tier .== Tier.plain.rawValue
        let plainRows = plain.take(
            which(isPlain, rowOfToken.take(flat), MLXArray(UInt32(0))), axis: 0)
        return which(
            isPlain.expandedDimensions(axis: 1), plainRows.asType(dtype),
            rotation.inverse(coded, outputDType: dtype)
        ).reshaped(tokens.shape + [width])
    }

    /// One thread for each run of four weights of a token, in the basis of the coded rows.
    private static let kernel = MLXFast.metalKernel(
        name: "inkling2_coded_embedding",
        inputNames: [
            "tokens", "tiers", "rows", "four", "four_scales", "three", "three_scales", "coded",
            "coded_scales", "codewords", "levels", "unit",
        ],
        outputNames: ["out"],
        source: """
            constexpr uint RING_STEPS = 144;
            constexpr uint RING_BYTES = 126;
            const uint step = thread_position_in_grid.x;
            const uint i = thread_position_in_grid.y;
            const uint token = tokens[i];
            const size_t row = rows[token];
            const uint run = step / 32;
            float4 weights = 0.0f;
            switch (tiers[token]) {
                case 0: {
                    const device uchar* b = four + row * (D / 2) + 2 * step;
                    weights = float4(
                        levels[b[0] & 15], levels[b[0] >> 4], levels[b[1] & 15], levels[b[1] >> 4])
                        * float(four_scales[row * (D / 128) + run]);
                    break;
                }
                case 1: {
                    const device uchar* b = three + row * (3 * D / 8) + 3 * step / 2;
                    const uint codes = (b[0] | uint(b[1]) << 8) >> (step % 2 * 4);
                    for (int c = 0; c < 4; c++) {
                        weights[c] = levels[16 + ((codes >> (3 * c)) & 7)];
                    }
                    weights *= float(three_scales[row * (D / 128) + run]);
                    break;
                }
                case 2: {
                    const device uchar* ring =
                        coded + (row * (D / 576) + step / RING_STEPS) * RING_BYTES;
                    const uint end = 7 * (step % RING_STEPS + 1);
                    const uint start = (end + 8 * RING_BYTES - 16) % (8 * RING_BYTES);
                    const uint b = start / 8;
                    const uint bits = uint(ring[b]) << 16
                        | uint(ring[(b + 1) % RING_BYTES]) << 8 | ring[(b + 2) % RING_BYTES];
                    weights = trellis_weights<float>(ushort(bits >> (8 - start % 8)), codewords)
                        * float(coded_scales[row]) * unit[0];
                    break;
                }
                default: break;
            }
            for (int c = 0; c < 4; c++) {
                out[size_t(i) * D + 4 * step + c] = weights[c];
            }
            """,
        header: inkling2TrellisCodewordHeader)
}
