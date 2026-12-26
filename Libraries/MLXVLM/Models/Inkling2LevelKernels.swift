// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Format

/// Matrices whose weights are Lloyd-Max levels of the normal distribution, times a scale.
///
/// A matrix is stored in bands of 32 rows. A band is a run of planes, and a plane holds 16 bytes
/// for each of its rows: the low bits of the codes, first weight in the lowest bits. The 4-bit
/// format is nothing but such planes of 32 weights a row. The others keep the highest bit apart:
/// after each two planes comes a plane with one bit a weight, first weight in the lowest bit.
///
/// The scales follow the bands: for each run of ``scaleColumns`` weights, one scale a row.
enum Inkling2LevelFormat: Int, CaseIterable, Sendable {
    /// 2 low bits, 64 weights a plane row, and a high bit.
    case threeBit = 3
    /// 4 low bits, 32 weights a plane row.
    case fourBit = 4
    /// 4 low bits, 32 weights a plane row, and a high bit.
    case fiveBit = 5

    static let bandRows = 32

    var bits: Int { rawValue }

    /// Weights in a row that share a scale.
    var scaleColumns: Int { self == .fiveBit ? 64 : 128 }

    /// The levels of the upper half, ascending. The lower half mirrors them.
    var upperLevels: [Float] {
        switch self {
        case .threeBit: [0.24509418, 0.756005287, 1.34390926, 2.15194559]
        case .fourBit:
            [
                0.128395036, 0.388048291, 0.656759143, 0.942340434, 1.25623119, 1.6180464,
                2.06901717, 2.73258948,
            ]
        case .fiveBit:
            [
                0.0658896565, 0.198051825, 0.331378311, 0.466699511, 0.604933619, 0.747135699,
                0.894565105, 1.0487833, 1.21180439, 1.38634038, 1.57622802, 1.78723323,
                2.02872849, 2.31773949, 2.69111967, 3.26073241,
            ]
        }
    }

    /// All levels, ascending: the weight of each code.
    var levels: [Float] { upperLevels.reversed().map { -$0 } + upperLevels }

    /// The levels of two neighbours at once, float16 `[4^bits, 2]` as uint32 words. The index is
    /// the low bits of both codes, first code lowest, and above them their high bits.
    fileprivate var pairs: MLXArray {
        let levels = levels.map { Float16($0) }
        let low = self == .fourBit ? bits : bits - 1
        let words = (0 ..< 1 << (2 * bits)).map { index -> UInt32 in
            func bitPattern(_ place: Int) -> UInt32 {
                let code =
                    index >> (place * low) & (1 << low - 1)
                    | (index >> (2 * low + place) & 1) << low
                return UInt32(levels[code].bitPattern)
            }
            return bitPattern(0) | bitPattern(1) << 16
        }
        return MLXArray(words)
    }
}

/// A matrix in an ``Inkling2LevelFormat``, read in place.
final class Inkling2LevelMatrix: Module {
    let format: Inkling2LevelFormat
    let rows: Int
    let columns: Int
    /// The packed bytes as uint32 words.
    let payload: MLXArray
    /// float16, `[band, run of columns, row of the band]` in one dimension.
    let scales: MLXArray

    private let pairs: Inkling2ConstantBox

    /// The matrix of `payload`. The bits for each scale tell the format, and so the rows. It is
    /// `nil` when no format has them.
    init?(columns: Int, payload: MLXArray, scales: MLXArray) {
        guard
            let format = Inkling2LevelFormat.allCases.first(where: {
                $0.bits * $0.scaleColumns * scales.size == payload.nbytes * 8
            }),
            columns.isMultiple(of: Inkling2LevelKernels.simdgroupColumns),
            (scales.size * format.scaleColumns).isMultiple(
                of: columns * Inkling2LevelFormat.bandRows)
        else { return nil }
        self.format = format
        rows = scales.size * format.scaleColumns / columns
        self.columns = columns
        self.payload = payload
        self.scales = scales
        pairs = Inkling2LevelKernels.pairs(format)
        super.init()
    }

    /// `x · Mᵀ` for the rows of `x`, `[B, columns]`, in the basis of the coded weights.
    ///
    /// - Parameters:
    ///   - correction: a low-rank term added to the product: `factor`, float16 `[rows, R]`, times
    ///     each row of `inputs`, `[B, R]`.
    ///   - outputDType: the type of the product.
    /// - Returns: `[B, rows]`.
    func products(
        _ x: MLXArray, correction: (factor: MLXArray, inputs: MLXArray)? = nil,
        outputDType: DType
    ) -> MLXArray {
        let batch = x.size / columns
        let threads = columns / Inkling2LevelKernels.simdgroupColumns * metalSimdWidth
        return Inkling2LevelKernels.products(
            [
                x, payload, scales, pairs.value,
                correction?.factor ?? Inkling2KernelConstants.zeros(.float16),
                correction?.inputs ?? Inkling2KernelConstants.zeros(.float16),
            ],
            template: [
                ("T", x.dtype), ("OUT", outputDType), ("BITS", format.bits),
                ("SCALE_COLUMNS", format.scaleColumns),
                ("ROWS", rows), ("COLUMNS", columns), ("RANK", correction?.factor.dim(1) ?? 0),
            ],
            grid: (rows / Inkling2LevelFormat.bandRows * threads, batch, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[batch, rows]], outputDTypes: [outputDType])[0]
    }

    /// The decoded matrix, float16 `[rows, columns]`.
    func unpacked() -> MLXArray {
        Inkling2LevelKernels.unpack(
            [payload, scales, pairs.value],
            template: [
                ("BITS", format.bits), ("SCALE_COLUMNS", format.scaleColumns),
                ("COLUMNS", columns),
            ],
            grid: (
                columns / Inkling2LevelKernels.simdgroupColumns * metalSimdWidth,
                rows / Inkling2LevelFormat.bandRows, 1
            ),
            threadGroup: (metalSimdWidth, 1, 1),
            outputShapes: [[rows, columns]], outputDTypes: [.float16])[0]
    }
}

// MARK: - Kernels

/// The scalar the coded kernels compute in: 16 bits for 16-bit inputs.
let inkling2CodedScalarHeader = """
    template <typename T> struct coded_scalar { using type = half; };
    template <> struct coded_scalar<float> { using type = float; };

    """

private let levelHeader =
    inkling2CodedScalarHeader + """
        // Decodes 256 columns of `row` of a band: take(pair, levels) for each two neighbours in
        // order, and take.run_end(run) after each run of columns that shares a scale.
        template <int BITS, int SCALE_COLUMNS, typename Take>
        inline void level_walk(
            const device uint* planes, uint row, const device uint* pairs, thread Take& take) {
            constexpr bool SPLIT = BITS != 4;
            constexpr int LOW = SPLIT ? BITS - 1 : BITS;
            constexpr int PLANE_COLUMNS = 128 / LOW;
            constexpr int HIGH_WORDS = SPLIT ? PLANE_COLUMNS / 32 : 0;
            // Two planes of 32 rows of four words, and the high bits of both.
            constexpr int TILE_WORDS = 2 * 32 * (4 + HIGH_WORDS);
            constexpr int PAIRS_PER_WORD = 16 / LOW;
            #pragma clang loop unroll(full)
            for (int run = 0; run < 256 / SCALE_COLUMNS; run++) {
                #pragma clang loop unroll(full)
                for (int p = 0; p < SCALE_COLUMNS / PLANE_COLUMNS; p++) {
                    const int plane = run * (SCALE_COLUMNS / PLANE_COLUMNS) + p;
                    const device uint* tile = planes + plane / 2 * TILE_WORDS;
                    const uint4 low = ((const device uint4*)(tile + plane % 2 * 128))[row];
                    #pragma clang loop unroll(full)
                    for (int w = 0; w < 4; w++) {
                        uint high = 0;
                        if (SPLIT) {
                            const int bit = (plane % 2 * 4 + w) * 2 * PAIRS_PER_WORD;
                            high = tile[256 + row * 2 * HIGH_WORDS + bit / 32] >> (bit % 32);
                        }
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < PAIRS_PER_WORD; i++) {
                            uint index = (low[w] >> (2 * LOW * i)) & ((1 << 2 * LOW) - 1);
                            if (SPLIT) {
                                index |= ((high >> (2 * i)) & 3) << (2 * LOW);
                            }
                            take((plane * 4 + w) * PAIRS_PER_WORD + i, as_type<half2>(pairs[index]));
                        }
                    }
                }
                take.run_end(run);
            }
        }

        // Adds up the products of the weights with x.
        template <typename T>
        struct level_dot {
            using A = typename coded_scalar<T>::type;
            const device vec<T, 2>* x;
            const device half* scales;
            uint row;
            float sum;
            A run_sum;

            void operator()(int pair, half2 levels) thread {
                run_sum += dot(vec<A, 2>(levels), vec<A, 2>(x[pair]));
            }
            void run_end(int run) thread {
                sum += float(run_sum) * float(scales[run * 32 + row]);
                run_sum = 0;
            }
        };

        // Writes the weights.
        template <int SCALE_COLUMNS>
        struct level_store {
            device half2* out;
            const device half* scales;
            uint row;

            void operator()(int pair, half2 levels) thread {
                out[pair] = levels * scales[2 * pair / SCALE_COLUMNS * 32 + row];
            }
            void run_end(int) thread {}
        };

        """

/// One threadgroup a band of rows, one simdgroup per 256 columns, one lane a row.
private let levelProductsSource = """
        constexpr int GROUPS = COLUMNS / 256;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint band = threadgroup_position_in_grid.x;
        const size_t input = threadgroup_position_in_grid.y;
        threadgroup float sums[GROUPS * 32];
        level_dot<T> take = {
            (const device vec<T, 2>*)(x + input * COLUMNS + sg * 256),
            scales + (band * GROUPS + sg) * (256 / SCALE_COLUMNS) * 32, lane, 0.0f, 0};
        level_walk<BITS, SCALE_COLUMNS>(
            payload + size_t(band * GROUPS + sg) * 256 * BITS, lane, pairs, take);
        sums[sg * 32 + lane] = take.sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const uint row = band * 32 + lane;
            float sum = 0.0f;
            for (int i = 0; i < GROUPS; i++) {
                sum += sums[i * 32 + lane];
            }
            for (int r = 0; r < RANK; r++) {
                sum += float(factor[row * RANK + r]) * float(inputs[input * RANK + r]);
            }
            out[input * ROWS + row] = OUT(sum);
        }
    """

/// One simdgroup per 256 columns of a band of rows, one lane a row.
private let levelUnpackSource = """
        constexpr int GROUPS = COLUMNS / 256;
        const uint lane = thread_index_in_simdgroup;
        const uint group = threadgroup_position_in_grid.x;
        const uint band = threadgroup_position_in_grid.y;
        level_store<SCALE_COLUMNS> take = {
            (device half2*)(out + size_t(band * 32 + lane) * COLUMNS + group * 256),
            scales + (band * GROUPS + group) * (256 / SCALE_COLUMNS) * 32, lane};
        level_walk<BITS, SCALE_COLUMNS>(
            payload + size_t(band * GROUPS + group) * 256 * BITS, lane, pairs, take);
    """

private enum Inkling2LevelKernels {
    /// Columns one simdgroup multiplies.
    static let simdgroupColumns = 256

    static let products = MLXFast.metalKernel(
        name: "inkling2_level_products",
        inputNames: ["x", "payload", "scales", "pairs", "factor", "inputs"],
        outputNames: ["out"], source: levelProductsSource, header: levelHeader)

    static let unpack = MLXFast.metalKernel(
        name: "inkling2_level_unpack", inputNames: ["payload", "scales", "pairs"],
        outputNames: ["out"], source: levelUnpackSource, header: levelHeader)

    private static let pairTables = Dictionary(
        uniqueKeysWithValues: Inkling2LevelFormat.allCases.map {
            ($0, Inkling2ConstantBox($0.pairs))
        })

    static func pairs(_ format: Inkling2LevelFormat) -> Inkling2ConstantBox {
        pairTables[format]!
    }
}
