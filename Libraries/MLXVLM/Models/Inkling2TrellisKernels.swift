// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Format

/// The packed form of trellis-coded matrices, read in place.
///
/// A matrix is stored in tiles of 32 rows by 64 weights, one band of 32 rows after the other.
/// Each row of a tile is `2 * rate` bytes: 16 steps of `rate` bits, and each step gives four
/// weights. The 16 bits that end at a step are its state, a hash of the state is its codeword.
/// The first states of a tile reach into the tile before it, and nine tiles close a ring, so a
/// state never depends on a decoded value and every step decodes on its own.
///
/// The bytes of a tile lie in planes of falling width, one entry a row, that a little-endian
/// load turns into the bit stream: 8 bytes (rates 4 to 7) or 16 (rate 8), then 4 (rates 6 and
/// 7), then 2 (rates 5 and 7).
enum Inkling2TrellisFormat {
    static let tileRows = 32
    static let tileColumns = 64
    static let ringTiles = 9
    static let ringColumns = ringTiles * tileColumns
    static let rates = 4 ... 8

    /// Codebook entries are multiples of 1/36.
    static let codebookUnit: Float = 1 / 36

    static let codebookRows = 1024
    static let codewordWidth = 4

    static func byteCount(rows: Int, columns: Int, rate: Int) -> Int {
        rows * columns / codewordWidth * rate / 8
    }
}

/// The codebook as the kernels read it: every row in its four turns, one uint32 a codeword.
///
/// - Parameter codebook: int8 `[1024, 4]`, no entry below -127.
/// - Returns: uint32 `[4096]`, where entry `turn * 1024 + row` holds `row` turned by `turn`.
func inkling2TrellisCodewords(_ codebook: MLXArray) -> MLXArray {
    let width = Inkling2TrellisFormat.codewordWidth
    preconditionOnResults(
        codebook.shape == [Inkling2TrellisFormat.codebookRows, width] && codebook.dtype == .int8,
        "a codebook is int8 [1024, 4]")
    return concatenated((0 ..< width).map { roll(codebook, shift: -$0, axis: 1) })
        .view(dtype: .uint32).reshaped(-1)
}

/// Trellis-coded matrices of one shape, such as one projection of all experts.
final class Inkling2TrellisMatrices: Module {
    /// The matrices, uint32 words of the packed bytes.
    let payload: MLXArray
    /// uint32 `[M, 2]`: the rate and the byte offset in `payload` of each matrix.
    let layout: MLXArray
    /// float16 `[M, rows]`, one scale a row.
    let scales: MLXArray
    /// The result of ``inkling2TrellisCodewords(_:)``.
    let codewords: MLXArray

    init(payload: MLXArray, layout: MLXArray, scales: MLXArray, codewords: MLXArray) {
        self.payload = payload
        self.layout = layout
        self.scales = scales
        self.codewords = codewords
        super.init()
    }

    fileprivate var inputs: [MLXArray] { [payload, layout, scales, codewords] }
}

// MARK: - Kernels

/// The weight of a codeword entry that the GPU has unpacked to `entry / 127`.
var inkling2TrellisUnit: MLXArray {
    Inkling2KernelConstants.floats([Float(Int8.max) * Inkling2TrellisFormat.codebookUnit])
}

/// The weights of a state, `trellis_weights`, for every layout of the states.
let inkling2TrellisCodewordHeader = """
    inline half4 trellis_unpack(uint codeword, half) { return unpack_snorm4x8_to_half(codeword); }
    inline float4 trellis_unpack(uint codeword, float) { return unpack_snorm4x8_to_float(codeword); }

    // The weights of a state, in units of 127 codebook units.
    template <typename A>
    inline vec<A, 4> trellis_weights(ushort state, const device uint* codewords) {
        // The hash is hash16_xm2 of github.com/skeeto/hash-prospector, public domain.
        ushort h = state ^ (state >> 8);
        h = ushort(h * 0x88b5);
        h ^= h >> 7;
        h = ushort(h * 0xdb2d);
        h ^= h >> 9;
        const vec<A, 4> w = trellis_unpack(codewords[(h & 1023) | ((h >> 14) << 10)], A(0));
        return select(w, -w, bool4(h & 1024, h & 2048, h & 4096, h & 8192));
    }

    """

/// The decoder: one simdgroup takes one ring of tiles, and each lane one of its 32 rows.
///
/// Sums within a tile stay in 16 bits for 16-bit activations; the tiles add up in 32.
private let trellisHeader =
    inkling2SwiGLUHeader + inkling2CodedScalarHeader + inkling2TrellisCodewordHeader + """
        // The bits of `row` of a tile from the top of stream[1] down. Returns its last 16 bits.
        template <int RATE>
        inline uint trellis_load(const device uint* tile, uint row, thread uint* stream) {
            constexpr int WIDE = RATE == 8 ? 4 : 2;
            #pragma clang loop unroll(full)
            for (int i = 0; i < WIDE; i++) {
                stream[1 + i] = tile[row * WIDE + i];
            }
            if (RATE == 4 || RATE == 8) {
                return stream[WIDE];
            }
            if (RATE >= 6) {
                stream[3] = tile[64 + row];
            }
            if (RATE == 6) {
                return stream[3];
            }
            constexpr int TAIL = RATE == 5 ? 64 : 96;
            const uint last = ((const device ushort*)(tile + TAIL))[row];
            stream[RATE == 5 ? 3 : 4] = last << 16;
            return last;
        }

        // Decodes `row` of one ring of tiles: take(step, weights) for each run of four weights in
        // order, and take.tile_end() after each tile.
        template <int RATE, typename A, typename Take>
        inline void trellis_walk(
            const device uint* tiles, uint row, const device uint* codewords, thread Take& take) {
            constexpr int TILE_WORDS = 16 * RATE;
            uint stream[5];
            uint before = trellis_load<RATE>(tiles + 8 * TILE_WORDS, row, stream);
            for (int t = 0; t < 9; t++) {
                const uint last = trellis_load<RATE>(tiles + t * TILE_WORDS, row, stream);
                stream[0] = before;
                before = last;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 16; i++) {
                    const int start = 16 + RATE * (i + 1);
                    const int word = start / 32;
                    const int shift = start % 32;
                    const ushort state = shift <= 16
                        ? ushort(stream[word] >> (16 - shift))
                        : ushort((stream[word] << (shift - 16)) | (stream[word + 1] >> (48 - shift)));
                    take(t * 16 + i, trellis_weights<A>(state, codewords));
                }
                take.tile_end();
            }
        }

        // `trellis_walk` of ring `ring` of a band of rows, in a matrix of `TILES` tiles a band.
        template <int TILES, typename A, typename Take>
        inline void trellis_walk(
            uint rate, const device uint* matrix, uint band, uint ring, uint row,
            const device uint* codewords, thread Take& take) {
            const device uint* tiles = matrix + (size_t(band) * TILES + ring * 9) * 16 * rate;
            switch (rate) {
                case 4: return trellis_walk<4, A>(tiles, row, codewords, take);
                case 5: return trellis_walk<5, A>(tiles, row, codewords, take);
                case 6: return trellis_walk<6, A>(tiles, row, codewords, take);
                case 7: return trellis_walk<7, A>(tiles, row, codewords, take);
                default: return trellis_walk<8, A>(tiles, row, codewords, take);
            }
        }

        // Adds up the products of the weights with x.
        template <typename T, typename A>
        struct trellis_dot {
            const device vec<T, 4>* x;
            float sum;
            A tile_sum;

            void operator()(int step, vec<A, 4> weights) thread {
                tile_sum += dot(weights, vec<A, 4>(x[step]));
            }
            void tile_end() thread {
                sum += float(tile_sum);
                tile_sum = 0;
            }
        };

        // Writes the weights times a scale.
        template <typename W>
        struct trellis_store {
            device vec<W, 4>* out;
            float scale;

            void operator()(int step, float4 weights) thread {
                out[step] = vec<W, 4>(weights * scale);
            }
            void tile_end() thread {}
        };

        // The dot product of `row` of one ring of a band with x, before the row scale.
        template <int TILES, typename T>
        inline float trellis_ring_dot(
            uint rate, const device uint* matrix, uint band, uint ring, const device T* x, uint row,
            const device uint* codewords) {
            using A = typename coded_scalar<T>::type;
            trellis_dot<T, A> take = {(const device vec<T, 4>*)(x + ring * 576), 0.0f, 0};
            trellis_walk<TILES, A>(rate, matrix, band, ring, row, codewords, take);
            return take.sum;
        }
        """

/// One threadgroup per 32 channels of one routed expert: the rings of its gate rows, then those
/// of its up rows, which follow all gate rows in the matrix.
private let trellisGateUpSource = """
        constexpr int RINGS = DIN / 576;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint band = threadgroup_position_in_grid.x;
        const uint slot = threadgroup_position_in_grid.y;
        const uint e = indices[slot];
        const uint part = sg / RINGS;
        threadgroup float sums[2 * RINGS * 32];
        sums[sg * 32 + lane] = trellis_ring_dot<DIN / 64>(
            layout[2 * e], payload + layout[2 * e + 1] / 4, part * (I / 32) + band, sg % RINGS,
            x + size_t(slot / KE) * DIN, lane, codewords);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const uint c = band * 32 + lane;
            float dots[2] = {0.0f, 0.0f};
            for (int i = 0; i < 2 * RINGS; i++) {
                dots[i / RINGS] += sums[i * 32 + lane];
            }
            const device half* s = scales + size_t(e) * 2 * I + c;
            const float gate = dots[0] * float(s[0]) * unit[0];
            const float up = dots[1] * float(s[I]) * unit[0];
            act[size_t(slot) * I + c] = T(inkling2_softcapped_swiglu(gate, up, caps[0], caps[1]));
        }
    """

/// One threadgroup per 32 outputs of one row: the rings of every routed expert, then their
/// weighted sum.
private let trellisDownSource = """
        constexpr int RINGS = I / 576;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint band = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint slot = row * KE + sg / RINGS;
        const uint e = indices[slot];
        const uint d = band * 32 + lane;
        threadgroup float sums[KE * RINGS * 32];
        sums[sg * 32 + lane] = trellis_ring_dot<I / 64>(
            layout[2 * e], payload + layout[2 * e + 1] / 4, band, sg % RINGS,
            act + size_t(slot) * I, lane, codewords);
        threadgroup float routed[KE * 32];
        if (sg % RINGS == 0) {
            routed[sg / RINGS * 32 + lane] = float(scales[size_t(e) * D + d]) * unit[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float sum = 0.0f;
            for (int k = 0; k < KE; k++) {
                float dot = 0.0f;
                for (int i = 0; i < RINGS; i++) {
                    dot += sums[(k * RINGS + i) * 32 + lane];
                }
                sum += dot * routed[k * 32 + lane] * weights[row * KE + k];
            }
            out[size_t(row) * D + d] = OUT(sum);
        }
    """

/// One threadgroup per 32 rows of the first matrix: its rings, then their sums.
private let trellisProductsSource = """
        constexpr int RINGS = COLUMNS / 576;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint band = threadgroup_position_in_grid.x;
        const size_t input = threadgroup_position_in_grid.y;
        threadgroup float sums[RINGS * 32];
        sums[sg * 32 + lane] = trellis_ring_dot<COLUMNS / 64>(
            layout[0], payload + layout[1] / 4, band, sg, x + input * COLUMNS, lane, codewords);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const uint row = band * 32 + lane;
            float sum = 0.0f;
            for (int i = 0; i < RINGS; i++) {
                sum += sums[i * 32 + lane];
            }
            out[input * ROWS + row] = OUT(sum * float(scales[row]) * unit[0]);
        }
    """

/// One simdgroup a ring of a band of rows, one lane a row.
private let trellisUnpackSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint ring = threadgroup_position_in_grid.x;
        const uint band = threadgroup_position_in_grid.y;
        const size_t slot = threadgroup_position_in_grid.z;
        const uint m = indices[slot];
        const size_t row = band * 32 + lane;
        trellis_store<half> take = {
            (device half4*)(out + (slot * ROWS + row) * COLUMNS + ring * 576),
            float(scales[size_t(m) * ROWS + row]) * unit[0]};
        trellis_walk<COLUMNS / 64, float>(
            layout[2 * m], payload + layout[2 * m + 1] / 4, band, ring, lane, codewords, take);
    """

private enum Inkling2TrellisKernels {
    private static let matrices = ["payload", "layout", "scales", "codewords"]
    private static let experts = matrices + ["indices"]

    static let gateUp = MLXFast.metalKernel(
        name: "inkling2_trellis_gate_up", inputNames: ["x"] + experts + ["caps", "unit"],
        outputNames: ["act"], source: trellisGateUpSource, header: trellisHeader)

    static let down = MLXFast.metalKernel(
        name: "inkling2_trellis_down", inputNames: ["act"] + experts + ["weights", "unit"],
        outputNames: ["out"], source: trellisDownSource, header: trellisHeader)

    static let products = MLXFast.metalKernel(
        name: "inkling2_trellis_products", inputNames: ["x"] + matrices + ["unit"],
        outputNames: ["out"], source: trellisProductsSource, header: trellisHeader)

    static let unpack = MLXFast.metalKernel(
        name: "inkling2_trellis_unpack", inputNames: experts + ["unit"],
        outputNames: ["out"], source: trellisUnpackSource, header: trellisHeader)

    /// Simdgroups that take one band of rows of `columns` weights, one a ring.
    static func rings(columns: Int) -> Int {
        preconditionOnResults(
            columns.isMultiple(of: Inkling2TrellisFormat.ringColumns),
            "a coded row is whole rings of tiles")
        return columns / Inkling2TrellisFormat.ringColumns
    }
}

extension Inkling2TrellisMatrices {
    /// `x · Mᵀ` of the first matrix for the rows of `x`, `[B, columns]`, in the basis of the coded
    /// weights.
    func products(_ x: MLXArray, outputDType: DType) -> MLXArray {
        let (columns, rows) = (x.dim(-1), scales.dim(1))
        let batch = x.size / columns
        let threads = Inkling2TrellisKernels.rings(columns: columns) * metalSimdWidth
        return Inkling2TrellisKernels.products(
            [x] + inputs + [inkling2TrellisUnit],
            template: [
                ("T", x.dtype), ("OUT", outputDType), ("ROWS", rows), ("COLUMNS", columns),
            ],
            grid: (rows / Inkling2TrellisFormat.tileRows * threads, batch, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[batch, rows]], outputDTypes: [outputDType])[0]
    }

    /// The decoded matrices `indices`, uint32 `[M]`: float16 `[M, rows, columns]`.
    func unpacked(_ indices: MLXArray, columns: Int) -> MLXArray {
        let rows = scales.dim(1)
        return Inkling2TrellisKernels.unpack(
            inputs + [indices, inkling2TrellisUnit],
            template: [("ROWS", rows), ("COLUMNS", columns)],
            grid: (
                Inkling2TrellisKernels.rings(columns: columns) * metalSimdWidth,
                rows / Inkling2TrellisFormat.tileRows, indices.size
            ),
            threadGroup: (metalSimdWidth, 1, 1),
            outputShapes: [[indices.size, rows, columns]], outputDTypes: [.float16])[0]
    }
}

/// ``inkling2ExpertGateUp(_:experts:indices:softcaps:)`` on trellis-coded experts, whose gate
/// rows all come before their up rows.
///
/// - Parameters:
///   - x: `[B, D]`, in the basis of the coded weights.
///   - indices: uint32 `[B, K]`.
///   - softcaps: float32 `[2]`, the gate and up softcaps.
/// - Returns: `[B, K, I]`.
func inkling2TrellisExpertGateUp(
    _ x: MLXArray, experts: Inkling2TrellisMatrices, indices: MLXArray, softcaps: MLXArray
) -> MLXArray {
    let (rows, k) = (indices.dim(0), indices.dim(1))
    let (inputs, channels) = (x.dim(-1), experts.scales.dim(1) / 2)
    let threads = 2 * Inkling2TrellisKernels.rings(columns: inputs) * metalSimdWidth
    return Inkling2TrellisKernels.gateUp(
        [x] + experts.inputs + [indices, softcaps, inkling2TrellisUnit],
        template: [("T", x.dtype), ("DIN", inputs), ("I", channels), ("KE", k)],
        grid: (channels / Inkling2TrellisFormat.tileRows * threads, rows * k, 1),
        threadGroup: (threads, 1, 1),
        outputShapes: [[rows, k, channels]], outputDTypes: [x.dtype])[0]
}

/// The weighted sums of the down projections of trellis-coded experts, the input of
/// ``inkling2ExpertConvolution(sums:residual:state:convolutionWeight:)``.
///
/// - Parameters:
///   - activations: `[B, K, I]`, in the basis of the coded weights.
///   - indices: uint32 `[B, K]`.
///   - weights: float32 `[B, K]`.
///   - outputDType: the type of the sums.
/// - Returns: `[B, D]`.
func inkling2TrellisExpertDown(
    _ activations: MLXArray, experts: Inkling2TrellisMatrices, indices: MLXArray,
    weights: MLXArray, outputDType: DType
) -> MLXArray {
    let (rows, k, inner) = activations.shape3
    let outputs = experts.scales.dim(1)
    let threads = k * Inkling2TrellisKernels.rings(columns: inner) * metalSimdWidth
    return Inkling2TrellisKernels.down(
        [activations] + experts.inputs + [indices, weights, inkling2TrellisUnit],
        template: [
            ("T", activations.dtype), ("OUT", outputDType), ("I", inner), ("D", outputs), ("KE", k),
        ],
        grid: (outputs / Inkling2TrellisFormat.tileRows * threads, rows, 1),
        threadGroup: (threads, 1, 1),
        outputShapes: [[rows, outputs]], outputDTypes: [outputDType])[0]
}
