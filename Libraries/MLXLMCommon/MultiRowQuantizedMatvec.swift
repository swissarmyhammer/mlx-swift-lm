// Copyright © 2026 Apple Inc.
//
// A Metal kernel for the quantized projections of a speculative verify of 3
// to 8 rows, which reads each weight from memory one time for all rows.
//
// For 2 or more rows MLX runs `qmv_wide`, which reads the weights again for
// each tile of rows and sums each row in another order than `qmv_fast`, the
// kernel of a plain decode of one row. The matmuls of a Qwen3.8 step on the
// M5 Ultra then cost 1.6 times a plain step for 3 rows, and 3.4 times for 6
// rows. This kernel gives each lane the input numbers that `qmv_fast` gives
// it (MLX `quantized.h` and `fp_quantized.h`), or the generic `qmv` for an
// input width that fills whole blocks of `qmv` but not of `qmv_fast` (the
// 2304 of Inkling 2), and adds them in the same order, so each output row has the same bits as the plain decode of that
// row, in the input range `MultiRowQuantizedMatvec` states. It decodes the
// weights of each block one time and reuses them for every row, and the SIMD
// groups of a threadgroup share one load of the inputs of each block through
// threadgroup memory; it costs 1.18 times a plain step for 3 rows and 2.1
// times for 6.
//
// On a GPU with neural accelerators, MLX runs affine weights through
// `qmv_nax`, faster from 4 rows at 4 bits and from 6 at 8 bits; a verify
// takes it there.

import Foundation
import MLX
import MLXNN

/// The quantized projection of a speculative verify of 3 to 8 rows, which
/// reads each weight one time for all rows.
///
/// Each output row has the same bits as `quantizedMM` over that row alone,
/// the matvec of a plain decode step. Thus a verify that runs its
/// projections through ``quantizedMatmulRows(_:_:)`` gives the logits of a
/// plain decode for the quantized matmuls.
///
/// That holds in this input range: for bfloat16 each input is 0 or has a
/// magnitude of at least 2^-114, up to the largest finite number; for float16
/// every finite input; in both, each sum of four inputs of a pack stays finite
/// and no output is NaN. The lower edge is the 4-bit affine `qmv_fast`, which
/// divides an input by up to 4096: a GPU that flushes a subnormal float, as the
/// M5 Ultra does, drops a smaller input there, and the kernel, which does not
/// divide, keeps it. An activation of that size next to ordinary numbers rounds
/// away in both.
///
/// A model runs its projections through `projection(_:by:)`, which takes
/// the kernel only inside the scope of a speculative verify
/// (`run(asSpeculativeVerify:_:)`), and only where the matvec of MLX does not
/// run the rows faster (`matvecOfMLXIsFaster(rows:outputs:width:bits:mode:gpu:)`):
/// on a GPU with neural accelerators, MLX runs affine weights through
/// `qmv_nax`, faster from 4 rows at 4 bits and from 6 at 8 bits. Every other
/// call of 3 to 8 rows keeps the matvec of MLX and its bits.
public enum MultiRowQuantizedMatvec {

    /// The fewest rows the kernel runs. One row keeps the `qmv_fast` of MLX.
    /// Two rows keep `qmv_wide`: the 2-token MTP verify of Qwen3.8 ran about
    /// 11% slower end to end through the first form of the kernel, which
    /// loaded the inputs in each SIMD group, on the M5 Ultra. The kernel with
    /// staged inputs runs 2 rows faster than `qmv_wide` (task ^q1yp3b1).
    static let fewestRows = 3

    /// The most rows the kernel runs, the longest verify it serves.
    static let mostRows = 8

    /// The most rows one threadgroup holds. A longer call splits its rows
    /// over threadgroups of equal size side by side in the grid, so the
    /// second threadgroup of an output tile reads the weights from the cache.
    static let mostRowsPerThreadgroup = 6

    /// The most SIMD groups of one threadgroup. The SIMD groups of a
    /// threadgroup share one load of the inputs of each block, so a wide
    /// threadgroup loads the inputs fewer times: on the M5 Ultra the matmuls
    /// of a 4-row Qwen3.8 step cost 18.9 ms with 8 SIMD groups and 25.8 ms
    /// with 4. A threadgroup of 8 holds the 6 rows of
    /// ``mostRowsPerThreadgroup``, so each SIMD group stages one row.
    private static let widestSimdGroups = 8

    /// The SIMD groups of a threadgroup over an output width of whole tiles
    /// of 16 rows and not of 32.
    private static let mediumSimdGroups = 4

    /// The fewest SIMD groups of one threadgroup, as in `qmv_fast`.
    private static let narrowestSimdGroups = 2

    /// The SIMD groups a threadgroup can have, the widest first.
    private static let simdGroupChoices = [widestSimdGroups, mediumSimdGroups, narrowestSimdGroups]

    /// The output rows one SIMD group computes, as in `qmv_fast`.
    private static let resultsPerSimdGroup = 4

    /// The output rows of the narrowest threadgroup. An output width the
    /// kernel runs is a whole number of these tiles.
    private static let narrowestTileRows = narrowestSimdGroups * resultsPerSimdGroup

    /// The stages of the inputs in threadgroup memory: the SIMD groups fill
    /// one while they read the other.
    private static let inputStages = 2

    /// The input numbers of one `float4` in threadgroup memory.
    private static let floatsPerVector = 4

    /// The matvec of MLX whose lanes, input numbers and order of sums a
    /// layer's kernel reproduces. MLX picks one by the input width: `qmv_fast`
    /// when the width fills whole blocks of two packed words for each lane,
    /// else the generic `qmv`, which reads one packed word for each lane in a
    /// block (and closes an input width of whole blocks of its own with a
    /// last block of the same sums, `qdot_safe` over every number of each
    /// lane).
    enum MatvecLayout: CaseIterable {
        /// `qmv_fast`, and `fp_qmv_fast` for mxfp4.
        case fast
        /// The generic `qmv`, and `fp_qmv` for mxfp4: Inkling 2 runs it for
        /// its 2304-wide inputs, which fill whole blocks of 256 but not of 512.
        case generic

        /// The packed words one lane reads from one weight row in each block.
        var packsPerLane: Int {
            switch self {
            case .fast: fastPacksPerLane
            case .generic: genericPacksPerLane
            }
        }

        /// The suffix of the kernel names of this layout.
        var kernelSuffix: String {
            switch self {
            case .fast: "fast"
            case .generic: "generic"
            }
        }

        /// The layout MLX's single-row matvec takes for an input width of
        /// `width` at `bits` bits, or `nil` when it fills whole blocks of
        /// neither, which takes the bounds-checked tail of `qmv`.
        static func of(width: Int, bits: Int) -> MatvecLayout? {
            allCases.first { width > 0 && width % $0.blockWidth(bits: bits) == 0 }
        }

        /// The input numbers of one block of one SIMD group at `bits` bits.
        func blockWidth(bits: Int) -> Int {
            (packBits / bits) * packsPerLane * metalSimdWidth
        }
    }

    /// The packed words one lane of `qmv_fast` reads from one weight row in
    /// each block, for 4 and 8 bits.
    private static let fastPacksPerLane = 2

    /// The packed words one lane of the generic `qmv` reads from one weight
    /// row in each block.
    private static let genericPacksPerLane = 1

    /// The most packed words one lane reads from one weight row in each
    /// block, those of `qmv_fast`.
    private static let mostPacksPerLane = fastPacksPerLane

    /// The bits of one packed word of the weights.
    private static let packBits = 32

    /// The narrow affine bit width: `qdot` reads four weights from each
    /// 16-bit half of a packed word.
    private static let narrowAffineBits = 4

    /// The `float4` vectors of the inputs of one lane in one block at the
    /// narrowest bit width, the most of any format. The threadgroup memory of
    /// the inputs holds this many for each lane, stage and row: 24 KiB for
    /// ``mostRowsPerThreadgroup`` rows, under the 32 KiB of a threadgroup.
    private static let mostInputVectorsPerLane =
        (packBits / narrowAffineBits) * mostPacksPerLane / floatsPerVector

    /// The wide affine bit width: `qdot` reads one weight from each byte.
    private static let wideAffineBits = 8

    /// The affine bit widths the kernel reads.
    private static let affineBits: Set<Int> = [narrowAffineBits, wideAffineBits]

    /// The smallest affine group size the kernel reads.
    private static let smallAffineGroupSize = 32

    /// The default affine group size of MLX.
    private static let defaultAffineGroupSize = 64

    /// The largest affine group size the kernel reads.
    private static let largeAffineGroupSize = 128

    /// The affine group sizes the kernel reads.
    private static let affineGroupSizes: Set<Int> = [
        smallAffineGroupSize, defaultAffineGroupSize, largeAffineGroupSize,
    ]

    /// The bit width and the group size of mxfp4.
    private static let mxfp4Bits = 4
    private static let mxfp4GroupSize = 32

    /// The axes of the packed weights: `(N, K * BITS / 32)`.
    private static let weightAxes = 2

    /// The input dtypes the kernel reads.
    private static let inputTypes: Set<DType> = [.bfloat16, .float16]

    /// The Metal header of one matvec layout: the vector load and the dot
    /// products of `qmv_fast` and `fp_qmv_fast`, or of the generic `qmv` and
    /// `fp_qmv`, with their order of operations, and the kernel body of both
    /// formats. The generic matvecs close an input width of whole blocks with
    /// `qdot_safe` over every number of each lane, which runs the sums of
    /// `qdot`, thus the kernel runs every block alike in both layouts.
    ///
    /// `qdot` of MLX multiplies each input number by the masked integer of
    /// its weight (`ws[i] & 0x00f0` for the second number of a 4-bit pack,
    /// with that input divided by 16), or by the decoded fp4 value. The
    /// `decode_*` functions turn the same integers and fp4 values into half
    /// precision one time for each block, which is exact, and the `dot` of
    /// each format runs the sums of `qdot` over them. `decode_affine` sets the
    /// integer of a field into the mantissa of the half 1024 and subtracts
    /// 1024, for two fields at one time; both steps are exact.
    ///
    /// For 4 bits the kernel reads the nibble and the input as they are, with
    /// no shift and no division. The product of a nibble and a 16-bit input
    /// holds at most 15 significant bits, thus it is exact in float and equal
    /// to the product of `qdot` for an input in the range of the type comment.
    /// The sum of a pack keeps the form of `qdot`, thus the Metal compiler
    /// fuses the same adds with the same multiplies, and a product that
    /// overflows float gives the same result in both.
    ///
    /// `project_rows` runs one block after the other. For each block, the
    /// SIMD groups put the inputs of the rows in threadgroup memory as float,
    /// with the sums of the bias term, and every SIMD group of the threadgroup
    /// reads them there: one load, conversion and sum of each input for the
    /// threadgroup, in place of one for each SIMD group. Two stages of that
    /// memory take turns, so one barrier for each block is enough. Before the
    /// barrier each lane decodes the weights of its four output rows and starts
    /// the loads of the next block, its weights and its inputs, which the
    /// barrier and the dot products then hide. The SIMD sum closes each row as
    /// in `qmv_fast`.
    ///
    /// `PACKS` is the packed words of one lane in one weight row of a block,
    /// that of the `layout` the header serves; the threadgroup memory of the
    /// inputs keeps the size of the widest layout.
    ///
    /// MLX writes the kernel signature directly after the header, thus the
    /// header ends in a line break.
    private static func header(_ layout: MatvecLayout) -> String {
        metalSimdWidthDeclaration + """
            constexpr constant int RESULTS = \(resultsPerSimdGroup);
            constexpr constant int PACKS = \(layout.packsPerLane);

            """ + sharedHeader
    }

    /// The part of ``header(_:)`` that every matvec layout shares: all of it
    /// after `PACKS`.
    private static let sharedHeader = """
        constexpr constant int PACK_BITS = \(packBits);
        constexpr constant int BYTES_PER_PACK = PACK_BITS / 8;
        constexpr constant int STAGES = \(inputStages);
        constexpr constant int MOST_VECTORS = \(mostInputVectorsPerLane);
        #define UNROLL_FULL _Pragma("clang loop unroll(full)")

        /// A decoded weight. Every masked integer and fp4 value the
        /// kernels decode is exact in half precision.
        typedef half decoded_weight;

        /// The bits of the half 1024 in both halves of a word. 1024 has a
        /// mantissa of zeros, and the mantissa holds every integer below 1024.
        constexpr constant uint32_t HALF_1024_PAIR_BITS = 0x64006400u;
        constexpr constant half HALF_1024 = 1024.0h;

        template <typename T, int VALUES>
        inline void load_vector(const device T* x, thread float (&x_thread)[VALUES]) {
            UNROLL_FULL for (int i = 0; i < VALUES; i++) {
                x_thread[i] = x[i];
            }
        }

        /// The sum of the inputs of one lane for the bias term of `qdot`, in its order.
        template <int BITS, int VALUES>
        inline float affine_sum(thread const float (&x_thread)[VALUES]) {
            float sum = 0;
            if (BITS == 4) {
                // MLX 0.32.4 widens each input before the sum of a pack, not after.
                UNROLL_FULL for (int i = 0; i < VALUES; i += 4) {
                    sum += x_thread[i] + x_thread[i + 1] + x_thread[i + 2] + x_thread[i + 3];
                }
            } else {
                UNROLL_FULL for (int i = 0; i < VALUES; i++) {
                    sum += x_thread[i];
                }
            }
            return sum;
        }

        /// The fp4 value `fp_qdot` multiplies by for a nibble.
        inline decoded_weight fp4_value(uint32_t bits) {
            half converted = as_type<half>(ushort((bits & 7) << 9));
            converted *= 16384.0;
            return bits & 8 ? -converted : converted;
        }

        /// The eight nibbles of each word as fp4 values.
        template <int VALUES>
        inline void decode_fp4(
            thread const uint32_t (&words)[PACKS], thread decoded_weight (&w)[VALUES]) {
            UNROLL_FULL for (int pack = 0; pack < PACKS; pack++) {
                UNROLL_FULL for (int j = 0; j < 8; j++) {
                    w[pack * 8 + j] = fp4_value((words[pack] >> (4 * j)) & 0xf);
                }
            }
        }

        /// The integers of the weights: for 4 bits each nibble; for 8 bits each byte. A
        /// shift of a word by `j` fields puts field `j` in its low half and field
        /// `j + FIELDS / 2` in its high half, and both convert in one step.
        template <int BITS, int VALUES>
        inline void decode_affine(
            thread const uint32_t (&words)[PACKS], thread decoded_weight (&w)[VALUES]) {
            constexpr int FIELDS = PACK_BITS / BITS;
            constexpr int HALF_FIELDS = FIELDS / 2;
            constexpr uint32_t FIELD_PAIR_MASK = ((1u << BITS) - 1) * 0x00010001u;
            UNROLL_FULL for (int pack = 0; pack < PACKS; pack++) {
                UNROLL_FULL for (int j = 0; j < HALF_FIELDS; j++) {
                    const uint32_t fields = (words[pack] >> (BITS * j)) & FIELD_PAIR_MASK;
                    const half2 pair = as_type<half2>(fields | HALF_1024_PAIR_BITS) - HALF_1024;
                    w[pack * FIELDS + j] = pair.x;
                    w[pack * FIELDS + j + HALF_FIELDS] = pair.y;
                }
            }
        }

        /// The packed words of one lane in one weight row of a block.
        inline void load_words(const device uint32_t* wl, thread uint32_t (&words)[PACKS]) {
            UNROLL_FULL for (int pack = 0; pack < PACKS; pack++) {
                words[pack] = wl[pack];
            }
        }

        /// The packed words and the scale of one lane in one weight row of a block,
        /// the loads of every format.
        template <typename S>
        inline void load_words_and_scale(
            const device uint32_t* wl, const device S* scales, int group,
            thread uint32_t (&words)[PACKS], thread S& scale) {
            load_words(wl, words);
            scale = scales[group];
        }

        inline float fp8_e8m0_value(uint8_t bits) {
            uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
            return as_type<float>(out);
        }

        /// The sum of the 4-bit packs of one lane, before any scale. Affine weights add
        /// their bias term to the scaled sum and fp4 weights have none: a bias of 0 is not
        /// the same as no bias, as it adds +0 to a result of -0.
        template <int VALUES>
        inline float pack_sums(
            thread const decoded_weight (&w)[VALUES], thread const float (&x_thread)[VALUES]) {
            float accum = 0;
            UNROLL_FULL for (int i = 0; i < (VALUES / 4); i++) {
                accum +=
                    (x_thread[4 * i] * float(w[4 * i]) +
                     x_thread[4 * i + 1] * float(w[4 * i + 1]) +
                     x_thread[4 * i + 2] * float(w[4 * i + 2]) +
                     x_thread[4 * i + 3] * float(w[4 * i + 3]));
            }
            return accum;
        }

        template <int BITS, int VALUES>
        inline float affine_dot(
            thread const decoded_weight (&w)[VALUES], thread const float (&x_thread)[VALUES],
            float scale, float bias, float sum) {
            float accum = 0;
            if (BITS == 4) {
                accum = pack_sums<VALUES>(w, x_thread);
            } else {
                UNROLL_FULL for (int i = 0; i < VALUES; i++) {
                    accum += x_thread[i] * w[i];
                }
            }
            return scale * accum + sum * bias;
        }

        /// The place of one lane in the weights, the inputs and the
        /// outputs, as in `qmv_fast`.
        template <int BITS, int GROUP_SIZE, int SIMD_GROUPS>
        struct LaneLayout {
            static constexpr constant int pack_factor = PACK_BITS / BITS;
            static constexpr constant int values = pack_factor * PACKS;
            static constexpr constant int vectors = values / 4;
            static constexpr constant int block = values * SIMD_WIDTH;
            static constexpr constant int block_bytes = block * BYTES_PER_PACK / pack_factor;
            static constexpr constant int scale_step = GROUP_SIZE / values;
            static constexpr constant int groups_per_block = block / GROUP_SIZE;

            int row_bytes;
            int row_groups;
            int out_row;

            LaneLayout(int in_vec_size, uint3 tid, uint simd_gid) thread
                : row_bytes(in_vec_size * BYTES_PER_PACK / pack_factor),
                  row_groups(in_vec_size / GROUP_SIZE),
                  out_row(tid.y * (SIMD_GROUPS * RESULTS) + simd_gid * RESULTS) {}

            int weight_offset(uint simd_lid) const thread {
                return out_row * row_bytes + simd_lid * PACKS * BYTES_PER_PACK;
            }

            int scale_offset(uint simd_lid) const thread {
                return out_row * row_groups + simd_lid / scale_step;
            }
        };

        /// Closes each row with the SIMD sum of `qmv_fast` and writes it.
        template <typename T, int ROWS>
        inline void store_rows(
            thread float (&result)[ROWS][RESULTS], device T* y, int out_vec_size,
            int row_count, uint simd_lid) {
            UNROLL_FULL for (int r = 0; r < ROWS; r++) {
                UNROLL_FULL for (int row = 0; row < RESULTS; row++) {
                    float total = simd_sum(result[r][row]);
                    if (simd_lid == 0 && r < row_count) {
                        y[r * out_vec_size + row] = static_cast<T>(total);
                    }
                }
            }
        }

        /// The scale and the bias of one output row in one affine block.
        struct AffineScale {
            float scale;
            float bias;
        };

        /// The affine weights of `project_rows`.
        template <typename T, int GROUP_SIZE, int BITS, int SIMD_GROUPS>
        struct AffineFormat {
            typedef LaneLayout<BITS, GROUP_SIZE, SIMD_GROUPS> Layout;
            typedef AffineScale Scale;

            /// The packed words, the scale and the bias of one output row in one
            /// block, as the lane reads them.
            struct Raw {
                uint32_t words[PACKS];
                T scale;
                T bias;
            };

            const device T* scales;
            const device T* biases;

            void advance(int groups) thread {
                scales += groups;
                biases += groups;
            }

            void fetch_row(const device uint32_t* wl, int group, thread Raw& raw) const thread {
                load_words_and_scale(wl, scales, group, raw.words, raw.scale);
                raw.bias = biases[group];
            }

            static void decode(
                thread const Raw& raw, thread decoded_weight (&w)[Layout::values],
                thread Scale& s) {
                decode_affine<BITS, Layout::values>(raw.words, w);
                s.scale = raw.scale;
                s.bias = raw.bias;
            }

            static float sum(thread const float (&x_thread)[Layout::values]) {
                return affine_sum<BITS, Layout::values>(x_thread);
            }

            static float dot(
                thread const decoded_weight (&w)[Layout::values],
                thread const float (&x_thread)[Layout::values], thread const Scale& s,
                float sum) {
                return affine_dot<BITS, Layout::values>(w, x_thread, s.scale, s.bias, sum);
            }
        };

        /// The mxfp4 weights of `project_rows`: no bias, thus no sum of the inputs.
        template <typename T, int GROUP_SIZE, int SIMD_GROUPS>
        struct Mxfp4Format {
            typedef LaneLayout<4, GROUP_SIZE, SIMD_GROUPS> Layout;
            typedef float Scale;

            /// The packed words and the e8m0 scale of one output row in one block,
            /// as the lane reads them.
            struct Raw {
                uint32_t words[PACKS];
                uint8_t scale;
            };

            const device uint8_t* scales;

            void advance(int groups) thread {
                scales += groups;
            }

            void fetch_row(const device uint32_t* wl, int group, thread Raw& raw) const thread {
                load_words_and_scale(wl, scales, group, raw.words, raw.scale);
            }

            static void decode(
                thread const Raw& raw, thread decoded_weight (&w)[Layout::values],
                thread Scale& s) {
                decode_fp4<Layout::values>(raw.words, w);
                s = fp8_e8m0_value(raw.scale);
            }

            static float sum(thread const float (&)[Layout::values]) {
                return 0;
            }

            static float dot(
                thread const decoded_weight (&w)[Layout::values],
                thread const float (&x_thread)[Layout::values], thread const Scale& s, float) {
                return s * pack_sums<Layout::values>(w, x_thread);
            }
        };

        /// The rows whose inputs one SIMD group puts in threadgroup memory: the rows
        /// `simd_gid`, `simd_gid + SIMD_GROUPS` and so on.
        template <int ROWS, int SIMD_GROUPS>
        struct StagedRows {
            static constexpr constant int loads = (ROWS + SIMD_GROUPS - 1) / SIMD_GROUPS;

            static int row(uint simd_gid, int load) {
                return int(simd_gid) + load * SIMD_GROUPS;
            }
        };

        /// One stage of the inputs in threadgroup memory: for each row, the float4
        /// vectors of the inputs of each lane, lane by lane so the lanes of a SIMD
        /// group read consecutive vectors, and the sum of the inputs of each lane.
        template <int ROWS>
        struct InputStage {
            static constexpr constant int vectors = ROWS * MOST_VECTORS * SIMD_WIDTH;
            static constexpr constant int sums = ROWS * SIMD_WIDTH;

            threadgroup float4* x;
            threadgroup float* sum;

            InputStage(threadgroup float4* staged_x, threadgroup float* staged_sums, int stage) thread
                : x(staged_x + stage * vectors), sum(staged_sums + stage * sums) {}

            int vector(int r, int v, uint simd_lid) const thread {
                return (r * MOST_VECTORS + v) * SIMD_WIDTH + simd_lid;
            }

            int lane_sum(int r, uint simd_lid) const thread {
                return r * SIMD_WIDTH + simd_lid;
            }
        };

        /// The packed words and the scales of the `RESULTS` weight rows of one lane in
        /// the block whose first row starts at `ws`, read through `format`.
        template <typename Format>
        inline void fetch_block(
            thread const Format& format, const device uint8_t* ws, int row_bytes,
            int row_groups, thread typename Format::Raw (&raw)[RESULTS]) {
            UNROLL_FULL for (int row = 0; row < RESULTS; row++) {
                format.fetch_row(
                    (const device uint32_t*)(ws + row * row_bytes), row * row_groups, raw[row]);
            }
        }

        /// Runs the rows of one threadgroup through the weights `format` reads.
        ///
        /// The loop keeps the weights, the inputs and the results of a block in
        /// its own body: a helper that takes those arrays by reference made the
        /// 4-row matmuls of a Qwen3.8 step about 0.3 ms slower on the M5 Ultra.
        template <typename T, typename Format, int ROWS, int SIMD_GROUPS>
        inline void project_rows(
            Format format, const device T* x, const device uint32_t* w, device T* y,
            int in_vec_size, int out_vec_size, int first_row, int row_count, uint3 tid,
            uint simd_gid, uint simd_lid, threadgroup float4* staged_x,
            threadgroup float* staged_sums) {
            typedef typename Format::Layout Layout;
            typedef StagedRows<ROWS, SIMD_GROUPS> Staged;
            const Layout layout(in_vec_size, tid, simd_gid);
            const device uint8_t* ws = (const device uint8_t*)w + layout.weight_offset(simd_lid);
            format.advance(layout.scale_offset(simd_lid));
            x += first_row * in_vec_size + simd_lid * Layout::values;
            y += first_row * out_vec_size + layout.out_row;

            float pending[Staged::loads][Layout::values];
            UNROLL_FULL for (int load = 0; load < Staged::loads; load++) {
                const int r = Staged::row(simd_gid, load);
                if (r < row_count) {
                    load_vector<T, Layout::values>(x + r * in_vec_size, pending[load]);
                }
            }
            typename Format::Raw raw[RESULTS];
            fetch_block(format, ws, layout.row_bytes, layout.row_groups, raw);

            float result[ROWS][RESULTS] = {};
            int stage = 0;
            for (int k = 0; k < in_vec_size; k += Layout::block) {
                const bool has_next = k + Layout::block < in_vec_size;
                decoded_weight weights[RESULTS][Layout::values];
                typename Format::Scale s[RESULTS];
                UNROLL_FULL for (int row = 0; row < RESULTS; row++) {
                    Format::decode(raw[row], weights[row], s[row]);
                }
                if (has_next) {
                    ws += Layout::block_bytes;
                    format.advance(Layout::groups_per_block);
                    fetch_block(format, ws, layout.row_bytes, layout.row_groups, raw);
                }

                const InputStage<ROWS> input_stage(staged_x, staged_sums, stage);
                UNROLL_FULL for (int load = 0; load < Staged::loads; load++) {
                    const int r = Staged::row(simd_gid, load);
                    if (r < row_count) {
                        UNROLL_FULL for (int v = 0; v < Layout::vectors; v++) {
                            input_stage.x[input_stage.vector(r, v, simd_lid)] = float4(
                                pending[load][4 * v], pending[load][4 * v + 1],
                                pending[load][4 * v + 2], pending[load][4 * v + 3]);
                        }
                        input_stage.sum[input_stage.lane_sum(r, simd_lid)] =
                            Format::sum(pending[load]);
                        if (has_next) {
                            load_vector<T, Layout::values>(
                                x + Layout::block + r * in_vec_size, pending[load]);
                        }
                    }
                }
                x += Layout::block;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                UNROLL_FULL for (int r = 0; r < ROWS; r++) {
                    if (r < row_count) {
                        float x_thread[Layout::values];
                        UNROLL_FULL for (int v = 0; v < Layout::vectors; v++) {
                            const float4 vector = input_stage.x[input_stage.vector(r, v, simd_lid)];
                            x_thread[4 * v] = vector.x;
                            x_thread[4 * v + 1] = vector.y;
                            x_thread[4 * v + 2] = vector.z;
                            x_thread[4 * v + 3] = vector.w;
                        }
                        const float sum = input_stage.sum[input_stage.lane_sum(r, simd_lid)];
                        UNROLL_FULL for (int row = 0; row < RESULTS; row++) {
                            result[r][row] += Format::dot(weights[row], x_thread, s[row], sum);
                        }
                    }
                }
                stage ^= 1;
            }
            store_rows<T, ROWS>(result, y, out_vec_size, row_count, simd_lid);
        }

        """

    /// The start of the kernel bodies: the rows of this threadgroup and the
    /// threadgroup memory of their inputs. The row groups of one output tile
    /// stand side by side along the grid x axis.
    private static let rowRangeSource = """
        const int first_row = int(threadgroup_position_in_grid.x) * ROWS;
        const int row_count = min(ROWS, int(x_shape[0]) - first_row);
        threadgroup float4 staged_x[STAGES * ROWS * MOST_VECTORS * SIMD_WIDTH];
        threadgroup float staged_sums[STAGES * ROWS * SIMD_WIDTH];

        """

    /// The end of the kernel bodies: every argument of `project_rows` after the format.
    private static let projectRowsArguments = """
        x, w, y, int(x_shape[1]), int(w_shape[0]), first_row, row_count,
        threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup,
        staged_x, staged_sums);
        """

    /// The kernel body for affine weights. `x` is `(rows, K)`, `w` is
    /// `(N, K * BITS / 32)`, and `scales` and `biases` are `(N, K / GROUP_SIZE)`.
    private static let affineSource =
        rowRangeSource + """
            project_rows<T, AffineFormat<T, GROUP_SIZE, BITS, SIMD_GROUPS>, ROWS, SIMD_GROUPS>(
            {scales, biases},
            """ + projectRowsArguments

    /// The kernel body for mxfp4 weights. `scales` is `(N, K / 32)` of e8m0
    /// bytes.
    private static let mxfp4Source =
        rowRangeSource + """
            project_rows<T, Mxfp4Format<T, GROUP_SIZE, SIMD_GROUPS>, ROWS, SIMD_GROUPS>({scales},
            """ + projectRowsArguments

    /// The kernels of one weight format, one for each matvec layout.
    ///
    /// - Parameters:
    ///   - name: the start of the kernel names; the layout's suffix ends each.
    ///   - inputNames: the inputs of the kernels.
    ///   - source: the kernel body of the format.
    /// - Returns: the kernel of each layout.
    private static func makeKernels(name: String, inputNames: [String], source: String)
        -> [MatvecLayout: MLXFast.MLXFastKernel]
    {
        Dictionary(
            uniqueKeysWithValues: MatvecLayout.allCases.map { layout in
                (
                    layout,
                    MLXFast.metalKernel(
                        name: "\(name)_\(layout.kernelSuffix)", inputNames: inputNames,
                        outputNames: ["y"], source: source, header: header(layout))
                )
            })
    }

    /// The kernel of affine weights in each matvec layout.
    private static let affineKernels = makeKernels(
        name: "multi_row_affine_qmv", inputNames: ["x", "w", "scales", "biases"],
        source: affineSource)

    /// The kernel of mxfp4 weights in each matvec layout.
    private static let mxfp4Kernels = makeKernels(
        name: "multi_row_mxfp4_qmv", inputNames: ["x", "w", "scales"], source: mxfp4Source)

    /// The projection of `x` by `layer`, with each output row bit-identical
    /// to the projection of that row alone in the input range of the type
    /// comment.
    ///
    /// The kernel runs when ``canRun(_:_:)`` holds: 3 to 8 rows through a
    /// stock `QuantizedLinear` whose single-row matvec is the `qmv_fast` or
    /// the generic `qmv` of MLX over whole blocks. Every other call, one or two rows among them, runs `layer(x)`.
    ///
    /// - Parameters:
    ///   - x: The input, shape `(..., K)`.
    ///   - layer: The projection. A layer that is not a stock
    ///     `QuantizedLinear` always runs its own call.
    /// - Returns: The projection, shape `(..., N)`, of the dtype of `x`.
    public static func quantizedMatmulRows(_ x: MLXArray, _ layer: Linear) -> MLXArray {
        guard canRun(x, layer), let quantized = layer as? QuantizedLinear else {
            return layer(x)
        }
        let output = project(x.reshaped(-1, x.dim(-1)), quantized)
            .reshaped(Array(x.shape.dropLast()) + [quantized.weight.dim(0)])
        guard let bias = quantized.bias else { return output }
        return output + bias
    }

    /// The fewest rows of a verify from which the matvec of MLX runs a
    /// projection faster than the kernel on a GPU with neural accelerators,
    /// for each affine bit width; a bit width with no entry keeps the kernel.
    ///
    /// MLX runs affine weights through `qmv_nax` there from 4 rows at 4 bits
    /// and from 6 rows at other widths. Over the projections of four
    /// Qwen3.8-27B decoder layers and the LM head on the M5
    /// (`Qwen38VerifyRouteProfileTests`, Release, two runs), the kernel took
    /// 0.59-0.61, 1.25, 1.48-1.50, 1.80-1.83 and 2.05 times the time of MLX at
    /// 3 to 7 rows of 4-bit weights, and 0.55-0.76 times at 3 to 5 rows and
    /// 1.22-1.23, 1.66-1.67 and 1.73-1.74 times at 6 to 8 rows of 8-bit
    /// weights.
    static let fewestRowsMLXRunsFaster: [Int: Int] = [
        narrowAffineBits: 4, wideAffineBits: 6,
    ]

    /// The fewest outputs `qmv_nax` reads.
    private static let naxFewestOutputs = 512

    /// The output tile of `qmv_nax`: it reads a whole number of them.
    private static let naxOutputTile = 32

    /// The fewest input numbers `qmv_nax` reads.
    private static let naxFewestInputs = 1024

    /// The input block of `qmv_nax`: it reads a whole number of them.
    private static let naxInputBlock = 128

    /// Tells if the matvec of MLX runs `rows` rows of a projection faster
    /// than the kernel: MLX runs `qmv_nax` for the call on a GPU with neural
    /// accelerators, from the rows of ``fewestRowsMLXRunsFaster`` for the bit
    /// width of the affine weights.
    ///
    /// - Parameters:
    ///   - rows: The rows of the call.
    ///   - outputs: The output width of the projection.
    ///   - width: The input width of the projection.
    ///   - bits: The bits of each weight.
    ///   - mode: The quantization mode of the weights.
    ///   - gpu: The GPU that runs the call, or `nil` for another device.
    /// - Returns: True when the matvec of MLX runs the call faster.
    static func matvecOfMLXIsFaster(
        rows: Int, outputs: Int, width: Int, bits: Int, mode: QuantizationMode,
        gpu: GPUArchitecture?
    ) -> Bool {
        guard gpu?.hasNeuralAccelerators == true, mode == .affine,
            let fewestRows = fewestRowsMLXRunsFaster[bits]
        else { return false }
        return rows >= fewestRows && outputs >= naxFewestOutputs
            && outputs % naxOutputTile == 0 && width >= naxFewestInputs
            && width % naxInputBlock == 0
    }

    /// Tells if the matvec of MLX runs the projection of `x` by `layer`
    /// faster than the kernel on the GPU of the default device.
    ///
    /// - Parameters:
    ///   - x: The input, shape `(..., K)`.
    ///   - layer: The projection.
    /// - Returns: True when `layer` is a `QuantizedLinear` and
    ///   ``matvecOfMLXIsFaster(rows:outputs:width:bits:mode:gpu:)`` holds.
    private static func matvecOfMLXIsFaster(_ x: MLXArray, _ layer: Linear) -> Bool {
        guard let quantized = layer as? QuantizedLinear, x.ndim >= 1, x.dim(-1) > 0 else {
            return false
        }
        return matvecOfMLXIsFaster(
            rows: x.size / x.dim(-1), outputs: quantized.weight.dim(0), width: x.dim(-1),
            bits: quantized.bits, mode: quantized.mode, gpu: GPUArchitecture.current)
    }

    /// The scope of a speculative verify: true while
    /// ``run(asSpeculativeVerify:_:)`` runs the forward pass of a verify.
    private static let speculativeVerifyScope = TaskLocal<Bool>(wrappedValue: false)

    /// Runs `body`, the forward pass of a model call, inside or outside the
    /// scope of a speculative verify.
    ///
    /// Inside the scope, ``projection(_:by:)`` runs 3 to 8 rows through the
    /// kernel, or through the matvec of MLX where that runs them faster. A
    /// model enters it only for a verify, so a prefill (the prompt
    /// tail after a checkpoint among them), a plain decode step and the
    /// drafter keep the matvec of MLX. A compiled trace of a verify reads the
    /// scope when it traces, inside the scope.
    ///
    /// - Parameters:
    ///   - isSpeculativeVerify: True when `body` is the forward pass of a
    ///     speculative verify.
    ///   - body: The forward pass.
    /// - Returns: The result of `body`.
    package static func run<Result>(
        asSpeculativeVerify isSpeculativeVerify: Bool, _ body: () throws -> Result
    ) rethrows -> Result {
        try speculativeVerifyScope.withValue(isSpeculativeVerify, operation: body)
    }

    /// The projection of `x` by `layer`: through
    /// ``quantizedMatmulRows(_:_:)`` inside the scope of a speculative verify
    /// (``run(asSpeculativeVerify:_:)``) where the matvec of MLX does not run
    /// the rows faster
    /// (``matvecOfMLXIsFaster(rows:outputs:width:bits:mode:gpu:)``), else
    /// `layer(x)`.
    ///
    /// - Parameters:
    ///   - x: The input, shape `(..., K)`.
    ///   - layer: The projection.
    /// - Returns: The projection, shape `(..., N)`.
    package static func projection(_ x: MLXArray, by layer: Linear) -> MLXArray {
        guard speculativeVerifyScope.get(), !matvecOfMLXIsFaster(x, layer) else {
            return layer(x)
        }
        return quantizedMatmulRows(x, layer)
    }

    /// Tells if the kernel runs the projection of `x` by `layer`.
    ///
    /// It runs on the GPU for 3 to 8 rows of float16 or bfloat16, through a
    /// stock `QuantizedLinear` with no global scale, of affine 4 or 8 bits in
    /// groups of 32, 64 or 128, or of mxfp4, when MLX runs `qmv_fast` or the
    /// generic `qmv` for one row: the outputs fill whole tiles of 8 and the
    /// input width fills whole blocks of that matvec (`MatvecLayout`).
    ///
    /// - Parameters:
    ///   - x: The input, shape `(..., K)`.
    ///   - layer: The projection.
    /// - Returns: True when ``quantizedMatmulRows(_:_:)`` runs the kernel.
    public static func canRun(_ x: MLXArray, _ layer: Linear) -> Bool {
        guard Device.defaultDevice().deviceType == .gpu,
            let quantized = layer.stockQuantized,
            readsFormat(quantized),
            inputTypes.contains(x.dtype),
            x.ndim >= 1
        else { return false }
        let width = x.dim(-1)
        let rows = width > 0 ? x.size / width : 0
        return (fewestRows ... mostRows).contains(rows)
            && fitsTiles(quantized, width: width, inputType: x.dtype)
    }

    /// Tells if the kernel reads the quantization format of `layer`.
    private static func readsFormat(_ layer: QuantizedLinear) -> Bool {
        switch layer.mode {
        case .affine:
            return affineBits.contains(layer.bits)
                && affineGroupSizes.contains(layer.groupSize)
                && layer.biases != nil
        case .mxfp4:
            return layer.bits == mxfp4Bits && layer.groupSize == mxfp4GroupSize
        case .mxfp8, .nvfp4:
            return false
        }
    }

    /// Tells if the weights, the scales and the biases of `layer` have the
    /// layout of a `(N, width)` projection that the single-row `qmv_fast` or
    /// `qmv` of MLX runs: the outputs fill whole tiles of 8 and the input
    /// fills whole blocks of one SIMD group of that matvec.
    private static func fitsTiles(_ layer: QuantizedLinear, width: Int, inputType: DType) -> Bool {
        let outputs = layer.weight.dim(0)
        let groups = width / layer.groupSize
        let scaleType: DType = layer.mode == .affine ? inputType : .uint8
        return layer.weight.ndim == weightAxes && layer.weight.dtype == .uint32
            && layer.weight.dim(1) * packBits == width * layer.bits
            && layer.scales.shape == [outputs, groups] && layer.scales.dtype == scaleType
            && (layer.biases.map { $0.shape == [outputs, groups] && $0.dtype == inputType }
                ?? true)
            && outputs > 0 && outputs % narrowestTileRows == 0
            && MatvecLayout.of(width: width, bits: layer.bits) != nil
    }

    /// The SIMD groups of a threadgroup over an output width of `outputs`:
    /// the most of 8, 4 and 2 whose tile of 4 output rows for each SIMD
    /// group divides `outputs`.
    static func simdGroups(outputs: Int) -> Int {
        simdGroupChoices.first { outputs % ($0 * resultsPerSimdGroup) == 0 }
            ?? narrowestSimdGroups
    }

    /// The rows each threadgroup holds: the rows split evenly over the
    /// fewest threadgroups that hold at most ``mostRowsPerThreadgroup``.
    static func rowsPerThreadgroup(rows: Int) -> Int {
        let threadgroups = ceilDiv(rows, mostRowsPerThreadgroup)
        return ceilDiv(rows, threadgroups)
    }

    /// The quotient of `dividend` and `divisor`, rounded up.
    private static func ceilDiv(_ dividend: Int, _ divisor: Int) -> Int {
        (dividend + divisor - 1) / divisor
    }

    /// Runs the kernel over `x`, shape `(rows, K)`.
    private static func project(_ x: MLXArray, _ layer: QuantizedLinear) -> MLXArray {
        let rows = x.dim(0)
        let outputs = layer.weight.dim(0)
        let rowsPerGroup = rowsPerThreadgroup(rows: rows)
        let rowGroups = ceilDiv(rows, rowsPerGroup)
        let simdGroups = simdGroups(outputs: outputs)
        let tiles = outputs / (simdGroups * resultsPerSimdGroup)
        let grid = (metalSimdWidth * rowGroups, simdGroups * tiles, 1)
        let threadGroup = (metalSimdWidth, simdGroups, 1)
        var template: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("GROUP_SIZE", layer.groupSize), ("ROWS", rowsPerGroup),
            ("SIMD_GROUPS", simdGroups),
        ]
        guard let layout = MatvecLayout.of(width: x.dim(1), bits: layer.bits) else {
            preconditionFailure("canRun admits only an input width of whole blocks")
        }
        let inputs: [MLXArray]
        let kernel: MLXFast.MLXFastKernel?
        if let biases = layer.biases, layer.mode == .affine {
            template.append(("BITS", layer.bits))
            inputs = [x, layer.weight, layer.scales, biases]
            kernel = affineKernels[layout]
        } else {
            inputs = [x, layer.weight, layer.scales]
            kernel = mxfp4Kernels[layout]
        }
        guard let kernel else { preconditionFailure("Every layout has a kernel") }
        return kernel(
            inputs, template: template, grid: grid, threadGroup: threadGroup,
            outputShapes: [[rows, outputs]], outputDTypes: [x.dtype])[0]
    }
}

extension Linear {
    /// This layer when it is a `QuantizedLinear` itself, not a subclass with a call of its own
    /// (a LoRA adapter, say), and has no global scale: a kernel may read its weights and run in
    /// place of its call.
    package var stockQuantized: QuantizedLinear? {
        guard type(of: self) == QuantizedLinear.self, let quantized = self as? QuantizedLinear,
            quantized.globalScale == nil
        else { return nil }
        return quantized
    }
}
