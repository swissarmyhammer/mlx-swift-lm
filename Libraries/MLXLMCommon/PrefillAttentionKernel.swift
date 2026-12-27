// Copyright © 2026 Apple Inc.
//
// One Metal flash-attention kernel for the short prefill blocks of a
// grouped-query model with a head width of 256, as Qwen3.8 (24 query heads,
// 4 KV heads): a tool result or the turn of a user over a filled cache, and
// the last block of a prompt. A longer block takes the fused kernel of MLX.
//
// MLX does not pick its fused SDPA kernel for this head width. Its op path
// writes the full score tensor of each layer: at a 32k context one block of
// 128 tokens writes `(24, 128, 32768)` scores, then reads them again for the
// softmax and for the value product. This kernel holds the scores of one key
// tile in registers and adds the keys with an online softmax, in float32,
// thus it writes only the output.
//
//  1. A threadgroup reads 8 query tokens of 3 query heads that share one KV
//     head. Two SIMD groups hold each head, each one half of the head width,
//     and the partial scores of the two halves meet in threadgroup memory.
//     The scores and the output are 8x8 SIMD-group matrices. Each matrix row
//     is one token of one head, thus a call of fewer than 8 tokens holds
//     several heads in one matrix (``rowMatrices(heads:tokens:)``).
//  2. Four more SIMD groups only load the key and value tiles into
//     threadgroup memory. They load the next tile while the other SIMD groups
//     read the current one, into a second value tile and into the key tile
//     after the scores of the current tile are done.
//  3. A causal block reads only the keys up to its last token. The tiles
//     that stand fully behind the first token of the block take no mask.

import Foundation
import MLX

/// The attention of a prefill block over its key cache, for grouped-query
/// attention with a head width of 256, in one Metal kernel.
///
/// The kernel output is not bit-exact with the SDPA of MLX: the kernel adds
/// the keys in tiles with an online softmax, in float32, in another order.
/// Its value product reads the softmax weights in float32.
package enum PrefillAttentionKernel {

    /// The fewest query tokens the kernel reads. Below this count the other
    /// attention routes are as fast, and a decode step keeps
    /// ``DecodeAttentionKernel``.
    static let fewestQueries = 64

    /// The query tokens from which a block takes the fused kernel of MLX.
    ///
    /// Measured on the first token of a turn of Qwen3.8-27B (24 query heads,
    /// 4 KV heads, bfloat16) over 2k, 8k and 32k cached tokens. From 192
    /// tokens the fused kernel is 4 to 30% faster on an M5 Ultra and as fast
    /// or 4% faster on an M3 Ultra. At 128 tokens it is 2 to 13% faster on
    /// the M5 Ultra, but up to 6% slower on the M3 Ultra. The time of the
    /// kernels of one layer: `PrefillAttentionRouteProfileTests`.
    static let fewestQueriesOfTheFusedKernel = 192

    /// The only head width the kernel reads, which
    /// ``QuantizedKVAttentionKernel`` shares.
    static let headWidth = 256

    /// The number of query heads of one KV head that one threadgroup reads.
    private static let threadgroupHeads = 3

    /// The number of SIMD groups that share the head width of one query head.
    private static let headParts = 2

    /// The number of SIMD groups of one threadgroup that only load tiles.
    private static let loaderSimdGroups = 4

    /// The number of query tokens one threadgroup reads: one row of a
    /// SIMD-group matrix for each token.
    private static let tokensPerThreadgroup = 8

    /// The number of value tiles in threadgroup memory. The loaders fill one
    /// while the other SIMD groups read the other.
    private static let valueTiles = 2

    /// The padding of each tile row, in values. It moves the rows of a tile
    /// to other threadgroup memory banks.
    private static let tileRowPadding = 8

    /// The number of keys of one tile for 2-byte dtypes.
    private static let halfTileKeys = 16

    /// The number of keys of one tile for float32, whose tiles take two
    /// times the threadgroup memory of one 2-byte tile.
    private static let float32TileKeys = 8

    /// The number of tiles whose keys ``windowedLoopSource`` checks against
    /// the key mask in one pass, before it reads the tiles that hold a key
    /// the mask keeps.
    private static let maskWindowTiles = 64

    /// The dtypes the kernel reads, which ``QuantizedKVAttentionKernel``
    /// shares.
    static let floatTypes: [DType] = [.float32, .float16, .bfloat16]

    /// The Metal header.
    ///
    /// The upper-case constants are the layout constants of this type and
    /// the ``HeadRowsAxis`` axes. Lanes `lane`, `lane ^ nearRowLane` and
    /// `lane ^ farRowLane` hold the elements of one matrix row, thus one row
    /// reduction takes two shuffles.
    ///
    /// `TileRows` reads rows of one KV head from device memory. `copy_tiles`
    /// copies one tile of keys and one tile of values to threadgroup memory:
    /// each thread issues all its loads first, then all its stores, so that
    /// its loads are in flight at the same time. With `WIDE`, one load reads
    /// 16 bytes; this needs side-by-side head numbers and rows on 16-byte
    /// steps, the layout of every key cache. `load_tiles` picks the form. A
    /// key row that the key mask reader of ``AttentionKeyMask`` drops for
    /// every token row of the threadgroup is not read: its tile row holds
    /// zeros.
    ///
    /// MLX writes the kernel signature directly after the header, thus the
    /// header ends in a line break. ``VerifyAttentionKernel`` shares it.
    static let header =
        metalSimdWidthDeclaration + metalMatrixLaneDeclaration + """
            constexpr constant int HEAD_PARTS = \(headParts);
            constexpr constant int LOADER_SIMD_GROUPS = \(loaderSimdGroups);
            constexpr constant int TOKENS = \(tokensPerThreadgroup);
            constexpr constant int VALUE_TILES = \(valueTiles);
            constexpr constant int TILE_PADDING = \(tileRowPadding);
            constexpr constant int MASK_WINDOW_TILES = \(maskWindowTiles);
            constexpr constant int SEQUENCE_AXIS = \(HeadRowsAxis.batch);
            constexpr constant int HEAD_AXIS = \(HeadRowsAxis.head);
            constexpr constant int ROW_AXIS = \(HeadRowsAxis.row);
            constexpr constant int WIDTH_AXIS = \(HeadRowsAxis.width);
            constexpr constant ushort nearRowLane = 1;
            constexpr constant ushort farRowLane = lanesPerQuad * quadColumnBit;
            constexpr constant float maskedScore = -INFINITY;
            #define UNROLL_FULL _Pragma("clang loop unroll(full)")

            static_assert(TOKENS == matrixSide, "one matrix row for each query token");
            static_assert(HEAD_PARTS == 2, "each SIMD group adds the partial scores of one peer");

            """ + AttentionKeyMask.metalDeclarations + """
            template <int BK>
            inline int next_live_tile(
                threadgroup const uchar* live, int window, int windowEnd, int from
            ) {
                for (int first = from; first < windowEnd; first += BK) {
                    if (live[(first - window) / BK] != 0) {
                        return first;
                    }
                }
                return windowEnd;
            }

            template <typename T>
            struct TileRows {
                const device T* first;
                int64_t rowStep;
                int64_t numberStep;

                template <typename Unit>
                inline Unit read(int row, int column) const {
                    return *(const device Unit*)(first + row * rowStep + column * numberStep);
                }
            };

            template <typename T, typename Strides>
            inline bool wide_rows(Strides strides) {
                constexpr int64_t perChunk = sizeof(uint4) / sizeof(T);
                return strides[WIDTH_AXIS] == 1 && strides[ROW_AXIS] % perChunk == 0
                    && strides[HEAD_AXIS] % perChunk == 0 && strides[SEQUENCE_AXIS] % perChunk == 0;
            }

            template <typename T, int DIM, int ROWS, int THREADS, bool WIDE, typename Mask>
            inline void copy_tiles(
                threadgroup T* keyTile, threadgroup T* valueTile, TileRows<T> keys, TileRows<T> values,
                Mask keyMask, int first, int count, uint threadIndex
            ) {
                typedef typename metal::conditional<WIDE, uint4, T>::type Unit;
                constexpr int perUnit = sizeof(Unit) / sizeof(T);
                constexpr int unitsPerRow = DIM / perUnit;
                constexpr int units = ROWS * unitsPerRow;
                constexpr int perThread = (units + THREADS - 1) / THREADS;
                constexpr int tileStride = DIM + TILE_PADDING;
                Unit keyUnits[perThread];
                Unit valueUnits[perThread];
                UNROLL_FULL for (int i = 0; i < perThread; i++) {
                    int unit = threadIndex + i * THREADS;
                    int row = unit / unitsPerRow;
                    int column = (unit % unitsPerRow) * perUnit;
                    bool real = (units % THREADS == 0 || unit < units) && first + row < count
                        && keyMask.keeps(first + row);
                    keyUnits[i] = real ? keys.template read<Unit>(first + row, column) : Unit(0);
                    valueUnits[i] = real ? values.template read<Unit>(first + row, column) : Unit(0);
                }
                UNROLL_FULL for (int i = 0; i < perThread; i++) {
                    int unit = threadIndex + i * THREADS;
                    if (units % THREADS == 0 || unit < units) {
                        int row = unit / unitsPerRow;
                        int column = (unit % unitsPerRow) * perUnit;
                        *(threadgroup Unit*)(keyTile + row * tileStride + column) = keyUnits[i];
                        *(threadgroup Unit*)(valueTile + row * tileStride + column) = valueUnits[i];
                    }
                }
            }

            template <typename T, int DIM, int ROWS, int THREADS, typename Mask>
            inline void load_tiles(
                bool wide, threadgroup T* keyTile, threadgroup T* valueTile, TileRows<T> keys,
                TileRows<T> values, Mask keyMask, int first, int count, uint threadIndex
            ) {
                if (wide) {
                    copy_tiles<T, DIM, ROWS, THREADS, true>(
                        keyTile, valueTile, keys, values, keyMask, first, count, threadIndex);
                } else {
                    copy_tiles<T, DIM, ROWS, THREADS, false>(
                        keyTile, valueTile, keys, values, keyMask, first, count, threadIndex);
                }
            }

            """

    /// The first part of the kernel body, which ``VerifyAttentionKernel``
    /// shares: the layout of the threadgroup, the queries of its token rows
    /// and an empty online softmax.
    ///
    /// SIMD group `g` below `ROW_MATRICES * HEAD_PARTS` holds matrix
    /// `g / HEAD_PARTS` of the threadgroup and the head-width part
    /// `g % HEAD_PARTS`; the SIMD groups above it are loaders. The matrices
    /// hold the token rows of the `THREADGROUP_HEADS` query heads one after
    /// the other, the tokens of one head side by side, and `realRow` is false
    /// for the rows behind the last token. `keyEnd` is the end of the keys
    /// the token rows of the threadgroup read.
    ///
    /// A key range part follows it, which sets `loopFirst` and `loopEnd`, the
    /// keys the threadgroup reads, then ``loopSource``.
    ///
    /// It joins ``layoutSource``, the readers of the plain keys and values
    /// (``tileRowsSource``), a key mask reader that keeps every key, and
    /// ``querySource``.
    static let setupSource =
        layoutSource + tileRowsSource + AttentionKeyMask.unmaskedSource + querySource

    /// The first part of ``setupSource``, which
    /// ``QuantizedKVAttentionKernel`` shares: the layout of the threadgroup.
    ///
    /// A rows part follows it, which sets the tile readers `keyRows` and
    /// `valueRows` of the KV head of the threadgroup, the flag `wide` of
    /// their loads and the key mask reader `keyMask` of its token rows, then
    /// ``querySource``.
    static let layoutSource = """
        constexpr int partDim = DIM / HEAD_PARTS;
        constexpr int dimFrags = partDim / matrixSide;
        constexpr int keyFrags = BK / matrixSide;
        constexpr int laneScores = keyFrags * elementsPerLane;
        constexpr int computeGroups = ROW_MATRICES * HEAD_PARTS;
        constexpr int computeThreads = computeGroups * SIMD_WIDTH;
        constexpr int allThreads = (computeGroups + LOADER_SIMD_GROUPS) * SIMD_WIDTH;
        constexpr int loaderThreads = LOADER_SIMD_GROUPS * SIMD_WIDTH;
        constexpr int tileSize = BK * (DIM + TILE_PADDING);
        constexpr int tileStride = DIM + TILE_PADDING;
        constexpr int headGroups = GQA / THREADGROUP_HEADS;
        static_assert(GQA % THREADGROUP_HEADS == 0, "whole head groups for each KV head");
        static_assert(partDim % matrixSide == 0 && BK % matrixSide == 0, "whole matrices");
        threadgroup T tiles[(1 + VALUE_TILES) * tileSize];
        threadgroup float exchange[computeGroups * laneScores * SIMD_WIDTH];

        ushort lane = thread_index_in_simdgroup;
        ushort simdGroup = simdgroup_index_in_threadgroup;
        uint threadIndex = thread_position_in_threadgroup.x;
        bool loader = simdGroup >= computeGroups;
        int queryCount = queries_shape[ROW_AXIS];
        int keyCount = keys_shape[ROW_AXIS];
        uint kvHeads = keys_shape[HEAD_AXIS];
        uint queryHeads = queries_shape[HEAD_AXIS];
        uint place = threadgroup_position_in_grid.y;
        uint sequence = place / (kvHeads * headGroups);
        uint kvHead = (place / headGroups) % kvHeads;
        int dimFirst = (simdGroup % HEAD_PARTS) * partDim;
        int firstToken = threadgroup_position_in_grid.x * TOKENS;
        int offset = keyCount - queryCount;
        int keyEnd = CAUSAL ? min(keyCount, offset + firstToken + TOKENS) : keyCount;
        short2 at = lane_coordinate(lane);
        int headTokens = min(queryCount, TOKENS);
        int matrixRow = (simdGroup / HEAD_PARTS) * TOKENS + at.y;
        int head = matrixRow / headTokens;
        int token = firstToken + matrixRow % headTokens;
        bool realRow = head < THREADGROUP_HEADS && token < queryCount;
        uint queryHead = kvHead * GQA + (place % headGroups) * THREADGROUP_HEADS + head;

        """

    /// The rows part of ``setupSource``, which ``VerifyAttentionKernel``
    /// shares: tile readers of the plain keys and values, and the flag of
    /// their 16-byte loads.
    static let tileRowsSource = """

        TileRows<T> keyRows = {
            keys + sequence * keys_strides[SEQUENCE_AXIS] + kvHead * keys_strides[HEAD_AXIS],
            keys_strides[ROW_AXIS], keys_strides[WIDTH_AXIS]};
        TileRows<T> valueRows = {
            values + sequence * values_strides[SEQUENCE_AXIS] + kvHead * values_strides[HEAD_AXIS],
            values_strides[ROW_AXIS], values_strides[WIDTH_AXIS]};
        bool wide = wide_rows<T>(keys_strides) && wide_rows<T>(values_strides);

        """

    /// The last part of ``setupSource``, which ``QuantizedKVAttentionKernel``
    /// shares: the queries of the token row of this SIMD group and an empty
    /// online softmax.
    static let querySource = """
        const device T* queryRows = queries + sequence * queries_strides[SEQUENCE_AXIS]
            + queryHead * queries_strides[HEAD_AXIS];

        // The queries of this token row and head-width part, and an empty
        // output.
        simdgroup_matrix<T, matrixSide, matrixSide> query[dimFrags];
        simdgroup_matrix<float, matrixSide, matrixSide> out[dimFrags];
        UNROLL_FULL for (int d = 0; d < dimFrags; d++) {
            UNROLL_FULL for (int e = 0; e < elementsPerLane; e++) {
                int column = dimFirst + d * matrixSide + at.x + e;
                query[d].thread_elements()[e] = realRow
                    ? queryRows[token * queries_strides[ROW_AXIS] + column * queries_strides[WIDTH_AXIS]]
                    : T(0);
            }
            out[d] = make_filled_simdgroup_matrix<float, matrixSide, matrixSide>(0.0f);
        }
        float rowMax = maskedScore;
        float rowSum = 0.0f;
        float factor = scale[0] * M_LOG2E_F;

        """

    /// The key range of a prefill threadgroup: each key its token rows read.
    private static let prefillRangeSource = """
        int loopFirst = 0;
        int loopEnd = keyEnd;

        """

    /// The online softmax of the token rows over the keys
    /// `loopFirst ..< loopEnd`, which ``VerifyAttentionKernel`` shares. It
    /// leaves the unnormalized output in `out`, the largest score of each
    /// token row in `rowMax`, in base 2, and the sum of its weights in
    /// `rowSum`.
    ///
    /// Each tile takes two threadgroup barriers on every SIMD group: one after
    /// the partial scores, when the key tile is free, and one at the end, when
    /// the next tiles are in place. Only a tile that reaches past the first
    /// key the first token row does not read, or past the range, takes the
    /// mask. A token row that sees no key yet keeps an empty softmax: its
    /// largest score stays `maskedScore`, and its weights stay zero. Each
    /// score of a real token row also takes the bias of `keyMask`.
    static let loopSource = """
        int openEnd = CAUSAL ? min(loopEnd, offset + firstToken + 1) : loopEnd;
        load_tiles<T, DIM, BK, allThreads>(
            wide, tiles, tiles + tileSize, keyRows, valueRows, keyMask, loopFirst, keyCount,
            threadIndex);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int tile = 0;
        for (int first = loopFirst; first < loopEnd; first += BK, tile++) {
            int next = first + BK;
            int stepEnd = loopEnd;
        """ + tileStepSource + """
            }

            """

    /// The online softmax of ``loopSource`` over the tiles that hold a key
    /// that `keyMask` keeps, which ``VerifyAttentionKernel`` and
    /// ``QuantizedKVAttentionKernel`` read with a mask array.
    ///
    /// The threadgroup checks the keys of ``maskWindowTiles`` tiles against
    /// the key mask in one pass, and marks each tile with a key that a token
    /// row keeps. It then reads the marked tiles alone, as ``loopSource``
    /// reads every tile, and it loads the first marked tile of each pass
    /// before it reads it. Thus a mask that keeps a few blocks of keys costs
    /// the reads of their tiles, and one byte of the mask for each key and
    /// token row.
    static let windowedLoopSource = """
        int openEnd = CAUSAL ? min(loopEnd, offset + firstToken + 1) : loopEnd;
        threadgroup uchar liveTiles[MASK_WINDOW_TILES];
        static_assert(MASK_WINDOW_TILES <= allThreads, "one thread clears each tile mark");

        int tile = 0;
        for (int window = loopFirst; window < loopEnd; window += MASK_WINDOW_TILES * BK) {
            int windowEnd = min(loopEnd, window + MASK_WINDOW_TILES * BK);
            if (threadIndex < MASK_WINDOW_TILES) {
                liveTiles[threadIndex] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int key = window + int(threadIndex); key < windowEnd; key += allThreads) {
                if (keyMask.keeps(key)) {
                    liveTiles[(key - window) / BK] = 1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int start = next_live_tile<BK>(liveTiles, window, windowEnd, window);
            if (start < windowEnd) {
                load_tiles<T, DIM, BK, allThreads>(
                    wide, tiles, tiles + (1 + tile % VALUE_TILES) * tileSize, keyRows, valueRows,
                    keyMask, start, keyCount, threadIndex);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int next = windowEnd;
            for (int first = start; first < windowEnd; first = next, tile++) {
                next = next_live_tile<BK>(liveTiles, window, windowEnd, first + BK);
                int stepEnd = windowEnd;
        """ + tileStepSource + """
                }
            }

            """

    /// The step of one tile of ``loopSource`` and ``windowedLoopSource``: the
    /// scores, the online softmax and the weighted values of the tile that
    /// starts at key `first`. The loaders load the tile at key `next` while
    /// the other SIMD groups read this one, when it stands before `stepEnd`.
    private static let tileStepSource = """
            threadgroup T* keyTile = tiles;
            threadgroup T* valueTile = tiles + (1 + tile % VALUE_TILES) * tileSize;

            // A loader waits for the partial scores, which free the key
            // tile, and loads the next tiles.
            if (loader) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (next < stepEnd) {
                    load_tiles<T, DIM, BK, loaderThreads>(
                        wide, keyTile, tiles + (1 + (tile + 1) % VALUE_TILES) * tileSize, keyRows,
                        valueRows, keyMask, next, keyCount, threadIndex - computeThreads);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            // The partial scores of this head-width part.
            simdgroup_matrix<float, matrixSide, matrixSide> scores[keyFrags];
            UNROLL_FULL for (int k = 0; k < keyFrags; k++) {
                scores[k] = make_filled_simdgroup_matrix<float, matrixSide, matrixSide>(0.0f);
            }
            UNROLL_FULL for (int d = 0; d < dimFrags; d++) {
                simdgroup_matrix<T, matrixSide, matrixSide> keyMatrix[keyFrags];
                simdgroup_barrier(mem_flags::mem_none);
                UNROLL_FULL for (int k = 0; k < keyFrags; k++) {
                    simdgroup_load(
                        keyMatrix[k], keyTile + k * matrixSide * tileStride + dimFirst + d * matrixSide,
                        tileStride, ulong2(0, 0), true);
                }
                simdgroup_barrier(mem_flags::mem_none);
                UNROLL_FULL for (int k = 0; k < keyFrags; k++) {
                    simdgroup_multiply_accumulate(scores[k], query[d], keyMatrix[k], scores[k]);
                }
            }

            // The whole scores: each SIMD group adds the part of its peer.
            UNROLL_FULL for (int k = 0; k < keyFrags; k++) {
                UNROLL_FULL for (int e = 0; e < elementsPerLane; e++) {
                    exchange[(simdGroup * laneScores + k * elementsPerLane + e) * SIMD_WIDTH + lane] =
                        scores[k].thread_elements()[e];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ushort peer = simdGroup ^ (HEAD_PARTS - 1);
            UNROLL_FULL for (int k = 0; k < keyFrags; k++) {
                UNROLL_FULL for (int e = 0; e < elementsPerLane; e++) {
                    scores[k].thread_elements()[e] +=
                        exchange[(peer * laneScores + k * elementsPerLane + e) * SIMD_WIDTH + lane];
                }
            }

            // The online softmax, in base 2. Only a tile that reaches past
            // the first token of the block, or past the last key, takes the
            // mask.
            bool masked = first + BK > openEnd;
            float tileMax = maskedScore;
            UNROLL_FULL for (int k = 0; k < keyFrags; k++) {
                UNROLL_FULL for (int e = 0; e < elementsPerLane; e++) {
                    float score = scores[k].thread_elements()[e] * factor;
                    int key = first + k * matrixSide + at.x + e;
                    if (keyMask.masks() && realRow && key < loopEnd) {
                        score += keyMask.bias(head, token - firstToken, key) * M_LOG2E_F;
                    }
                    if (masked) {
                        bool visible = key < loopEnd && (!CAUSAL || key <= offset + token);
                        score = visible ? score : maskedScore;
                    }
                    scores[k].thread_elements()[e] = score;
                    tileMax = max(tileMax, score);
                }
            }
            tileMax = max(tileMax, simd_shuffle_xor(tileMax, nearRowLane));
            tileMax = max(tileMax, simd_shuffle_xor(tileMax, farRowLane));
            float largest = max(rowMax, tileMax);
            bool empty = largest == maskedScore;
            float correction = empty ? 1.0f : fast::exp2(rowMax - largest);
            rowMax = largest;
            float tileSum = 0.0f;
            simdgroup_matrix<float, matrixSide, matrixSide> weights[keyFrags];
            UNROLL_FULL for (int k = 0; k < keyFrags; k++) {
                UNROLL_FULL for (int e = 0; e < elementsPerLane; e++) {
                    float weight = empty ? 0.0f : fast::exp2(scores[k].thread_elements()[e] - largest);
                    weights[k].thread_elements()[e] = weight;
                    tileSum += weight;
                }
            }
            tileSum += simd_shuffle_xor(tileSum, nearRowLane);
            tileSum += simd_shuffle_xor(tileSum, farRowLane);
            rowSum = rowSum * correction + tileSum;
            UNROLL_FULL for (int d = 0; d < dimFrags; d++) {
                out[d].thread_elements() *= correction;
            }

            // The weighted values, in float32: the weights keep their float32
            // bits, and each value widens to float32 exactly.
            UNROLL_FULL for (int d = 0; d < dimFrags; d++) {
                simdgroup_matrix<T, matrixSide, matrixSide> valueMatrix[keyFrags];
                simdgroup_barrier(mem_flags::mem_none);
                UNROLL_FULL for (int k = 0; k < keyFrags; k++) {
                    simdgroup_load(
                        valueMatrix[k], valueTile + k * matrixSide * tileStride + dimFirst + d * matrixSide,
                        tileStride);
                }
                simdgroup_barrier(mem_flags::mem_none);
                UNROLL_FULL for (int k = 0; k < keyFrags; k++) {
                    simdgroup_matrix<float, matrixSide, matrixSide> wideValues;
                    UNROLL_FULL for (int e = 0; e < elementsPerLane; e++) {
                        wideValues.thread_elements()[e] = float(valueMatrix[k].thread_elements()[e]);
                    }
                    simdgroup_multiply_accumulate(out[d], weights[k], wideValues, out[d]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """

    /// The last part of the kernel body: the normalized output of each token
    /// row.
    private static let outputSource = """
        if (!loader && realRow) {
            float inverse = 1.0f / rowSum;
            size_t rowBase = ((size_t(sequence) * queryHeads + queryHead) * queryCount + token) * DIM;
            UNROLL_FULL for (int d = 0; d < dimFrags; d++) {
                UNROLL_FULL for (int e = 0; e < elementsPerLane; e++) {
                    output[rowBase + dimFirst + d * matrixSide + at.x + e] =
                        T(out[d].thread_elements()[e] * inverse);
                }
            }
        }
        """

    /// The kernel body: each token row reads every key of its causal range.
    private static let source = setupSource + prefillRangeSource + loopSource + outputSource

    /// The kernel. It reads the strides of the queries, the keys and the
    /// values, so a cache slice reaches it with no copy.
    private static let kernel = MLXFast.metalKernel(
        name: "prefill_attention",
        inputNames: ["queries", "keys", "values", "scale"],
        outputNames: ["output"],
        source: source,
        header: header,
        ensureRowContiguous: false)

    /// Tells if the kernel runs one attention call: the default device is
    /// the GPU, the call has at least ``fewestQueries`` query tokens, the
    /// layout holds its shapes (``layoutHolds(queries:keys:values:)``), and
    /// the mask is causal over at least as many keys as queries, or there is
    /// no mask.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The keys, shape `(batch, kvHeads, keys, headDim)`.
    ///   - values: The values, of the shape of `keys`.
    ///   - mask: The mask of the call.
    /// - Returns: True when the kernel runs the call.
    static func canRun(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> Bool {
        guard layoutHolds(queries: queries, keys: keys, values: values),
            queries.dim(HeadRowsAxis.row) >= fewestQueries,
            let causal = causalFlag(of: mask)
        else { return false }
        return !causal || keys.dim(HeadRowsAxis.row) >= queries.dim(HeadRowsAxis.row)
    }

    /// Tells if the threadgroup layout of this kernel, which
    /// ``VerifyAttentionKernel`` shares, holds the shapes of a call: the
    /// default device is the GPU, there is at least one key, the heads are
    /// 256 numbers wide, each threadgroup gets a whole head group, and the
    /// queries, the keys and the values share one float dtype.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The keys, shape `(batch, kvHeads, keys, headDim)`.
    ///   - values: The values, of the shape of `keys`.
    /// - Returns: True when the layout holds the shapes.
    static func layoutHolds(queries: MLXArray, keys: MLXArray, values: MLXArray) -> Bool {
        guard Device.defaultDevice().deviceType == .gpu,
            queries.ndim == HeadRowsAxis.count, keys.ndim == HeadRowsAxis.count,
            values.shape == keys.shape, keys.dim(HeadRowsAxis.row) > 0,
            queries.dim(HeadRowsAxis.batch) == keys.dim(HeadRowsAxis.batch),
            queries.dim(HeadRowsAxis.width) == headWidth, keys.dim(HeadRowsAxis.width) == headWidth,
            floatTypes.contains(queries.dtype),
            keys.dtype == queries.dtype, values.dtype == queries.dtype
        else { return false }
        return headGroupsFit(
            queryHeads: queries.dim(HeadRowsAxis.head), kvHeads: keys.dim(HeadRowsAxis.head))
    }

    /// Tells if the query heads of each KV head make whole threadgroup head
    /// groups, a rule ``QuantizedKVAttentionKernel`` shares.
    ///
    /// - Parameters:
    ///   - queryHeads: The number of query heads.
    ///   - kvHeads: The number of KV heads.
    /// - Returns: True when each KV head has whole head groups.
    static func headGroupsFit(queryHeads: Int, kvHeads: Int) -> Bool {
        guard kvHeads > 0, queryHeads % kvHeads == 0 else { return false }
        return (queryHeads / kvHeads) % threadgroupHeads == 0
    }

    /// The causal flag of a mask this kernel and ``VerifyAttentionKernel``
    /// read: true for a causal mask, false for no mask, and `nil` for a mask
    /// they do not read.
    static func causalFlag(of mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool? {
        if case .causal = mask { return true }
        if case .none = mask { return false }
        return nil
    }

    /// The SIMD-group matrices that hold the token rows of some query heads:
    /// the fewest matrices of 8 rows for one row of each token of each head.
    ///
    /// Each matrix takes ``headParts`` SIMD groups, and each costs its matrix
    /// products and its softmax for every key tile, used rows or not, thus
    /// the fewer tokens of a verify fill fewer matrices.
    ///
    /// - Parameters:
    ///   - heads: The query heads of one threadgroup.
    ///   - tokens: The query tokens of the call. One threadgroup reads
    ///     ``tokensPerThreadgroup`` of them at most.
    /// - Returns: The matrices of one threadgroup.
    static func rowMatrices(heads: Int, tokens: Int) -> Int {
        let rows = heads * min(tokens, tokensPerThreadgroup)
        return (rows + tokensPerThreadgroup - 1) / tokensPerThreadgroup
    }

    /// The number of keys of one tile for a dtype: the most keys whose key
    /// tile and two value tiles fit in threadgroup memory.
    private static func tileKeys(_ dtype: DType) -> Int {
        dtype == .float32 ? float32TileKeys : halfTileKeys
    }

    /// Runs a kernel of this threadgroup layout over the queries: one
    /// threadgroup for each block of token rows, each head group of each KV
    /// head of each sequence, and each of `keyBlocks` key blocks.
    ///
    /// - Parameters:
    ///   - kernel: A kernel built from ``header``, ``setupSource`` and
    ///     ``loopSource``.
    ///   - inputs: The inputs of the kernel, the queries and the keys first.
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The keys, shape `(batch, kvHeads, keys, headDim)`.
    ///   - causal: The causal flag of the call.
    ///   - keyBlocks: The number of key blocks.
    ///   - headsPerThreadgroup: The query heads of one KV head that one
    ///     threadgroup reads, a multiple of 3 that divides the query heads of
    ///     each KV head.
    ///   - outputShapes: The shape of each output.
    ///   - outputDTypes: The dtype of each output.
    /// - Returns: The outputs of the kernel.
    static func run(
        _ kernel: MLXFast.MLXFastKernel, inputs: [MLXArray], queries: MLXArray, keys: MLXArray,
        causal: Bool, keyBlocks: Int, headsPerThreadgroup: Int = threadgroupHeads,
        outputShapes: [[Int]], outputDTypes: [DType]
    ) -> [MLXArray] {
        let groupSize = queries.dim(HeadRowsAxis.head) / keys.dim(HeadRowsAxis.head)
        let matrices = rowMatrices(
            heads: headsPerThreadgroup, tokens: queries.dim(HeadRowsAxis.row))
        let threads = (matrices * headParts + loaderSimdGroups) * metalSimdWidth
        let tokenBlocks =
            (queries.dim(HeadRowsAxis.row) + tokensPerThreadgroup - 1) / tokensPerThreadgroup
        let headBlocks =
            keys.dim(HeadRowsAxis.batch) * keys.dim(HeadRowsAxis.head)
            * (groupSize / headsPerThreadgroup)
        return kernel(
            inputs,
            template: [
                ("T", queries.dtype), ("DIM", headWidth), ("GQA", groupSize),
                ("BK", tileKeys(queries.dtype)), ("CAUSAL", causal),
                ("THREADGROUP_HEADS", headsPerThreadgroup), ("ROW_MATRICES", matrices),
            ],
            grid: (threads * tokenBlocks, headBlocks, keyBlocks),
            threadGroup: (threads, 1, 1),
            outputShapes: outputShapes,
            outputDTypes: outputDTypes)
    }

    /// The attention output of each query token over the keys.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The keys, shape `(batch, kvHeads, keys, headDim)`. A slice
    ///     of the first rows of a larger cache buffer reaches the kernel with
    ///     no copy.
    ///   - values: The values, of the shape of `keys`.
    ///   - scale: The factor each score takes before the softmax.
    ///   - causal: True when query `t` reads only the keys up to key
    ///     `keys - tokens + t`, the causal mask of MLX.
    /// - Returns: The attention output, of the shape and the dtype of
    ///   `queries`.
    static func attention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, causal: Bool
    ) -> MLXArray {
        preconditionOnResults(
            canRun(queries: queries, keys: keys, values: values, mask: causal ? .causal : .none),
            "the prefill attention kernel cannot read queries \(queries.shape) "
                + "over keys \(keys.shape)")
        return run(
            kernel, inputs: [queries, keys, values, MLXArray([scale])], queries: queries,
            keys: keys, causal: causal, keyBlocks: 1, outputShapes: [queries.shape],
            outputDTypes: [queries.dtype])[0]
    }

    /// The scaled dot-product attention of a call: this kernel or, from
    /// ``fewestQueriesOfTheFusedKernel`` tokens, the fused kernel of MLX when
    /// this kernel can run the call, else the route of
    /// ``VerifyAttentionKernel``, which reads the few tokens of a speculative
    /// verify over a long cache and gives every other call to the route of
    /// ``DecodeAttentionKernel``.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The keys, shape `(batch, kvHeads, keys, headDim)`.
    ///   - values: The values, of the shape of `keys`.
    ///   - scale: The factor each score takes before the softmax.
    ///   - mask: The mask of the call.
    /// - Returns: The attention output, of the shape and the dtype of
    ///   `queries`.
    package static func scaledDotProductAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        guard canRun(queries: queries, keys: keys, values: values, mask: mask),
            let causal = causalFlag(of: mask)
        else {
            return VerifyAttentionKernel.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        guard queries.dim(HeadRowsAxis.row) < fewestQueriesOfTheFusedKernel else {
            return matrixFreeScaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: mask,
                minimumLength: fewestQueriesOfTheFusedKernel)
        }
        return attention(queries: queries, keys: keys, values: values, scale: scale, causal: causal)
    }

    /// The attention of rotated queries over the cache of a layer, after the
    /// cache takes the new keys and values. A plain key cache gives its keys
    /// to ``scaledDotProductAttention(queries:keys:values:scale:mask:)``,
    /// which reads a prefill block with this kernel, the few tokens of a
    /// speculative verify with ``VerifyAttentionKernel``, and one query over
    /// a long cache with ``DecodeAttentionKernel``. A quantized cache gives
    /// its packed keys to
    /// ``QuantizedKVAttentionKernel/scaledDotProductAttention(queries:quantizedKeys:quantizedValues:scale:mask:groupSize:bits:mode:)``,
    /// which reads a decode step and a verify over an 8-bit cache in its
    /// kernels and gives every other call, a prefill among them, to
    /// ``quantizedCacheAttention(queries:quantizedKeys:quantizedValues:scale:mask:groupSize:bits:mode:sinks:)``. A
    /// TurboQuant or cache-native cache, and a call with no cache, keep the
    /// route of
    /// ``MLXLMCommon/attentionWithCacheUpdate(queries:keys:values:cache:scale:mask:sinks:)``.
    ///
    /// The prefill kernel reads a causal mask mode or no mask. The verify and
    /// the decode kernels also read a mask array that ``AttentionKeyMask``
    /// reads, as the QSA indexer of qwen4_exp gives one past its budget. Any
    /// other mask keeps the SDPA of MLX.
    ///
    /// - Parameters:
    ///   - queries: The rotated queries, shape `(batch, heads, tokens, headDim)`.
    ///   - keys: The rotated new keys, shape `(batch, kvHeads, tokens, headDim)`.
    ///   - values: The new values, of the shape of `keys`.
    ///   - cache: The cache of the layer, or `nil`.
    ///   - scale: The factor each score takes before the softmax.
    ///   - mask: The mask of the call.
    /// - Returns: The attention output, of the shape of `queries`.
    package static func attentionWithCacheUpdate(
        queries: MLXArray, keys: MLXArray, values: MLXArray, cache: KVCache?, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        guard let cache, !(cache is TurboQuantKVCache), !(cache is KVCacheAttentionProtocol)
        else {
            return MLXLMCommon.attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: cache, scale: scale,
                mask: mask)
        }
        if let quantizedCache = cache as? QuantizedKVCacheProtocol {
            let (quantizedKeys, quantizedValues) = quantizedCache.updateQuantized(
                keys: keys, values: values)
            return QuantizedKVAttentionKernel.scaledDotProductAttention(
                queries: queries, quantizedKeys: quantizedKeys, quantizedValues: quantizedValues,
                scale: scale, mask: mask, groupSize: quantizedCache.groupSize,
                bits: quantizedCache.bits, mode: quantizedCache.mode)
        }
        let (cachedKeys, cachedValues) = cache.update(keys: keys, values: values)
        return scaledDotProductAttention(
            queries: queries, keys: cachedKeys, values: cachedValues, scale: scale, mask: mask)
    }
}
