// Copyright © 2026 Apple Inc.
//
// Two Metal kernels for the attention of one query token over a long key
// cache, for grouped-query attention.
//
// The SDPA of MLX gives one SIMD group to each query head, thus each SIMD
// group of a threadgroup reads the same key and value rows again. At a 32k
// context it reads the cache of the Qwen3.8 shape (24 query heads, 4 KV heads,
// head width 256) at about 465 GB/s. These kernels give each SIMD group one
// head group of the query heads of one KV head, and the SIMD groups of the
// other head groups read the same key rows. The Qwen3.8 shape makes 2 head
// groups of 3 heads, so two SIMD groups share each row, and each SIMD group
// reads its own key rows: the kernels read its cache at about 600 GB/s. The 12
// query heads of each KV head of qwen4_exp make 4 head groups of 3 heads, so
// the four SIMD groups of a threadgroup share each row.
//
//  1. The block pass. Each threadgroup reads one block of the keys of one KV
//     head and gives, for each query head of that KV head, the largest score,
//     the sum of the weights, and the weighted sum of the values, in float32.
//     A call with a mask array, as the QSA indexer of qwen4_exp gives one past
//     its budget (``AttentionKeyMask``), takes the block pass that reads the
//     mask and skips the rows of each key that no head of a head group keeps.
//  2. The combine pass. Each threadgroup reads the blocks of one query head
//     and gives the attention output.

import Foundation
import MLX

/// The attention of one query token over a long key cache, for grouped-query
/// attention, in two Metal kernels.
///
/// The kernel output is not bit-exact with the SDPA of MLX: the kernel adds
/// the keys in blocks with an online softmax, in float32, in another order.
package enum DecodeAttentionKernel {

    /// The fewest cached keys the kernel reads. Below this count the SDPA of
    /// MLX is faster, because it reads the keys in one pass.
    static let fewestKeys = 1024

    /// The number of SIMD groups of one threadgroup of the block pass.
    private static let blockSimdGroups = 4

    /// The fewest groups the query heads of one KV head make: two SIMD
    /// groups share each key row, and each key stream of a threadgroup reads
    /// its own rows. The Qwen3.8 shape takes this count. The decode block
    /// pass of ``QuantizedKVAttentionKernel`` reads only this count.
    static let fewestHeadGroups = 2

    /// The most groups the query heads of one KV head make: one for each
    /// SIMD group of a threadgroup, which then reads each key row in every
    /// SIMD group.
    private static let mostHeadGroups = blockSimdGroups

    /// The head group counts a call picks from, fewest first. Each SIMD
    /// group holds one group of heads, and the SIMD groups of the other
    /// groups read the same key rows. Each count divides
    /// ``blockSimdGroups``.
    private static let headGroupChoices = [fewestHeadGroups, mostHeadGroups]

    /// The number of SIMD groups of one threadgroup of the combine pass.
    private static let combineSimdGroups = 8

    /// The most query numbers one lane holds in registers: the heads of one
    /// group times the numbers of one head that one lane reads. The Qwen3.8
    /// shape holds 3 heads of 8 numbers.
    private static let mostQueryNumbersPerLane = 24

    /// The number of keys one block holds when the block count is not at a
    /// limit.
    private static let targetKeysPerBlock = 128

    /// The fewest blocks of one KV head.
    private static let fewestBlocks = 32

    /// The most blocks of one KV head.
    private static let mostBlocks = 128

    /// The axis of the `(rows, blocks)` block results that holds the blocks.
    private static let blockAxis = 1

    /// The dtypes the kernels read.
    private static let floatTypes: [DType] = [.float32, .float16, .bfloat16]

    /// The Metal header.
    ///
    /// The upper-case constants are the layout constants of this type and
    /// the ``HeadRowsAxis`` axes, written once here so that a kernel call
    /// names only the template arguments that change with the shape, the
    /// head group count `HEAD_GROUPS` among them. A short call list keeps the
    /// graph build of a decode step cheap.
    ///
    /// `lowestScore` stands below every real score. `UNROLL_FULL` unrolls a
    /// loop with a count the compiler knows. Each loop that indexes the
    /// per-lane arrays must unroll, else the arrays leave the registers.
    ///
    /// `LaneRows` reads the numbers of one lane from the rows of one KV
    /// head. With `UNIT_STEP` the numbers stand side by side, which is the
    /// layout of every key cache, and the reads join into wide loads.
    ///
    /// `GroupSoftmax` holds the queries and the online softmax of the heads
    /// of one head group, and adds one key stream to them. The stream reads
    /// its rows through any reader with the `read` of `LaneRows`, thus
    /// ``QuantizedKVAttentionKernel`` adds its reader of packed rows. It
    /// reads the mask of its heads through a key mask reader of
    /// ``AttentionKeyMask``, and skips the rows of each key the mask drops
    /// for every head of the group.
    ///
    /// MLX writes the kernel signature directly after the header, thus the
    /// header ends in a line break. ``QuantizedKVAttentionKernel`` shares it.
    static let header =
        metalSimdWidthDeclaration + """
            constexpr constant int BLOCK_SIMD_GROUPS = \(blockSimdGroups);
            constexpr constant int COMBINE_SIMD_GROUPS = \(combineSimdGroups);
            constexpr constant int SEQUENCE_AXIS = \(HeadRowsAxis.batch);
            constexpr constant int HEAD_AXIS = \(HeadRowsAxis.head);
            constexpr constant int ROW_AXIS = \(HeadRowsAxis.row);
            constexpr constant int WIDTH_AXIS = \(HeadRowsAxis.width);
            constexpr constant int BLOCK_AXIS = \(blockAxis);
            constexpr constant float lowestScore = -metal::numeric_limits<float>::max();
            #define UNROLL_FULL _Pragma("clang loop unroll(full)")

            """ + AttentionKeyMask.metalDeclarations + """
            template <typename T>
            struct LaneRows {
                const device T* first;
                int64_t rowStep;
                int64_t numberStep;

                template <bool UNIT_STEP, int COUNT>
                inline void read(int row, thread float (&numbers)[COUNT]) const {
                    const device T* source = first + row * rowStep;
                    UNROLL_FULL for (int number = 0; number < COUNT; number++) {
                        numbers[number] = float(source[UNIT_STEP ? number : number * numberStep]);
                    }
                }
            };

            template <int HEADS, int NUMBERS>
            struct GroupSoftmax {
                float query[HEADS][NUMBERS];
                float output[HEADS][NUMBERS];
                float largest[HEADS];
                float total[HEADS];

                template <typename Mask>
                inline void add(
                    thread const float (&keyRow)[NUMBERS], thread const float (&valueRow)[NUMBERS],
                    Mask mask, int key
                ) {
                    UNROLL_FULL for (int head = 0; head < HEADS; head++) {
                        float score = 0.0f;
                        UNROLL_FULL for (int number = 0; number < NUMBERS; number++) {
                            score += query[head][number] * keyRow[number];
                        }
                        score = simd_sum(score);
                        if (mask.masks()) {
                            score += mask.bias(head, 0, key);
                        }
                        float next = max(largest[head], score);
                        float factor = exp(largest[head] - next);
                        float weight = exp(score - next);
                        largest[head] = next;
                        total[head] = total[head] * factor + weight;
                        UNROLL_FULL for (int number = 0; number < NUMBERS; number++) {
                            output[head][number] = output[head][number] * factor + weight * valueRow[number];
                        }
                    }
                }

                template <bool UNIT_STEP, typename Rows, typename Mask>
                inline void add_stream(Rows keys, Rows values, Mask mask, int first, int end, int step) {
                    for (int key = first; key < end; key += step) {
                        if (!mask.keeps(key)) {
                            continue;
                        }
                        float keyRow[NUMBERS];
                        float valueRow[NUMBERS];
                        keys.template read<UNIT_STEP>(key, keyRow);
                        values.template read<UNIT_STEP>(key, valueRow);
                        add(keyRow, valueRow, mask, key);
                    }
                }
            };

            """

    /// The first part of the block pass, which ``QuantizedKVAttentionKernel``
    /// shares: the threadgroup layout and the place of this lane.
    ///
    /// The template argument `HEAD_GROUPS` is the head group count of the
    /// call (``headGroups(queryHeads:kvHeads:headDim:)``). SIMD group `g`
    /// holds the query heads of group `g % HEAD_GROUPS` and reads key
    /// `first + g / HEAD_GROUPS` of the block, then each key
    /// `BLOCK_SIMD_GROUPS / HEAD_GROUPS` rows further. One lane holds
    /// `DIM / SIMD_WIDTH` neighbouring numbers of each head, from number
    /// `laneFirstNumber`.
    ///
    /// A rows part follows it, which sets the readers `keyRows` and
    /// `valueRows` of the KV head of the threadgroup, then a key mask part,
    /// which sets the key mask reader `keyMask` of the heads of its head
    /// group, then ``blockSoftmaxSource``; see
    /// ``blockPassSource(rows:form:)``.
    static let blockSetupSource = """
        static_assert(BLOCK_SIMD_GROUPS % HEAD_GROUPS == 0 && GQA % HEAD_GROUPS == 0,
            "whole head groups for the SIMD groups and for the query heads of each KV head");
        constexpr int numbersPerLane = DIM / SIMD_WIDTH;
        constexpr int headsPerGroup = GQA / HEAD_GROUPS;
        constexpr int keyStreams = BLOCK_SIMD_GROUPS / HEAD_GROUPS;
        threadgroup float streamLargest[keyStreams * GQA];
        threadgroup float streamTotal[keyStreams * GQA];
        threadgroup float streamOutput[keyStreams * GQA * DIM];

        uint lane = thread_index_in_simdgroup;
        uint simdGroup = simdgroup_index_in_threadgroup;
        uint headGroup = simdGroup % HEAD_GROUPS;
        uint keyStream = simdGroup / HEAD_GROUPS;
        uint kvHeads = keys_shape[HEAD_AXIS];
        uint queryHeads = queries_shape[HEAD_AXIS];
        uint sequence = threadgroup_position_in_grid.y / kvHeads;
        uint kvHead = threadgroup_position_in_grid.y % kvHeads;
        uint block = threadgroup_position_in_grid.z;
        uint blocks = threadgroups_per_grid.z;
        int first = int(block) * blockKeys[0];
        int end = min(int(keys_shape[ROW_AXIS]), first + blockKeys[0]);
        uint laneFirstNumber = lane * numbersPerLane;
        uint kvFirstHead = kvHead * GQA;
        uint groupFirstHead = kvFirstHead + headGroup * headsPerGroup;

        """

    /// The rows part of the block pass: readers of the plain keys and values.
    private static let laneRowsSource = """

        LaneRows<T> keyRows = {
            keys + sequence * keys_strides[SEQUENCE_AXIS] + kvHead * keys_strides[HEAD_AXIS]
                + laneFirstNumber * keys_strides[WIDTH_AXIS],
            keys_strides[ROW_AXIS], keys_strides[WIDTH_AXIS]};
        LaneRows<T> valueRows = {
            values + sequence * values_strides[SEQUENCE_AXIS] + kvHead * values_strides[HEAD_AXIS]
                + laneFirstNumber * values_strides[WIDTH_AXIS],
            values_strides[ROW_AXIS], values_strides[WIDTH_AXIS]};

        """

    /// The key mask part of a block pass with a mask array: the key mask
    /// reader of the query heads of the head group of the SIMD group, over
    /// the one query row.
    private static let keyMaskSource = """

        auto keyMask = key_mask(mask, mask_strides, sequence, groupFirstHead, headsPerGroup, 0, 1);

        """

    /// The source of a block pass of one mask form, which
    /// ``QuantizedKVAttentionKernel`` shares: ``blockSetupSource``, a rows
    /// part, the key mask part of the form, and ``blockSoftmaxSource``.
    ///
    /// - Parameters:
    ///   - rows: The rows part, which sets `keyRows` and `valueRows`.
    ///   - form: The mask form of the kernel. A kernel of the ``AttentionMaskForm/array``
    ///     form reads its mask array from the input `mask`.
    /// - Returns: The kernel source.
    static func blockPassSource(rows: String, form: AttentionMaskForm) -> String {
        blockSetupSource + rows + form.keyMaskSource(keyMaskSource) + blockSoftmaxSource
    }

    /// The last part of the block pass, which ``QuantizedKVAttentionKernel``
    /// shares: the online softmax of the query heads over the rows of
    /// `keyRows` and `valueRows` that `keyMask` keeps. After the keys, the threadgroup joins the
    /// key streams of each head in threadgroup memory and writes one row of
    /// block results for each query head.
    static let blockSoftmaxSource = """
        const device T* queryRows = queries + sequence * queries_strides[SEQUENCE_AXIS]
            + laneFirstNumber * queries_strides[WIDTH_AXIS];

        // The queries of the group, times the scale, and an empty softmax for
        // each head.
        GroupSoftmax<headsPerGroup, numbersPerLane> softmax;
        UNROLL_FULL for (int head = 0; head < headsPerGroup; head++) {
            UNROLL_FULL for (int number = 0; number < numbersPerLane; number++) {
                size_t at = (groupFirstHead + head) * queries_strides[HEAD_AXIS]
                    + number * queries_strides[WIDTH_AXIS];
                softmax.query[head][number] = float(queryRows[at]) * scale[0];
                softmax.output[head][number] = 0.0f;
            }
            softmax.largest[head] = lowestScore;
            softmax.total[head] = 0.0f;
        }

        // The online softmax over the keys of this key stream. One uniform
        // test picks the loop for side-by-side numbers.
        int streamFirst = first + int(keyStream);
        if (keys_strides[WIDTH_AXIS] == 1 && values_strides[WIDTH_AXIS] == 1) {
            softmax.template add_stream<true>(
                keyRows, valueRows, keyMask, streamFirst, end, keyStreams);
        } else {
            softmax.template add_stream<false>(
                keyRows, valueRows, keyMask, streamFirst, end, keyStreams);
        }

        // Join the key streams of each head.
        UNROLL_FULL for (int head = 0; head < headsPerGroup; head++) {
            uint slot = keyStream * GQA + headGroup * headsPerGroup + head;
            if (lane == 0) {
                streamLargest[slot] = softmax.largest[head];
                streamTotal[slot] = softmax.total[head];
            }
            UNROLL_FULL for (int number = 0; number < numbersPerLane; number++) {
                streamOutput[slot * DIM + laneFirstNumber + number] = softmax.output[head][number];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint head = simdGroup; head < GQA; head += BLOCK_SIMD_GROUPS) {
            float blockLargest = lowestScore;
            UNROLL_FULL for (int stream = 0; stream < keyStreams; stream++) {
                blockLargest = max(blockLargest, streamLargest[stream * GQA + head]);
            }
            float blockTotal = 0.0f;
            float blockOutput[numbersPerLane] = {};
            UNROLL_FULL for (int stream = 0; stream < keyStreams; stream++) {
                uint slot = stream * GQA + head;
                float weight = exp(streamLargest[slot] - blockLargest);
                blockTotal += streamTotal[slot] * weight;
                UNROLL_FULL for (int number = 0; number < numbersPerLane; number++) {
                    blockOutput[number] += streamOutput[slot * DIM + laneFirstNumber + number] * weight;
                }
            }
            size_t row = (size_t(sequence) * queryHeads + kvFirstHead + head) * blocks + block;
            UNROLL_FULL for (int number = 0; number < numbersPerLane; number++) {
                partials[row * DIM + laneFirstNumber + number] = blockOutput[number];
            }
            if (lane == 0) {
                largestScores[row] = blockLargest;
                weightTotals[row] = blockTotal;
            }
        }
        """

    /// The combine pass.
    ///
    /// SIMD group `g` reads block `g` of one query head and each block
    /// `COMBINE_SIMD_GROUPS` further. The threadgroup then adds the SIMD
    /// groups in threadgroup memory and writes the attention output of the
    /// head.
    private static let combineSource = """
        constexpr int numbersPerLane = DIM / SIMD_WIDTH;
        threadgroup float groupOutput[COMBINE_SIMD_GROUPS * DIM];
        threadgroup float groupTotal[COMBINE_SIMD_GROUPS];

        uint lane = thread_index_in_simdgroup;
        uint simdGroup = simdgroup_index_in_threadgroup;
        uint row = threadgroup_position_in_grid.y;
        int blocks = largestScores_shape[BLOCK_AXIS];
        uint laneFirstNumber = lane * numbersPerLane;
        const device float* rowLargest = largestScores + size_t(row) * blocks;
        const device float* rowTotal = weightTotals + size_t(row) * blocks;
        const device float* rowPartials = partials + size_t(row) * blocks * DIM + laneFirstNumber;

        float largest = lowestScore;
        for (int block = int(lane); block < blocks; block += SIMD_WIDTH) {
            largest = max(largest, rowLargest[block]);
        }
        largest = simd_max(largest);

        float total = 0.0f;
        float sum[numbersPerLane] = {};
        for (int block = int(simdGroup); block < blocks; block += COMBINE_SIMD_GROUPS) {
            float weight = exp(rowLargest[block] - largest);
            total += rowTotal[block] * weight;
            UNROLL_FULL for (int number = 0; number < numbersPerLane; number++) {
                sum[number] += rowPartials[block * DIM + number] * weight;
            }
        }
        UNROLL_FULL for (int number = 0; number < numbersPerLane; number++) {
            groupOutput[simdGroup * DIM + laneFirstNumber + number] = sum[number];
        }
        if (lane == 0) {
            groupTotal[simdGroup] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint column = simdGroup * SIMD_WIDTH + lane; column < DIM;
             column += COMBINE_SIMD_GROUPS * SIMD_WIDTH) {
            float value = 0.0f;
            float weights = 0.0f;
            for (int group = 0; group < COMBINE_SIMD_GROUPS; group++) {
                value += groupOutput[group * DIM + column];
                weights += groupTotal[group];
            }
            output[size_t(row) * DIM + column] = T(value / weights);
        }
        """

    /// The block pass kernel of a call with no mask, the flag form.
    private static let flagBlockKernel = makeBlockKernel(.flag)

    /// The block pass kernel of a call with a mask array.
    private static let maskedBlockKernel = makeBlockKernel(.array)

    /// The block pass kernel of one mask form. It reads the strides of the
    /// queries, the keys, the values and the mask, so a cache slice and a
    /// broadcast mask reach it with no copy.
    private static func makeBlockKernel(_ form: AttentionMaskForm) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "\(form.namePrefix)decode_attention_blocks",
            inputNames: BlockPass.inputNames(cache: ["keys", "values"], form: form),
            outputNames: BlockPass.outputNames,
            source: blockPassSource(rows: laneRowsSource, form: form),
            header: header,
            ensureRowContiguous: false)
    }

    /// The block pass kernel of one mask form.
    private static func blockKernel(for form: AttentionMaskForm) -> MLXFast.MLXFastKernel {
        switch form {
        case .flag: flagBlockKernel
        case .array: maskedBlockKernel
        }
    }

    /// The combine pass kernel.
    private static let combineKernel = MLXFast.metalKernel(
        name: "decode_attention_combine",
        inputNames: ["partials", "largestScores", "weightTotals"],
        outputNames: ["output"],
        source: combineSource,
        header: header)

    /// The number of blocks the keys of one KV head make: the power of two
    /// at or below `keys / 128`, from 32 to 128 blocks. Each block then holds
    /// enough keys to hide the cost of its block results, and the blocks of
    /// all KV heads fill the GPU.
    ///
    /// - Parameter keys: The number of cached keys, 1 or more.
    /// - Returns: The block count.
    static func blockCount(keys: Int) -> Int {
        blockCount(
            keys: keys, targetKeysPerBlock: targetKeysPerBlock, fewest: fewestBlocks,
            most: mostBlocks)
    }

    /// The number of blocks some keys make, which ``VerifyAttentionKernel``
    /// shares: the power of two at or below `keys / targetKeysPerBlock`,
    /// from `fewest` to `most` blocks.
    ///
    /// - Parameters:
    ///   - keys: The number of keys, 1 or more.
    ///   - targetKeysPerBlock: The keys one block holds when the block count
    ///     is not at a limit.
    ///   - fewest: The fewest blocks, a power of two.
    ///   - most: The most blocks, a power of two.
    /// - Returns: The block count.
    static func blockCount(keys: Int, targetKeysPerBlock: Int, fewest: Int, most: Int) -> Int {
        let wanted = max(keys / targetKeysPerBlock, 1)
        let powerOfTwo = 1 << (Int.bitWidth - 1 - wanted.leadingZeroBitCount)
        return min(max(powerOfTwo, fewest), most)
    }

    /// The number of keys of each block but the last, which holds the rest.
    ///
    /// - Parameters:
    ///   - keys: The number of cached keys.
    ///   - blocks: The block count.
    /// - Returns: The fewest keys for each block that cover all keys.
    static func keysPerBlock(keys: Int, blocks: Int) -> Int {
        (keys + blocks - 1) / blocks
    }

    /// The inputs and the outputs of a block pass, which the decode, the
    /// verify and the quantized block passes share. Each caller keeps its own
    /// kernel dispatch and grid.
    struct BlockPass {
        /// The names of the block results in each block pass kernel: the
        /// weighted values, the largest scores and the weight sums.
        static let outputNames = ["partials", "largestScores", "weightTotals"]

        /// The dtype of each block result: the weighted values, the largest
        /// scores and the weight sums.
        static let outputDTypes: [DType] = [.float32, .float32, .float32]

        /// The names of the inputs of a block pass kernel of one mask form,
        /// in the order of ``inputs``.
        ///
        /// - Parameters:
        ///   - cache: The names of the arrays the rows part reads.
        ///   - form: The mask form of the kernel.
        /// - Returns: The queries, the cache arrays, the mask inputs of the
        ///   form, the score factor and the keys of one block.
        static func inputNames(cache: [String], form: AttentionMaskForm) -> [String] {
            ["queries"] + cache + form.inputNames + ["scale", "blockKeys"]
        }

        /// The kernel inputs: the queries, the arrays of the cache, the score
        /// factor and the keys of each block but the last.
        let inputs: [MLXArray]

        /// The shapes of the block results: the weighted values, shape
        /// `(rows, blocks, headDim)`, the largest scores and the weight sums,
        /// shape `(rows, blocks)`. The rows are the `(batch, queryHeads,
        /// tokens)` rows of the queries.
        let outputShapes: [[Int]]

        /// The inputs and the outputs of a block pass.
        ///
        /// - Parameters:
        ///   - queries: The queries, shape `(batch, queryHeads, tokens,
        ///     headDim)`.
        ///   - cache: The arrays the rows part of the kernel reads, in the
        ///     order of the kernel inputs.
        ///   - scale: The factor each score takes before the softmax.
        ///   - keyCount: The number of cached keys.
        ///   - blocks: The block count.
        init(queries: MLXArray, cache: [MLXArray], scale: Float, keyCount: Int, blocks: Int) {
            let rows =
                queries.dim(HeadRowsAxis.batch) * queries.dim(HeadRowsAxis.head)
                * queries.dim(HeadRowsAxis.row)
            inputs =
                [queries] + cache + [
                    MLXArray([scale]),
                    MLXArray([Int32(keysPerBlock(keys: keyCount, blocks: blocks))]),
                ]
            outputShapes = [
                [rows, blocks, queries.dim(HeadRowsAxis.width)], [rows, blocks], [rows, blocks],
            ]
        }
    }

    /// Tells if the kernels run one attention call: the default device is
    /// the GPU, one query token reads at least ``fewestKeys`` keys, and the
    /// head shape fits the registers of one lane.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The cached keys, shape `(batch, kvHeads, keys, headDim)`.
    ///   - values: The cached values, of the shape of `keys`.
    /// - Returns: True when the kernels run the call.
    static func canRun(queries: MLXArray, keys: MLXArray, values: MLXArray) -> Bool {
        guard Device.defaultDevice().deviceType == .gpu,
            queries.ndim == HeadRowsAxis.count, keys.ndim == HeadRowsAxis.count,
            values.shape == keys.shape,
            queries.dim(HeadRowsAxis.row) == 1, keys.dim(HeadRowsAxis.row) >= fewestKeys,
            queries.dim(HeadRowsAxis.batch) == keys.dim(HeadRowsAxis.batch),
            queries.dim(HeadRowsAxis.width) == keys.dim(HeadRowsAxis.width),
            floatTypes.contains(queries.dtype),
            keys.dtype == queries.dtype, values.dtype == queries.dtype
        else { return false }
        return headShapeFits(
            queryHeads: queries.dim(HeadRowsAxis.head), kvHeads: keys.dim(HeadRowsAxis.head),
            headDim: queries.dim(HeadRowsAxis.width))
    }

    /// Tells if the kernels run one attention call with a mask: the kernels
    /// run the call (``canRun(queries:keys:values:)``), and the mask is no
    /// mask or a mask array that ``AttentionKeyMask`` reads. A causal mask
    /// keeps the SDPA of MLX.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keys: The cached keys, shape `(batch, kvHeads, keys, headDim)`.
    ///   - values: The cached values, of the shape of `keys`.
    ///   - mask: The mask of the call.
    /// - Returns: True when the kernels run the call.
    static func canRun(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> Bool {
        guard canRun(queries: queries, keys: keys, values: values),
            let callMask = AttentionCallMask(
                mask, queries: queries, keyCount: keys.dim(HeadRowsAxis.row))
        else { return false }
        return !callMask.isCausal
    }

    /// Tells if one SIMD group holds the queries of one head group in
    /// registers for some head group count
    /// (``headGroups(queryHeads:kvHeads:headDim:)``).
    /// ``QuantizedKVAttentionKernel`` shares the rule.
    ///
    /// - Parameters:
    ///   - queryHeads: The number of query heads.
    ///   - kvHeads: The number of KV heads.
    ///   - headDim: The width of one head.
    /// - Returns: True when the registers of one lane hold the queries.
    static func headShapeFits(queryHeads: Int, kvHeads: Int, headDim: Int) -> Bool {
        headGroups(queryHeads: queryHeads, kvHeads: kvHeads, headDim: headDim) != nil
    }

    /// The number of groups the query heads of one KV head make in the block
    /// pass: the fewest of ``headGroupChoices`` that splits them evenly, and
    /// whose heads of one group times the numbers of one head that one lane
    /// reads fit ``mostQueryNumbersPerLane``. The lanes share the head width
    /// evenly.
    ///
    /// The Qwen3.8 shape (6 query heads of 256 for each KV head) makes 2
    /// groups, and qwen4_exp (12 query heads of 256 for each KV head) makes
    /// 4, each of 3 heads of 8 numbers for each lane.
    ///
    /// - Parameters:
    ///   - queryHeads: The number of query heads.
    ///   - kvHeads: The number of KV heads.
    ///   - headDim: The width of one head.
    /// - Returns: The head group count, or `nil` when no count fits.
    static func headGroups(queryHeads: Int, kvHeads: Int, headDim: Int) -> Int? {
        guard kvHeads > 0, queryHeads % kvHeads == 0, headDim % metalSimdWidth == 0 else {
            return nil
        }
        let group = queryHeads / kvHeads
        let numbersPerHead = headDim / metalSimdWidth
        return headGroupChoices.first { groups in
            group % groups == 0 && (group / groups) * numbersPerHead <= mostQueryNumbersPerLane
        }
    }

    /// The attention output of one query token over every cached key, with
    /// no mask.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, 1, headDim)`.
    ///   - keys: The cached keys, shape `(batch, kvHeads, keys, headDim)`. A
    ///     slice of a larger cache buffer reaches the kernel with no copy.
    ///   - values: The cached values, of the shape of `keys`.
    ///   - scale: The factor each score takes before the softmax.
    /// - Returns: The attention output, of the shape and the dtype of
    ///   `queries`.
    static func attention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float
    ) -> MLXArray {
        attention(queries: queries, keys: keys, values: values, scale: scale, mask: .none)
    }

    /// The attention output of one query token over the cached keys that a
    /// mask keeps.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, 1, headDim)`.
    ///   - keys: The cached keys, shape `(batch, kvHeads, keys, headDim)`. A
    ///     slice of a larger cache buffer reaches the kernel with no copy.
    ///   - values: The cached values, of the shape of `keys`.
    ///   - scale: The factor each score takes before the softmax.
    ///   - mask: No mask, or a mask array that ``AttentionKeyMask`` reads.
    /// - Returns: The attention output, of the shape and the dtype of
    ///   `queries`.
    static func attention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let keyCount = keys.dim(HeadRowsAxis.row)
        guard canRun(queries: queries, keys: keys, values: values, mask: mask),
            let callMask = AttentionCallMask(mask, queries: queries, keyCount: keyCount)
        else {
            preconditionFailure(
                "the decode attention kernel cannot read queries \(queries.shape) "
                    + "over keys \(keys.shape)")
        }
        return blockAttention(
            blockKernel(for: callMask.form), cache: [keys, values] + callMask.arrays,
            queries: queries, kvHeads: keys.dim(HeadRowsAxis.head), keyCount: keyCount,
            scale: scale)
    }

    /// The block pass of a kernel built by ``blockPassSource(rows:form:)``,
    /// then the combine pass, which ``QuantizedKVAttentionKernel`` shares.
    /// The block pass takes the head group count of the head shape
    /// (``headGroups(queryHeads:kvHeads:headDim:)``).
    ///
    /// - Parameters:
    ///   - kernel: The block pass kernel. Its inputs are the queries, the
    ///     arrays of `cache`, the score factor and the keys of one block.
    ///   - cache: The arrays the rows part and the key mask part read, in
    ///     the order of the kernel inputs.
    ///   - queries: The queries, shape `(batch, queryHeads, 1, headDim)`.
    ///   - kvHeads: The number of KV heads of the cache.
    ///   - keyCount: The number of cached keys.
    ///   - scale: The factor each score takes before the softmax.
    /// - Returns: The attention output, of the shape and the dtype of
    ///   `queries`.
    static func blockAttention(
        _ kernel: MLXFast.MLXFastKernel, cache: [MLXArray], queries: MLXArray, kvHeads: Int,
        keyCount: Int, scale: Float
    ) -> MLXArray {
        let queryHeads = queries.dim(HeadRowsAxis.head)
        let headDim = queries.dim(HeadRowsAxis.width)
        guard let groups = headGroups(queryHeads: queryHeads, kvHeads: kvHeads, headDim: headDim)
        else {
            preconditionFailure(
                "the decode block pass cannot hold \(queryHeads) query heads of \(headDim) "
                    + "over \(kvHeads) KV heads")
        }
        let blocks = blockCount(keys: keyCount)
        let pass = BlockPass(
            queries: queries, cache: cache, scale: scale, keyCount: keyCount, blocks: blocks)
        let blockThreads = blockSimdGroups * metalSimdWidth
        let results = kernel(
            pass.inputs,
            template: [
                ("T", queries.dtype), ("DIM", headDim), ("GQA", queryHeads / kvHeads),
                ("HEAD_GROUPS", groups),
            ],
            grid: (blockThreads, queries.dim(HeadRowsAxis.batch) * kvHeads, blocks),
            threadGroup: (blockThreads, 1, 1),
            outputShapes: pass.outputShapes,
            outputDTypes: BlockPass.outputDTypes)
        return combine(results, like: queries)
    }

    /// The combine pass over the block results of each query row, which
    /// ``VerifyAttentionKernel`` shares: the attention output of each row.
    ///
    /// - Parameters:
    ///   - results: The block results, in float32: the weighted sums of the
    ///     values, shape `(rows, blocks, headDim)`, the largest score of each
    ///     block in natural-log units, shape `(rows, blocks)`, and the sum of
    ///     the weights of each block, shape `(rows, blocks)`. Row `r` is row
    ///     `r` of the `(batch, queryHeads, tokens)` rows of `queries`.
    ///   - queries: The queries, whose shape and dtype the output takes.
    /// - Returns: The attention output, of the shape and the dtype of
    ///   `queries`.
    static func combine(_ results: [MLXArray], like queries: MLXArray) -> MLXArray {
        let rows = results[0].dim(0)
        return combineKernel(
            results,
            template: [("T", queries.dtype), ("DIM", queries.dim(HeadRowsAxis.width))],
            grid: (metalSimdWidth, rows * combineSimdGroups, 1),
            threadGroup: (metalSimdWidth, combineSimdGroups, 1),
            outputShapes: [queries.shape],
            outputDTypes: [queries.dtype])[0]
    }

    /// Tells if the route gives a call that the kernels run to them: a call
    /// with a mask array always, and a call with no mask when its query heads
    /// make ``fewestHeadGroups`` head groups.
    ///
    /// With no mask, the block pass in more head groups (the 12 query heads
    /// of each KV head of qwen4_exp) measured slower than the SDPA of MLX at
    /// the key counts of the unmasked qwen4_exp calls, at most the indexer
    /// budget and a partial block: 0.88x to 0.94x for 12 query heads over
    /// one KV head at 1500 and 2051 keys (`Qwen4ExpAttentionRouteProfileTests`).
    /// A mask array lets the kernels skip the rows of the keys it drops,
    /// which the SDPA of MLX reads.
    ///
    /// - Parameters:
    ///   - queries: The queries, shape `(batch, queryHeads, 1, headDim)`.
    ///   - keys: The cached keys, shape `(batch, kvHeads, keys, headDim)`.
    ///   - callMask: The mask of the call, which the kernels read.
    /// - Returns: True when the route takes the kernels.
    private static func routeTakesTheKernels(
        queries: MLXArray, keys: MLXArray, callMask: AttentionCallMask
    ) -> Bool {
        guard case .flag = callMask else { return true }
        return headGroups(
            queryHeads: queries.dim(HeadRowsAxis.head), kvHeads: keys.dim(HeadRowsAxis.head),
            headDim: queries.dim(HeadRowsAxis.width)) == fewestHeadGroups
    }

    /// The scaled dot-product attention of a call: the kernels when they run
    /// the call with its mask, no mask or a mask array
    /// (``canRun(queries:keys:values:mask:)``), and the route takes them
    /// (``routeTakesTheKernels(queries:keys:callMask:)``), else the SDPA of
    /// MLX.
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
            let callMask = AttentionCallMask(
                mask, queries: queries, keyCount: keys.dim(HeadRowsAxis.row)),
            routeTakesTheKernels(queries: queries, keys: keys, callMask: callMask)
        else {
            return matrixFreeScaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        return attention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
    }
}
