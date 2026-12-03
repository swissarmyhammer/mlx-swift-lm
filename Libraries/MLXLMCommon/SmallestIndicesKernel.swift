// Copyright © 2026 Apple Inc.
//
// One Metal kernel for the indices of the smallest numbers of each row, as the QSA indexer of
// qwen4_exp picks its top key blocks past its budget (task ^kzjzz19).
//
// The indexer takes `argPartition(keys, kth: count - 1)[..., ..<count]` of each query row, over
// one score for each block of 4 keys of the context: 7.5k blocks at 30k keys, 22.5k at 90k.
// MLX runs a partition as a whole merge sort, and a row of more than 2048 numbers as a
// multi-block sort: a block sort, then two dispatches for each merge round, then a copy, about
// ten dispatches that each fill a few threadgroups. On the M5 Ultra it took 0.05-0.08 ms for the
// top 512 of 7.5k to 22.5k blocks (30k to 90k keys); this kernel takes 0.02 ms.
//
// This kernel reads each row in one threadgroup:
//
//  1. Each number becomes an unsigned key whose order is the order of the numbers: negative
//     and positive zero give one key, and every NaN gives the largest key, as the merge sort of
//     MLX orders them.
//  2. A radix select over the keys, one byte at a time from the top, finds the key of the
//     `count`-th smallest number, and how many numbers of that key the result takes.
//  3. Each thread reads its own run of the row, and a prefix sum over the threads places the
//     numbers below that key, then the first numbers of that key by index, in threadgroup
//     memory.
//  4. A bitonic sort orders them by key, then by index.
//
// The merge sort of MLX is stable, so its first `count` indices are those of the `count`
// smallest numbers, by number, then by index. This kernel gives the same indices in the same
// order. Tests/MLXLMTests/SmallestIndicesKernelTests.swift compares them.

import Foundation
import MLX

/// The indices of the smallest numbers of each row of a float32 array, in one Metal kernel: the
/// first `count` indices of `argPartition(values, kth: count - 1)`, in the same order.
package enum SmallestIndicesKernel {

    /// The threads of the threadgroup that reads one row.
    private static let threads = 1024

    /// The most indices one row gives: one for each thread, which the bitonic sort orders.
    package static let mostCount = threads

    /// The bits of one radix pass.
    private static let radixBits = 8

    /// The kernel body. Threadgroup `y` reads row `y`.
    private static let source = """
        constexpr uint BINS = 1u << RADIX_BITS;
        constexpr uint DIGIT_MASK = BINS - 1u;
        constexpr int PASSES = 32 / RADIX_BITS;
        constexpr int SIMD_GROUPS = THREADS / SIMD_WIDTH;
        threadgroup atomic_uint histogram[BINS];
        threadgroup uint selectedDigit;
        threadgroup uint selectedRemaining;
        threadgroup uint lessTotals[SIMD_GROUPS];
        threadgroup uint equalTotals[SIMD_GROUPS];
        threadgroup uint sortedKeys[SORT_SIZE];
        threadgroup int sortedIndices[SORT_SIZE];

        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint simdGroup = simdgroup_index_in_threadgroup;
        uint row = threadgroup_position_in_grid.y;
        int length = values_shape[values_ndim - 1];
        // MLX binds an input of fewer than 8 numbers as `constant`, a larger one as `device`.
        auto rowValues = values + size_t(row) * length;

        // 2. The radix select: `prefix` holds the top bytes of the key of the `COUNT`-th
        // smallest number, and `remaining` its rank among the numbers with those top bytes.
        uint prefix = 0;
        uint prefixMask = 0;
        uint remaining = COUNT;
        for (int pass = 0; pass < PASSES; pass++) {
            uint shift = 32 - RADIX_BITS * (pass + 1);
            for (uint bin = tid; bin < BINS; bin += THREADS) {
                atomic_store_explicit(&histogram[bin], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < length; i += THREADS) {
                uint key = ordered_key(rowValues[i]);
                if ((key & prefixMask) == prefix) {
                    atomic_fetch_add_explicit(
                        &histogram[(key >> shift) & DIGIT_MASK], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint below = 0;
                for (uint bin = 0; bin < BINS; bin++) {
                    uint count = atomic_load_explicit(&histogram[bin], memory_order_relaxed);
                    if (below + count >= remaining) {
                        selectedDigit = bin;
                        selectedRemaining = remaining - below;
                        break;
                    }
                    below += count;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= selectedDigit << shift;
            prefixMask |= DIGIT_MASK << shift;
            remaining = selectedRemaining;
        }
        uint threshold = prefix;
        uint equalTaken = remaining;
        uint lessTotal = COUNT - equalTaken;

        // 3. The numbers below the threshold, and the first `equalTaken` numbers at it by
        // index: each thread reads its own run of the row, and a prefix sum over the threads
        // places them.
        int run = (length + THREADS - 1) / THREADS;
        int runFirst = min(length, int(tid) * run);
        int runEnd = min(length, runFirst + run);
        uint less = 0;
        uint equal = 0;
        for (int i = runFirst; i < runEnd; i++) {
            uint key = ordered_key(rowValues[i]);
            less += key < threshold ? 1u : 0u;
            equal += key == threshold ? 1u : 0u;
        }
        uint lessBefore = simd_prefix_exclusive_sum(less);
        uint equalBefore = simd_prefix_exclusive_sum(equal);
        if (lane == SIMD_WIDTH - 1) {
            lessTotals[simdGroup] = lessBefore + less;
            equalTotals[simdGroup] = equalBefore + equal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint group = 0; group < simdGroup; group++) {
            lessBefore += lessTotals[group];
            equalBefore += equalTotals[group];
        }
        for (int i = runFirst; i < runEnd; i++) {
            uint key = ordered_key(rowValues[i]);
            if (key < threshold) {
                sortedKeys[lessBefore] = key;
                sortedIndices[lessBefore] = i;
                lessBefore++;
            } else if (key == threshold) {
                if (equalBefore < equalTaken) {
                    sortedKeys[lessTotal + equalBefore] = key;
                    sortedIndices[lessTotal + equalBefore] = i;
                }
                equalBefore++;
            }
        }
        for (uint slot = COUNT + tid; slot < SORT_SIZE; slot += THREADS) {
            sortedKeys[slot] = 0xFFFFFFFFu;
            sortedIndices[slot] = INT_MAX;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. The bitonic sort, by key, then by index.
        for (uint size = 2; size <= SORT_SIZE; size <<= 1) {
            for (uint stride = size >> 1; stride > 0; stride >>= 1) {
                for (uint slot = tid; slot < SORT_SIZE; slot += THREADS) {
                    uint partner = slot ^ stride;
                    if (partner > slot) {
                        bool ascending = (slot & size) == 0;
                        uint keyA = sortedKeys[slot];
                        uint keyB = sortedKeys[partner];
                        int indexA = sortedIndices[slot];
                        int indexB = sortedIndices[partner];
                        bool after = keyA > keyB || (keyA == keyB && indexA > indexB);
                        if (after == ascending) {
                            sortedKeys[slot] = keyB;
                            sortedKeys[partner] = keyA;
                            sortedIndices[slot] = indexB;
                            sortedIndices[partner] = indexA;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint slot = tid; slot < COUNT; slot += THREADS) {
            indices[size_t(row) * COUNT + slot] = sortedIndices[slot];
        }
        """

    /// The Metal header: the key of a float32 number whose unsigned order is the order of
    /// the numbers, with one key for both zeros and the largest key for every NaN.
    private static let header =
        metalSimdWidthDeclaration + """
            inline uint ordered_key(float number) {
                if (isnan(number)) {
                    return 0xFFFFFFFFu;
                }
                uint bits = as_type<uint>(number == 0.0f ? 0.0f : number);
                return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
            }

            """

    /// The kernel.
    private static let kernel = MLXFast.metalKernel(
        name: "smallest_indices",
        inputNames: ["values"],
        outputNames: ["indices"],
        source: source,
        header: header)

    /// Tells if the kernel reads a call: float32 numbers on the GPU, and from 1 to
    /// ``mostCount`` indices of rows at least that long.
    ///
    /// - Parameters:
    ///   - values: The numbers, of any shape; the last axis holds the rows.
    ///   - count: The indices of each row.
    /// - Returns: True when ``indices(ofSmallest:in:)`` reads the call.
    package static func canRun(count: Int, in values: MLXArray) -> Bool {
        Device.defaultDevice().deviceType == .gpu && values.dtype == .float32
            && values.ndim >= 1 && (1 ... mostCount).contains(count)
            && values.dim(-1) >= count
    }

    /// The indices of the `count` smallest numbers of each row, smallest first, a tie by
    /// index: the first `count` indices of `argPartition(values, kth: count - 1)`.
    ///
    /// - Parameters:
    ///   - count: The indices of each row, 1 to ``mostCount``.
    ///   - values: The float32 numbers; the last axis holds the rows, at least `count` long.
    /// - Returns: The indices, int32, of the shape of `values` with `count` on its last axis.
    package static func indices(ofSmallest count: Int, in values: MLXArray) -> MLXArray {
        precondition(
            canRun(count: count, in: values),
            "the smallest-indices kernel cannot take \(count) of rows \(values.shape)")
        var shape = values.shape
        shape[shape.count - 1] = count
        let rows = values.size / values.dim(-1)
        let sortSize = 1 << (Int.bitWidth - (count - 1).leadingZeroBitCount)
        return kernel(
            [values],
            template: [
                ("COUNT", count), ("SORT_SIZE", max(sortSize, 2)), ("THREADS", threads),
                ("RADIX_BITS", radixBits),
            ],
            grid: (threads, rows, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [shape],
            outputDTypes: [.int32])[0]
    }
}
