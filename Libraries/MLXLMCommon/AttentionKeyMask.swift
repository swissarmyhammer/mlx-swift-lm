// Copyright © 2026 Apple Inc.
//
// The mask array of an attention call, as the attention kernels read it.
//
// The QSA indexer of qwen4_exp gives each full-attention call past its budget a boolean mask
// of the keys each query keeps: at most 2048 of them, in blocks of 4. A kernel that reads that
// mask reads only the rows of the keys it keeps, so the cost of a decode step or a verify
// follows the budget of the indexer and not the length of the cache.
//
// The Metal side is a key mask reader that each kernel holds as `keyMask`:
//
//  - `NoKeyMask`, for a call with no mask array: it keeps every key, and the compiler removes
//    each test of it.
//  - `KeyMask<M>`, over a mask of dtype `M`: a boolean mask keeps the keys where it is true, an
//    additive mask adds its numbers to the scores and drops the keys where it is negative
//    infinity, as the SDPA of MLX reads them.

import Foundation
import MLX

/// The mask array of an attention call in the layout the attention kernels read: a view of
/// shape `(batch, queryHeads, queries, keys)` whose broadcast axes have a stride of zero.
struct AttentionKeyMask {

    /// The dtypes of an additive mask the kernels read.
    private static let additiveTypes: [DType] = [.float32, .float16, .bfloat16]

    /// The axes of the kernel layout: the sequences, the query heads, the queries and the keys.
    private static let axisCount = HeadRowsAxis.count

    /// The mask, shape `(batch, queryHeads, queries, keys)`.
    let array: MLXArray

    /// The Metal declarations of the key mask readers, for the header of each attention kernel.
    ///
    /// `bias(head, row, key)` gives the number a score takes, in natural-log units: 0 or
    /// negative infinity for a boolean mask, the mask number for an additive one. `keeps(key)`
    /// tells if any query row of the reader keeps a key, for any of its heads: a reader skips
    /// the key and value rows of a key no row keeps. `masks()` is a constant, thus a kernel with
    /// `NoKeyMask` compiles to the kernel with no mask.
    static let metalDeclarations = """
        struct NoKeyMask {
            constexpr bool masks() const { return false; }
            inline float bias(int, int, int) const { return 0.0f; }
            inline bool keeps(int) const { return true; }
        };

        inline float key_mask_bias(bool kept) {
            return kept ? 0.0f : -INFINITY;
        }

        template <typename M>
        inline float key_mask_bias(M bias) {
            return float(bias);
        }

        template <typename M>
        struct KeyMask {
            const device M* first;
            int64_t headStep;
            int64_t rowStep;
            int64_t keyStep;
            int heads;
            int rows;

            constexpr bool masks() const { return true; }

            inline float bias(int head, int row, int key) const {
                return key_mask_bias(first[head * headStep + row * rowStep + key * keyStep]);
            }

            inline bool keeps(int key) const {
                for (int head = 0; head < heads; head++) {
                    for (int row = 0; row < rows; row++) {
                        if (bias(head, row, key) != -INFINITY) {
                            return true;
                        }
                    }
                }
                return false;
            }
        };

        template <typename M, typename Strides>
        inline KeyMask<M> key_mask(
            const device M* mask, Strides strides, uint sequence, uint firstHead, int heads,
            int firstRow, int rows
        ) {
            int64_t headStep = strides[\(HeadRowsAxis.head)];
            return {
                mask + sequence * strides[\(HeadRowsAxis.batch)] + firstHead * headStep
                    + firstRow * strides[\(HeadRowsAxis.row)],
                headStep, strides[\(HeadRowsAxis.row)], strides[\(HeadRowsAxis.width)],
                headStep == 0 ? 1 : heads, rows};
        }

        """

    /// The rows part of a kernel with no mask array: a reader that keeps every key.
    static let unmaskedSource = """

        NoKeyMask keyMask;

        """

    /// The mask array of a call in the kernel layout, or `nil` when the kernels do not read it.
    ///
    /// The kernels read a boolean mask, or an additive mask of a float dtype, whose shape
    /// broadcasts to `(batch, queryHeads, queries, keys)` with every key: a mask of fewer axes
    /// stands for the last axes.
    ///
    /// - Parameters:
    ///   - mask: The mask array of the call.
    ///   - queries: The queries, shape `(batch, queryHeads, queries, headDim)`.
    ///   - keyCount: The number of keys of the call.
    init?(_ mask: MLXArray, queries: MLXArray, keyCount: Int) {
        guard mask.dtype == .bool || Self.additiveTypes.contains(mask.dtype),
            (1 ... Self.axisCount).contains(mask.ndim)
        else { return nil }
        var shape = queries.shape
        shape[HeadRowsAxis.width] = keyCount
        let padded = Array(repeating: 1, count: Self.axisCount - mask.ndim) + mask.shape
        let broadcasts = zip(padded, shape).allSatisfy { $0 == 1 || $0 == $1 }
        guard broadcasts, padded[HeadRowsAxis.width] == keyCount else { return nil }
        let leadingAxes = Array(0 ..< (Self.axisCount - mask.ndim))
        let aligned = leadingAxes.isEmpty ? mask : expandedDimensions(mask, axes: leadingAxes)
        array = broadcast(aligned, to: shape)
    }
}

/// The two forms of each block-pass kernel of the attention kernels: one whose layout states a
/// causal mask or no mask, and one that reads a mask array as an input.
enum AttentionMaskForm {
    /// A causal mask or no mask, which the kernel layout states.
    case flag
    /// A mask array in the layout of ``AttentionKeyMask``, an input of the kernel.
    case array

    /// The names of the mask inputs of a kernel of this form, which stand after the inputs of
    /// the cache: none, or the mask array.
    var inputNames: [String] {
        switch self {
        case .flag: []
        case .array: ["mask"]
        }
    }

    /// The part of the kernel name that tells the form.
    var namePrefix: String {
        switch self {
        case .flag: ""
        case .array: "masked_"
        }
    }

    /// The rows part of a kernel of this form that sets the key mask reader `keyMask`.
    ///
    /// - Parameter maskedSource: The rows part that reads the mask array of the kernel.
    /// - Returns: A reader that keeps every key for ``flag``, `maskedSource` for ``array``.
    func keyMaskSource(_ maskedSource: String) -> String {
        switch self {
        case .flag: AttentionKeyMask.unmaskedSource
        case .array: maskedSource
        }
    }

    /// The loop of a verify block pass of this form: every tile of the block for ``flag``, the
    /// tiles that hold a key the mask keeps for ``array``.
    var verifyLoopSource: String {
        switch self {
        case .flag: PrefillAttentionKernel.loopSource
        case .array: PrefillAttentionKernel.windowedLoopSource
        }
    }
}

/// The mask of one attention call, as the decode, the verify and the quantized attention kernels
/// read it.
enum AttentionCallMask {
    /// A causal mask, or no mask.
    case flag(causal: Bool)
    /// A mask array in the kernel layout.
    case keys(AttentionKeyMask)

    /// The mask of a call, or `nil` when the kernels do not read it: a causal mask, no mask, or
    /// a mask array that ``AttentionKeyMask`` reads.
    ///
    /// - Parameters:
    ///   - mask: The mask of the call.
    ///   - queries: The queries, shape `(batch, queryHeads, tokens, headDim)`.
    ///   - keyCount: The number of keys of the call.
    init?(_ mask: MLXFast.ScaledDotProductAttentionMaskMode, queries: MLXArray, keyCount: Int) {
        if let causal = PrefillAttentionKernel.causalFlag(of: mask) {
            self = .flag(causal: causal)
            return
        }
        guard case .array(let array) = mask,
            let keyMask = AttentionKeyMask(array, queries: queries, keyCount: keyCount)
        else { return nil }
        self = .keys(keyMask)
    }

    /// True for the causal mask of MLX.
    var isCausal: Bool {
        if case .flag(causal: true) = self { return true }
        return false
    }

    /// The mask form of the kernels that read this mask.
    var form: AttentionMaskForm {
        switch self {
        case .flag: .flag
        case .keys: .array
        }
    }

    /// The kernel inputs of the mask: the mask array, or none.
    var arrays: [MLXArray] {
        switch self {
        case .flag: []
        case .keys(let keyMask): [keyMask.array]
        }
    }
}
