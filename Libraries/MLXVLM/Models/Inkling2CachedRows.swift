// Copyright © 2026 Apple Inc.
//
// The key and value rows an attention call of Inkling 2 reads, in the form their cache holds them.

import MLX
import MLXLMCommon

/// How the rows of a cache lie in memory, for the kernels that read them.
///
/// The attention kernels have one source for every storage: it reads rows through the readers of
/// ``metalHeader``, and only the expression that makes a reader is different.
enum Inkling2RowStorage: String, CaseIterable {
    /// The numbers themselves.
    case plain
    /// 8-bit codes, scales and biases in three arrays, as `QuantizedKVCache` holds them.
    case affine

    /// The bits of the codes that the kernels read.
    static let codeBits = 8

    /// The name of a kernel for this storage, from its name for plain rows.
    func kernelName(_ name: String) -> String {
        self == .plain ? name : "\(name)_\(rawValue)"
    }

    /// The kernel inputs that hold the keys and values.
    var inputNames: [String] {
        switch self {
        case .plain: ["k", "v"]
        case .affine: ["k", "v", "k_scales", "k_biases", "v_scales", "v_biases"]
        }
    }

    /// The MSL type that holds the numbers of these rows without loss for a half-precision matmul.
    ///
    /// Keys are clipped and values have unit RMS, so `half` holds what the codes stand for.
    var matmulType: String { self == .plain ? "T" : "half" }

    /// The MSL expression that makes the reader of the rows of `input`, `"k"` or `"v"`, in batch
    /// row `batch` and key head `head`.
    func reader(_ input: String, batch: String, head: String) -> String {
        let place = "\(input), \(input)_strides, \(batch), \(head)"
        switch self {
        case .plain:
            return "inkling2_plain_rows(\(place))"
        case .affine:
            return "inkling2_affine_rows<GROUP>(\(place), \(input)_scales, "
                + "\(input)_scales_strides, \(input)_biases, \(input)_biases_strides)"
        }
    }

    /// The readers. Each reads `N` consecutive numbers of row `key` from column `col`; for
    /// quantized rows they must lie in one group.
    static let metalHeader = """
        template <typename O, typename T>
        inline O inkling2_number(T x) {
            if constexpr (metal::is_same_v<O, T>) {
                return x;
            } else {
                return O(float(x));
            }
        }

        template <typename T>
        struct Inkling2PlainRows {
            const device T* rows;
            size_t stride;

            template <typename O, int N>
            void read(int key, int col, thread O (&out)[N]) const {
                const device T* row = rows + size_t(key) * stride + col;
                if (N % 4 == 0) {
                    for (int i = 0; i < N; i += 4) {
                        const vec<T, 4> x = *(const device vec<T, 4>*)(row + i);
                        for (int j = 0; j < 4; j++) {
                            out[i + j] = inkling2_number<O>(T(x[j]));
                        }
                    }
                } else {
                    for (int i = 0; i < N; i++) {
                        out[i] = inkling2_number<O>(row[i]);
                    }
                }
            }
        };

        template <typename T, typename S>
        inline Inkling2PlainRows<T> inkling2_plain_rows(
            const device T* x, S strides, int batch, int head) {
            return {x + batch * strides[0] + head * strides[1], size_t(strides[2])};
        }

        template <typename P, int GROUP>
        struct Inkling2AffineRows {
            const device uchar* codes;
            P scales;
            P biases;
            size_t stride;
            size_t scale_stride;
            size_t bias_stride;
            size_t scale_step;
            size_t bias_step;

            template <typename O, int N>
            void read(int key, int col, thread O (&out)[N]) const {
                const device uchar* row = codes + size_t(key) * stride + col;
                const int group = col / GROUP;
                const float scale = float(scales[size_t(key) * scale_stride + group * scale_step]);
                const float bias = float(biases[size_t(key) * bias_stride + group * bias_step]);
                if (N % 4 == 0) {
                    for (int i = 0; i < N; i += 4) {
                        const float4 x = float4(*(const device uchar4*)(row + i)) * scale + bias;
                        for (int j = 0; j < 4; j++) {
                            out[i + j] = O(x[j]);
                        }
                    }
                } else {
                    for (int i = 0; i < N; i++) {
                        out[i] = O(float(row[i]) * scale + bias);
                    }
                }
            }
        };

        // MLX binds an array of a few values as constant memory, so the address space of the
        // scales and biases is deduced.
        template <int GROUP, typename S, typename P, typename PS>
        inline Inkling2AffineRows<P, GROUP> inkling2_affine_rows(
            const device uint* x, S strides, int batch, int head, P scales, PS scale_strides,
            P biases, PS bias_strides) {
            return {
                (const device uchar*)(x + batch * strides[0] + head * strides[1]),
                scales + batch * scale_strides[0] + head * scale_strides[1],
                biases + batch * bias_strides[0] + head * bias_strides[1],
                size_t(strides[2]) * 4,
                size_t(scale_strides[2]), size_t(bias_strides[2]),
                size_t(scale_strides[3]), size_t(bias_strides[3])};
        }

        """
}

/// The rows of a key-value cache that one attention call reads, the rows it wrote included.
struct Inkling2CachedRows {
    /// The quantization of the rows of a compressed cache.
    private struct Quantization {
        let groupSize: Int
        let bits: Int
        let mode: QuantizationMode
    }

    /// How the rows lie in ``arrays``.
    let storage: Inkling2RowStorage
    /// The arrays of ``Inkling2RowStorage/inputNames``, each `[B, Hkv, S, ...]`.
    private(set) var arrays: [MLXArray]
    /// The key heads.
    var heads: Int { arrays[0].dim(1) }
    /// The rows of each head.
    var count: Int { arrays[0].dim(headPositionAxis) }

    private let quantization: Quantization?

    /// The number type of the rows before any quantization.
    let dtype: DType

    /// Whether the attention kernels read these rows: full precision, or 8-bit codes.
    var hasKernels: Bool {
        quantization.map { $0.mode == .affine && $0.bits == Inkling2RowStorage.codeBits } ?? true
    }

    /// Whether the attention kernels read the rows that `cache` holds.
    static func hasKernels(_ cache: KVCache) -> Bool {
        guard let quantized = cache as? QuantizedKVCacheProtocol else {
            return !(cache is KVCacheAttentionProtocol)
        }
        return quantized.bits == Inkling2RowStorage.codeBits && quantized.mode == .affine
    }

    /// Whether the attention kernels read the compressed caches that `parameters` ask for, so that
    /// a layer can start compressed.
    static func hasKernels(for parameters: GenerateParameters?) throws -> Bool {
        guard
            case .affine(let affine) = try parameters?.resolvedKVCacheConfiguration()?
                .strategy.storage
        else { return false }
        return affine.bits == Inkling2RowStorage.codeBits
    }

    private init(
        _ storage: Inkling2RowStorage, arrays: [MLXArray], quantization: Quantization?, dtype: DType
    ) {
        self.storage = storage
        self.arrays = arrays
        self.quantization = quantization
        self.dtype = dtype
    }

    /// Stores the new keys and values, `[B, Hkv, L, D]`, in `cache` and returns the rows to attend:
    /// without a cache, the new rows alone.
    init(appending keys: MLXArray, _ values: MLXArray, to cache: KVCache?) {
        precondition(
            !(cache is KVCacheAttentionProtocol),
            "Inkling 2 attention needs full-precision or affine-quantized KV caches")
        if let quantized = cache as? QuantizedKVCacheProtocol {
            let (k, v) = quantized.updateQuantized(keys: keys, values: values)
            // The attention kernels need the biases; other modes than affine have none.
            self.init(
                .affine, arrays: [k.0, v.0, k.1, k.2, v.1, v.2].compactMap { $0 },
                quantization: Quantization(
                    groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode),
                dtype: keys.dtype)
        } else {
            let rows = cache?.update(keys: keys, values: values) ?? (keys, values)
            self.init(.plain, arrays: [rows.0, rows.1], quantization: nil, dtype: keys.dtype)
        }
    }

    /// The template arguments of the readers of ``storage``.
    var template: [(String, any KernelTemplateArg)] {
        quantization.map { [("GROUP", $0.groupSize)] } ?? []
    }

    /// The rows of one sequence for each of `rows` queries; the batch axis gets stride 0.
    func broadcast(rows: Int) -> Inkling2CachedRows {
        var result = self
        result.arrays = arrays.map { MLX.broadcast($0, to: [rows] + $0.shape.dropFirst()) }
        return result
    }

    // MARK: The general path

    /// The float32 products `[B, Hkv, G, L, S]` of the grouped queries `[B, Hkv, G, L, D]` with the
    /// keys. The query groups of each key head share its rows.
    func scores(_ queries: MLXArray) -> MLXArray {
        guard let quantization else {
            return matmul(
                queries.asType(.float32),
                Self.grouped(arrays[0]).asType(.float32).swappedAxes(-1, matrixRowAxis))
        }
        return product(queries, 0, quantization, transpose: true).asType(.float32)
    }

    /// The attention weights `[B, Hkv, G, L, S]` applied to the values.
    func weighted(_ weights: MLXArray) -> MLXArray {
        guard let quantization else { return matmul(weights, Self.grouped(arrays[1])) }
        return product(weights, 1, quantization, transpose: false)
    }

    /// `x` times the quantized keys (`index` 0) or values (`index` 1).
    private func product(
        _ x: MLXArray, _ index: Int, _ quantization: Quantization, transpose: Bool
    ) -> MLXArray {
        let rows = separateArrays(index)
        return quantizedMM(
            x, Self.grouped(rows.0), scales: Self.grouped(rows.1),
            biases: rows.2.map(Self.grouped), transpose: transpose,
            groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode)
    }

    /// The codes, scales and biases of the affine storage's keys (`index` 0) or values (1).
    private func separateArrays(_ index: Int) -> (MLXArray, MLXArray, MLXArray?) {
        let parameters = (arrays.count - 2) / 2
        let scales = 2 + index * parameters
        return (arrays[index], arrays[scales], parameters == 2 ? arrays[scales + 1] : nil)
    }

    private static func grouped(_ x: MLXArray) -> MLXArray {
        x.expandedDimensions(axis: headPositionAxis)
    }
}
