// Copyright © 2026 Apple Inc.
//
// What the Metal kernels share that read the rows of a projection, affine quantized or dense: the
// Metal functions of the dot product, and the check that a projection is one they can read.

import MLX
import MLXNN

/// The dot product of a row of weights with a vector, for a kernel that gives one SIMD group to a
/// row or to a part of it.
enum RowDot {

    /// The weights a lane reads at a time. Packed ones share one scale and one bias.
    private static let numbersPerLane = 8

    /// The fewest numbers of an array that MLX binds as `device` memory, which the functions read;
    /// it binds a smaller one as `constant`.
    private static let fewestDeviceNumbers = 8

    /// The bit widths the functions unpack.
    private static let bitWidths = [4, 8]

    /// The numbers a SIMD group reads at a time.
    private static let stride = metalSimdWidth * numbersPerLane

    /// `rowPartDot<BITS, GROUP>`: the part of the lane in the dot product of `count` weights of a
    /// row, from `start`, with `x`. The caller adds the lanes.
    ///
    /// `rowDot<BITS, GROUP>`: the whole dot product of row `row` of a projection from `columns`
    /// numbers with `x`.
    ///
    /// Both read packed `uint32_t` words with scales and biases, or dense weights: a word of 32
    /// bits holds one of those, and `readWeights` ignores its scale and bias.
    static let header =
        metalSimdWidthDeclaration + """
            template <int BITS, typename S>
            inline void readWeights(
                const device uint32_t* w, const device S* scale, const device S* bias,
                thread float4& low, thread float4& high) {
                if (BITS == 4) {
                    uint p = w[0];
                    low = float4((uint4(p) >> uint4(0, 4, 8, 12)) & 15u);
                    high = float4((uint4(p) >> uint4(16, 20, 24, 28)) & 15u);
                } else {
                    low = float4((uint4(w[0]) >> uint4(0, 8, 16, 24)) & 255u);
                    high = float4((uint4(w[1]) >> uint4(0, 8, 16, 24)) & 255u);
                }
                low = fma(low, float(*scale), float(*bias));
                high = fma(high, float(*scale), float(*bias));
            }

            template <int BITS, typename W>
            inline void readWeights(
                const device W* w, const device W*, const device W*, thread float4& low,
                thread float4& high) {
                low = float4(w[0], w[1], w[2], w[3]);
                high = float4(w[4], w[5], w[6], w[7]);
            }

            template <int BITS, int GROUP, typename W, typename X, typename S>
            inline float rowPartDot(
                const device W* words, const device S* scales, const device S* biases,
                const device X* x, uint start, uint count, uint lane) {
                constexpr uint perLane = \(numbersPerLane);
                float sum = 0;
                for (uint c = start + lane * perLane; c < start + count; c += SIMD_WIDTH * perLane) {
                    float4 low, high;
                    readWeights<BITS>(
                        words + (c / perLane) * (perLane * BITS / 32), scales + c / GROUP,
                        biases + c / GROUP, low, high);
                    sum += dot(low, float4(x[c], x[c + 1], x[c + 2], x[c + 3]));
                    sum += dot(high, float4(x[c + 4], x[c + 5], x[c + 6], x[c + 7]));
                }
                return sum;
            }

            template <int BITS, int GROUP, typename W, typename X, typename S>
            inline float rowDot(
                const device W* words, const device S* scales, const device S* biases,
                size_t row, uint columns, const device X* x, uint lane) {
                size_t group = row * (columns / GROUP);
                return simd_sum(rowPartDot<BITS, GROUP>(
                    words + row * (columns * BITS / 32), scales + group, biases + group, x, 0,
                    columns, lane));
            }

            """

    /// The weights of a projection the functions can read, or of the experts of a layer.
    struct Weights {
        /// The words, the scales and the biases, `[..., rows, packed columns]` each. The weight
        /// of a dense projection takes all three places, so that a kernel has one signature.
        let arrays: [MLXArray]
        let bits: Int
        let groupSize: Int
        /// The outputs of the projection, or of each expert.
        let rows: Int

        /// The weights of `linear`, or `nil` when it is not a plain affine projection of a bit
        /// width the functions unpack, `columns` wide, whose `parts` parts of a row each fill
        /// whole SIMD groups.
        init?(_ linear: Linear, columns: Int, parts: Int = 1, dtype: DType) {
            guard let linear = linear.stockQuantized, linear.bias == nil else { return nil }
            self.init(
                linear.weight, linear.scales, linear.biases, layer: linear, stack: [],
                columns: columns, parts: parts, dtype: dtype)
        }

        /// The weights of `linear`, packed or dense, or `nil` when the functions cannot read it.
        init?(packedOrDense linear: Linear, columns: Int, dtype: DType) {
            if type(of: linear) == Linear.self {
                self.init(dense: linear, columns: columns, dtype: dtype)
            } else {
                self.init(linear, columns: columns, dtype: dtype)
            }
        }

        private init?(dense linear: Linear, columns: Int, dtype: DType) {
            let weight = linear.weight
            guard linear.bias == nil, weight.ndim == 2, weight.dim(-1) == columns,
                columns.isMultiple(of: stride), weight.dtype == dtype
            else { return nil }
            arrays = [weight, weight, weight]
            (bits, groupSize, rows) = (UInt32.bitWidth, 1, weight.dim(0))
        }

        /// The weights of the experts of `layer`, or `nil` when the functions cannot read them or
        /// they are not those of `layer.numExperts` experts.
        init?(_ layer: SwitchLinear, columns: Int, dtype: DType) {
            guard type(of: layer) == QuantizedSwitchLinear.self,
                let layer = layer as? QuantizedSwitchLinear, layer.expertBias == nil
            else { return nil }
            self.init(
                layer.packedWeight, layer.packedScales, layer.packedBiases, layer: layer,
                stack: [layer.numExperts], columns: columns, parts: 1, dtype: dtype)
        }

        /// The weights whose shapes are `stack + [rows, packed columns]`, or `nil`: a kernel
        /// reads them without a check of its own.
        private init?(
            _ weight: MLXArray, _ scales: MLXArray, _ biases: MLXArray?, layer: any Quantized,
            stack: [Int], columns: Int, parts: Int, dtype: DType
        ) {
            guard let biases, layer.mode == .affine, bitWidths.contains(layer.bits),
                layer.groupSize.isMultiple(of: numbersPerLane),
                columns.isMultiple(of: stride * parts), columns.isMultiple(of: layer.groupSize),
                weight.ndim == stack.count + 2, Array(weight.shape.dropLast(2)) == stack,
                weight.dim(-1) * UInt32.bitWidth == columns * layer.bits,
                scales.shape == stack + [weight.dim(-2), columns / layer.groupSize],
                biases.shape == scales.shape,
                scales.size >= fewestDeviceNumbers,
                scales.dtype == dtype, biases.dtype == dtype
            else { return nil }
            arrays = [weight, scales, biases]
            bits = layer.bits
            groupSize = layer.groupSize
            rows = weight.dim(-2)
        }

        /// The template arguments `<name>BITS` and `<name>GROUP`.
        func template(_ name: String = "") -> [(String, any KernelTemplateArg)] {
            [("\(name)BITS", bits), ("\(name)GROUP", groupSize)]
        }
    }
}
