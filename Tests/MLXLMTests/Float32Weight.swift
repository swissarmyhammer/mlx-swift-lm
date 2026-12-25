// Copyright © 2026 Apple Inc.

import MLX
import MLXNN

@testable import MLXLMCommon

/// The unpacked weights of a quantized layer in float32: the reference of the kernels that
/// compute in float32 and round only their output.
extension QuantizedLinear {
    var float32Weight: MLXArray {
        unpackedFloat32(weight, scales, biases, of: self)
    }
}

extension QuantizedSwitchLinear {
    var float32Weight: MLXArray {
        unpackedFloat32(packedWeight, packedScales, packedBiases, of: self)
    }
}

private func unpackedFloat32(
    _ weight: MLXArray, _ scales: MLXArray, _ biases: MLXArray?, of layer: any Quantized
) -> MLXArray {
    dequantized(
        weight, scales: scales.asType(.float32), biases: biases?.asType(.float32),
        groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode)
}
