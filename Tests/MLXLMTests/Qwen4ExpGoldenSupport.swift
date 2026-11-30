// Copyright © 2026 Apple Inc.

import MLX
import MLXNN

/// A floating-point tensor that the mlx-lm reference wrote: its shape, and its values in
/// row-major order.
struct Qwen4ExpGoldenTensor {
    /// The shape of the tensor.
    let shape: [Int]

    /// The values of the tensor, in row-major order.
    let values: [Float]

    /// The tensor as a float32 array.
    var array: MLXArray { MLXArray(values, shape) }
}

/// An integer tensor that the mlx-lm reference wrote: its shape, and its values in row-major
/// order.
struct Qwen4ExpGoldenIntegers {
    /// The shape of the tensor.
    let shape: [Int]

    /// The values of the tensor, in row-major order.
    let values: [Int64]

    /// The tensor as an int32 array, the dtype of token ids.
    var int32Array: MLXArray { MLXArray(values.map { Int32($0) }, shape) }

    /// The tensor as a uint32 array, the dtype of a packed quantized weight.
    var uint32Array: MLXArray { MLXArray(values.map { UInt32($0) }, shape) }

    /// The values as `Int`.
    var ints: [Int] { values.map { Int($0) } }
}

extension Module {
    /// Loads the parameters the reference wrote, and checks that each one has a slot.
    ///
    /// - Parameter parameters: the parameters, keyed by their dotted path.
    func loadGolden(_ parameters: [String: Qwen4ExpGoldenTensor]) throws {
        try update(
            parameters: ModuleParameters.unflattened(parameters.mapValues(\.array)),
            verify: [.all])
    }
}

/// The largest absolute difference between two float arrays.
///
/// - Parameters:
///   - actual: the array the Swift port computed.
///   - expected: the array the reference computed.
/// - Returns: the largest absolute difference, as a Swift `Float`.
func qwen4ExpMaxDifference(_ actual: MLXArray, _ expected: MLXArray) -> Float {
    abs(actual.asType(.float32) - expected).max().item(Float.self)
}
