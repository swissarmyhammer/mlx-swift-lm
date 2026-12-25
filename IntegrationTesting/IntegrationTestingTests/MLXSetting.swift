// Copyright © 2026 Apple Inc.

import Darwin
import Testing

/// A setting of MLX that a test switches while the process runs. MLX reads it at each dispatch,
/// and it holds for the whole process: a suite that runs at the same time sees it too.
enum MLXSetting: String {
    /// The int8 path of an affine quantized matmul.
    case int8QuantizedMatmul = "MLX_ENABLE_INT8_QMM"

    /// The computation of a float32 matmul in TF32, about three decimal digits, on NAX kernels.
    /// It is on by default.
    case tf32 = "MLX_ENABLE_TF32"

    /// `void mlx::core::config::update(const char *name, int value)`.
    private typealias Update = @convention(c) (UnsafePointer<CChar>, Int32) -> Void

    /// The mangled name of `mlx::core::config::update(const char *, int)`.
    private static let updateSymbol = "_ZN3mlx4core6config6updateEPKci"

    /// `RTLD_DEFAULT`: a `dlsym` over every image of the process.
    private static let everyImage = UnsafeMutableRawPointer(bitPattern: -2)

    /// The setter of the MLX settings, or `nil` when no image of the process exports it.
    private static let update: Update? = dlsym(everyImage, updateSymbol).map {
        unsafeBitCast($0, to: Update.self)
    }

    /// Turns the setting on or off for the dispatches that follow.
    func set(_ enabled: Bool) throws {
        let update = try #require(Self.update, "MLX exports \(Self.updateSymbol)")
        update(rawValue, enabled ? 1 : 0)
    }
}
