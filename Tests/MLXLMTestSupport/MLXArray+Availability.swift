// Copyright © 2026 Apple Inc.

import Cmlx
import MLX

extension MLXArray {
    /// Whether the data of the array is computed. Reading this evaluates nothing.
    public var isAvailable: Bool {
        var available = false
        _mlx_array_is_available(&available, ctx)
        return available
    }
}
