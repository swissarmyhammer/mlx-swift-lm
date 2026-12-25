// Copyright © 2026 Apple Inc.

import MLX
import MLXNN

extension Module {
    /// The paths of the parameters whose numbers do not lie one after the other in memory, such as
    /// a slice of a wider tensor. A Metal kernel copies such an input in every call.
    public var parametersNotRowContiguous: [String] {
        parameters().flattened().filter { !$0.1.isRowContiguous }.map(\.0).sorted()
    }
}

extension MLXArray {
    /// Whether the numbers of the array lie one after the other in memory. It is evaluated.
    fileprivate var isRowContiguous: Bool {
        let layout = asData(access: .noCopy)
        var stride = 1
        for (count, actual) in zip(layout.shape, layout.strides).reversed() where count != 1 {
            guard actual == stride else { return false }
            stride *= count
        }
        return true
    }
}
