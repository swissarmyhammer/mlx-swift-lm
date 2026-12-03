// Copyright © 2026 Apple Inc.
//
// The input shard of a projection for a share made in one process. It lives in the test target,
// not in MLXLMTestSupport, because the rank-and-size form of `TensorParallel.makeInputShard` is
// internal to MLXLMCommon.

import MLX
import MLXLMTestSupport
import MLXNN

@testable import MLXLMCommon

extension TensorParallelShares {
    /// Replaces the projection `key` of `module` with the input shard of `whole` that process
    /// `rank` of `groupSize` holds.
    ///
    /// - Parameters:
    ///   - module: The module that owns the projection.
    ///   - key: The key of the projection in `module`.
    ///   - whole: The whole projection.
    ///   - path: The path of the projection in a decoder layer, for the errors of the shard.
    ///   - rank: The process.
    ///   - groupSize: The number of processes.
    static func replaceWithInputShard(
        of module: Module, key: String, whole: Linear, path: String, rank: Int, groupSize: Int
    ) throws {
        let shard = try TensorParallel.makeInputShard(
            whole, at: path, rank: rank, groupSize: groupSize)
        module.update(modules: ModuleChildren(values: [key: .value(shard)]))
    }
}
