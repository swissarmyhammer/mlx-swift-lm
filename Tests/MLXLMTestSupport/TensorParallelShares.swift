// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon
import MLXNN

/// The share of one process of a module, made in a single process, so a test can sum the partial
/// outputs of every share and compare the sum with the output of the whole module.
public enum TensorParallelShares {

    /// Keeps part `rank` of `groupSize` equal parts of each segment of each parameter of
    /// `module` that `splits` names, on the axis of its split, as a group splits it. Every other
    /// parameter stays whole.
    ///
    /// - Parameters:
    ///   - rank: The process whose part the module keeps.
    ///   - groupSize: The number of processes.
    ///   - module: The module whose parameters split, in place.
    ///   - splits: The split of each key; see `TensorParallel.split(of:in:)`.
    public static func keep(
        rank: Int, of groupSize: Int, in module: Module, _ splits: [String: TensorParallel.Split]
    ) {
        let parameters = module.parameters().flattened().map { path, value in
            guard let split = TensorParallel.split(of: path, in: splits) else {
                return (path, value)
            }
            return (path, share(of: value, split, rank: rank, groupSize: groupSize))
        }
        module.update(parameters: ModuleParameters.unflattened(parameters))
    }

    /// Part `rank` of `groupSize` equal parts of each segment of `value` on the axis of `split`,
    /// concatenated.
    private static func share(
        of value: MLXArray, _ split: TensorParallel.Split, rank: Int, groupSize: Int
    ) -> MLXArray {
        let length = value.dim(split.axis)
        let boundaries: [Int]
        switch split.segments {
        case .count(let count):
            boundaries = (1 ..< count).map { $0 * length / count }
        case .indices(let indices):
            boundaries = indices
        case .fractions(let fractions):
            boundaries = fractions.map { Int($0 * Double(length)) }
        }
        let segments =
            boundaries.isEmpty ? [value] : value.split(indices: boundaries, axis: split.axis)
        let parts = segments.map { $0.split(parts: groupSize, axis: split.axis)[rank] }
        return contiguous(concatenated(parts, axis: split.axis))
    }

    /// A new module made by `make`, with the weights of `whole`, which a test then splits into
    /// the share of one process.
    ///
    /// - Parameters:
    ///   - whole: The module whose weights the copy takes.
    ///   - make: Makes a module of the configuration of `whole`.
    /// - Returns: The copy.
    public static func copy<M: Module>(of whole: M, _ make: () throws -> M) throws -> M {
        let module = try make()
        try module.update(parameters: whole.parameters(), verify: .all)
        return module
    }

    /// The sum over the processes of the output of each step.
    ///
    /// - Parameter rankOutputs: The outputs of each process, one per step, in step order; at
    ///   least one process.
    /// - Returns: The summed output of each step.
    public static func sumOfSteps(_ rankOutputs: [[MLXArray]]) -> [MLXArray] {
        rankOutputs[0].indices.map { step in
            rankOutputs.dropFirst().reduce(rankOutputs[0][step]) { $0 + $1[step] }
        }
    }

    /// The sum over every process of `groupSize` processes of the partial output of its share,
    /// which the all-sum of a group of `groupSize` processes computes.
    ///
    /// - Parameters:
    ///   - groupSize: The number of processes, at least one.
    ///   - partialOutput: The partial output of the share of a process, given its rank.
    /// - Returns: The sum of the partial outputs of every process.
    public static func sum(
        over groupSize: Int, _ partialOutput: (Int) throws -> MLXArray
    ) rethrows -> MLXArray {
        try (1 ..< groupSize).reduce(try partialOutput(0)) { sum, rank in
            sum + (try partialOutput(rank))
        }
    }
}
