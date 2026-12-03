// Copyright © 2026 Apple Inc.

import MLX
import MLXNN

extension Module {
    /// Replaces the child modules at the dotted paths of `replacements`, without the shape check
    /// of a weight load, as a test does to swap a projection for another kind of layer.
    ///
    /// - Parameter replacements: the new module of each path, such as `indexer.index_qk_proj`.
    public func replaceChildren(_ replacements: [String: Module]) throws {
        try update(
            modules: ModuleChildren.unflattened(replacements.map { ($0.key, $0.value) }),
            verify: [])
    }

    /// Replaces the projection at `path` with a plain `Linear` of the shape of `projection`,
    /// without a bias, which turns off any fusion that reads the projection it replaces.
    ///
    /// - Parameters:
    ///   - path: the dotted path of the projection in this module.
    ///   - projection: the projection whose input and output widths the replacement takes.
    public func replaceWithPlainProjection(at path: String, shapedLike projection: Linear) throws {
        let (outputs, inputs) = projection.shape
        try replaceChildren([path: Linear(inputs, outputs, bias: false)])
    }
}
