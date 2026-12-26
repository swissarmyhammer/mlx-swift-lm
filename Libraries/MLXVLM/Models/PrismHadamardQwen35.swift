// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Qwen3.5 vision-language model loaded from a Hadamard-rotated ternary pack
/// (`model_type: prism_hadamard_qwen35`, `base_model_type: qwen3_5`).
///
/// The stock ``Qwen35`` with the manifest's language-model modules replaced by rotated layers
/// before the weights load. `HadamardQuantizedCheckpointPolicy` prepares the checkpoint after
/// ``Qwen35`` has mapped its names. The vision tower is not rotated. It still loads on first use,
/// through the same `prepareCheckpoint`.
public final class PrismHadamardQwen35: Qwen35 {

    /// The pack's manifest, validated for the Qwen3.5 vision class.
    public let checkpointPolicy: HadamardQuantizedCheckpointPolicy

    /// Builds the base model and substitutes the manifest modules.
    ///
    /// - Throws: `HadamardQuantizedCheckpointError` when the manifest is not one this loader
    ///   can honor or names a module the base model does not have.
    public init(_ configuration: Qwen35Configuration, manifest: HadamardQuantizedManifest)
        throws
    {
        checkpointPolicy = try HadamardQuantizedCheckpointPolicy(
            manifest: manifest, baseModelType: "qwen3_5", tensorNamespace: "mlx-vlm-qwen3_5",
            pathPrefix: "language_model.")
        super.init(configuration)
        try checkpointPolicy.substituteModules(in: self)
    }

    public override func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws
        -> ModelCheckpoint
    {
        try checkpointPolicy.prepare(super.prepareCheckpoint(checkpoint))
    }
}

/// Registry creator for `prism_hadamard_qwen35`: the manifest and the base configuration sit in
/// the same `config.json`.
var prismHadamardQwen35Creator: ModelCreator<any LanguageModel> {
    .init(
        HadamardQuantizedConfiguration<Qwen35Configuration>.self, PrismHadamardQwen35.self,
        checkpointPlan: { $0.checkpointPlan(PrismHadamardQwen35.checkpointPlan(for:)) },
        make: { try PrismHadamardQwen35($0.base, manifest: $0.manifest) })
}
