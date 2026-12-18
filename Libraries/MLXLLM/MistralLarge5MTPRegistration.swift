// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon

/// Registers the MTP drafter of `mistral_large5` checkpoints with the shared drafter factory.
///
/// The drafter loads from the target's own checkpoint directory: it reads the `text_config` of
/// the target's `config.json` and only the shards that the checkpoint's index maps the
/// `language_model.mtp.*` tensors to.
public enum MistralLarge5MTPRegistration {
    /// The model types of the checkpoints that ship the head.
    static let modelTypes = ["mistral_large5"]

    /// Registers the drafter for the `mistral_large5` model type with the shared drafter
    /// registry.
    public static func register() async {
        await MTPDrafterTypeRegistry.shared.registerDrafter(
            modelTypes: modelTypes, configuration: MistralLarge5Configuration.self,
            create: { MistralLarge5MTPDraftModel($0) })
    }
}

extension MTPDrafterRegistration {
    /// The MTP drafters of `mistral_large5` checkpoints, for a ``MistralLarge5Model`` target: a
    /// deferred `SpeculativeDecodingConfig` that takes this registers
    /// ``MistralLarge5MTPRegistration`` and loads the drafter through
    /// `MTPDrafterModelFactory.shared`.
    public static let mistralLarge5 = MTPDrafterRegistration(
        factory: .shared, registerDrafterTypes: MistralLarge5MTPRegistration.register,
        draftsForTarget: { $0 is MistralLarge5Model })
}
