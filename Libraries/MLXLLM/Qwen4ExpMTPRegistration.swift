// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon

/// Registers the MTP drafter of `qwen4_exp` checkpoints with the shared drafter factory.
///
/// The drafter loads from the target's own checkpoint directory: it reads the `text_config` of
/// the target's `config.json` and the MTP file ``weightFile`` alone, never the target shards that
/// the checkpoint's index maps beside it.
public enum Qwen4ExpMTPRegistration {
    /// The file that holds the MTP head in a `qwen4_exp` checkpoint, such as
    /// `mlx-community/Qwen3.8-Flash-Next-4bit-mtp`.
    public static let weightFile = "model-mtp-00001-of-00001.safetensors"

    /// The model types of the checkpoints that ship the head.
    static let modelTypes = ["qwen4_exp", "qwen4_moe"]

    /// Registers the drafter for the `qwen4_exp` model type with the shared drafter registry.
    public static func register() async {
        await MTPDrafterTypeRegistry.shared.registerDrafter(
            modelTypes: modelTypes, configuration: Qwen4ExpConfiguration.self,
            create: { Qwen4ExpMTPDraftModel($0) })
    }
}

extension MTPDrafterRegistration {
    /// The MTP drafters of `qwen4_exp` checkpoints, for a ``Qwen4ExpMTPTarget``: a deferred
    /// `SpeculativeDecodingConfig` that takes this registers ``Qwen4ExpMTPRegistration`` and loads
    /// the drafter through `MTPDrafterModelFactory.shared`.
    public static let qwen4Exp = MTPDrafterRegistration(
        factory: .shared, registerDrafterTypes: Qwen4ExpMTPRegistration.register,
        draftsForTarget: { $0 is any Qwen4ExpMTPTarget })
}
