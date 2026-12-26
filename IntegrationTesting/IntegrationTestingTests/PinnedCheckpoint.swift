// Copyright © 2026 Apple Inc.
//
// The checkpoints more than one suite pins, and what a suite asks of a pinned checkpoint before
// it loads one.

import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

/// `mlx-community/Qwen3.5-9B-4bit`, pinned: the `qwen3_5` architecture, with its M-RoPE state and
/// the chat template of Qwen 3.5, at a size that loads fast.
let qwen35NineBillionFourBit = ModelConfiguration(
    id: "mlx-community/Qwen3.5-9B-4bit", revision: "8b2b98c00a6b4d291155e4890773ca8f769aee53")

extension ModelConfiguration {

    /// The revision a Hub configuration names when it pins none.
    private static let unpinnedRevision = "main"

    /// The commit this configuration pins, or `nil` for a directory and for the default revision.
    var pinnedRevision: String? {
        guard case .id(_, let revision) = id, revision != Self.unpinnedRevision else { return nil }
        return revision
    }

    /// Whether the Hugging Face cache holds the checkpoint at its revision, and the checkpoint it
    /// takes its tokenizer from. Asking downloads and loads nothing.
    var isLocal: Bool {
        let holdsTokenizer =
            switch tokenizerSource {
            case .id(let source, let revision):
                hfSnapshotDir(modelId: source, revision: revision) != nil
            case .directory, nil: true
            }
        return holdsTokenizer && hfSnapshotDir(modelId: name, revision: pinnedRevision) != nil
    }
}

/// The cache of a layer that holds its attention keys and values: the first child of a list, as
/// a full-attention layer of Qwen4 keeps it beside the keys of its block indexer, or the cache
/// itself.
func attentionCache(of layer: any KVCache) -> any KVCache {
    (layer as? CacheList)?[0] ?? layer
}

/// The MTP head in the checkpoint ``qwen4MoEAffine8MTP``, loaded fresh after its drafter types
/// register.
func loadQwen4MoEAffine8MTPDrafter() async throws -> MTPDrafterContext {
    await Qwen4ExpMTPRegistration.register()
    return try await MTPDrafterModelFactory.shared.load(
        from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
        configuration: qwen4MoEAffine8MTP)
}

/// The model context of ``qwen4MoEAffine8MTP`` and its MTP head, loaded fresh.
func loadQwen4MoEAffine8MTP() async throws -> (
    context: ModelContext, drafter: any MTPDrafterModel
) {
    let context = try await LLMModelFactory.shared.load(
        from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
        configuration: qwen4MoEAffine8MTP)
    return (context, try await loadQwen4MoEAffine8MTPDrafter().model)
}
