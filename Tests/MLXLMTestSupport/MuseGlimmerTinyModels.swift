// Copyright © 2026 Apple Inc.

import Foundation
import MLXVLM

/// A tiny Muse Glimmer 1.5 target and its DFlash 2 draft on random weights, which the Muse Glimmer
/// tests of every bundle build from a `config.json`.
public enum MuseGlimmerTinyModels {

    /// The `config.json` of the target: enough layers of width 32 to cover one full sliding/full
    /// cycle, with a window of 8 rows, and a vocabulary of 64 tokens.
    public static let json = """
        {
          "model_type": "muse_glimmer",
          "image_token_id": 7,
          "video_token_id": 8,
          "out_hidden_size": 64,
          "projector_hidden_size": 32,
          "text_config": {
            "hidden_size": 32,
            "num_hidden_layers": 5,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
            "sliding_window": 8,
            "vocab_size": 64,
            "rope_parameters": { "rope_theta": 500000.0 }
          },
          "vision_config": {
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "patch_size": 14,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 32,
            "pos_emb_width": 32
          }
        }
        """

    /// The `config.json` of a DFlash 2 draft that reads two layers of the target, in blocks of 4.
    public static let draftJSON = TinyDFlash2Draft.json(
        hiddenSize: 32, targetLayers: 5, taps: [1, 3], isCausal: false)

    /// The target, with weights from the current random state.
    public static func target() throws -> MuseGlimmer {
        let configuration = try JSONDecoder().decode(
            MuseGlimmerConfiguration.self, from: Data(json.utf8))
        return MuseGlimmer(configuration)
    }
}
