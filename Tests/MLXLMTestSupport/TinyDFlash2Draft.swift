// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// A small DFlash 2 draft with random weights, for the tiny targets of 64 tokens.
public enum TinyDFlash2Draft {
    /// The scale of the random weights. The zero kernels and codebooks of a new draft give weak
    /// drafts; random weights give drafts that a target sometimes accepts.
    private static let weightScale: Float = 0.1

    /// The `config.json` of a draft of 2 layers with a window of 8 rows.
    ///
    /// - Parameters:
    ///   - hiddenSize: The width of the target.
    ///   - targetLayers: The logical layers of the target, or `nil` for a draft that writes
    ///     `null`, as the Qwen4 draft does.
    ///   - taps: The target layers the draft reads.
    ///   - blockSize: The trained block.
    ///   - isCausal: The `is_causal` of the draft, or `nil` for a draft that does not write it.
    ///   - layerType: The attention of both layers.
    public static func json(
        hiddenSize: Int, targetLayers: Int?, taps: [Int], blockSize: Int = 4,
        isCausal: Bool?, layerType: String = "sliding_attention"
    ) -> String {
        """
        {
          "architectures": ["DFlash2DraftModel"],
          "model_type": "qwen3",
          "hidden_size": \(hiddenSize),
          "intermediate_size": \(2 * hiddenSize),
          "num_hidden_layers": 2,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 8,
          "rms_norm_eps": 1e-05,
          "rope_parameters": { "rope_theta": 500000.0 },
          "vocab_size": 64,
          "hidden_act": "silu",
          "num_target_layers": \(targetLayers.map(String.init) ?? "null"),
          "dflash_config": {
            "block_size": \(blockSize),
            "mask_token_id": 63,
            "target_layer_ids": \(taps),
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 8,
            "selector_top_k": 4
          },
          \(isCausal.map { "\"is_causal\": \($0)," } ?? "")
          "sliding_window": 8,
          "layer_types": ["\(layerType)", "\(layerType)"]
        }
        """
    }

    /// The configuration of a draft `config.json`.
    public static func configuration(_ json: String) throws -> DFlash2Configuration {
        try JSONDecoder.json5().decode(DFlash2Configuration.self, from: Data(json.utf8))
    }

    /// The draft of a `config.json`, with weights from the current random state.
    public static func model(_ json: String) throws -> DFlash2DraftModel {
        let configuration = try configuration(json)
        try configuration.validateModelConfiguration()
        let drafter = DFlash2DraftModel(configuration)
        drafter.update(
            parameters: drafter.parameters().mapValues { MLXRandom.normal($0.shape) * weightScale })
        eval(drafter)
        return drafter
    }
}
