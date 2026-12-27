// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

/// A small DFlash 2 draft with random weights, for the tiny targets of 64 tokens.
enum TinyDFlash2Draft {
    /// The scale of the random weights. The zero kernels and codebooks of a new draft give weak
    /// drafts; random weights give drafts that a target sometimes accepts.
    private static let weightScale: Float = 0.1

    /// The largest difference of a context key after a chunked and after a whole prefill.
    private static let contextTolerance: Float = 1e-3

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
    static func json(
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
    static func configuration(_ json: String) throws -> DFlash2Configuration {
        try JSONDecoder.json5().decode(DFlash2Configuration.self, from: Data(json.utf8))
    }

    /// The draft of a `config.json`, with weights from the current random state.
    static func model(_ json: String) throws -> DFlash2DraftModel {
        let configuration = try configuration(json)
        try configuration.validateModelConfiguration()
        let drafter = DFlash2DraftModel(configuration)
        drafter.update(
            parameters: drafter.parameters().mapValues { MLXRandom.normal($0.shape) * weightScale })
        eval(drafter)
        return drafter
    }

    /// Holds that a prefill of `prompt` in chunks gives `drafter` the context that one forward
    /// pass over the whole prompt gives it.
    static func expectChunkedPrefillGivesEveryRow(
        to drafter: DFlash2DraftModel, target: any LanguageModel, prompt: [Int32], stepSize: Int
    ) throws {
        var parameters = GenerateParameters(maxTokens: 1, temperature: 0)
        parameters.prefill.stepSize = stepSize

        // The reference: the draft primed from the taps of every prompt row at once.
        var request = LMOutput.State()
        request[mtpEmitFlagKey] = true
        request[mtpTargetLayerIdsKey] = drafter.targetLayerIds
        let tokens = MLXArray(prompt)[.newAxis]
        let whole = target(
            LMInput.Text(tokens: tokens), cache: try target.newCache(parameters: parameters),
            state: request)
        var expected = drafter.makeState(parameters: parameters)
        drafter.prepareDrafterState(
            target: target, promptTokens: tokens,
            targetHidden: try #require(whole.state?[mtpLastHiddenStatesKey]),
            firstBonus: argMax(whole.logits[0..., -1, 0...], axis: -1), positionDeltas: nil,
            state: &expected, sampler: ArgMaxSampler())

        let iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt)), mainModel: target, drafter: drafter,
            parameters: parameters)
        let actual = try #require(iterator.drafterState)

        #expect(actual.nextPosition == expected.nextPosition)
        for (actualCache, expectedCache) in zip(actual.cache, expected.cache) {
            #expect(actualCache.offset == prompt.count)
            #expect(actualCache.offset == expectedCache.offset)
            let actualKeys = try #require(actualCache.currentKeyValues()).keys
            let expectedKeys = try #require(expectedCache.currentKeyValues()).keys
            try #require(actualKeys.shape == expectedKeys.shape)
            let difference = abs(actualKeys - expectedKeys).max().item(Float.self)
            #expect(difference < contextTolerance)
        }
    }
}
