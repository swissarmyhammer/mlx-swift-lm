// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The `config.json` of `RadixArk/Qwen4-35B-A3B-Dflash2`, the DFlash 2 draft of Qwen4-35B-A3B,
/// without the keys no draft reads.
private let qwen4DraftJSON = """
    {
      "architectures": ["DFlash2DraftModel"],
      "model_type": "qwen3",
      "hidden_size": 2048,
      "intermediate_size": 6144,
      "num_hidden_layers": 5,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 128,
      "rms_norm_eps": 1e-06,
      "rope_theta": 10000000,
      "vocab_size": 248320,
      "hidden_act": "silu",
      "block_size": 8,
      "num_target_layers": null,
      "sliding_window": 2048,
      "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
        "sliding_attention", "sliding_attention"],
      "dflash_config": {
        "block_size": 8,
        "target_layer_ids": [19, 23, 27, 31, 35],
        "num_target_layers": null,
        "mask_token_id": 248077,
        "attention_mode": "gqa",
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16
      }
    }
    """

/// The tiny `qwen4_exp` model of ``Qwen4ExpTinyFixture`` as the target of a DFlash 2 draft.
@Suite("qwen4_exp DFlash 2 target", .serialized)
struct Qwen4ExpDFlash2Tests {
    /// The tapped layers of the tiny model. Their features come from each place that makes one:
    /// the head of a full-attention layer (layer 1), a linear layer (layer 2, which has a PLE),
    /// and the final mix.
    static let taps = [0, 1, 3]

    /// The largest difference of a feature from the hyper connection that defines it, in float32.
    private static let tolerance: Float = 1e-5

    /// The prompt: more tokens than the indexer budget of the tiny model, and than the window of
    /// the draft.
    private static let prompt: [Int32] = [1, 7, 3, 9, 2, 11, 5, 13, 4, 8, 7, 7]

    /// A draft of the tiny model with random weights, trained on a longer block than the target
    /// rewinds.
    private static func drafter() throws -> DFlash2DraftModel {
        MLXRandom.seed(29)
        return try TinyDFlash2Draft.model(
            TinyDFlash2Draft.json(
                hiddenSize: Qwen4ExpTinyFixture.configuration().textConfiguration.hiddenSize,
                targetLayers: nil, taps: taps, blockSize: 8))
    }

    @Test("The Qwen4 draft configuration, with no count of target layers, decodes and validates")
    func qwen4ConfigurationDecodes() throws {
        let configuration = try TinyDFlash2Draft.configuration(qwen4DraftJSON)
        try configuration.validateModelConfiguration()
        #expect(configuration.targetLayerCount == nil)
        #expect(configuration.fitsTarget(ofLayers: 40))
        #expect(!configuration.fitsTarget(ofLayers: 35))
    }

    @Test("A draft that states its target layers fits only a target of that many")
    func statedTargetLayersMustMatch() throws {
        let configuration = try TinyDFlash2Draft.configuration(
            TinyDFlash2Draft.json(hiddenSize: 64, targetLayers: 4, taps: Self.taps))
        #expect(configuration.fitsTarget(ofLayers: 4))
        #expect(!configuration.fitsTarget(ofLayers: 5))
    }

    /// The feature of layer `L` is what the attention hyper connection of layer `L + 1` mixes from
    /// the streams, or the final mix after the last layer.
    @Test("A target gives a draft the mixer input after each tapped layer, side by side")
    func featuresAreTheMixedStreamsAfterTheTappedLayers() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let taps = [0, 2, 3]
        let ids = MLXArray(Self.prompt)[.newAxis]
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpTargetLayerIdsKey] = taps
        let output = model(LMInput.Text(tokens: ids), cache: nil, state: state)
        let features = try #require(output.state?[mtpLastHiddenStatesKey])

        // The layers after layers 0 and 2 have no PLE, which would add to the streams first.
        let inner = model.model
        var streams = tiled(inner.embedTokens(ids), repetitions: [1, 1, inner.streamCount])
        var expected: [MLXArray] = []
        for (index, layer) in inner.layers.enumerated() {
            streams = layer(
                streams, mask: createAttentionMask(h: streams, cache: nil as KVCache?),
                convMask: nil,
                cache: nil, ids: ids)
            guard taps.contains(index) else { continue }
            let mixer =
                index + 1 < inner.layers.count
                ? inner.layers[index + 1].attnHyperConnection : inner.hyperConnectionMixer
            expected.append(mixer.mixed(streams))
        }
        #expect(
            qwen4ExpMaxDifference(features, concatenated(expected, axis: -1)) <= Self.tolerance)
        #expect(
            arrayEqual(output.logits, model(ids, cache: nil)).item(Bool.self),
            "the taps changed the logits")
    }

    @Test("Without target layers a target still gives the streams the MTP head reads")
    func mtpStillReadsTheStreams() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = MLXArray(Self.prompt)[.newAxis]
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let output = model(LMInput.Text(tokens: ids), cache: nil, state: state)
        let streams = try #require(output.state?[mtpLastHiddenStatesKey])
        #expect(streams.dim(-1) == model.mtpHyperStreams.rowWidth)
    }

    @Test("A decode step that a draft taps runs in the compiled schedule, as the general path")
    func tappedDecodeStepIsCompiled() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let steps = try [true, false].map { compiled in
            let cache = try model.newCache(parameters: nil)
            eval(model(MLXArray(Self.prompt)[.newAxis], cache: cache))
            return model.model.forward(
                MLXArray([Int32(4)])[.newAxis], cache: cache, taps: Self.taps,
                compiledDecode: compiled)
        }
        #expect(steps[0].features.count == Self.taps.count)
        for (compiled, general) in zip(steps[0].features, steps[1].features) {
            #expect(qwen4ExpMaxDifference(compiled, general) <= Self.tolerance)
        }
        #expect(model.model.compiledDecodeSegmentCount > 0)
    }

    @Test(
        "Greedy DFlash 2 decodes the tokens of plain greedy decoding, in rounds the target rewinds",
        arguments: [2, 4, 8])
    func greedyMatchesPlainGreedy(blockSize: Int) async throws {
        let target = try await Qwen4ExpTinyFixture.loadModel()
        let parameters = GenerateParameters(maxTokens: 48, temperature: 0)
        let input = LMInput(tokens: MLXArray(Self.prompt))
        let expected = Array(
            try TokenIterator(input: input, model: target, parameters: parameters))
        var iterator = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: try Self.drafter(), parameters: parameters,
            blockSize: blockSize)

        var output: [Int] = []
        while let token = iterator.next() { output.append(token) }

        #expect(output == expected)
        #expect(iterator.blockSize == min(blockSize, GatedDeltaDecodeKernel.mostTokens))
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.proposedCount > 0)
    }

    @Test(
        "A chunked prefill gives the draft the context of all the prompt rows",
        arguments: [4, 7, 512])
    func chunkedPrefillKeepsEveryContextRow(stepSize: Int) async throws {
        try TinyDFlash2Draft.expectChunkedPrefillGivesEveryRow(
            to: try Self.drafter(), target: try await Qwen4ExpTinyFixture.loadModel(),
            prompt: Self.prompt, stepSize: stepSize)
    }
}
