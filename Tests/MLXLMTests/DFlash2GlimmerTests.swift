// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

/// The `config.json` of `meta-models/Muse-Glimmer-1.5-30B-assistant`, the DFlash 2 draft of Muse
/// Glimmer 1.5.
private let glimmerDraftJSON = """
    {
      "architectures": ["DFlash2DraftModel"],
      "model_type": "qwen3",
      "hidden_size": 6656,
      "intermediate_size": 19968,
      "num_hidden_layers": 5,
      "num_attention_heads": 32,
      "num_key_value_heads": 8,
      "head_dim": 128,
      "rms_norm_eps": 1e-05,
      "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
      "vocab_size": 202048,
      "max_position_embeddings": 1048576,
      "hidden_act": "silu",
      "attention_bias": false,
      "tie_word_embeddings": false,
      "is_causal": false,
      "num_target_layers": 52,
      "dflash_config": {
        "block_size": 16,
        "mask_token_id": 201818,
        "target_layer_ids": [1, 13, 25, 37, 49],
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16
      },
      "sliding_window": 2048,
      "use_sliding_window": true,
      "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
        "sliding_attention", "sliding_attention"]
    }
    """

/// The draft of the tiny Muse Glimmer target of `MuseGlimmerForwardTests`: 5 layers of width 32.
private let tinyDraftJSON = TinyDFlash2Draft.json(
    hiddenSize: 32, targetLayers: 5, taps: [1, 3], isCausal: false)

@Suite("DFlash 2 draft for Muse Glimmer", .serialized)
struct DFlash2GlimmerTests {

    @Test("The Muse Glimmer draft configuration decodes and validates")
    func glimmerConfigurationDecodes() throws {
        let configuration = try TinyDFlash2Draft.configuration(glimmerDraftJSON)
        try configuration.validateModelConfiguration()
        #expect(configuration.blockSize == 16)
        #expect(configuration.ropeTheta == 500_000)
        #expect(configuration.slidingWindow == 2048)
        #expect(!configuration.isCausal)
        #expect(configuration.dflash.targetLayerIDs == [1, 13, 25, 37, 49])
        #expect(configuration.dflash.attentionMode == nil)
        let model = DFlash2DraftModel(configuration)
        #expect(model.maximumBlockSize == 16)
        #expect(model.targetLayerIds == [1, 13, 25, 37, 49])
    }

    @Test("The Muse Glimmer draft decodes in blocks of 8 when the caller sets no block")
    func glimmerDraftPrefersBlockEight() throws {
        let model = DFlash2DraftModel(try TinyDFlash2Draft.configuration(glimmerDraftJSON))
        #expect(model.preferredBlockSize == 8)
        #expect(SpeculativeDecodingConfig.mtpBlockSize(nil, for: model) == 8)
        #expect(SpeculativeDecodingConfig.mtpBlockSize(4, for: model) == 4)
        #expect(SpeculativeDecodingConfig.mtpMinimumDraftProbability(nil, for: model) == 0)
    }

    @Test("A draft trained on blocks smaller than 8 prefers its whole trained block")
    func smallDraftPrefersItsTrainedBlock() throws {
        let model = DFlash2DraftModel(try TinyDFlash2Draft.configuration(tinyDraftJSON))
        #expect(model.preferredBlockSize == 4)
    }

    @Test("A sliding-window draft without a window is refused")
    func slidingDraftNeedsWindow() throws {
        let json = tinyDraftJSON.replacingOccurrences(of: "\"sliding_window\": 8,", with: "")
        let configuration = try TinyDFlash2Draft.configuration(json)
        #expect(configuration.slidingWindow == nil)
        #expect(throws: ModelFactoryError.self) {
            try configuration.validateModelConfiguration()
        }
    }

    @Test("The window cache attends the newest window rows and trims a block exactly")
    func windowCacheKeepsTheWindow() throws {
        let cache = DFlash2WindowCache(window: 4, blockRows: 3)
        func rows(_ values: [Float]) -> MLXArray {
            MLXArray(values).reshaped(1, 1, values.count, 1)
        }
        func flat(_ array: MLXArray) -> [Float] { array.reshaped(-1).asArray(Float.self) }

        var (keys, _) = cache.update(keys: rows([0, 1, 2]), values: rows([0, 1, 2]))
        #expect(flat(keys) == [0, 1, 2])
        (keys, _) = cache.update(keys: rows([3, 4, 5, 6]), values: rows([3, 4, 5, 6]))
        #expect(flat(keys) == [3, 4, 5, 6])
        #expect(cache.offset == 7)

        // A block of 3 rows is attended with the newest context, then trimmed away.
        (keys, _) = cache.update(keys: rows([7, 8, 9]), values: rows([7, 8, 9]))
        #expect(flat(keys) == [6, 7, 8, 9])
        #expect(cache.trim(3) == 3)
        #expect(cache.offset == 7)
        let held = try #require(cache.currentKeyValues())
        #expect(flat(held.keys).suffix(4) == [3, 4, 5, 6])

        let copy = try #require(cache.copy() as? DFlash2WindowCache)
        _ = cache.update(keys: rows([10]), values: rows([10]))
        #expect(copy.offset == 7)
        #expect(flat(try #require(copy.currentKeyValues()).keys).suffix(4) == [3, 4, 5, 6])
    }

    @Test("The draft registers for qwen3 checkpoints that declare DFlash2DraftModel")
    func draftRegisters() async throws {
        await DFlash2DraftRegistration.register()
        let registry = MTPDrafterTypeRegistry.shared
        let model = try await registry.createModel(
            configuration: Data(tinyDraftJSON.utf8), modelType: "qwen3")
        #expect(model is DFlash2DraftModel)
        let target = try MuseGlimmerForwardTests.model()
        #expect(MTPDrafterRegistration.dflash2.drafts(for: target))
    }

    /// Meta's reference draft reads `embed_tokens` without `embed_norm`, and scores its
    /// candidates with the plain output head, without the output multiplier and the soft cap of
    /// the target's logits.
    @Test("The draft reads the plain embeddings and the plain output head of Muse Glimmer")
    func draftReadsPlainEmbeddingsAndHead() throws {
        let target = try MuseGlimmerForwardTests.model()
        let weights = Dictionary(uniqueKeysWithValues: target.parameters().flattened())
        let table = try #require(weights["language_model.model.embed_tokens.weight"])
        let ids: [Int32] = [3, 17, 42]
        let tokens = MLXArray(ids)[.newAxis]
        let rows = table[MLXArray(ids)][.newAxis]
        #expect(allClose(target.embed(tokens), rows).item(Bool.self))

        // The target's logits are the draft logits, scaled and then capped.
        let text = target.config.textConfiguration
        #expect(text.outputMultiplier != 1)
        let hidden = MLXRandom.normal([1, 3, target.hiddenSize])
        let draftLogits = target.draftLogits(hidden)
        var scaled = draftLogits * text.outputMultiplier
        if text.finalLogitSoftcapping > 0 {
            scaled = tanh(scaled / text.finalLogitSoftcapping) * text.finalLogitSoftcapping
        }
        #expect(allClose(scaled, target.projectLogits(hidden), atol: 1e-4).item(Bool.self))
        #expect(!allClose(draftLogits, target.projectLogits(hidden)).item(Bool.self))
    }

    /// Greedy speculation through the draft gives the tokens of plain greedy decoding, across
    /// the sliding window of the target (8) and, for 270 tokens, across the first move of the
    /// tail buffer of the full-attention layers into their main buffer.
    @Test(
        "Greedy speculation gives the tokens of plain greedy decoding",
        arguments: [(3, 20), (12, 20), (40, 270)])
    func greedySpeculationMatchesPlainDecoding(promptLength: Int, maxTokens: Int) throws {
        MLXRandom.seed(29)
        let target = try MuseGlimmerForwardTests.model()
        let drafter = try TinyDFlash2Draft.model(tinyDraftJSON)
        eval(target)
        try drafter.validateCompatibility(with: target)

        let input = LMInput(
            tokens: MLXArray((0 ..< promptLength).map { Int32(($0 * 7 + 3) % 60) }))
        let parameters = GenerateParameters(maxTokens: maxTokens, temperature: 0)
        let baselineCache = try target.newCache(parameters: parameters)
        let speculativeCache = try target.newCache(parameters: parameters)
        #expect(speculativeCache[0] is TailBufferKVCache)
        var baseline = try TokenIterator(
            input: input, model: target, cache: baselineCache, parameters: parameters)
        var iterator = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: drafter,
            mainCache: speculativeCache, parameters: parameters, blockSize: 4)

        var expected: [Int] = []
        while let token = baseline.next() { expected.append(token) }
        var output: [Int] = []
        while let token = iterator.next() { output.append(token) }

        #expect(output.count == maxTokens)
        #expect(output == expected)
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.proposedCount > 0)
    }

    /// A turn that reuses the prompt cache of an earlier turn, and has no drafter state for it,
    /// starts the draft on the rows after the cached ones.
    @Test(
        "A warm turn without a drafter state drafts, and gives the tokens of plain decoding",
        arguments: [1, 9, 23], [4, 512])
    func aWarmTurnStartsTheDraftCold(suffixLength: Int, stepSize: Int) throws {
        MLXRandom.seed(29)
        let target = try MuseGlimmerForwardTests.model()
        let drafter = try TinyDFlash2Draft.model(tinyDraftJSON)
        eval(target)
        let tokens = (0 ..< (12 + suffixLength)).map { Int32(($0 * 7 + 3) % 60) }
        var parameters = GenerateParameters(maxTokens: 20, temperature: 0)
        parameters.prefill.stepSize = stepSize
        func warmCache() throws -> [KVCache] {
            let cache = try target.newCache(parameters: parameters)
            eval(target(MLXArray(Array(tokens[..<12]))[.newAxis], cache: cache))
            return cache
        }
        let suffix = LMInput(tokens: MLXArray(Array(tokens[12...])))

        let expected = Array(
            try TokenIterator(
                input: suffix, model: target, cache: warmCache(), parameters: parameters))
        var iterator = try MTPSpeculativeTokenIterator(
            input: suffix, mainModel: target, drafter: drafter, mainCache: warmCache(),
            parameters: parameters, blockSize: 4)
        var output: [Int] = []
        while let token = iterator.next() { output.append(token) }

        #expect(output == expected)
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.proposedCount > 0)
    }

    /// A prefill in chunks gives the draft the context of all the prompt rows together. The
    /// prefill feed of this fork holds back the row of the last position of each chunk, and the
    /// resume must give that row back. Without it, the draft has one context row less, and the
    /// rows after it have the wrong positions.
    @Test(
        "A chunked prefill gives the draft the context of all the prompt rows",
        arguments: [4, 7, 512])
    func chunkedPrefillKeepsEveryContextRow(stepSize: Int) throws {
        MLXRandom.seed(29)
        let target = try MuseGlimmerForwardTests.model()
        let drafter = try TinyDFlash2Draft.model(tinyDraftJSON)
        eval(target)
        try TinyDFlash2Draft.expectChunkedPrefillGivesEveryRow(
            to: drafter, target: target, prompt: (0 ..< 23).map { Int32(($0 * 7 + 3) % 60) },
            stepSize: stepSize)
    }

    /// A prefill to a prompt cache checkpoint feeds the draft too. The draft reads the outputs of
    /// several target layers side by side, thus the forward passes of that prefill must ask the
    /// target for these layers, and not only for its last layer.
    @Test(
        "A prefill to a prompt cache checkpoint gives the draft the taps of its target layers",
        arguments: [4, 512])
    func checkpointPrefillFeedsTheTargetLayers(stepSize: Int) throws {
        MLXRandom.seed(29)
        let target = try MuseGlimmerForwardTests.model()
        let drafter = try TinyDFlash2Draft.model(tinyDraftJSON)
        eval(target)
        let prompt = (0 ..< 23).map { ($0 * 7 + 3) % 60 }
        let boundary = 16
        var parameters = GenerateParameters(maxTokens: 1, temperature: 0)
        parameters.prefill.stepSize = stepSize

        // The reference: the taps of the rows before the checkpoint, from one forward pass.
        var request = LMOutput.State()
        request[mtpEmitFlagKey] = true
        request[mtpTargetLayerIdsKey] = drafter.targetLayerIds
        let head = MLXArray(prompt[..<boundary].map { Int32($0) })[.newAxis]
        let whole = target(
            LMInput.Text(tokens: head), cache: try target.newCache(parameters: parameters),
            state: request)
        let rows = try #require(whole.state?[mtpLastHiddenStatesKey])
        var expected = drafter.makeState(parameters: parameters)
        #expect(
            drafter.appendDrafterState(
                target: target, tokens: head[0..., ..<(boundary - 1)], targetHidden: rows,
                positionDeltas: nil, state: &expected, sampler: ArgMaxSampler()))

        let feed = try #require(
            MTPDrafterPrefillFeed.starting(
                drafter: drafter, target: target, parameters: parameters, cachePosition: 0,
                continuation: nil))
        let prefilled = try #require(
            try PromptCacheCheckpoint.prefillToCheckpoint(
                at: boundary, of: prompt, representing: prompt, from: 0,
                into: try target.newCache(parameters: parameters), state: nil, model: target,
                prefill: parameters.prefill, drafterFeed: feed))
        let continuation = try #require(prefilled.drafterContinuation)

        #expect(continuation.targetBoundaryHidden.shape == [1, 1, rows.dim(2)])
        #expect(
            allClose(
                continuation.targetBoundaryHidden, rows[0..., (boundary - 1)..., 0...], atol: 1e-3
            ).item(Bool.self))
        for (actualCache, expectedCache) in zip(continuation.state.cache, expected.cache) {
            #expect(actualCache.offset == expectedCache.offset)
            let actualKeys = try #require(actualCache.currentKeyValues()).keys
            let expectedKeys = try #require(expectedCache.currentKeyValues()).keys
            try #require(actualKeys.shape == expectedKeys.shape)
            #expect(allClose(actualKeys, expectedKeys, atol: 1e-3).item(Bool.self))
        }
    }
}
