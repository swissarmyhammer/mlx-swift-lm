// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The assembled `qwen4_exp` model against the mlx-lm reference, on the tiny checkpoint of
/// ``Qwen4ExpTinyFixture``.
///
/// The model computes in float32 over 4-bit and 8-bit weights. The `MLXTestPrecision` target
/// sets `MLX_ENABLE_TF32=0` when this bundle loads, as the reference ran with it.
@Suite(.serialized)
struct Qwen4ExpModelTests {
    /// The largest difference between a logit or a stream of the port and of the reference.
    /// Both dequantize the same weights in float32; the difference is the order of the sums.
    private static let referenceTolerance: Float = 1e-4

    /// The logits of `ids` fed into `caches` in one call.
    private static func logits(
        _ model: Qwen4ExpModel, _ ids: MLXArray, caches: [KVCache]
    ) -> MLXArray {
        model(LMInput.Text(tokens: ids), cache: caches, state: nil).logits
    }

    @Test("the one-shot logits match the reference")
    func oneShotLogitsMatchTheReference() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = try Qwen4ExpTinyFixture.golden("ids")

        let logits = Self.logits(model, ids, caches: try model.newCache(parameters: nil))

        let expected = try Qwen4ExpTinyFixture.golden("logits")
        #expect(qwen4ExpMaxDifference(logits, expected) <= Self.referenceTolerance)
    }

    @Test("the logits without a cache match the reference")
    func uncachedLogitsMatchTheReference() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = try Qwen4ExpTinyFixture.golden("ids")

        let logits = model(ids, cache: nil)

        let expected = try Qwen4ExpTinyFixture.golden("logits")
        #expect(qwen4ExpMaxDifference(logits, expected) <= Self.referenceTolerance)
    }

    @Test("a chunked prefill and greedy decode match the reference")
    func chunkedPrefillAndDecodeMatchTheReference() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = try Qwen4ExpTinyFixture.golden("ids")
        let caches = try model.newCache(parameters: nil)

        let chunked = concatenated(
            Qwen4ExpTinyFixture.referenceChunks.map {
                Self.logits(model, ids[0..., $0], caches: caches)
            }, axis: 1)
        let tokens = try Qwen4ExpTinyFixture.golden("decodeTokens")
        let decoded = concatenated(
            (0 ..< tokens.dim(1)).map {
                Self.logits(model, tokens[0..., $0 ..< ($0 + 1)], caches: caches)
            }, axis: 1)

        #expect(
            qwen4ExpMaxDifference(chunked, try Qwen4ExpTinyFixture.golden("chunkedLogits"))
                <= Self.referenceTolerance)
        #expect(
            qwen4ExpMaxDifference(decoded, try Qwen4ExpTinyFixture.golden("decodeLogits"))
                <= Self.referenceTolerance)
    }

    @Test("a chunked prefill plus decode equals a one-shot prefill of the same tokens")
    func chunkedPrefillPlusDecodeEqualsOneShot() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = try Qwen4ExpTinyFixture.golden("ids")
        let tokens = try Qwen4ExpTinyFixture.golden("decodeTokens")
        let caches = try model.newCache(parameters: nil)
        for chunk in Qwen4ExpTinyFixture.referenceChunks {
            _ = Self.logits(model, ids[0..., chunk], caches: caches)
        }

        let stepped = concatenated(
            (0 ..< tokens.dim(1)).map {
                Self.logits(model, tokens[0..., $0 ..< ($0 + 1)], caches: caches)
            }, axis: 1)
        let oneShot = Self.logits(
            model, concatenated([ids, tokens], axis: 1),
            caches: try model.newCache(parameters: nil))[0..., ids.dim(1)..., 0...]

        #expect(qwen4ExpMaxDifference(stepped, oneShot) <= Self.referenceTolerance)
    }

    @Test("the drafter state carries the pre-mixer hyper streams of the reference")
    func drafterStateCarriesThePreMixerHyperStreams() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = try Qwen4ExpTinyFixture.golden("ids")
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true

        let output = model(
            LMInput.Text(tokens: ids), cache: try model.newCache(parameters: nil), state: state)

        let streams = try #require(output.state?[mtpLastHiddenStatesKey])
        let expected = try Qwen4ExpTinyFixture.golden("hyperStreams")
        #expect(streams.shape == expected.shape)
        #expect(qwen4ExpMaxDifference(streams, expected) <= Self.referenceTolerance)
    }

    @Test("the MTP target states the width of the streams it emits")
    func mtpTargetStatesTheStreamWidth() throws {
        let target: any Qwen4ExpMTPTarget = Qwen4ExpModel(
            try Qwen4ExpTinyFixture.configuration())

        let expected = try Qwen4ExpTinyFixture.golden("hyperStreams")

        #expect(target.mtpHyperStreams.rowWidth == expected.dim(-1))
    }

    @Test("a call that does not ask for the drafter state emits none")
    func plainCallEmitsNoDrafterState() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = try Qwen4ExpTinyFixture.golden("ids")

        let output = model(
            LMInput.Text(tokens: ids), cache: try model.newCache(parameters: nil), state: nil)

        #expect(output.state?[mtpLastHiddenStatesKey] == nil)
    }

    @Test("a full-attention layer has a cache list of the attention and the indexer")
    func fullAttentionLayersHaveCacheLists() throws {
        let model = Qwen4ExpModel(try Qwen4ExpTinyFixture.configuration())

        let caches = try model.newCache(parameters: nil)

        #expect(caches.map { ($0 as? CacheList)?.children.count } == [nil, 2, nil, 2])
    }

    @Test("a linear layer without a PLE has an ArraysCache of the two gated delta slots")
    func plainLinearLayersHaveTwoSlots() throws {
        var configuration = try Qwen4ExpTinyFixture.configuration()
        configuration.textConfiguration.pleLayerIds = [1]
        let model = Qwen4ExpModel(configuration)

        let caches = try model.newCache(parameters: nil)

        #expect(
            caches.compactMap { ($0 as? ArraysCache)?.slotCount }
                == [Qwen4ExpPLECacheSlot.count, Qwen4ExpGatedDeltaNet.cacheSlotCount])
    }
}
