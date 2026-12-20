// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import MLXNN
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

    /// The Qwen4 chat template writes `<think></think>` after its generation prompt with
    /// thinking off, not the `<think>\n\n</think>\n\n` of the Qwen 3.5 template.
    @Test("a thinking off prompt ends with the closed think block of the Qwen4 template")
    func thinkingOffEndsWithTheQwen4ClosedBlock() throws {
        let model = Qwen4ExpModel(try Qwen4ExpTinyFixture.configuration())

        #expect(
            model.reasoningConfig?.promptStrategy.closedBlock(forThinkingEnabled: false)
                == "<think></think>")
    }

    @Test("the one-shot logits match the reference")
    func oneShotLogitsMatchTheReference() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = try Qwen4ExpTinyFixture.golden("ids")

        let logits = Self.logits(model, ids, caches: try model.newCache(parameters: nil))

        let expected = try Qwen4ExpTinyFixture.golden("logits")
        #expect(qwen4ExpMaxDifference(logits, expected) <= Self.referenceTolerance)
    }

    /// The logits of a greedy decode of `tokens`, one token per step through `caches`.
    ///
    /// - Parameters:
    ///   - model: the model.
    ///   - tokens: the tokens to decode, `[1, T]`.
    ///   - caches: the caches of the prompt before `tokens`, which the steps advance.
    /// - Returns: the logits of every step, `[1, T, vocabularySize]`.
    private static func decodeLogits(
        _ model: Qwen4ExpModel, _ tokens: MLXArray, caches: [KVCache]
    ) -> MLXArray {
        concatenated(
            (0 ..< tokens.dim(1)).map {
                logits(model, tokens[0..., $0 ..< ($0 + 1)], caches: caches)
            }, axis: 1)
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
        let decoded = Self.decodeLogits(model, tokens, caches: caches)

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

        let stepped = Self.decodeLogits(model, tokens, caches: caches)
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

/// `nextTokenLogits` of the `qwen4_exp` model: it projects only the last 64-row-aligned tile of
/// a prompt tail through the LM head, which keeps the bits of the last row of the full
/// projection, and every row when the call emits the drafter state.
extension Qwen4ExpModelTests {
    /// The tokens of the prompt the cache holds before each tail.
    private static let promptLength = 8

    /// The tail of one token.
    private static let singleTokenTailLength = 1

    /// The tail of the 33 rows that no trim drops.
    private static let untrimmedTailLength = 33

    /// The rows of one tile of the LM-head projection.
    private static let tileRows = 64

    /// The tail of many tiles, whose projection the trim shortens.
    private static let longTailLength = 600

    /// The tail lengths: one token, the rows that no trim drops, one tile past them, and a
    /// tail of many tiles.
    private static let tailLengths = [
        singleTokenTailLength, untrimmedTailLength, untrimmedTailLength + tileRows,
        longTailLength,
    ]

    /// The seed of the weights of the quantized bfloat16 build.
    private static let weightSeed: UInt64 = 20_261_204

    /// The seed of the prompt and of each tail.
    private static let tokenSeed: UInt64 = 20_261_205

    /// The bits of the quantized bfloat16 build.
    private static let quantizedBits = 4

    /// The group size of the quantized bfloat16 build.
    private static let quantizedGroupSize = 32

    /// The two builds whose last row the trim must keep bit for bit: the tiny checkpoint, which
    /// computes in float32, and the tiny configuration on seeded bfloat16 weights quantized to
    /// 4 bits.
    enum Build: String, CaseIterable, Sendable {
        case tinyCheckpoint
        case quantizedBFloat16
    }

    /// The model of `build`, in inference mode.
    private static func model(_ build: Build) async throws -> Qwen4ExpModel {
        switch build {
        case .tinyCheckpoint: try await Qwen4ExpTinyFixture.loadModel()
        case .quantizedBFloat16: try quantizedBFloat16Model()
        }
    }

    /// The tiny configuration on seeded bfloat16 weights, each projection whose input fills
    /// groups of ``quantizedGroupSize`` quantized to ``quantizedBits`` bits, prepared as the
    /// loader prepares a model.
    private static func quantizedBFloat16Model() throws -> Qwen4ExpModel {
        let configuration = try Qwen4ExpTinyFixture.configuration()
        let model = withRandomState(MLXRandom.RandomState(seed: weightSeed)) {
            Qwen4ExpModel(configuration)
        }
        model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
        quantize(model: model, groupSize: quantizedGroupSize, bits: quantizedBits) { _, module in
            let weight = module.parameters().flattened().first { $0.0 == "weight" }?.1
            return weight.map { $0.dim(-1) % quantizedGroupSize == 0 } ?? false
        }
        try model.prepare()
        model.train(false)
        eval(model)
        return model
    }

    /// The seeded tokens of a call, `[1, count]`, drawn with the key `tokenSeed + salt`.
    private static func tokens(_ count: Int, of model: Qwen4ExpModel, salt: Int) -> MLXArray {
        MLXRandom.randInt(
            low: 0, high: model.vocabularySize, [1, count],
            key: MLXRandom.key(tokenSeed + UInt64(salt)))
    }

    /// The output of `call` over a tail of `tailLength` tokens after the prompt, in a new cache.
    private static func tailOutput(
        _ model: Qwen4ExpModel, tailLength: Int, state: LMOutput.State?,
        call: (LMInput.Text, [KVCache], LMOutput.State?) -> LMOutput
    ) throws -> LMOutput {
        let cache = try model.newCache(parameters: nil)
        let prompt = LMInput.Text(tokens: tokens(promptLength, of: model, salt: 0))
        eval(model(prompt, cache: cache, state: nil).logits)
        let output = call(
            LMInput.Text(tokens: tokens(tailLength, of: model, salt: tailLength)), cache, state)
        eval(output.logits)
        return output
    }

    /// The last logits row, `[1, 1, vocabulary]`.
    private static func lastRow(_ logits: MLXArray) -> MLXArray {
        logits[0..., (-1)..., 0...]
    }

    @Test(
        "nextTokenLogits keeps the bits of the full projection's last row",
        arguments: Build.allCases, tailLengths)
    func nextTokenLogitsKeepsTheLastRowOfTheFullProjection(build: Build, tailLength: Int)
        async throws
    {
        let model = try await Self.model(build)

        let trimmed = try Self.tailOutput(model, tailLength: tailLength, state: nil) {
            model.nextTokenLogits($0, cache: $1, state: $2)
        }
        let full = try Self.tailOutput(model, tailLength: tailLength, state: nil) {
            model($0, cache: $1, state: $2)
        }

        #expect(
            BitwiseComparison.mismatchCount(Self.lastRow(trimmed.logits), Self.lastRow(full.logits))
                == 0)
    }

    @Test("nextTokenLogits trims the rows it projects")
    func nextTokenLogitsTrimsTheRowsItProjects() throws {
        let model = try Self.quantizedBFloat16Model()
        let merged = MLXArray.zeros(
            [1, Self.longTailLength, model.configuration.textConfiguration.hiddenSize],
            dtype: .bfloat16)

        #expect(model.lastTokenProjectionInput(merged).dim(1) < Self.longTailLength)
    }

    @Test("with drafter state every row projects")
    func withDrafterStateEveryRowProjects() throws {
        let model = try Self.quantizedBFloat16Model()
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true

        let output = try Self.tailOutput(model, tailLength: Self.longTailLength, state: state) {
            model.nextTokenLogits($0, cache: $1, state: $2)
        }

        let streams = try #require(output.state?[mtpLastHiddenStatesKey])
        #expect(output.logits.dim(1) == Self.longTailLength)
        #expect(streams.dim(1) == Self.longTailLength)
    }
}
