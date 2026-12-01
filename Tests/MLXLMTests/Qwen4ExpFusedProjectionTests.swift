// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The fused input projections of the tiny `qwen4_exp` model: the four input projections of
/// each gated delta net, and the query, key, value and indexer projections of each QSA
/// attention, which the load prepares as one quantized matmul each.
@Suite(.serialized)
struct Qwen4ExpFusedProjectionTests {
    /// The largest difference of a prefill logit with and without the fusion: the fused
    /// prefill matmul of the gated delta net sums in another order.
    private static let prefillTolerance: Float = 1e-4

    /// The decode tokens after the prompt.
    private static let decodeSteps = 4

    /// Turns every fusion of `model` on or off.
    private static func setFusion(_ model: Qwen4ExpModel, enabled: Bool) {
        for layer in model.model.layers {
            layer.linearAttn?.fusedInputProjectionEnabled = enabled
            layer.selfAttn?.fusedProjectionEnabled = enabled
        }
    }

    /// The logits of the golden prompt, then of `decodeSteps` greedy tokens, one at a time.
    private static func logits(_ model: Qwen4ExpModel) throws -> (
        prefill: MLXArray, decode: MLXArray
    ) {
        let cache = try model.newCache(parameters: nil)
        let prefill = model(try Qwen4ExpTinyFixture.golden("ids"), cache: cache)
        var token = argMax(prefill[0..., -1, 0...], axis: -1).reshaped(1, 1)
        var decoded: [MLXArray] = []
        for _ in 0 ..< decodeSteps {
            let step = model(token, cache: cache)
            decoded.append(step)
            token = argMax(step[0..., -1, 0...], axis: -1).reshaped(1, 1)
        }
        let decode = concatenated(decoded, axis: 1)
        eval(prefill, decode)
        return (prefill, decode)
    }

    @Test("the load fuses the projections of every layer")
    func theLoadFusesEveryLayer() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()

        for layer in model.model.layers {
            if let linearAttn = layer.linearAttn {
                #expect(linearAttn.hasFusedInputProjection)
            }
            if let selfAttn = layer.selfAttn {
                #expect(selfAttn.hasFusedProjection)
            }
        }
    }

    @Test("a decode step with the fusion has the bits of the separate projections")
    func fusedDecodeHasTheBitsOfTheSeparateProjections() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()

        let fused = try Self.logits(model)
        Self.setFusion(model, enabled: false)
        let separate = try Self.logits(model)

        #expect(qwen4ExpMaxDifference(fused.prefill, separate.prefill) <= Self.prefillTolerance)
        #expect(arrayEqual(fused.decode, separate.decode).item(Bool.self))
    }

    @Test("replacing the indexer projection turns the attention fusion off")
    func replacingTheIndexerProjectionTurnsTheFusionOff() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let attention = try #require(model.model.layers.compactMap(\.selfAttn).first)
        let projection = attention.indexer.indexQKProj
        let replacement = Linear(
            projection.shape.1, projection.shape.0, bias: false)

        try attention.update(
            modules: ModuleChildren.unflattened(["indexer.index_qk_proj": replacement]),
            verify: [])

        #expect(!attention.hasFusedProjection)
    }
}
