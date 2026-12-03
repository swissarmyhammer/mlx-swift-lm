// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The fused input projections of the tiny `qwen4_exp` model: the four input projections of
/// each gated delta net, the query, key, value and indexer projections of each QSA attention,
/// and the gate and up projections of each shared expert, which the load prepares as one
/// quantized matmul each.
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
        setSharedExpertFusion(model, enabled: enabled)
    }

    /// Turns the fusion of every shared expert of `model` on or off.
    private static func setSharedExpertFusion(_ model: Qwen4ExpModel, enabled: Bool) {
        for layer in model.model.layers {
            layer.mlp.sharedExpert.fusedProjectionEnabled = enabled
        }
    }

    /// The greedy token of the last row of `logits`, `[1, 1]`.
    private static func greedyToken(_ logits: MLXArray) -> MLXArray {
        argMax(logits[0..., -1, 0...], axis: -1).reshaped(1, 1)
    }

    /// Replaces the projection `key` of `module` with a plain projection of the shape of
    /// `projection`.
    private static func replaceProjection(in module: Module, key: String, of projection: Linear)
        throws
    {
        let replacement = Linear(projection.shape.1, projection.shape.0, bias: false)
        try module.update(modules: ModuleChildren.unflattened([key: replacement]), verify: [])
    }

    /// Runs one compiled decode step after the golden prompt, so the compiled decode segments
    /// hold traces.
    private static func runCompiledDecodeStep(_ model: Qwen4ExpModel) throws {
        let cache = try model.newCache(parameters: nil)
        let streams = model.model.hyperStreams(
            try Qwen4ExpTinyFixture.golden("ids"), cache: cache)
        let token = greedyToken(model.logits(ofStreams: streams))
        eval(model.model.hyperStreams(token, cache: cache, compiledDecode: true))
    }

    /// Replaces the gate projection of the shared expert of the first layer of `model` with a
    /// plain projection of its shape, and returns that shared expert.
    private static func replaceSharedExpertGateProjection(_ model: Qwen4ExpModel) throws
        -> Qwen3NextMLP
    {
        let sharedExpert = try #require(model.model.layers.first).mlp.sharedExpert
        try replaceProjection(in: sharedExpert, key: "gate_proj", of: sharedExpert.gateProj)
        return sharedExpert
    }

    /// The logits of the golden prompt, then of `decodeSteps` greedy tokens, one at a time.
    private static func logits(_ model: Qwen4ExpModel) throws -> (
        prefill: MLXArray, decode: MLXArray
    ) {
        let cache = try model.newCache(parameters: nil)
        let prefill = model(try Qwen4ExpTinyFixture.golden("ids"), cache: cache)
        var token = greedyToken(prefill)
        var decoded: [MLXArray] = []
        for _ in 0 ..< decodeSteps {
            let step = model(token, cache: cache)
            decoded.append(step)
            token = greedyToken(step)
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

    @Test("the load fuses the gate and up projections of every shared expert")
    func theLoadFusesEverySharedExpert() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()

        #expect(model.model.layers.allSatisfy { $0.mlp.sharedExpert.hasFusedProjection })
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

        try Self.replaceProjection(
            in: attention, key: "indexer.index_qk_proj", of: attention.indexer.indexQKProj)

        #expect(!attention.hasFusedProjection)
    }

    @Test("a decode step with the fused shared expert has the bits of its separate projections")
    func fusedSharedExpertDecodeHasTheBitsOfTheSeparateProjections() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()

        let fused = try Self.logits(model)
        Self.setSharedExpertFusion(model, enabled: false)
        let separate = try Self.logits(model)

        #expect(arrayEqual(fused.decode, separate.decode).item(Bool.self))
    }

    @Test("replacing the gate projection of a shared expert turns its fusion off")
    func replacingTheSharedExpertGateProjectionTurnsTheFusionOff() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        try #require(model.model.layers.first?.mlp.sharedExpert.hasFusedProjection == true)

        let sharedExpert = try Self.replaceSharedExpertGateProjection(model)

        #expect(!sharedExpert.hasFusedProjection)
    }

    @Test("replacing the gate projection of a shared expert drops the compiled decode segments")
    func replacingTheSharedExpertGateProjectionDropsTheCompiledDecode() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        try Self.runCompiledDecodeStep(model)
        try #require(model.model.compiledDecodeSegmentCount > 0)

        _ = try Self.replaceSharedExpertGateProjection(model)

        #expect(model.model.compiledDecodeSegmentCount == 0)
    }
}
