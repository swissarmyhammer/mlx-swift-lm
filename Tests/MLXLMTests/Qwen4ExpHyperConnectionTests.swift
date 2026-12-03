// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The tolerance of a float32 comparison with the reference.
private let float32Tolerance: Float = 1e-5

/// The `qwen4_exp` GatedResidual, with and without the combine, and `_inject` equal the mlx-lm
/// reference.
@Suite struct Qwen4ExpHyperConnectionTests {
    /// Makes a GatedResidual of the tiny config of the goldens and loads its golden parameters.
    private func makeResidual(
        combinesBlock: Bool, parameters: [String: Qwen4ExpGoldenTensor]
    ) throws -> Qwen4ExpGatedResidual {
        let residual = Qwen4ExpGatedResidual(
            hiddenSize: 4, streamCount: 2, lowRank: 3, epsilon: 1e-6, combinesBlock: combinesBlock)
        try residual.loadGolden(parameters)
        return residual
    }

    @Test func combineMixedOutputMatchesTheReference() throws {
        let residual = try makeResidual(
            combinesBlock: true, parameters: Qwen4ExpGoldens.combineParameters)
        let (mixed, _) = residual.mixedWithInject(Qwen4ExpGoldens.residualHyper.array)
        #expect(
            qwen4ExpMaxDifference(mixed, Qwen4ExpGoldens.combineMixed.array) < float32Tolerance)
    }

    @Test func combineInjectScalesMatchTheReference() throws {
        let residual = try makeResidual(
            combinesBlock: true, parameters: Qwen4ExpGoldens.combineParameters)
        let (_, inject) = residual.mixedWithInject(Qwen4ExpGoldens.residualHyper.array)
        #expect(
            qwen4ExpMaxDifference(inject, Qwen4ExpGoldens.combineInject.array)
                < float32Tolerance)
    }

    @Test func mixerWithoutCombineMatchesTheReference() throws {
        let mixer = try makeResidual(
            combinesBlock: false, parameters: Qwen4ExpGoldens.mixerParameters)
        let mixed = mixer.mixed(Qwen4ExpGoldens.residualHyper.array)
        #expect(
            qwen4ExpMaxDifference(mixed, Qwen4ExpGoldens.mixerMixed.array) < float32Tolerance)
    }

    @Test func injectMatchesTheReference() {
        let output = Qwen4ExpGatedResidual.inject(
            Qwen4ExpGoldens.injectBlock.array, into: Qwen4ExpGoldens.residualHyper.array,
            scales: Qwen4ExpGoldens.combineInject.array)
        #expect(
            qwen4ExpMaxDifference(output, Qwen4ExpGoldens.injectOutput.array) < float32Tolerance)
    }
}

/// A `qwen4_exp` decoder layer and the general path run the inject of a block output and the
/// `hc_norm` that reads the streams in one ``HyperConnectionInjectNormKernel`` dispatch, with
/// the bits of the op path.
@Suite(.serialized)
struct Qwen4ExpHyperConnectionInjectNormTests {
    /// The tokens of the input of a layer.
    private static let tokens = 3

    /// The seed of the random streams.
    private static let streamsSeed: UInt64 = 71

    /// The name `exportToDot(_:)` writes for a node of the MLX RMS norm.
    private static let rmsNormPrimitive = "RMSNorm"

    /// The layers of the tiny checkpoint: linear and full-attention, with and without a PLE.
    private static let layerIndices = Array(0 ..< 4)

    /// Random streams of `model`, `[1, tokens, streamCount * hiddenSize]`, in the dtype of its
    /// embedding.
    private static func streams(_ model: Qwen4ExpModel) -> MLXArray {
        let embedded = model.model.embedTokens(MLXArray.zeros([1, 1], dtype: .int32))
        return MLXRandom.normal(
            [1, tokens, model.model.streamCount * embedded.dim(-1)],
            key: MLXRandom.key(streamsSeed)
        ).asType(embedded.dtype)
    }

    /// The token ids of the PLE.
    private static var ids: MLXArray {
        MLXArray(Array(Int32(1) ... Int32(tokens)), [1, tokens])
    }

    /// The layer over `hyper` through the unfused ops: each inject, then the `hc_norm` of the
    /// next hyper connection.
    private static func opPath(_ layer: Qwen4ExpDecoderLayer, _ hyper: MLXArray, ids: MLXArray)
        throws -> MLXArray
    {
        var streams = hyper
        if let ple = layer.ple {
            streams = streams + ple(streams, ids: ids, cache: nil, mask: nil)
        }
        let attention = layer.attnHyperConnection.mixedWithInject(streams)
        let mixed: MLXArray
        if let linearAttn = layer.linearAttn {
            mixed = linearAttn(attention.mixed, mask: nil, cache: nil)
        } else {
            let selfAttn = try #require(layer.selfAttn)
            mixed = selfAttn(attention.mixed, mask: .causal, cache: nil)
        }
        streams = Qwen4ExpGatedResidual.inject(mixed, into: streams, scales: attention.inject)
        let mlp = layer.mlpHyperConnection.mixedWithInject(streams)
        return Qwen4ExpGatedResidual.inject(layer.mlp(mlp.mixed), into: streams, scales: mlp.inject)
    }

    /// The streams of the general path of `model` over `ids`, through the unfused ops.
    private static func opPath(_ model: Qwen4ExpModel, ids: MLXArray) throws -> MLXArray {
        var hyper = tiled(
            model.model.embedTokens(ids), repetitions: [1, 1, model.model.streamCount])
        for layer in model.model.layers {
            hyper = try opPath(layer, hyper, ids: ids)
        }
        return hyper
    }

    @Test(arguments: layerIndices)
    func aDecoderLayerGivesTheBitsOfTheOpPath(layerIndex: Int) async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let layer = model.model.layers[layerIndex]
        let hyper = Self.streams(model)

        let fused = layer(hyper, mask: .causal, convMask: nil, cache: nil, ids: Self.ids)

        #expect(
            BitwiseComparison.mismatchCount(fused, try Self.opPath(layer, hyper, ids: Self.ids))
                == 0)
    }

    @Test(arguments: layerIndices)
    func aDecoderLayerNormsItsAttentionInjectInTheKernel(layerIndex: Int) async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let layer = model.model.layers[layerIndex]
        let hyper = Self.streams(model)
        eval(hyper)

        let fused = layer(hyper, mask: .causal, convMask: nil, cache: nil, ids: Self.ids)
        let reference = try Self.opPath(layer, hyper, ids: Self.ids)

        #expect(
            DeepSeekV4TestArrays.nodeCount([fused], primitive: Self.rmsNormPrimitive)
                == DeepSeekV4TestArrays.nodeCount([reference], primitive: Self.rmsNormPrimitive)
                - 1)
    }

    @Test func theGeneralPathGivesTheBitsOfTheOpPath() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = try Qwen4ExpTinyFixture.golden("ids")

        let fused = model.model.hyperStreams(ids, cache: nil)

        #expect(BitwiseComparison.mismatchCount(fused, try Self.opPath(model, ids: ids)) == 0)
    }

    @Test func theGeneralPathHandsTheStreamsToTheNextLayerInTheKernel() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let ids = try Qwen4ExpTinyFixture.golden("ids")
        let layers = model.model.layers
        // The MLP hc_norm of each layer, and the attention hc_norm of each later layer that
        // opens without a PLE.
        let fusedNorms = layers.count + layers.dropFirst().filter { $0.ple == nil }.count

        let fused = model.model.hyperStreams(ids, cache: nil)
        let reference = try Self.opPath(model, ids: ids)

        #expect(
            DeepSeekV4TestArrays.nodeCount([fused], primitive: Self.rmsNormPrimitive)
                == DeepSeekV4TestArrays.nodeCount([reference], primitive: Self.rmsNormPrimitive)
                - fusedNorms)
    }
}
