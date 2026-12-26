// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The `qwen4_exp` MoE block against the reference formula of mlx-lm: float32 router logits,
/// the precise softmax of the top-k logits, and `(switch_mlp(x, idx) * w[..., None]).sum(-2)`
/// rounded to the input dtype, plus the gated shared expert.
///
/// The blocks are too narrow for ``SharedExpertMoEKernel``, so these tests cover the MLX
/// operations the block falls back to; ``SharedExpertMoEKernelTests`` covers the kernels.
@Suite(.serialized)
struct Qwen4ExpSparseMoeBlockTests {
    /// The experts of a block and the experts each token uses.
    struct RouterShape: Sendable, CustomTestStringConvertible {
        /// The experts of the block.
        let experts: Int
        /// The experts each token uses.
        let expertsPerToken: Int

        var testDescription: String { "\(expertsPerToken) of \(experts) experts" }
    }

    /// The router of the reference test: more experts than the ten each token uses, as in
    /// Qwen3.8-Flash-Next.
    private static let referenceShape = RouterShape(experts: 16, expertsPerToken: 10)

    /// The router of Qwen3.8-Flash-Next: ten of 512 experts.
    private static let flashNextShape = RouterShape(experts: 512, expertsPerToken: 10)

    /// The router of the tiny fixture: two of four experts.
    private static let tinyFixtureShape = RouterShape(experts: 4, expertsPerToken: 2)

    /// The routers of the fused-router tests.
    static let fusedRouterShapes = [flashNextShape, tinyFixtureShape]

    /// The tokens of a prefill: more than the rows a fused router or a matvec takes.
    static let prefillTokens = 19

    /// The seed of the weights and of the input.
    private static let seed: UInt64 = 2026_12_02

    /// A quantized block of the tiny configuration with the router of `shape`.
    private static func block(_ shape: RouterShape = referenceShape) throws
        -> Qwen4ExpSparseMoeBlock
    {
        var text = try Qwen4ExpTinyFixture.configuration().textConfiguration
        text.expertCount = shape.experts
        text.expertsPerToken = shape.expertsPerToken
        MLXRandom.seed(seed)
        let block = Qwen4ExpSparseMoeBlock(text)
        block.update(parameters: block.parameters().mapValues { $0.asType(.bfloat16) })
        quantize(model: block, groupSize: 32, bits: 4)
        block.train(false)
        eval(block)
        return block
    }

    /// A bfloat16 input of `tokens` tokens, `[1, tokens, hiddenSize]`.
    private static func input(tokens: Int) throws -> MLXArray {
        let hiddenSize = try Qwen4ExpTinyFixture.configuration().textConfiguration.hiddenSize
        return MLXRandom.normal([1, tokens, hiddenSize], key: MLXRandom.key(seed))
            .asType(.bfloat16)
    }

    /// The routed sum, in the dtype of `x`, plus the shared expert under its sigmoid gate: the
    /// output of the block from its routed experts.
    private static func combine(
        _ block: Qwen4ExpSparseMoeBlock, _ x: MLXArray, routed: MLXArray
    ) -> MLXArray {
        routed.asType(x.dtype) + sigmoid(block.sharedExpertGate(x)) * block.sharedExpert(x)
    }

    /// The output of the reference formula.
    private static func reference(_ block: Qwen4ExpSparseMoeBlock, _ x: MLXArray) -> MLXArray {
        let logits = block.gate(x.asType(.float32))
        let indices = argPartition(-logits, kth: block.topK - 1, axis: -1)[
            .ellipsis, ..<block.topK]
        let weights = softmax(takeAlong(logits, indices, axis: -1), axis: -1, precise: true)
        let routed = (block.switchMLP(x, indices) * weights[.ellipsis, .newAxis]).sum(axis: -2)
        return combine(block, x, routed: routed)
    }

    /// The output of the block for `x` with the experts of the chain router
    /// (`argPartition(logits, kth: E - k)[(E - k)...]`) in its order, reduced as the block
    /// reduces them.
    private static func chainRouted(_ block: Qwen4ExpSparseMoeBlock, _ x: MLXArray) -> MLXArray {
        let logits = block.gate(x.asType(.float32))
        let chain = chainRouterTopK(logits, k: block.topK, normalize: false)
        let weights = softmax(chain.scores, axis: -1, precise: true)
        let tokenCount = x.size / x.dim(-1)
        let routed = block.switchMLP.callAndWeightedReduce(
            x.reshaped(tokenCount, x.dim(-1)), chain.indices.reshaped(tokenCount, block.topK),
            weights: weights.reshaped(tokenCount, block.topK), fuseSortedReduction: true
        ).reshaped(x.shape)
        return combine(block, x, routed: routed)
    }

    @Test("the operations equal the reference formula", arguments: [1, prefillTokens])
    func operationsEqualTheReferenceFormula(tokens: Int) throws {
        let block = try Self.block()
        try #require(block.kernel(for: .bfloat16) == nil)
        let input = try Self.input(tokens: tokens)

        let output = block(input)
        let expected = Self.reference(block, input)

        #expect(output.dtype == expected.dtype)
        #expect(allClose(output, expected, rtol: 0, atol: 0).item(Bool.self))
    }

    @Test(
        "the decode row's fused router equals the chain router bitwise",
        arguments: fusedRouterShapes)
    func decodeRowFusedRouterEqualsTheChainRouter(shape: RouterShape) throws {
        let block = try Self.block(shape)
        let logits = block.gate(try Self.input(tokens: 1).asType(.float32))
        try #require(supportsFusedRouterTopK(logits, k: block.topK))

        let routed = block.route(logits)
        let chain = chainRouterTopK(logits, k: block.topK, normalize: false)

        #expect(arrayEqual(routed.indices, chain.indices).item(Bool.self))
    }

    @Test(
        "a decode row through the operations has the bits of the chain router",
        arguments: fusedRouterShapes)
    func decodeRowThroughTheOperationsHasTheBitsOfTheChainRouter(shape: RouterShape) throws {
        let block = try Self.block(shape)
        let input = try Self.input(tokens: 1)
        try #require(block.kernel(for: input.dtype) == nil, "the block runs the operations")

        let output = block(input)
        let expected = Self.chainRouted(block, input)

        #expect(arrayEqual(output, expected).item(Bool.self))
    }

    @Test(
        "a row routes alike among others and alone from equal logits", arguments: fusedRouterShapes)
    func equalLogitsRouteAlikeAmongOthersAndAlone(shape: RouterShape) throws {
        let block = try Self.block(shape)
        let logits = block.gate(try Self.input(tokens: Self.prefillTokens).asType(.float32))

        let prefill = block.route(logits)
        let decoded = (0 ..< Self.prefillTokens).map {
            block.route(logits[0..., $0 ..< $0 + 1, 0...])
        }

        #expect(
            arrayEqual(prefill.indices, concatenated(decoded.map(\.indices), axis: 1))
                .item(Bool.self))
        #expect(
            arrayEqual(prefill.weights, concatenated(decoded.map(\.weights), axis: 1))
                .item(Bool.self))
    }
}
