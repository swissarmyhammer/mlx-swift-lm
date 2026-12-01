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
@Suite(.serialized)
struct Qwen4ExpSparseMoeBlockTests {
    /// The experts of the test block: more than the ten each token uses.
    private static let experts = 16

    /// The experts each token uses, as in Qwen3.8-Flash-Next.
    private static let expertsPerToken = 10

    /// The seed of the weights and of the input.
    private static let seed: UInt64 = 2026_12_02

    /// A quantized block of the tiny configuration with ten of sixteen experts per token.
    private static func block() throws -> Qwen4ExpSparseMoeBlock {
        var text = try Qwen4ExpTinyFixture.configuration().textConfiguration
        text.expertCount = experts
        text.expertsPerToken = expertsPerToken
        MLXRandom.seed(seed)
        let block = Qwen4ExpSparseMoeBlock(text)
        block.update(parameters: block.parameters().mapValues { $0.asType(.bfloat16) })
        quantize(model: block, groupSize: 32, bits: 4)
        eval(block)
        return block
    }

    /// The output of the reference formula.
    private static func reference(_ block: Qwen4ExpSparseMoeBlock, _ x: MLXArray) -> MLXArray {
        let logits = block.gate(x.asType(.float32))
        let indices = argPartition(-logits, kth: block.topK - 1, axis: -1)[
            .ellipsis, ..<block.topK]
        let weights = softmax(takeAlong(logits, indices, axis: -1), axis: -1, precise: true)
        let routed = (block.switchMLP(x, indices) * weights[.ellipsis, .newAxis]).sum(axis: -2)
        return routed.asType(x.dtype)
            + sigmoid(block.sharedExpertGate(x)) * block.sharedExpert(x)
    }

    @Test("a prefill equals the reference formula", arguments: [1, 19])
    func blockEqualsTheReferenceFormula(tokens: Int) throws {
        let block = try Self.block()
        let hiddenSize = try Qwen4ExpTinyFixture.configuration().textConfiguration.hiddenSize
        let input = MLXRandom.normal([1, tokens, hiddenSize], key: MLXRandom.key(Self.seed))
            .asType(.bfloat16)

        let output = block(input)
        let expected = Self.reference(block, input)

        #expect(output.dtype == expected.dtype)
        #expect(allClose(output, expected, rtol: 0, atol: 0).item(Bool.self))
    }
}
