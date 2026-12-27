// Copyright © 2026 Apple Inc.
//
// Tests for ``SharedExpertMoEKernel`` through the MoE block of `qwen4_exp`. The kernels round
// only their output, so they do not give the bits of the operations they replace: these tests
// hold them to the float32 operations instead.

import Foundation
import MLX
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct SharedExpertMoEKernelTests {

    /// The hidden width, a quarter of that of Qwen4-35B-A3B.
    private static let width = 512

    /// The inner width of an expert, half of that of Qwen4-35B-A3B.
    private static let hidden = 256

    /// How a checkpoint holds the router and the shared gate.
    enum Gates: CaseIterable {
        case packed
        case dense
    }

    /// The experts of a block.
    private static let experts = 32

    /// A block of ``experts`` experts, four for each token, with 8-bit routers as in Qwen4-35B-A3B.
    private static func block(
        bits: Int = 4, dtype: DType = .bfloat16, gates: Gates = .packed, quantized: Bool = true,
        hidden: Int = hidden
    ) throws -> Qwen4ExpSparseMoeBlock {
        var text = try Qwen4ExpTinyFixture.configuration().textConfiguration
        text.hiddenSize = width
        text.moeIntermediateSize = hidden
        text.sharedExpertIntermediateSize = hidden
        text.expertCount = experts
        text.expertsPerToken = 4
        // The random state of this task, because parallel suites draw from the global one between
        // two blocks that must have the same weights.
        let block = withRandomState(MLXRandom.RandomState(seed: 7)) { Qwen4ExpSparseMoeBlock(text) }
        block.update(parameters: block.parameters().mapValues { $0.asType(dtype) })
        if quantized {
            quantize(model: block) { path, _ in
                guard path.hasSuffix("gate") else { return (64, bits, .affine) }
                return gates == .packed ? (64, 8, .affine) : nil
            }
        }
        block.train(false)
        eval(block)
        return block
    }

    private static func input(tokens: Int, dtype: DType = .bfloat16) -> MLXArray {
        MLXRandom.normal([1, tokens, width], key: MLXRandom.key(3)).asType(dtype)
    }

    /// The block by its definition, in float32 over the unpacked weights: every expert runs, and
    /// the weights of those a token does not choose are zero.
    private static func reference(_ block: Qwen4ExpSparseMoeBlock, _ x: MLXArray) throws
        -> MLXArray
    {
        func weight(_ layer: Linear) throws -> MLXArray {
            ((layer as? QuantizedLinear)?.float32Weight ?? layer.weight.asType(.float32)).T
        }
        func weight(_ layer: SwitchLinear) throws -> MLXArray {
            try #require(layer as? QuantizedSwitchLinear).float32Weight.swappedAxes(-1, -2)
        }
        let x = x.asType(.float32).reshaped(-1, width)
        let logits = matmul(x, try weight(block.gate))
        let least = sorted(logits, axis: -1)[0..., (-block.topK)].expandedDimensions(axis: -1)
        let weights = softmax(which(logits .>= least, logits, -Float.infinity), axis: -1)
        let experts = matmul(
            silu(matmul(x, try weight(block.switchMLP.gateProj)))
                * matmul(x, try weight(block.switchMLP.upProj)),
            try weight(block.switchMLP.downProj))
        let shared = matmul(
            silu(matmul(x, try weight(block.sharedExpert.gateProj)))
                * matmul(x, try weight(block.sharedExpert.upProj)),
            try weight(block.sharedExpert.downProj))
        return (experts * weights.T.expandedDimensions(axis: -1)).sum(axis: 0)
            + sigmoid(matmul(x, try weight(block.sharedExpertGate))) * shared
    }

    @Test(arguments: [4, 8], [DType.float32, .bfloat16, .float16])
    func theKernelsGiveTheOutputOfTheBlock(bits: Int, dtype: DType) throws {
        for gates in Gates.allCases {
            try expectTheOutput(of: try Self.block(bits: bits, dtype: dtype, gates: gates), dtype)
        }
    }

    /// Expects the kernels to give the output of `block` by its definition.
    private func expectTheOutput(of block: Qwen4ExpSparseMoeBlock, _ dtype: DType) throws {
        let input = Self.input(tokens: 3, dtype: dtype)

        let output = try #require(block.kernel(for: dtype)?(input))

        let expected = try Self.reference(block, input).reshaped(input.shape)
        #expect(output.dtype == dtype)
        #expect(output.shape == input.shape)
        // One unit in the last place of bfloat16 is 2^-7 of the number.
        let tolerance = abs(expected).max() * (dtype == .float32 ? 1e-4 : 1.0 / 128)
        #expect((abs(output.asType(.float32) - expected).max() .< tolerance).item(Bool.self))
        #expect(BitwiseComparison.mismatchCount(block(input), output) == 0)
    }

    /// A speculative verify must accept the token the decode step would write.
    @Test(arguments: Gates.allCases)
    func aTokenGetsTheSameBitsAloneAndAmongOthers(gates: Gates) throws {
        let block = try Self.block(gates: gates)
        try #require(block.kernel(for: .bfloat16) != nil)
        let input = Self.input(tokens: SharedExpertMoEKernel.maxRows)
        let together = block(input)

        for token in 0 ..< input.dim(1) {
            let row = token ..< token + 1
            #expect(
                BitwiseComparison.mismatchCount(block(input[0..., row]), together[0..., row]) == 0)
        }
    }

    /// Each process of a tensor-parallel group holds a slice of the inner width, which the kernels
    /// take from the packed rows.
    @Test func theSlicesOfAGroupRunInTheKernelsAndSumToTheBlock() throws {
        let whole = try Self.block(dtype: .float32, hidden: 2 * Self.hidden)
        let input = Self.input(tokens: 3, dtype: .float32)

        let sum = try TensorParallelShares.sum(over: 2) { rank in
            let share = try Self.block(dtype: .float32, hidden: 2 * Self.hidden)
            try Qwen4ExpShardFixture.keepShare(rank: rank, of: 2, in: share)
            return try #require(share.kernel(for: .float32)?(input))
        }

        let expected = whole(input)
        let tolerance = (abs(expected).max() * 1e-4).item(Float.self)
        let worstOfEachToken = abs(sum - expected).max(axis: -1).flattened().asArray(Float.self)
        #expect(
            worstOfEachToken.allSatisfy { $0 < tolerance },
            "largest difference of each token \(worstOfEachToken), tolerance \(tolerance)")
    }

    /// In training the block runs MLX operations, so a gradient passes through it: through the
    /// router of one token too, which a decode step selects in a kernel.
    @Test(arguments: [1, 2])
    func trainingHasAGradientThroughAQuantizedBlock(tokens: Int) throws {
        let block = try Self.block(dtype: .float32)
        block.train(true)

        let gradient = grad { (x: MLXArray) in block(x).square().sum() }(
            Self.input(tokens: tokens, dtype: .float32))

        #expect(abs(gradient).max().item(Float.self) > 0)
    }

    @Test func blocksTheKernelsCannotReadTakeTheOperations() throws {
        let block = try Self.block()
        let kernel = try #require(block.kernel(for: .bfloat16))
        #expect(kernel(Self.input(tokens: SharedExpertMoEKernel.maxRows + 1)) == nil)
        #expect(kernel(Self.input(tokens: 1, dtype: .float32)) == nil)
        #expect(block.kernel(for: .float32) == nil)
        #expect(try Self.block(quantized: false).kernel(for: .bfloat16) == nil)
        #expect(try Self.block(bits: 3).kernel(for: .bfloat16) == nil)
    }

    @Test func expertsWithAnotherActivationTakeTheOperations() throws {
        let block = try Self.block()
        let experts = SwitchGLU(
            inputDims: Self.width, hiddenDims: Self.hidden, numExperts: Self.experts,
            activation: { gelu($0) })
        quantize(model: experts, groupSize: 64, bits: 4)
        experts.update(parameters: block.switchMLP.parameters())
        block.update(modules: ModuleChildren(values: ["switch_mlp": .value(experts)]))

        #expect(block.kernel(for: .bfloat16) == nil)
    }

    /// The kernels index the packed weights without a check, so they refuse the weights of fewer
    /// experts or of narrower rows than the layer names.
    @Test func weightsThatDoNotFitTheLayerTakeTheOperations() throws {
        for cut in [{ $0[..<(Self.experts / 2)] }, { $0[.ellipsis, ..<8] }]
            as [(MLXArray) -> MLXArray]
        {
            let block = try Self.block()
            let up = block.switchMLP.upProj
            up.update(parameters: up.mapParameters(map: cut))
            #expect(block.kernel(for: .bfloat16) == nil)
        }
    }
}
