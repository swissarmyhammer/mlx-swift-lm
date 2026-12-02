// Copyright © 2026 Apple Inc.
//
// The route of the attention of a speculative verify: ``VerifyAttentionKernel``,
// or the split SDPA of MLX where MLX runs it faster. MLX runs its split kernel
// for a verify of up to 8 tokens whose token rows of one KV head (tokens times
// query heads per KV head) pass the rows of its vector kernel: 32 on an M3 or
// later, 8 before. For Qwen3.8 (6 query heads per KV head) on an M3 or later,
// that is a verify of 6, 7 or 8 tokens.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

struct VerifyAttentionRouteTests {

    /// An M5 GPU on a system that runs its neural accelerators.
    private static let m5 = GPUArchitecture(
        generation: 17, variant: "s", systemRunsNeuralAccelerators: true)

    /// An M4 GPU, which has no neural accelerators.
    private static let m4 = GPUArchitecture(
        generation: 16, variant: "s", systemRunsNeuralAccelerators: true)

    /// An M2 GPU, whose vector kernel of MLX holds 8 token rows.
    private static let m2 = GPUArchitecture(
        generation: 14, variant: "s", systemRunsNeuralAccelerators: false)

    /// The query heads of Qwen3.8.
    private static let qwen38QueryHeads = 24

    /// The KV heads of Qwen3.8.
    private static let qwen38KVHeads = 4

    /// The query heads of one KV head of Qwen3.8.
    private static let qwen38HeadGroup = 6

    /// The shortest verify of Qwen3.8 whose token rows pass the 32 rows of
    /// the vector kernel of MLX: 6 tokens of 6 query heads.
    private static let shortestSplitVerify = 6

    /// The longest verify of Qwen3.8 that the vector kernel of MLX holds: 5
    /// tokens of 6 query heads, 30 rows.
    private static let longestVectorVerify = 5

    /// A group of 24 query heads over one KV head: 8 tokens make 192 token
    /// rows, more than the 128 the split kernel of MLX holds.
    private static let wideHeadGroup = 24

    /// Tells if the split SDPA of MLX runs a Qwen3.8 verify faster, with the
    /// shape changes of the arguments.
    private static func splitIsFaster(
        tokens: Int, queryHeads: Int = qwen38QueryHeads, kvHeads: Int = qwen38KVHeads,
        keys: Int = VerifyAttentionKernel.splitSDPAFewestKeys, dtype: DType = .bfloat16,
        gpu: GPUArchitecture? = m5
    ) -> Bool {
        VerifyAttentionKernel.splitSDPAIsFaster(
            tokens: tokens, queryHeads: queryHeads, kvHeads: kvHeads, keys: keys, dtype: dtype,
            gpu: gpu)
    }

    /// On the M5, a Qwen3.8 verify of 6 tokens over the measured keys takes
    /// the split SDPA of MLX.
    @Test func aVerifyOfSixTokensTakesTheSplitSDPAOnTheM5() {
        #expect(Self.splitIsFaster(tokens: Self.shortestSplitVerify))
    }

    /// On the M5, the longest verify takes the split SDPA of MLX too.
    @Test func theLongestVerifyTakesTheSplitSDPAOnTheM5() {
        #expect(Self.splitIsFaster(tokens: VerifyAttentionKernel.mostQueries))
    }

    /// On the M5, a Qwen3.8 verify of 5 tokens, which the vector kernel of
    /// MLX holds, keeps the verify kernel.
    @Test func aVerifyOfFiveTokensKeepsTheKernelOnTheM5() {
        #expect(!Self.splitIsFaster(tokens: Self.longestVectorVerify))
    }

    /// A `qwen4_exp` verify, 12 query heads over each KV head, keeps the
    /// kernel past the measured keys: the split SDPA measured faster only for
    /// the 6 of Qwen3.8.
    @Test func aQwen4ExpVerifyKeepsTheKernelOnTheM5() {
        for (queryHeads, kvHeads) in [(24, 2), (12, 1)] {
            for tokens in 3 ... VerifyAttentionKernel.mostQueries {
                #expect(
                    !Self.splitIsFaster(
                        tokens: tokens, queryHeads: queryHeads, kvHeads: kvHeads, keys: 65_536),
                    "\(queryHeads)/\(kvHeads), \(tokens) tokens")
            }
        }
    }

    /// A verify over fewer keys than the measured threshold keeps the kernel.
    @Test func aVerifyBelowTheKeyThresholdKeepsTheKernel() {
        #expect(
            !Self.splitIsFaster(
                tokens: Self.shortestSplitVerify,
                keys: VerifyAttentionKernel.splitSDPAFewestKeys - 1))
    }

    /// Before the M3, the vector kernel of MLX holds 8 token rows, thus MLX
    /// runs even the fewest tokens of a Qwen3.8 verify through its split
    /// kernel.
    @Test func beforeTheM3TheFewestTokensTakeTheSplitSDPA() {
        #expect(Self.splitIsFaster(tokens: VerifyAttentionKernel.fewestQueries, gpu: Self.m2))
    }

    /// One KV head on a GPU without neural accelerators keeps the kernel:
    /// MLX runs its split kernel over one KV head only on the neural
    /// accelerators.
    @Test func oneKVHeadWithoutNeuralAcceleratorsKeepsTheKernel() {
        #expect(
            !Self.splitIsFaster(
                tokens: Self.shortestSplitVerify, queryHeads: Self.qwen38HeadGroup, kvHeads: 1,
                gpu: Self.m4))
    }

    /// One KV head on the M5 takes the split SDPA of MLX.
    @Test func oneKVHeadOnTheM5TakesTheSplitSDPA() {
        #expect(
            Self.splitIsFaster(
                tokens: Self.shortestSplitVerify, queryHeads: Self.qwen38HeadGroup, kvHeads: 1))
    }

    /// Float32 over one KV head keeps the kernel: the split kernel of MLX
    /// reads float32 over one KV head on the neural accelerators only in
    /// TF32, a setting of the process that the route does not read.
    @Test func float32OverOneKVHeadKeepsTheKernel() {
        #expect(
            !Self.splitIsFaster(
                tokens: Self.shortestSplitVerify, queryHeads: Self.qwen38HeadGroup, kvHeads: 1,
                dtype: .float32))
    }

    /// More token rows than the split kernel of MLX holds keep the kernel.
    @Test func tooManyTokenRowsKeepTheKernel() {
        #expect(
            !Self.splitIsFaster(
                tokens: VerifyAttentionKernel.mostQueries, queryHeads: Self.wideHeadGroup,
                kvHeads: 1))
    }

    /// A device that is not an Apple GPU keeps the kernel.
    @Test func noAppleGPUKeepsTheKernel() {
        #expect(!Self.splitIsFaster(tokens: Self.shortestSplitVerify, gpu: nil))
    }
}

/// A verify through the attention route of a model on this GPU gives the
/// output of the path the threshold picks: the SDPA of MLX bit for bit where
/// its split kernel runs faster, else the kernel bit for bit.
@Suite(.serialized)
struct VerifyAttentionRouteWiringTests {

    /// The random operands of this suite, from its own seeds.
    private static let random = AttentionKernelRandomOperands(
        queries: 20_261_203, keys: 20_261_204, values: 20_261_205)

    /// The token counts of a verify that the kernel reads.
    static let verifyTokens = Array(
        VerifyAttentionKernel.fewestQueries ... VerifyAttentionKernel.mostQueries)

    /// The mask kinds the kernel reads.
    static let kernelMasks: [AttentionMaskKind] = [.causal, .unmasked]

    /// The cached keys of the verify: the measured threshold of the split
    /// SDPA, and some more.
    private static let keys = VerifyAttentionKernel.splitSDPAFewestKeys + 77

    @Test(arguments: verifyTokens, kernelMasks)
    func aVerifyGivesTheOutputOfThePickedPath(tokens: Int, mask: AttentionMaskKind) {
        let operands = Self.random.qwen38(queries: tokens, keys: Self.keys)
        let splitIsFaster = VerifyAttentionKernel.splitSDPAIsFaster(
            tokens: tokens, queryHeads: AttentionKernelCase.qwen38QueryHeads,
            kvHeads: AttentionKernelCase.qwen38KVHeads, keys: Self.keys, dtype: .bfloat16,
            gpu: GPUArchitecture.current)

        operands.expectTheRoute(
            PrefillAttentionKernel.scaledDotProductAttention, with: mask,
            picksFrom: splitIsFaster ? [:] : VerifyAttentionKernelTests.kernels)
    }
}
