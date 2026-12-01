// Copyright © 2026 Apple Inc.
//
// The attention of a qwen4_exp full-attention layer over an 8-bit `QuantizedKVCache` past the
// indexer budget: the call takes the boolean sparse mask of the QSA indexer, and
// `PrefillAttentionKernel.attentionWithCacheUpdate` routes it over the quantized cache.
//
// `QuantizedKVAttentionKernel` reads the sparse mask, so a decode step and an MTP verify with it
// take the kernels. These tests hold that route to the kernel output, bit for bit, and to the
// tolerance of the kernel tests against the SDPA of MLX over the dequantized keys and values
// with the same mask.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct Qwen4ExpQuantizedSparseAttentionTests {

    /// The attention and indexer sizes of Qwen3.8-Flash-Next (`qwen4_exp`).
    private static let configuration = QSASparseMaskFixture.configuration

    /// The processes of the two-Mac split, each of which keeps half of the heads.
    private static let groupSize = 2

    /// The keys of each call, the query tokens among them: past the indexer budget by about
    /// half, so the mask drops about a third of the past.
    private static let keys = 3001

    /// The query tokens of a decode step and of the MTP verify.
    static let stepTokens = [1, 4]

    /// The head counts of a layer: the whole layer, and the share of one process.
    static let headShares = [1, groupSize]

    /// The seed of the indexer weights.
    private static let indexerSeed: UInt64 = 71

    /// The seed of the hidden states the indexer reads.
    private static let hiddenSeed: UInt64 = 72

    /// The random operands of this suite, from its own seeds.
    private static let random = AttentionKernelRandomOperands(
        queries: 20_261_201, keys: 20_261_202, values: 20_261_203)

    /// The boolean sparse mask the indexer gives the last `tokens` queries over ``keys`` keys,
    /// shape `[1, 1, tokens, keys]`.
    private static func sparseMask(tokens: Int) throws -> MLXArray {
        let indexer = withRandomState(MLXRandom.RandomState(seed: indexerSeed)) {
            Qwen4ExpIndexer(configuration)
        }
        let hidden = MLXRandom.normal(
            [1, keys, configuration.hiddenSize], key: MLXRandom.key(hiddenSeed))
        let mask = try #require(indexer(hidden, cache: nil))
        return mask[.ellipsis, (keys - tokens)..., 0...]
    }

    /// The shape of a call of `tokens` queries over a layer split into `processes` shares.
    private static func attentionCase(tokens: Int, processes: Int) -> AttentionKernelCase {
        AttentionKernelCase(
            batch: 1, queryHeads: configuration.attentionHeads / processes,
            kvHeads: configuration.kvHeads / processes, headDim: configuration.headDim,
            queries: tokens, keys: keys, capacity: keys)
    }

    /// The output of the attention route of a call of `attentionCase` in `dtype` with `mask`
    /// over an 8-bit cache that holds the keys ahead of the queries, and the operands that a
    /// twin cache gives for the same call.
    private static func route(
        _ attentionCase: AttentionKernelCase, dtype: DType,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> (output: MLXArray, operands: QuantizedAttentionOperands) {
        let plain = random.operands(attentionCase, dtype: dtype)
        let cache = QuantizedKVCache(
            groupSize: QuantizedKVAttentionKernel.groupSize, bits: QuantizedKVAttentionKernel.bits)
        let step = QuantizedAttentionOperands.filled(cache, plain: plain)
        let operands = QuantizedAttentionOperands(random, attentionCase, dtype: dtype)
        let output = PrefillAttentionKernel.attentionWithCacheUpdate(
            queries: operands.queries, keys: step.keys, values: step.values, cache: cache,
            scale: operands.scale, mask: mask)
        return (output, operands)
    }

    @Test(arguments: stepTokens)
    func theSparseMaskDropsPastKeys(tokens: Int) throws {
        let mask = try Self.sparseMask(tokens: tokens)

        let keptPerQuery = mask.asType(.int32).sum(axis: -1).max().item(Int32.self)
        #expect(Int(keptPerQuery) < Self.keys)
    }

    @Test(arguments: stepTokens, AttentionKernelTolerance.dtypes)
    func theRouteOverTheSparseMaskStaysInsideTheToleranceOfTheDequantizedSDPA(
        tokens: Int, dtype: DType
    ) throws {
        let mask = MLXFast.ScaledDotProductAttentionMaskMode.array(
            try Self.sparseMask(tokens: tokens))
        for processes in Self.headShares {
            let routed = Self.route(
                Self.attentionCase(tokens: tokens, processes: processes), dtype: dtype, mask: mask)
            let tolerance = try #require(AttentionKernelTolerance.of(dtype))

            let gap = AttentionKernelTolerance.worstGap(
                routed.output, routed.operands.dequantizedReference(mask: mask))
            #expect(gap <= tolerance, "\(dtype), \(processes) processes, worst gap \(gap)")
        }
    }

    /// The route gives a call with the sparse mask to the kernels, bit for bit, for the whole
    /// layer and for the share of one process.
    @Test(arguments: stepTokens)
    func theRouteGivesTheKernelOutputOverTheSparseMask(tokens: Int) throws {
        let mask = MLXFast.ScaledDotProductAttentionMaskMode.array(
            try Self.sparseMask(tokens: tokens))
        for processes in Self.headShares {
            let routed = Self.route(
                Self.attentionCase(tokens: tokens, processes: processes), dtype: .bfloat16,
                mask: mask)
            try #require(routed.operands.kernelRuns(mask: mask), "\(processes) processes")

            AttentionKernelTolerance.expectBitForBit(
                routed.output, routed.operands.kernelOutput(mask: mask))
        }
    }

    /// A positive control: the route keeps the sparse mask, so its output stands past each
    /// tolerance from the attention over every past key.
    @Test(arguments: stepTokens)
    func theRouteReadsTheSparseMask(tokens: Int) throws {
        let mask = MLXFast.ScaledDotProductAttentionMaskMode.array(
            try Self.sparseMask(tokens: tokens))
        let routed = Self.route(
            Self.attentionCase(tokens: tokens, processes: Self.groupSize), dtype: .float32,
            mask: mask)

        AttentionKernelTolerance.expectPastEachTolerance(
            routed.output, routed.operands.dequantizedReference(causal: tokens > 1))
    }
}
