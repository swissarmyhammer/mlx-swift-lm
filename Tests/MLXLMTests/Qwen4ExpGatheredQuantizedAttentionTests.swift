// Copyright © 2026 Apple Inc.
//
// The gathered attention of a qwen4_exp full-attention layer over an 8-bit `QuantizedKVCache`
// past the indexer budget, at the head shapes of Qwen3.8-Flash-Next.
//
// A decode step or an MTP verify past the budget of 2048 tokens takes
// `Qwen4ExpGatheredAttention`: each query becomes a row of its own over the keys of the blocks
// that the indexer picks for it, with no mask for a decode step and a mask of the kept slots for
// a verify. These tests check that `QuantizedKVAttentionKernel` runs each of those rows, never
// the quantized path of MLX, and that the output stays inside the kernel tolerance of the SDPA of
// MLX over the dequantized keys and values with the sparse mask of the indexer.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct Qwen4ExpGatheredQuantizedAttentionTests {

    /// The attention and indexer sizes of Qwen3.8-Flash-Next (`qwen4_exp`).
    private static let configuration = QSASparseMaskFixture.configuration

    /// The keys of each call, the query tokens among them: past the indexer budget by about
    /// half, so the indexer drops about a third of the past.
    private static let keys = 3001

    /// The query tokens of a decode step and of the MTP verify.
    static let stepTokens = [1, 4]

    /// The processes that share the heads: the whole layer, and one rank of the 2-Mac split.
    static let processCounts = [1, 2]

    /// The seed of the indexer weights.
    private static let indexerSeed: UInt64 = 91

    /// The seed of the past indexer keys.
    private static let pastKeySeed: UInt64 = 92

    /// The seed of the indexer projection of the query tokens.
    private static let projectionSeed: UInt64 = 93

    /// The random operands of this suite, from its own seeds.
    private static let random = AttentionKernelRandomOperands(
        queries: 20_261_211, keys: 20_261_212, values: 20_261_213)

    /// The blocks the indexer picks for the last `tokens` queries of a call over ``keys`` keys.
    private static func selection(tokens: Int) throws -> Qwen4ExpBlockSelection {
        let indexer = withRandomState(MLXRandom.RandomState(seed: indexerSeed)) {
            Qwen4ExpIndexer(configuration)
        }
        let cache = Qwen4ExpIndexerKeyCache()
        let pastKeys = MLXRandom.normal(
            [1, 1, keys - tokens, configuration.indexerHeadDim], key: MLXRandom.key(pastKeySeed))
        _ = cache.update(
            keys: pastKeys, values: Qwen4ExpIndexerKeyCache.placeholderValues(for: pastKeys))
        let projectionWidth =
            (configuration.indexerHeads + configuration.indexerKVHeads)
            * configuration.indexerHeadDim
        let projected = MLXRandom.normal(
            [1, tokens, projectionWidth], key: MLXRandom.key(projectionSeed))
        return try #require(
            indexer.select(projected: projected, cache: cache, leftPadding: nil, cachesBlocks: true)
        )
    }

    /// The shape of a call of `tokens` queries over a layer split into `processes` shares.
    private static func attentionCase(tokens: Int, processes: Int) -> AttentionKernelCase {
        AttentionKernelCase(
            batch: 1, queryHeads: configuration.attentionHeads / processes,
            kvHeads: configuration.kvHeads / processes, headDim: configuration.headDim,
            queries: tokens, keys: keys, capacity: keys)
    }

    /// One gathered call over an 8-bit cache that holds the keys ahead of the queries.
    private struct GatheredCall {
        /// The output of ``Qwen4ExpGatheredAttention``, shape `[batch, heads, tokens, headDim]`.
        let output: MLXArray
        /// The operands of a twin cache, for the kernel call and the dequantized reference.
        let operands: QuantizedAttentionOperands
        /// The keys each query keeps.
        let gathered: Qwen4ExpGatheredTokens

        /// The queries, one row per query token.
        var rowQueries: MLXArray { Qwen4ExpGatheredAttention.perQueryRows(operands.queries) }

        /// The output, one row per query token.
        var rowOutput: MLXArray { Qwen4ExpGatheredAttention.perQueryRows(output) }

        /// The cached keys of each row.
        var rowKeys: QuantizedKVAttentionKernel.QuantizedRows {
            Qwen4ExpGatheredAttention.rows(operands.keys, at: gathered.columns)
        }

        /// The cached values of each row.
        var rowValues: QuantizedKVAttentionKernel.QuantizedRows {
            Qwen4ExpGatheredAttention.rows(operands.values, at: gathered.columns)
        }

        /// The mask of the slots of each row.
        var rowMask: MLXFast.ScaledDotProductAttentionMaskMode {
            Qwen4ExpGatheredAttention.rowMask(gathered)
        }

        /// Whether the quantized kernels read the rows.
        var kernelRuns: Bool {
            QuantizedKVAttentionKernel.canRun(
                queries: rowQueries, keys: rowKeys, values: rowValues, mask: rowMask,
                groupSize: operands.groupSize, bits: operands.bits, mode: .affine)
        }

        /// The output of the quantized kernels over the rows.
        var kernelOutput: MLXArray {
            QuantizedKVAttentionKernel.attention(
                queries: rowQueries, keys: rowKeys, values: rowValues, scale: operands.scale,
                mask: rowMask)
        }
    }

    /// Runs the gathered attention of a call of `attentionCase` in `dtype` over `selection`.
    private static func gathered(
        _ attentionCase: AttentionKernelCase, dtype: DType, selection: Qwen4ExpBlockSelection
    ) -> GatheredCall {
        let plain = random.operands(attentionCase, dtype: dtype)
        let cache = QuantizedKVCache(
            groupSize: QuantizedKVAttentionKernel.groupSize, bits: QuantizedKVAttentionKernel.bits)
        let step = QuantizedAttentionOperands.filled(cache, plain: plain)
        let output = Qwen4ExpGatheredAttention.attention(
            queries: plain.queries, keys: step.keys, values: step.values, cache: cache,
            selection: selection, scale: plain.scale)
        return GatheredCall(
            output: output,
            operands: QuantizedAttentionOperands(random, attentionCase, dtype: dtype),
            gathered: selection.gatheredTokens())
    }

    /// A decode step and a verify past the budget give each gathered row to the quantized
    /// kernels, bit for bit, for the whole layer and for the share of one process.
    @Test(arguments: stepTokens)
    func theGatheredAttentionIsTheKernelOutput(tokens: Int) throws {
        let selection = try Self.selection(tokens: tokens)
        for processes in Self.processCounts {
            let call = Self.gathered(
                Self.attentionCase(tokens: tokens, processes: processes), dtype: .bfloat16,
                selection: selection)
            try #require(call.kernelRuns, "\(processes) processes")

            AttentionKernelTolerance.expectBitForBit(call.rowOutput, call.kernelOutput)
        }
    }

    @Test(arguments: stepTokens, AttentionKernelTolerance.dtypes)
    func theGatheredAttentionStaysInsideTheToleranceOfTheDequantizedSDPA(
        tokens: Int, dtype: DType
    ) throws {
        let selection = try Self.selection(tokens: tokens)
        let tolerance = try #require(AttentionKernelTolerance.of(dtype))
        for processes in Self.processCounts {
            let call = Self.gathered(
                Self.attentionCase(tokens: tokens, processes: processes), dtype: dtype,
                selection: selection)

            let gap = AttentionKernelTolerance.worstGap(
                call.output, call.operands.dequantizedReference(mask: .array(selection.mask)))
            #expect(gap <= tolerance, "\(dtype), \(processes) processes, worst gap \(gap)")
        }
    }
}
