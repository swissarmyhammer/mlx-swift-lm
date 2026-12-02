// Copyright © 2026 Apple Inc.
//
// The gathered attention of a qwen4_exp full-attention layer over a plain `KVCacheSimple` past
// the indexer budget, at the head shapes of Qwen3.8-Flash-Next.
//
// A decode step or an MTP verify past the budget of 2048 tokens takes
// `Qwen4ExpGatheredAttention`: each query becomes a row of its own over the keys of the blocks
// that the indexer picks for it, with no mask for a decode step and a mask of the kept slots for
// a verify. These tests check that the masked decode block pass of `DecodeAttentionKernel` runs
// each row of a verify, that a decode step keeps the SDPA of MLX, which measured faster for its
// unmasked rows, and that the output stays inside the kernel tolerance of the SDPA of MLX in
// float32 over every key with the sparse mask of the indexer.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct Qwen4ExpGatheredAttentionTests {

    /// The attention and indexer sizes of Qwen3.8-Flash-Next (`qwen4_exp`).
    private static let configuration = QSASparseMaskFixture.configuration

    /// The keys of each call, the query tokens among them: past the indexer budget by about
    /// half, so the indexer drops about a third of the past.
    private static let keys = 3001

    /// The query tokens of a decode step and of the MTP verify.
    static let stepTokens = [1, QuantizedRouteCall.mtpVerifyTokens]

    /// The processes that share the heads: the whole layer, and one rank of the 2-Mac split.
    static let processCounts = SparseMaskCase.processCounts

    /// The seed of the indexer weights.
    private static let indexerSeed: UInt64 = 94

    /// The seed of the past indexer keys.
    private static let pastKeySeed: UInt64 = 95

    /// The seed of the indexer projection of the query tokens.
    private static let projectionSeed: UInt64 = 96

    /// The random operands of this suite, from its own seeds.
    private static let random = AttentionKernelRandomOperands(
        queries: 20_261_234, keys: 20_261_235, values: 20_261_236)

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
        SparseMaskCase(keys: keys, tokens: tokens, processes: processes).attentionCase
    }

    /// One gathered call over a plain cache that holds the keys ahead of the queries.
    private struct GatheredCall {
        /// The output of ``Qwen4ExpGatheredAttention``, shape `[batch, heads, tokens, headDim]`.
        let output: MLXArray
        /// The queries, keys and values of the call, every key of the cache included.
        let operands: AttentionKernelOperands
        /// The keys each query keeps.
        let gathered: Qwen4ExpGatheredTokens

        /// The operands of the gathered rows: one row per query token over its gathered keys.
        var rows: AttentionKernelOperands {
            AttentionKernelOperands(
                queries: Qwen4ExpGatheredAttention.perQueryRows(operands.queries),
                keys: Qwen4ExpGatheredAttention.rows(operands.keys, at: gathered.columns),
                values: Qwen4ExpGatheredAttention.rows(operands.values, at: gathered.columns),
                scale: operands.scale)
        }

        /// The output, one row per query token.
        var rowOutput: MLXArray { Qwen4ExpGatheredAttention.perQueryRows(output) }

        /// The mask of the slots of each row.
        var rowMask: MLXFast.ScaledDotProductAttentionMaskMode {
            Qwen4ExpGatheredAttention.rowMask(gathered)
        }
    }

    /// Runs the gathered attention of a call of `attentionCase` in `dtype` over `selection`.
    private static func gathered(
        _ attentionCase: AttentionKernelCase, dtype: DType, selection: Qwen4ExpBlockSelection
    ) -> GatheredCall {
        let operands = random.operands(attentionCase, dtype: dtype)
        let tokens = attentionCase.queries
        let cached = attentionCase.keys - tokens
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: operands.keys[.ellipsis, ..<cached, 0...],
            values: operands.values[.ellipsis, ..<cached, 0...])
        let output = Qwen4ExpGatheredAttention.attention(
            queries: operands.queries, keys: operands.keys[.ellipsis, cached..., 0...],
            values: operands.values[.ellipsis, cached..., 0...], cache: cache,
            selection: selection, scale: operands.scale)
        return GatheredCall(
            output: output, operands: operands, gathered: selection.gatheredTokens())
    }

    /// A verify past the budget gives each gathered row, with the mask of its kept slots, to the
    /// masked decode block pass, bit for bit, for the whole layer and for the share of one
    /// process.
    @Test func theGatheredVerifyIsTheMaskedKernelOutput() throws {
        let tokens = QuantizedRouteCall.mtpVerifyTokens
        let selection = try Self.selection(tokens: tokens)
        for processes in Self.processCounts {
            let call = Self.gathered(
                Self.attentionCase(tokens: tokens, processes: processes), dtype: .bfloat16,
                selection: selection)
            let rows = call.rows
            try #require(
                rows.maskedKernelRuns(mask: call.rowMask), "\(processes) processes")

            AttentionKernelTolerance.expectBitForBit(
                call.rowOutput, rows.maskedKernelOutput(mask: call.rowMask))
        }
    }

    /// A decode step past the budget gathers its rows with no mask, which the route keeps on the
    /// SDPA of MLX (see `DecodeAttentionKernelTests`), bit for bit, for the whole layer and for
    /// the share of one process.
    @Test func theGatheredDecodeIsTheSDPAOutput() throws {
        let tokens = 1
        let selection = try Self.selection(tokens: tokens)
        for processes in Self.processCounts {
            let call = Self.gathered(
                Self.attentionCase(tokens: tokens, processes: processes), dtype: .bfloat16,
                selection: selection)

            AttentionKernelTolerance.expectBitForBit(
                call.rowOutput, call.rows.sdpa(mask: call.rowMask))
        }
    }

    @Test(arguments: stepTokens, AttentionKernelTolerance.dtypes)
    func theGatheredAttentionStaysInsideTheToleranceOfTheSDPA(
        tokens: Int, dtype: DType
    ) throws {
        let selection = try Self.selection(tokens: tokens)
        let tolerance = try #require(AttentionKernelTolerance.of(dtype))
        for processes in Self.processCounts {
            let call = Self.gathered(
                Self.attentionCase(tokens: tokens, processes: processes), dtype: dtype,
                selection: selection)

            let gap = AttentionKernelTolerance.worstGap(
                call.output, call.operands.reference(mask: .array(selection.mask)))
            #expect(gap <= tolerance, "\(dtype), \(processes) processes, worst gap \(gap)")
        }
    }
}
