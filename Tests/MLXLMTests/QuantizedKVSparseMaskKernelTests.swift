// Copyright © 2026 Apple Inc.
//
// The contract of ``QuantizedKVAttentionKernel`` with a mask array.
//
// Past its budget of 2048 tokens, the QSA indexer of qwen4_exp (Qwen3.8-Flash-Next) gives each
// full-attention call a boolean mask of the keys it keeps: 512 blocks of 4 keys, and the
// partial block of the query itself. A decode step and an MTP verify over an 8-bit
// `QuantizedKVCache` read that mask in the kernels, which read only the keys it keeps. Their
// output must stay inside the tolerance of the SDPA of MLX over the dequantized keys and values
// in float32, and inside the tolerance of the quantized path of MLX
// (`quantizedScaledDotProductAttention`) with the same mask.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The boolean sparse mask that the QSA indexer of qwen4_exp gives the last tokens of a call
/// over a long context.
///
/// The indexer cache takes random keys for the past, then the indexer reads a random projection
/// of the query tokens. Thus the mask comes from the code of the indexer, at any context,
/// without the score tensor of a whole prompt.
enum QSASparseMaskFixture {

    /// The attention and indexer sizes of Qwen3.8-Flash-Next (`qwen4_exp`), with a narrow
    /// hidden width: the indexer reads only its own projection of the hidden states.
    static let configuration = Qwen4ExpAttentionConfiguration(
        hiddenSize: 64, attentionHeads: 24, kvHeads: 2, headDim: 256, rmsNormEps: 1e-06,
        ropeTheta: 10_000_000, partialRotaryFactor: 0.25, indexerHeads: 4, indexerKVHeads: 1,
        indexerHeadDim: 128, indexerBudget: 2048, indexerCompressRatio: 4)

    /// The seed of the past indexer keys.
    private static let pastKeySeed: UInt64 = 81

    /// The seed of the indexer projection of the query tokens.
    private static let projectionSeed: UInt64 = 82

    /// The width of the value placeholder of the indexer cache, which nothing reads.
    private static let placeholderWidth = 1

    /// The most keys that one query row keeps: the budget, and its own partial block.
    static var mostKeptKeys: Int {
        configuration.indexerBudget + configuration.indexerCompressRatio
    }

    /// The mask of the last `tokens` queries of a call over `keys` keys.
    ///
    /// - Parameters:
    ///   - tokens: The query tokens of the call.
    ///   - keys: The keys of the cache after the call, more than the indexer budget.
    /// - Returns: The boolean mask, shape `[1, 1, tokens, keys]`.
    /// - Throws: A failed requirement when the indexer gives no mask.
    static func mask(tokens: Int, keys: Int) throws -> MLXArray {
        let indexer = Qwen4ExpIndexer(configuration)
        let cache = Qwen4ExpIndexerKeyCache()
        let past = keys - tokens
        _ = cache.update(
            keys: MLXRandom.normal(
                [1, 1, past, configuration.indexerHeadDim], key: MLXRandom.key(pastKeySeed)),
            values: MLXArray.zeros([1, 1, past, placeholderWidth]))
        let projectionWidth =
            (configuration.indexerHeads + configuration.indexerKVHeads)
            * configuration.indexerHeadDim
        let projected = MLXRandom.normal(
            [1, tokens, projectionWidth], key: MLXRandom.key(projectionSeed))
        let mask = try #require(
            indexer.select(
                projected: projected, cache: cache, leftPadding: nil, cachesBlocks: false)?.mask)
        eval(mask)
        return mask
    }
}

/// One shape of a sparse-mask call: a context, the query rows, and the head share of one
/// process.
struct SparseMaskCase: CustomTestStringConvertible, Sendable {

    /// The keys of the call: past the budget, at a short, a middle and a long context.
    static let contexts = [2500, 15_000, 60_000]

    /// The query rows of a decode step, and of an MTP verify of 1 to 5 drafted tokens.
    static let rows = Array(1 ... 6)

    /// The processes that share the heads: the whole layer, and one rank of the 2-Mac split.
    static let processCounts = [1, 2]

    /// Every case: each context, each row count and each head share.
    static let all = contexts.flatMap { keys in
        rows.flatMap { tokens in
            processCounts.map { SparseMaskCase(keys: keys, tokens: tokens, processes: $0) }
        }
    }

    /// The keys of the call.
    let keys: Int
    /// The query rows of the call.
    let tokens: Int
    /// The processes that share the heads.
    let processes: Int

    /// The text the test report shows for this case.
    var testDescription: String {
        "\(tokens) rows over \(keys) keys, \(processes) processes"
    }

    /// The attention shape of the call: the qwen4_exp heads of one process.
    var attentionCase: AttentionKernelCase {
        let configuration = QSASparseMaskFixture.configuration
        return AttentionKernelCase(
            batch: 1, queryHeads: configuration.attentionHeads / processes,
            kvHeads: configuration.kvHeads / processes, headDim: configuration.headDim,
            queries: tokens, keys: keys, capacity: keys)
    }
}

@Suite(.serialized)
struct QuantizedKVSparseMaskKernelTests {

    /// The context of the tests that do not sweep the contexts.
    private static let shortContext = SparseMaskCase.contexts[0]

    /// The query rows of a decode step and of the MTP verify of Qwen3.8.
    private static let stepTokens = [1, QuantizedRouteCall.mtpVerifyTokens]

    /// The random operands of this suite, from its own seeds.
    private static let random = AttentionKernelRandomOperands(
        queries: 20_261_204, keys: 20_261_205, values: 20_261_206)

    /// The seed of the per-head masks.
    private static let perHeadMaskSeed: UInt64 = 83

    /// The part of the keys that a random per-head mask keeps.
    private static let perHeadKeptPart: Float = 0.1

    /// The additive bias of a dropped key: MLX drops a key with negative infinity.
    private static let droppedKeyBias = -Float.infinity

    /// The operands of one case in one dtype, and the boolean sparse mask of the case.
    private static func operands(
        _ sparseCase: SparseMaskCase, dtype: DType = .bfloat16
    ) throws -> (operands: QuantizedAttentionOperands, kept: MLXArray) {
        let operands = QuantizedAttentionOperands(random, sparseCase.attentionCase, dtype: dtype)
        let kept = try QSASparseMaskFixture.mask(tokens: sparseCase.tokens, keys: sparseCase.keys)
        return (operands, kept)
    }

    /// The operands of one case in one dtype, and the sparse mask of the case as a mask mode.
    private static func maskedOperands(
        _ sparseCase: SparseMaskCase, dtype: DType = .bfloat16
    ) throws -> (
        operands: QuantizedAttentionOperands, mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) {
        let (operands, kept) = try Self.operands(sparseCase, dtype: dtype)
        return (operands, .array(kept))
    }

    @Test(arguments: SparseMaskCase.contexts)
    func theFixtureMaskKeepsAtMostTheBudgetOfEachRow(keys: Int) throws {
        let mask = try QSASparseMaskFixture.mask(
            tokens: QuantizedRouteCall.mtpVerifyTokens, keys: keys)

        let keptPerRow = mask.asType(.int32).sum(axis: -1).max().item(Int.self)
        #expect(keptPerRow <= QSASparseMaskFixture.mostKeptKeys, "kept \(keptPerRow)")
    }

    @Test(arguments: SparseMaskCase.all)
    func theKernelsReadTheSparseMaskInsideTheToleranceOfTheDequantizedSDPA(
        sparseCase: SparseMaskCase
    ) throws {
        let (operands, mask) = try Self.maskedOperands(sparseCase)
        try #require(operands.kernelRuns(mask: mask), "must run: \(sparseCase.testDescription)")
        let tolerance = try #require(AttentionKernelTolerance.of(.bfloat16))

        let gap = AttentionKernelTolerance.worstGap(
            operands.kernelOutput(mask: mask), operands.dequantizedReference(mask: mask))
        #expect(gap <= tolerance, "worst gap \(gap)")
    }

    @Test(arguments: SparseMaskCase.all)
    func theKernelsReadTheSparseMaskInsideTheToleranceOfTheQuantizedPath(
        sparseCase: SparseMaskCase
    ) throws {
        let (operands, mask) = try Self.maskedOperands(sparseCase)
        try #require(operands.kernelRuns(mask: mask), "must run: \(sparseCase.testDescription)")

        let gap = AttentionKernelTolerance.worstGap(
            operands.kernelOutput(mask: mask), operands.quantizedPathOutput(mask: mask))
        #expect(gap <= QuantizedKVAttentionKernelTests.quantizedPathTolerance, "worst gap \(gap)")
    }

    @Test(arguments: AttentionKernelTolerance.dtypes)
    func theKernelsReadTheSparseMaskInEachDtype(dtype: DType) throws {
        for tokens in Self.stepTokens {
            let sparseCase = SparseMaskCase(keys: Self.shortContext, tokens: tokens, processes: 1)
            let (operands, mask) = try Self.maskedOperands(sparseCase, dtype: dtype)
            try #require(operands.kernelRuns(mask: mask), "must run: \(sparseCase.testDescription)")
            let tolerance = try #require(AttentionKernelTolerance.of(dtype))

            let gap = AttentionKernelTolerance.worstGap(
                operands.kernelOutput(mask: mask), operands.dequantizedReference(mask: mask))
            #expect(gap <= tolerance, "\(dtype), \(tokens) rows, worst gap \(gap)")
        }
    }

    /// A positive control: the kernels keep the sparse mask, so their output stands past each
    /// tolerance from the attention over every past key.
    @Test(arguments: stepTokens)
    func theKernelsDropTheKeysTheMaskDrops(tokens: Int) throws {
        let sparseCase = SparseMaskCase(keys: Self.shortContext, tokens: tokens, processes: 1)
        let (operands, mask) = try Self.maskedOperands(sparseCase)
        try #require(operands.kernelRuns(mask: mask))

        AttentionKernelTolerance.expectPastEachTolerance(
            operands.kernelOutput(mask: mask), operands.dequantizedReference(causal: tokens > 1))
    }

    /// A boolean mask of its own for each query head, shape `[1, heads, tokens, keys]`, where
    /// each head keeps its own random keys.
    @Test(arguments: stepTokens)
    func theKernelsReadAMaskOfEachHead(tokens: Int) throws {
        let attentionCase = SparseMaskCase(keys: Self.shortContext, tokens: tokens, processes: 1)
            .attentionCase
        try Self.expectInsideTheToleranceWithAMaskOfEachHead(attentionCase)
    }

    /// The decode block pass reads the sparse mask and a mask of each head: one query row of
    /// Qwen3.8 dense, whose 6 query heads of each KV head fit its lanes.
    @Test func theDecodeBlockPassReadsTheMasks() throws {
        let attentionCase = AttentionKernelCase.qwen38(queries: 1, keys: Self.shortContext)
        let operands = QuantizedAttentionOperands(Self.random, attentionCase, dtype: .bfloat16)
        let mask = MLXFast.ScaledDotProductAttentionMaskMode.array(
            try QSASparseMaskFixture.mask(tokens: 1, keys: Self.shortContext))
        try #require(operands.kernelRuns(mask: mask))

        let gap = AttentionKernelTolerance.worstGap(
            operands.kernelOutput(mask: mask), operands.dequantizedReference(mask: mask))
        #expect(gap <= AttentionKernelTolerance.bfloat16, "worst gap \(gap)")
        try Self.expectInsideTheToleranceWithAMaskOfEachHead(attentionCase)
    }

    /// Checks the kernels over a random boolean mask of each query head against the SDPA of MLX
    /// over the dequantized keys and values.
    ///
    /// - Parameters:
    ///   - attentionCase: The shape of the call, in bfloat16.
    ///   - sourceLocation: The location that a failure reports.
    /// - Throws: A failed requirement when the kernels do not run.
    private static func expectInsideTheToleranceWithAMaskOfEachHead(
        _ attentionCase: AttentionKernelCase, sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let operands = QuantizedAttentionOperands(random, attentionCase, dtype: .bfloat16)
        let kept =
            MLXRandom.uniform(
                0 ..< 1, [1, attentionCase.queryHeads, attentionCase.queries, attentionCase.keys],
                key: MLXRandom.key(perHeadMaskSeed)) .< perHeadKeptPart
        let mask = MLXFast.ScaledDotProductAttentionMaskMode.array(kept)
        try #require(operands.kernelRuns(mask: mask), sourceLocation: sourceLocation)

        let gap = AttentionKernelTolerance.worstGap(
            operands.kernelOutput(mask: mask), operands.dequantizedReference(mask: mask))
        #expect(
            gap <= AttentionKernelTolerance.bfloat16, "worst gap \(gap)",
            sourceLocation: sourceLocation)
    }

    /// The additive form of the sparse mask, in the dtype of the queries: zero for a kept key,
    /// negative infinity for a dropped one.
    @Test(arguments: stepTokens)
    func theKernelsReadAnAdditiveMask(tokens: Int) throws {
        let (operands, kept) = try Self.operands(
            SparseMaskCase(keys: Self.shortContext, tokens: tokens, processes: 1))
        let additive = MLX.which(kept, MLXArray(Float(0)), MLXArray(Self.droppedKeyBias))
            .asType(.bfloat16)
        let mask = MLXFast.ScaledDotProductAttentionMaskMode.array(additive)
        try #require(operands.kernelRuns(mask: mask))

        let gap = AttentionKernelTolerance.worstGap(
            operands.kernelOutput(mask: mask), operands.dequantizedReference(mask: .array(kept)))
        #expect(gap <= AttentionKernelTolerance.bfloat16, "worst gap \(gap)")
    }

    /// The kernels refuse a mask array they cannot read: another key count, another row count
    /// and an integer dtype.
    @Test func theKernelsRefuseTheMasksTheyCannotRead() throws {
        let tokens = QuantizedRouteCall.mtpVerifyTokens
        let sparseCase = SparseMaskCase(keys: Self.shortContext, tokens: tokens, processes: 1)
        let (operands, kept) = try Self.operands(sparseCase)
        let refused: [MLXFast.ScaledDotProductAttentionMaskMode] = [
            .array(kept[.ellipsis, 1...]),
            .array(kept[.ellipsis, 1..., 0...]),
            .array(kept.asType(.int32)),
        ]

        for refusedMask in refused {
            #expect(!operands.kernelRuns(mask: refusedMask))
        }
    }
}
