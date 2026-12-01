// Copyright © 2026 Apple Inc.
//
// The contract of the plain attention kernels with a mask array.
//
// Past its budget of 2048 tokens, the QSA indexer of qwen4_exp (Qwen3.8-Flash-Next) gives each
// full-attention call a boolean mask of the keys it keeps. With a bfloat16 KV cache, a decode
// step reads that mask in the decode block pass of ``DecodeAttentionKernel``, and an MTP verify
// in the block pass of ``VerifyAttentionKernel``, which read only the keys it keeps. Their output
// must stay inside the tolerance of the SDPA of MLX in float32 with the same mask.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension AttentionKernelOperands {

    /// Tells if the plain kernel of the call reads the operands with a mask: the decode block
    /// pass for one query row, the verify block pass for more.
    func maskedKernelRuns(mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        if queries.dim(Self.rowAxis) == 1 {
            return DecodeAttentionKernel.canRun(
                queries: queries, keys: keys, values: values, mask: mask)
        }
        return VerifyAttentionKernel.canRun(
            queries: queries, keys: keys, values: values, mask: mask)
    }

    /// The output of the plain kernel of the call over the operands with a mask; see
    /// ``maskedKernelRuns(mask:)``.
    func maskedKernelOutput(mask: MLXFast.ScaledDotProductAttentionMaskMode) -> MLXArray {
        if queries.dim(Self.rowAxis) == 1 {
            return DecodeAttentionKernel.attention(
                queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        return VerifyAttentionKernel.attention(
            queries: queries, keys: keys, values: values, scale: scale, mask: mask)
    }
}

@Suite(.serialized)
struct AttentionSparseMaskKernelTests {

    /// The context of the tests that do not sweep the contexts.
    private static let shortContext = SparseMaskCase.contexts[0]

    /// The query rows of a decode step and of the MTP verify of Qwen3.8.
    private static let stepTokens = [1, QuantizedRouteCall.mtpVerifyTokens]

    /// The random operands of this suite, from its own seeds.
    private static let random = AttentionKernelRandomOperands(
        queries: 20_261_231, keys: 20_261_232, values: 20_261_233)

    /// The seed of the per-head masks.
    private static let perHeadMaskSeed: UInt64 = 84

    /// The part of the keys that a random per-head mask keeps.
    private static let perHeadKeptPart: Float = 0.1

    /// The additive bias of a dropped key: MLX drops a key with negative infinity.
    private static let droppedKeyBias = -Float.infinity

    /// The operands of one case in one dtype, and the boolean sparse mask of the case.
    private static func operands(
        _ sparseCase: SparseMaskCase, dtype: DType = .bfloat16
    ) throws -> (operands: AttentionKernelOperands, kept: MLXArray) {
        let operands = random.operands(sparseCase.attentionCase, dtype: dtype)
        let kept = try QSASparseMaskFixture.mask(tokens: sparseCase.tokens, keys: sparseCase.keys)
        return (operands, kept)
    }

    /// Checks that the plain kernel reads the operands with `mask`, and that its output stays
    /// inside the tolerance of the dtype of the SDPA of MLX in float32 with `reference`.
    ///
    /// - Parameters:
    ///   - operands: The operands of the call.
    ///   - mask: The mask the kernel reads.
    ///   - reference: The mask of the reference; `mask` when it is not given.
    ///   - sourceLocation: The location that a failure reports.
    /// - Throws: A failed requirement when the kernel does not run, or when the dtype has no
    ///   tolerance.
    private static func expectInsideTheTolerance(
        _ operands: AttentionKernelOperands, mask: MLXFast.ScaledDotProductAttentionMaskMode,
        reference: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        try #require(
            operands.maskedKernelRuns(mask: mask), "must run: \(operands.testDescription)",
            sourceLocation: sourceLocation)
        let dtype = operands.queries.dtype
        let tolerance = try #require(
            AttentionKernelTolerance.of(dtype), sourceLocation: sourceLocation)

        let gap = AttentionKernelTolerance.worstGap(
            operands.maskedKernelOutput(mask: mask), operands.reference(mask: reference ?? mask))
        #expect(
            gap <= tolerance, "\(dtype), \(operands.testDescription), worst gap \(gap)",
            sourceLocation: sourceLocation)
    }

    @Test(arguments: SparseMaskCase.all)
    func theKernelsReadTheSparseMaskInsideTheToleranceOfTheSDPA(
        sparseCase: SparseMaskCase
    ) throws {
        let (operands, kept) = try Self.operands(sparseCase)

        try Self.expectInsideTheTolerance(operands, mask: .array(kept))
    }

    @Test(arguments: AttentionKernelTolerance.dtypes)
    func theKernelsReadTheSparseMaskInEachDtype(dtype: DType) throws {
        for tokens in Self.stepTokens {
            let sparseCase = SparseMaskCase(keys: Self.shortContext, tokens: tokens, processes: 1)
            let (operands, kept) = try Self.operands(sparseCase, dtype: dtype)

            try Self.expectInsideTheTolerance(operands, mask: .array(kept))
        }
    }

    /// A positive control: the kernels keep the sparse mask, so their output stands past each
    /// tolerance from the attention over every past key.
    @Test(arguments: stepTokens)
    func theKernelsDropTheKeysTheMaskDrops(tokens: Int) throws {
        let sparseCase = SparseMaskCase(keys: Self.shortContext, tokens: tokens, processes: 1)
        let (operands, kept) = try Self.operands(sparseCase)
        let mask = MLXFast.ScaledDotProductAttentionMaskMode.array(kept)
        try #require(operands.maskedKernelRuns(mask: mask))

        AttentionKernelTolerance.expectPastEachTolerance(
            operands.maskedKernelOutput(mask: mask), operands.reference(causal: tokens > 1))
    }

    /// A boolean mask of its own for each query head, shape `[1, heads, tokens, keys]`, where
    /// each head keeps its own random keys, for the whole qwen4_exp layer and for the share of
    /// one process.
    @Test(arguments: stepTokens, SparseMaskCase.processCounts)
    func theKernelsReadAMaskOfEachHead(tokens: Int, processes: Int) throws {
        let attentionCase = SparseMaskCase(
            keys: Self.shortContext, tokens: tokens, processes: processes
        ).attentionCase
        let kept =
            MLXRandom.uniform(
                0 ..< 1, [1, attentionCase.queryHeads, attentionCase.queries, attentionCase.keys],
                key: MLXRandom.key(Self.perHeadMaskSeed)) .< Self.perHeadKeptPart

        try Self.expectInsideTheTolerance(
            Self.random.operands(attentionCase, dtype: .bfloat16), mask: .array(kept))
    }

    /// The additive form of the sparse mask, in the dtype of the queries: zero for a kept key,
    /// negative infinity for a dropped one.
    @Test(arguments: stepTokens)
    func theKernelsReadAnAdditiveMask(tokens: Int) throws {
        let (operands, kept) = try Self.operands(
            SparseMaskCase(keys: Self.shortContext, tokens: tokens, processes: 1))
        let additive = MLX.which(kept, MLXArray(Float(0)), MLXArray(Self.droppedKeyBias))
            .asType(.bfloat16)

        try Self.expectInsideTheTolerance(
            operands, mask: .array(additive), reference: .array(kept))
    }

    /// The kernels refuse a mask array they cannot read: another key count, another row count
    /// and an integer dtype.
    @Test(arguments: stepTokens)
    func theKernelsRefuseTheMasksTheyCannotRead(tokens: Int) throws {
        let sparseCase = SparseMaskCase(keys: Self.shortContext, tokens: tokens, processes: 1)
        let (operands, kept) = try Self.operands(sparseCase)
        let otherRows = concatenated([kept, kept], axis: AttentionKernelOperands.rowAxis)
        let refused: [MLXFast.ScaledDotProductAttentionMaskMode] = [
            .array(kept[.ellipsis, 1...]),
            .array(otherRows),
            .array(kept.asType(.int32)),
        ]

        for refusedMask in refused {
            #expect(!operands.maskedKernelRuns(mask: refusedMask))
        }
    }

    /// The attention route of a model gives a call with the sparse mask to the kernels, bit for
    /// bit, for the whole layer and for the share of one process.
    @Test(arguments: stepTokens, SparseMaskCase.processCounts)
    func theRouteGivesTheKernelOutputOverTheSparseMask(tokens: Int, processes: Int) throws {
        let (operands, kept) = try Self.operands(
            SparseMaskCase(keys: Self.shortContext, tokens: tokens, processes: processes))
        let mask = MLXFast.ScaledDotProductAttentionMaskMode.array(kept)
        try #require(operands.maskedKernelRuns(mask: mask))

        AttentionKernelTolerance.expectBitForBit(
            operands.routed(mask: mask, through: PrefillAttentionKernel.scaledDotProductAttention),
            operands.maskedKernelOutput(mask: mask))
    }
}
