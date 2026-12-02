// Copyright © 2026 Apple Inc.
//
// A Qwen3.5 / Qwen3.8 decode step reads a long key cache through
// ``DecodeAttentionKernel``. Both decode paths of a full-attention layer use
// it: the traced decode step (`attentionCacheStep`) and the general attention
// body. The kernel is deterministic, thus each path must give the kernel
// output bit for bit. The SDPA of MLX adds in another order, so a path that
// kept it fails these tests. A step with a mask array takes the kernel too,
// which reads the mask as an input. A step with a causal mask keeps the SDPA
// of MLX, bit for bit.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct Qwen35DecodeAttentionTests {

    /// The cached keys ahead of the decode step: the fewest keys the kernel
    /// reads, and some more.
    private static let cachedKeys = DecodeAttentionKernel.fewestKeys + 76

    /// The layer: a head of 64 numbers.
    private static let fixture = Qwen35AttentionLayerFixture(headDim: 64)

    /// The seed of each random operand.
    private static let seeds = Qwen35AttentionLayerFixture.Seeds(
        cache: 20_261_020, tokens: 20_261_021)

    /// The traced decode step gives the kernel output with no mask and with a
    /// mask array, and the SDPA of MLX with a causal mask, in each dtype.
    @Test(arguments: AttentionKernelTolerance.dtypes, AttentionMaskKind.allCases)
    func theTracedDecodeStepGivesTheKernelOutputOrTheSDPA(
        dtype: DType, mask: AttentionMaskKind
    ) throws {
        try Self.fixture.expectTheTracedStepGivesTheRouteOutput(
            cachedKeys: Self.cachedKeys, tokens: 1, dtype: dtype, mask: mask,
            picksFrom: DecodeAttentionKernelTests.kernels, seeds: Self.seeds)
    }

    /// The general attention body of one token gives the kernel output with
    /// no mask and with a mask array, and the SDPA of MLX with a causal mask,
    /// in each dtype.
    @Test(arguments: AttentionKernelTolerance.dtypes, AttentionMaskKind.allCases)
    func theGeneralAttentionBodyGivesTheKernelOutputOrTheSDPA(
        dtype: DType, mask: AttentionMaskKind
    ) throws {
        try Self.fixture.expectTheAttentionBodyGivesTheRouteOutput(
            cachedKeys: Self.cachedKeys, tokens: 1, dtype: dtype, mask: mask,
            picksFrom: DecodeAttentionKernelTests.kernels, seeds: Self.seeds)
    }

    /// The layer at the head width of Qwen3.8: 6 query heads of 256 numbers
    /// for each KV head, which the kernel holds in 2 head groups of 3 heads,
    /// the layout it had before it picked the head groups of each call.
    private static let qwen38WidthFixture = Qwen35AttentionLayerFixture(
        headDim: AttentionKernelCase.qwen38HeadDim)

    /// The traced decode step at the head width of Qwen3.8 gives the kernel
    /// output with no mask and with a mask array, and the SDPA of MLX with a
    /// causal mask, in each dtype.
    @Test(arguments: AttentionKernelTolerance.dtypes, AttentionMaskKind.allCases)
    func theTracedDecodeStepAtTheQwen38HeadWidthGivesTheKernelOutputOrTheSDPA(
        dtype: DType, mask: AttentionMaskKind
    ) throws {
        try Self.qwen38WidthFixture.expectTheTracedStepGivesTheRouteOutput(
            cachedKeys: Self.cachedKeys, tokens: 1, dtype: dtype, mask: mask,
            picksFrom: DecodeAttentionKernelTests.kernels, seeds: Self.seeds)
    }
}
