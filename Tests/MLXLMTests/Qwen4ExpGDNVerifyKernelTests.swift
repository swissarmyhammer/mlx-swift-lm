// Copyright © 2026 Apple Inc.
//
// The tokens of a speculative verify through the `qwen4_exp` gated delta net:
// with no mask they run in one ``GatedDeltaDecodeKernel`` run that keeps the
// snapshot slots, and the output, the states and each state a rollback
// selects stay inside the tolerance of the op path (the same layer under a
// mask that keeps every token). `GDNDecodeKernelLayerTests` holds the same
// contract for one decode token.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized)
struct Qwen4ExpGDNVerifyKernelTests {

    /// The shared operands of the GDN decode kernel tests.
    typealias Fixture = GDNDecodeKernelFixture

    /// The token counts of a speculative verify that the kernel runs.
    static let verifyTokenCounts = Array(2 ... GatedDeltaDecodeKernel.mostTokens)

    /// The seed of the hidden states of the verify tokens.
    private static let tokensSeed: UInt64 = 20_261_201

    /// The operands of one verify.
    struct Verify {
        /// The layer.
        let layer: Qwen4ExpGatedDeltaNet
        /// The hidden states of the tokens, shape `(batch, tokens, hiddenSize)`.
        let inputs: MLXArray
        /// The conv state before the first token.
        let convState: MLXArray
        /// The recurrent state before the first token.
        let recurrentState: MLXArray

        /// A cache that holds the states before the first token.
        func cache() -> MambaCache {
            let cache = MambaCache()
            cache[Qwen4ExpGatedDeltaNet.convStateSlot] = convState
            cache[Qwen4ExpGatedDeltaNet.recurrentStateSlot] = recurrentState
            return cache
        }

        /// The layer over the tokens with the snapshot slots of a verify,
        /// through `cache`.
        ///
        /// - Parameters:
        ///   - cache: The cache, which the call advances.
        ///   - masked: True to run the op path, under a mask that keeps every
        ///     token.
        /// - Returns: The layer output.
        func run(through cache: MambaCache, masked: Bool) -> MLXArray {
            let mask =
                masked ? MLXArray.ones([inputs.dim(0), inputs.dim(1)], dtype: .bool) : nil
            return layer(inputs, mask: mask, cache: cache, keepsSnapshots: true)
        }
    }

    /// Repeatable random operands of a verify of `tokens` tokens.
    static func verify(_ headCase: Fixture.HeadCase, dtype: DType, tokens: Int) throws -> Verify {
        let layer = try #require(
            Fixture.layer(Fixture.qwen4Exp, headCase, dtype: dtype) as? Qwen4ExpGatedDeltaNet)
        let states = Fixture.states(of: layer, batch: headCase.batch, dtype: dtype)
        let inputs = MLXRandom.normal(
            [headCase.batch, tokens, Fixture.hiddenSize], key: MLXRandom.key(tokensSeed)
        ).asType(dtype)
        eval(inputs)
        return Verify(
            layer: layer, inputs: inputs, convState: states.conv,
            recurrentState: states.recurrent)
    }

    @Test(arguments: Fixture.headCases, Fixture.dtypes)
    func aVerifyRunsThroughTheSnapshotKernel(headCase: Fixture.HeadCase, dtype: DType) throws {
        for tokens in Self.verifyTokenCounts {
            let verify = try Self.verify(headCase, dtype: dtype, tokens: tokens)
            let layer = verify.layer
            let (qkv, z, b, a) = layer.projectInputs(
                verify.inputs, batch: headCase.batch, sequence: tokens)
            let step = try #require(
                layer.speculativeKernelStep(
                    qkv: qkv, z: z, b: b, a: a, convState: verify.convState,
                    recState: verify.recurrentState))

            let output = verify.run(through: verify.cache(), masked: false)

            #expect(
                arrayEqual(output, layer.outProj(step.output)).item(Bool.self),
                "verify of \(tokens) tokens")
        }
    }

    @Test(arguments: Fixture.headCases, Fixture.dtypes)
    func aVerifyStaysInsideTheToleranceOfTheOpPath(headCase: Fixture.HeadCase, dtype: DType)
        throws
    {
        for tokens in Self.verifyTokenCounts {
            let verify = try Self.verify(headCase, dtype: dtype, tokens: tokens)
            let kernelCache = verify.cache()
            let opCache = verify.cache()

            let output = verify.run(through: kernelCache, masked: false)
            let reference = verify.run(through: opCache, masked: true)

            let outputGap = Fixture.worstGap(output, reference)
            let stateGap = Fixture.worstGap(
                kernelCache[Qwen4ExpGatedDeltaNet.recurrentStateSlot]!,
                opCache[Qwen4ExpGatedDeltaNet.recurrentStateSlot]!)
            #expect(outputGap <= Fixture.tolerance(dtype), "\(tokens) tokens: \(outputGap)")
            #expect(stateGap <= Fixture.tolerance(dtype), "\(tokens) tokens: \(stateGap)")
            #expect(
                arrayEqual(
                    kernelCache[Qwen4ExpGatedDeltaNet.convStateSlot]!,
                    opCache[Qwen4ExpGatedDeltaNet.convStateSlot]!
                ).item(Bool.self), "\(tokens) tokens")
        }
    }

    @Test(arguments: Fixture.headCases, Fixture.dtypes)
    func eachRollbackSelectsTheStatesOfTheOpPath(headCase: Fixture.HeadCase, dtype: DType)
        throws
    {
        for tokens in Self.verifyTokenCounts {
            let verify = try Self.verify(headCase, dtype: dtype, tokens: tokens)
            for rollback in 1 ..< tokens {
                let kernelCache = verify.cache()
                let opCache = verify.cache()
                eval(verify.run(through: kernelCache, masked: false))
                eval(verify.run(through: opCache, masked: true))

                #expect(kernelCache.selectSpeculativeSlot(rollingBack: rollback))
                #expect(opCache.selectSpeculativeSlot(rollingBack: rollback))

                let stateGap = Fixture.worstGap(
                    kernelCache[Qwen4ExpGatedDeltaNet.recurrentStateSlot]!,
                    opCache[Qwen4ExpGatedDeltaNet.recurrentStateSlot]!)
                #expect(
                    stateGap <= Fixture.tolerance(dtype),
                    "\(tokens) tokens, rollback \(rollback): \(stateGap)")
                #expect(
                    arrayEqual(
                        kernelCache[Qwen4ExpGatedDeltaNet.convStateSlot]!,
                        opCache[Qwen4ExpGatedDeltaNet.convStateSlot]!
                    ).item(Bool.self), "\(tokens) tokens, rollback \(rollback)")
            }
        }
    }
}
