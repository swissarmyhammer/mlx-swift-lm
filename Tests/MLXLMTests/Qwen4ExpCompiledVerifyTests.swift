// Copyright © 2026 Apple Inc.

import Foundation
import IntegrationTestHelpers
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The compiled verify of the tiny `qwen4_exp` model: a speculative verify of
/// ``CompiledVerifyShape/tokenRange`` tokens that keeps its snapshots runs its linear layers
/// (with their PLE), the heads and tails of its attention layers and the final mixer in the
/// compiled segments of its shape, with the attention over each cache between them. It gives
/// the streams of the general path, and leaves the caches and the rollback slots of the general
/// path for each rollback.
@Suite(.serialized)
struct Qwen4ExpCompiledVerifyTests {
    /// The largest difference of a stream or a cache state of the two paths: both compute in
    /// float32 from the same weights; a compiled trace may fuse the elementwise chains.
    private static let tolerance: Float = 1e-5

    /// The prompt the cache holds before the verify.
    private static let prompt: [Int32] = [1, 7, 3, 9, 2, 11, 5, 13]

    /// The tokens of the longest verify: the bonus token and its drafts. A verify of `n` tokens
    /// takes the first `n`.
    private static let verifyTokens: [Int32] = [4, 8, 6, 10, 12, 14, 16]

    /// The tokens of the prompt that leave a verify within the 8 keys the tiny indexer attends
    /// over whole. A verify after the whole prompt selects blocks of keys.
    private static let densePromptTokenCount = 2

    /// The amounts that change each later draft into another token of the vocabulary.
    private static let draftShifts = [1, 17, 40]

    /// The rollback of a verify that keeps every token.
    private static let noRollback = 0

    /// The factor that gives the floating-point parameters of the model other values.
    private static let weightUpdateFactor: Float = 1.5

    /// What one verify leaves: its streams and their mix, the caches after the rollback, and
    /// the rollback slots each linear cache held before it.
    private struct Outcome {
        /// The streams of each token of the verify.
        let streams: MLXArray
        /// The mix of the streams.
        let merged: MLXArray
        /// The features of the tapped layers.
        let features: [MLXArray]
        /// The caches of the model after the rollback.
        let caches: [KVCache]
        /// The rollback slots of each linear cache, before the rollback.
        let slotCounts: [Int]
    }

    /// The caches of `model` after the prompt.
    private static func prefilled(_ model: Qwen4ExpModel) throws -> [KVCache] {
        let cache = try model.newCache(parameters: nil)
        eval(model(MLXArray(prompt)[.newAxis], cache: cache))
        return cache
    }

    /// A verify of the first `tokenCount` verify tokens after the prompt, then a rollback of
    /// `rollback` of them, as the MTP iterator runs a round.
    ///
    /// - Parameters:
    ///   - model: The model.
    ///   - tokenCount: The tokens of the verify.
    ///   - rollback: The rejected tokens the cache rewinds.
    ///   - compiled: False to take the general path.
    ///   - taps: The layers whose features a draft asks for.
    /// - Returns: What the verify leaves.
    private static func verify(
        _ model: Qwen4ExpModel, tokenCount: Int, rollingBack rollback: Int, compiled: Bool,
        taps: [Int] = []
    ) throws -> Outcome {
        let cache = try prefilled(model)
        let ids = MLXArray(Array(verifyTokens.prefix(tokenCount)))[.newAxis]
        let output = model.model.forward(
            ids, cache: cache, keepsSnapshots: true, taps: taps, compiledDecode: compiled)
        let merged = output.merged ?? model.model.hyperConnectionMixer.mixed(output.streams)
        eval([output.streams, merged] + output.features)
        let slotCounts = cache.compactMap { ($0 as? MambaCache)?.speculativeSlotCount }
        if rollback > noRollback {
            #expect(rewindSpeculativePromptCache(cache, numTokens: rollback) == rollback)
        }
        eval(cache.flatMap(\.state))
        return Outcome(
            streams: output.streams, merged: merged, features: output.features, caches: cache,
            slotCounts: slotCounts)
    }

    /// Holds that `got` stays within ``tolerance`` of `expected`, array by array.
    private static func expectMatches(_ got: Outcome, _ expected: Outcome, _ round: String)
        throws
    {
        #expect(qwen4ExpMaxDifference(got.streams, expected.streams) <= tolerance, "\(round)")
        #expect(qwen4ExpMaxDifference(got.merged, expected.merged) <= tolerance, "\(round)")
        try #require(got.features.count == expected.features.count, "\(round)")
        for (feature, expectedFeature) in zip(got.features, expected.features) {
            #expect(qwen4ExpMaxDifference(feature, expectedFeature) <= tolerance, "\(round)")
        }
        #expect(got.slotCounts == expected.slotCounts, "\(round)")
        #expect(got.caches.map(\.offset) == expected.caches.map(\.offset), "\(round)")
        for (layer, (gotCache, expectedCache)) in zip(got.caches, expected.caches).enumerated() {
            try #require(gotCache.state.count == expectedCache.state.count, "\(round)")
            for (gotState, expectedState) in zip(gotCache.state, expectedCache.state) {
                #expect(
                    qwen4ExpMaxDifference(gotState, expectedState.asType(.float32)) <= tolerance,
                    "\(round) layer \(layer)")
            }
        }
    }

    @Test(
        "a verify through the compiled schedule matches the general path for each rollback",
        arguments: Qwen4ExpTinyFixture.Build.allCases, CompiledVerifyShape.tokenRange)
    func compiledVerifyMatchesTheGeneralPath(
        build: Qwen4ExpTinyFixture.Build, tokenCount: Int
    ) async throws {
        let model = try await Qwen4ExpTinyFixture.model(build)
        for rollback in noRollbackThrough(tokenCount) {
            let general = try Self.verify(
                model, tokenCount: tokenCount, rollingBack: rollback, compiled: false,
                taps: Qwen4ExpDFlash2Tests.taps)
            let compiled = try Self.verify(
                model, tokenCount: tokenCount, rollingBack: rollback, compiled: true,
                taps: Qwen4ExpDFlash2Tests.taps)
            #expect(compiled.features.count == Qwen4ExpDFlash2Tests.taps.count)

            try Self.expectMatches(compiled, general, "\(tokenCount) tokens, rollback \(rollback)")
        }
        #expect(model.model.compiledVerifySegmentCount > 0)
    }

    @Test(
        "a verify reads no later draft, and its rollback leaves nothing of one",
        arguments: Qwen4ExpTinyFixture.Build.allCases,
        [densePromptTokenCount, prompt.count])
    func aVerifyReadsNoLaterDraft(
        build: Qwen4ExpTinyFixture.Build, promptTokenCount: Int
    ) async throws {
        let model = try await Qwen4ExpTinyFixture.model(build)
        for tokenCount in CompiledVerifyShape.tokenRange {
            for taps in [nil, Qwen4ExpDFlash2Tests.taps] {
                let dependences = try laterDraftDependences(
                    of: model, after: Self.prompt.prefix(promptTokenCount).map(Int.init),
                    verifying: Self.verifyTokens.prefix(tokenCount).map(Int.init),
                    shifts: Self.draftShifts,
                    vocabularySize: model.configuration.textConfiguration.vocabularySize,
                    taps: taps)
                #expect(dependences.isEmpty)
            }
        }
        #expect(model.model.compiledVerifySegmentCount > 0)
    }

    /// A tap adds outputs to a trace, and must change none of the others: MTP and DFlash 2 verify
    /// the same tokens.
    @Test(
        "a verify that a draft taps has the bits of a verify without taps, and leaves its caches",
        arguments: Qwen4ExpTinyFixture.Build.allCases, CompiledVerifyShape.tokenRange)
    func tapsLeaveTheVerifyAsItIs(
        build: Qwen4ExpTinyFixture.Build, tokenCount: Int
    ) async throws {
        let model = try await Qwen4ExpTinyFixture.model(build)
        for rollback in noRollbackThrough(tokenCount) {
            let plain = try Self.verify(
                model, tokenCount: tokenCount, rollingBack: rollback, compiled: true)
            let tapped = try Self.verify(
                model, tokenCount: tokenCount, rollingBack: rollback, compiled: true,
                taps: Qwen4ExpDFlash2Tests.taps)

            #expect(plain.features.isEmpty)
            #expect(tapped.features.count == Qwen4ExpDFlash2Tests.taps.count)
            let plainArrays = [plain.streams, plain.merged] + plain.caches.flatMap(\.state)
            let tappedArrays = [tapped.streams, tapped.merged] + tapped.caches.flatMap(\.state)
            try #require(plainArrays.count == tappedArrays.count)
            for (index, (plain, tapped)) in zip(plainArrays, tappedArrays).enumerated() {
                #expect(
                    arrayEqual(plain, tapped).item(Bool.self),
                    "rollback \(rollback), array \(index)")
            }
        }
    }

    /// A speculative verify must accept the token the decode step would write. The kernels give
    /// that; the operations that the narrow ``Qwen4ExpTinyFixture/Build/tinyCheckpoint`` falls
    /// back to do not.
    @Test("a token has the same bits in a compiled verify and in a compiled decode step")
    func compiledVerifyHasTheBitsOfTheDecodeSteps() async throws {
        let model = try await Qwen4ExpTinyFixture.model(.quantizedBFloat16)
        let tokenCount = CompiledVerifyShape.tokenRange.upperBound
        let verify = try Self.verify(
            model, tokenCount: tokenCount, rollingBack: Self.noRollback, compiled: true)
        let cache = try Self.prefilled(model)

        for (row, token) in Self.verifyTokens.prefix(tokenCount).enumerated() {
            let step = model.model.forward(
                MLXArray([token])[.newAxis], cache: cache, compiledDecode: true)
            let merged = try #require(step.merged, "the step took the general path")
            #expect(
                arrayEqual(merged[0, 0], verify.merged[0, row]).item(Bool.self), "row \(row)")
        }
    }

    @Test(
        "a compiled verify reads the current weights",
        arguments: Qwen4ExpTinyFixture.Build.allCases)
    func compiledVerifyReadsUpdatedWeights(build: Qwen4ExpTinyFixture.Build) async throws {
        let model = try await Qwen4ExpTinyFixture.model(build)
        let tokenCount = CompiledVerifyShape.fewestTokens
        let before = try Self.verify(
            model, tokenCount: tokenCount, rollingBack: Self.noRollback, compiled: true)

        model.update(
            parameters: model.parameters().mapValues {
                $0.dtype.isFloatingPoint ? $0 * Self.weightUpdateFactor : $0
            })
        eval(model)
        let compiled = try Self.verify(
            model, tokenCount: tokenCount, rollingBack: Self.noRollback, compiled: true)
        let general = try Self.verify(
            model, tokenCount: tokenCount, rollingBack: Self.noRollback, compiled: false)

        #expect(qwen4ExpMaxDifference(compiled.streams, before.streams) > Self.tolerance)
        try Self.expectMatches(compiled, general, "after the weight update")
    }

    @Test("a verify of the model state the MTP iterator sends runs through the compiled schedule")
    func anMTPVerifyRunsThroughTheCompiledSchedule() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let cache = try Self.prefilled(model)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpVerifyKeepsSnapshotsKey] = true
        let ids = MLXArray(Array(Self.verifyTokens.prefix(CompiledVerifyShape.fewestTokens)))

        eval(model(LMInput.Text(tokens: ids[.newAxis]), cache: cache, state: state).logits)

        #expect(model.model.compiledVerifySegmentCount > 0)
    }

    @Test("a verify of more tokens than the gated delta kernel holds takes the general path")
    func aLongVerifyTakesTheGeneralPath() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()

        _ = try Self.verify(
            model, tokenCount: GatedDeltaDecodeKernel.mostTokens + 1,
            rollingBack: Self.noRollback, compiled: true)

        #expect(model.model.compiledVerifySegmentCount == 0)
    }

    @Test("a forward of several tokens that keeps no snapshots takes the general path")
    func aForwardWithoutSnapshotsTakesTheGeneralPath() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let cache = try Self.prefilled(model)
        let ids = MLXArray(Array(Self.verifyTokens.prefix(CompiledVerifyShape.fewestTokens)))

        eval(model.model.hyperStreams(ids[.newAxis], cache: cache))

        #expect(model.model.compiledVerifySegmentCount == 0)
    }

    /// The rollbacks of a verify of `tokenCount` tokens: none, then each count of rejected
    /// drafts.
    private func noRollbackThrough(_ tokenCount: Int) -> ClosedRange<Int> {
        Self.noRollback ... (tokenCount - GatedDeltaDecodeKernel.decodeTokens)
    }
}
