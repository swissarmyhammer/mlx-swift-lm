// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// A verify of the tiny `qwen4_exp` model followed by a rewind of its rejected drafts leaves the
/// main cache of a run of the kept tokens only, for each count of rejected drafts: the gated
/// delta net states, the PLE conv state and n-gram context, and the attention caches.
@Suite("qwen4_exp verify rewind", .serialized)
struct Qwen4ExpVerifyRewindTests {
    /// The prompt the cache holds before the verify.
    private static let prompt: [Int32] = [1, 7, 3, 9, 2, 11, 5, 13]

    /// The tokens of the verify: the bonus token and three drafts.
    private static let verifyTokens: [Int32] = [4, 8, 6, 10]

    /// The largest difference of a recurrent state rewound from its slot and the state of a
    /// run of the kept tokens: the two run the same one-token updates, in float32.
    private static let recurrentTolerance: Float = 1e-5

    /// The cache of `model` after the prompt and a verify of `tokens`, as the MTP iterator runs
    /// it.
    private func verifiedCache(_ model: Qwen4ExpModel, tokens: ArraySlice<Int32>) throws
        -> [KVCache]
    {
        let cache = try model.newCache(parameters: nil)
        eval(model(MLXArray(Self.prompt)[.newAxis], cache: cache))
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpVerifyKeepsSnapshotsKey] = true
        let output = model(
            LMInput.Text(tokens: MLXArray(Array(tokens))[.newAxis]), cache: cache, state: state)
        eval(output.logits)
        return cache
    }

    @Test("A verify rewound by each count of rejected drafts holds the cache of the kept tokens")
    func rewoundVerifyMatchesARunOfTheKeptTokens() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        for rollback in 1 ..< Self.verifyTokens.count {
            let rewound = try verifiedCache(model, tokens: Self.verifyTokens[...])
            #expect(rewindSpeculativePromptCache(rewound, numTokens: rollback) == rollback)
            let kept = try verifiedCache(
                model, tokens: Self.verifyTokens.dropLast(rollback))

            #expect(rewound.map(\.offset) == kept.map(\.offset), "rollback \(rollback)")
            for (layer, (got, expected)) in zip(rewound, kept).enumerated() {
                let gotStates = got.state
                let expectedStates = expected.state
                try #require(gotStates.count == expectedStates.count, "layer \(layer)")
                for (gotState, expectedState) in zip(gotStates, expectedStates) {
                    let gap = qwen4ExpMaxDifference(gotState, expectedState.asType(.float32))
                    #expect(
                        gap <= Self.recurrentTolerance, "rollback \(rollback) layer \(layer)")
                }
            }
        }
    }

    @Test("The model rewinds a verify of the most drafts the gated delta kernel holds")
    func rewindDepth() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        #expect(model.maximumNativeTargetCacheRewind == GatedDeltaDecodeKernel.mostRewoundTokens)
    }

    @Test("A linear layer's cache keeps verify snapshot slots")
    func linearCachesAreMambaCaches() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let linear = try model.newCache(parameters: nil).filter { !($0 is CacheList) }
        #expect(!linear.isEmpty)
        #expect(linear.allSatisfy { $0 is MambaCache })
    }
}
