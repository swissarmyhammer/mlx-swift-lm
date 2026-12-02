// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// A ``SpeculativeConvolutionCache`` that keeps a checkpoint before each decode step of an op
/// after the first, so that a trim of the steps the consumer did not take restores the states
/// after the last step it took, exactly.
///
/// Each test steps a cache as an Inkling 2 layer does: every step replaces the array of every
/// slot and advances the cache by one token.
@Suite("SpeculativeConvolutionCache decode-step checkpoints")
struct SpeculativeConvolutionCacheStepCheckpointTests {

    /// The slots of a cache: the key, value, attention and MLP convolutions of an Inkling 2
    /// layer.
    private static let slotCount = 4

    /// The rows of state each convolution keeps: its kernel less one.
    private static let stateRows = 3

    /// The width of each state row.
    private static let width = 2

    /// The positions the cache holds before the op: the prompt.
    private static let promptLength = 7

    /// The most tokens of a verify pass whose windows the cache keeps.
    private static let maximumVerifyPositions = 16

    /// The checkpoints an op of the deepest rewind keeps: one before each step but the first.
    private static let depth = MambaCache.mostStepCheckpoints

    /// The tokens of the verify pass of a window test.
    private static let verifyTokens = 3

    /// The factor each step scales a state by.
    private static let stepScale: Float = 2

    /// A cache that holds the prompt: a distinct state in each slot, at ``promptLength``.
    private static func promptCache() -> SpeculativeConvolutionCache {
        let cache = SpeculativeConvolutionCache(
            size: slotCount, maximumVerifyPositions: maximumVerifyPositions)
        let stateSize = stateRows * width
        for slot in 0 ..< slotCount {
            cache[slot] = MLXArray((0 ..< stateSize).map { Float(slot * stateSize + $0) })
                .reshaped(1, stateRows, width)
        }
        cache.advance(promptLength)
        return cache
    }

    /// Runs one decode step on `cache`: each slot takes a new array, and the cache advances by
    /// one token.
    private static func step(_ cache: SpeculativeConvolutionCache) {
        for slot in 0 ..< slotCount {
            if let state = cache[slot] {
                cache[slot] = state * stepScale + Float(slot + 1)
            }
        }
        cache.advance(1)
    }

    /// A cache after the prompt and `count` decode steps, with no checkpoint.
    private static func steppedCache(_ count: Int) -> SpeculativeConvolutionCache {
        let cache = promptCache()
        for _ in 0 ..< count {
            step(cache)
        }
        return cache
    }

    /// A cache after the prompt and one op of `checkpoints + 1` steps, which keeps a checkpoint
    /// before each step but the first.
    private static func checkpointedCache(checkpoints: Int) -> SpeculativeConvolutionCache {
        let cache = promptCache()
        step(cache)
        for _ in 0 ..< checkpoints {
            cache.pushStepCheckpoint()
            step(cache)
        }
        return cache
    }

    /// The values of every slot of `cache`, in slot order.
    private static func slotValues(_ cache: SpeculativeConvolutionCache) -> [[Float]] {
        (0 ..< slotCount).map { cache[$0]?.asArray(Float.self) ?? [] }
    }

    /// Hands `cache` the windows of a verify pass of ``verifyTokens`` tokens.
    private static func keepVerifyWindows(on cache: SpeculativeConvolutionCache) {
        cache.keepVerifyWindows(
            Array(
                repeating: MLXArray.zeros([1, stateRows + verifyTokens, width]),
                count: slotCount))
    }

    @Test(
        "a trim restores every slot to the step it rewinds to",
        arguments: 1 ... MambaCache.mostStepCheckpoints)
    func aTrimRestoresEverySlot(rewound: Int) {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        cache.trim(rewound)

        #expect(
            Self.slotValues(cache)
                == Self.slotValues(Self.steppedCache(Self.depth + 1 - rewound)))
    }

    @Test(
        "a trim restores the offset of the step it rewinds to",
        arguments: 1 ... MambaCache.mostStepCheckpoints)
    func aTrimRestoresTheOffset(rewound: Int) {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        cache.trim(rewound)

        #expect(cache.offset == Self.steppedCache(Self.depth + 1 - rewound).offset)
    }

    @Test("a trim answers the steps it rewound")
    func aTrimAnswersTheStepsItRewound() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        #expect(cache.trim(Self.depth) == Self.depth)
    }

    @Test("a second trim rewinds further, as one trim of both counts does")
    func aSecondTrimRewindsFurther() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        cache.trim(1)
        cache.trim(1)

        #expect(Self.slotValues(cache) == Self.slotValues(Self.steppedCache(Self.depth - 1)))
    }

    @Test("the cache trims as many steps as it keeps checkpoints")
    func theCacheTrimsAsManyStepsAsItKeepsCheckpoints() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        #expect(cache.maxTrimCount == Self.depth)
    }

    @Test("a trim past the checkpoints is refused")
    func aTrimPastTheCheckpointsIsRefused() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        #expect(cache.trim(Self.depth + 1) == 0)
    }

    @Test("a refused trim leaves the cache as it was")
    func aRefusedTrimLeavesTheCacheAsItWas() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        cache.trim(Self.depth + 1)

        #expect(Self.slotValues(cache) == Self.slotValues(Self.steppedCache(Self.depth + 1)))
    }

    @Test("checkpoints past the depth keep the newest")
    func checkpointsPastTheDepthKeepTheNewest() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth + 1)

        cache.trim(Self.depth)

        #expect(Self.slotValues(cache) == Self.slotValues(Self.steppedCache(2)))
    }

    @Test("a discard releases the checkpoints")
    func aDiscardReleasesTheCheckpoints() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        cache.discardStepCheckpoints()

        #expect(cache.maxTrimCount == 0)
    }

    @Test("the discard of the speculative data of a cache list releases the checkpoints")
    func theDiscardOfTheSpeculativeDataOfACacheListReleasesTheCheckpoints() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        discardSpeculativePromptCacheCheckpoints([CacheList(KVCacheSimple(), cache)])

        #expect(cache.maxTrimCount == 0)
    }

    @Test("a copy holds no checkpoint")
    func aCopyHoldsNoCheckpoint() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        #expect(cache.copy().maxTrimCount == 0)
    }

    @Test("the resident bytes leave the checkpoints out")
    func theResidentBytesLeaveTheCheckpointsOut() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        #expect(cache.residentByteCount == Self.steppedCache(Self.depth + 1).residentByteCount)
    }

    @Test("the state leaves the checkpoints out")
    func theStateLeavesTheCheckpointsOut() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        #expect(cache.state.count == Self.slotCount)
    }

    @Test("the windows of a verify replace the checkpoints")
    func theWindowsOfAVerifyReplaceTheCheckpoints() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        Self.keepVerifyWindows(on: cache)

        #expect(cache.maxTrimCount == Self.verifyTokens)
    }

    @Test("a checkpoint replaces the windows of a verify")
    func aCheckpointReplacesTheWindowsOfAVerify() {
        let cache = Self.promptCache()
        Self.keepVerifyWindows(on: cache)

        cache.pushStepCheckpoint()

        #expect(cache.maxTrimCount == 1)
    }

    @Test("a cache without checkpoints trims nothing")
    func aCacheWithoutCheckpointsTrimsNothing() {
        #expect(Self.steppedCache(1).maxTrimCount == 0)
    }
}
