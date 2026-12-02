// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// A ``MambaCache`` that keeps a checkpoint before each decode step of an op after the first, so
/// that a rewind of the steps the consumer did not take restores the states after the last step
/// it took, exactly.
///
/// Each test steps a cache as a model does: every step replaces the arrays of every slot and
/// advances the cache by one token.
@Suite("MambaCache decode-step checkpoints")
struct MambaCacheStepCheckpointTests {

    /// The slots of a cache: the two gated delta net states and one extra slot, as a `qwen4_exp`
    /// PLE layer holds.
    private static let slotCount = 3

    /// The positions the cache holds before the op: the prompt.
    private static let promptLength = 7

    /// The width of each state.
    private static let width = 4

    /// The checkpoints an op of the deepest rewind keeps: one before each step but the first.
    private static let depth = MambaCache.mostStepCheckpoints

    /// The steps of the verify pass of a snapshot test.
    private static let verifyTokens = 3

    /// The rows of conv state before the tokens of the verify of a snapshot test.
    private static let convStateRows = 1

    /// The slots a cache of one checkpoint offers: the checkpoint and the state after it.
    private static let slotsOfOneCheckpoint = 2

    /// The factor each step scales a state by.
    private static let stepScale: Float = 2

    /// A cache that holds the prompt: a distinct state in each slot, at ``promptLength``.
    private static func promptCache() -> MambaCache {
        let cache = MambaCache(slotCount: slotCount)
        for slot in 0 ..< slotCount {
            cache[slot] = MLXArray((0 ..< width).map { Float(slot * width + $0) })
        }
        cache.advance(promptLength)
        return cache
    }

    /// Runs one decode step on `cache`: each slot takes a new array, and the cache advances by
    /// one token.
    private static func step(_ cache: MambaCache) {
        for slot in 0 ..< slotCount {
            if let state = cache[slot] {
                cache[slot] = state * stepScale + Float(slot + 1)
            }
        }
        cache.advance(1)
    }

    /// A cache after the prompt and `count` decode steps, with no checkpoint.
    private static func steppedCache(_ count: Int) -> MambaCache {
        let cache = promptCache()
        for _ in 0 ..< count {
            step(cache)
        }
        return cache
    }

    /// A cache after the prompt and one op of `checkpoints + 1` steps, which keeps a checkpoint
    /// before each step but the first.
    private static func checkpointedCache(checkpoints: Int) -> MambaCache {
        let cache = promptCache()
        step(cache)
        for _ in 0 ..< checkpoints {
            cache.pushStepCheckpoint()
            step(cache)
        }
        return cache
    }

    /// The values of every slot of `cache`, in slot order.
    private static func slotValues(_ cache: MambaCache) -> [[Float]] {
        (0 ..< slotCount).map { cache[$0]?.asArray(Float.self) ?? [] }
    }

    /// A verify pass of ``verifyTokens`` tokens whose snapshots `cache` keeps.
    private static func saveVerifySnapshots(on cache: MambaCache) {
        cache.saveSpeculativeSnapshots(
            GatedDeltaDecodeKernel.Snapshots(
                recurrent: MLXArray.zeros([verifyTokens - 1, 1, 1, 1, 1]),
                convWindow: MLXArray.zeros([1, convStateRows + verifyTokens, width])))
    }

    @Test(
        "a rewind restores every slot to the step it rewinds to",
        arguments: 1 ... MambaCache.mostStepCheckpoints)
    func aRewindRestoresEverySlot(rewound: Int) {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        cache.selectSpeculativeSlot(rollingBack: rewound)

        #expect(
            Self.slotValues(cache)
                == Self.slotValues(Self.steppedCache(Self.depth + 1 - rewound)))
    }

    @Test(
        "a rewind restores the offset of the step it rewinds to",
        arguments: 1 ... MambaCache.mostStepCheckpoints)
    func aRewindRestoresTheOffset(rewound: Int) {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        cache.selectSpeculativeSlot(rollingBack: rewound)

        #expect(cache.offset == Self.steppedCache(Self.depth + 1 - rewound).offset)
    }

    @Test("a second rewind rewinds further, as one rewind of both counts does")
    func aSecondRewindRewindsFurther() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        cache.selectSpeculativeSlot(rollingBack: 1)
        cache.selectSpeculativeSlot(rollingBack: 1)

        #expect(Self.slotValues(cache) == Self.slotValues(Self.steppedCache(Self.depth - 1)))
    }

    @Test("the cache offers one slot more than its checkpoints")
    func theCacheOffersOneSlotMoreThanItsCheckpoints() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        #expect(cache.speculativeSlotCount == Self.depth + 1)
    }

    @Test("a rewind past the checkpoints is refused")
    func aRewindPastTheCheckpointsIsRefused() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        #expect(!cache.selectSpeculativeSlot(rollingBack: Self.depth + 1))
    }

    @Test("a refused rewind leaves the cache as it was")
    func aRefusedRewindLeavesTheCacheAsItWas() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        cache.selectSpeculativeSlot(rollingBack: Self.depth + 1)

        #expect(Self.slotValues(cache) == Self.slotValues(Self.steppedCache(Self.depth + 1)))
    }

    @Test("checkpoints past the depth keep the newest")
    func checkpointsPastTheDepthKeepTheNewest() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth + 1)

        cache.selectSpeculativeSlot(rollingBack: Self.depth)

        #expect(Self.slotValues(cache) == Self.slotValues(Self.steppedCache(2)))
    }

    @Test("a discard releases the checkpoints")
    func aDiscardReleasesTheCheckpoints() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        cache.discardSpeculativeCheckpoint()

        #expect(cache.speculativeSlotCount == 0)
    }

    @Test("a copy holds no checkpoint")
    func aCopyHoldsNoCheckpoint() throws {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        let copy = try #require(cache.copy() as? MambaCache)

        #expect(copy.speculativeSlotCount == 0)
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

    @Test("the snapshots of a verify replace the checkpoints")
    func theSnapshotsOfAVerifyReplaceTheCheckpoints() {
        let cache = Self.checkpointedCache(checkpoints: Self.depth)

        Self.saveVerifySnapshots(on: cache)

        #expect(cache.speculativeSlotCount == Self.verifyTokens)
    }

    @Test("a checkpoint replaces the snapshots of a verify")
    func aCheckpointReplacesTheSnapshotsOfAVerify() {
        let cache = Self.promptCache()
        Self.saveVerifySnapshots(on: cache)

        cache.pushStepCheckpoint()

        #expect(cache.speculativeSlotCount == Self.slotsOfOneCheckpoint)
    }

    @Test("a cache without checkpoints offers no slot")
    func aCacheWithoutCheckpointsOffersNoSlot() {
        #expect(Self.steppedCache(1).speculativeSlotCount == 0)
    }
}
