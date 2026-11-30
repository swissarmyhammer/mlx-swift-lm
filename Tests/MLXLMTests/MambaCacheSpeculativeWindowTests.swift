// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// A ``MambaCache`` with slots beyond the gated delta net's conv and recurrent states, whose
/// verify pass rewinds those slots through the input window of each.
@Suite("MambaCache speculative slot windows")
struct MambaCacheSpeculativeWindowTests {
    /// The slots of a cache with two extra slots, as a `qwen4_exp` PLE layer holds.
    private static let slotCount = 4

    /// The extra slot the tests rewind.
    private static let extraSlot = 2

    /// The rows of state the extra slot keeps.
    private static let stateRows = 2

    /// The tokens of the verify pass.
    private static let verifyTokens = 4

    /// The width of one row of each state.
    private static let width = 3

    /// A verify pass of ``verifyTokens`` tokens over a cache of ``slotCount`` slots: the
    /// snapshots of the gated delta net, and a window of ``stateRows`` rows of state before the
    /// tokens, then one row per token, for ``extraSlot``.
    private static func verifiedCache() -> (cache: MambaCache, window: MLXArray) {
        let cache = MambaCache(slotCount: slotCount)
        for slot in 0 ..< slotCount {
            cache[slot] = MLXArray.zeros([1, stateRows, width])
        }
        let window = MLXArray(0 ..< (stateRows + verifyTokens) * width)
            .reshaped(1, stateRows + verifyTokens, width).asType(.float32)
        cache.saveSpeculativeWindow(window, ofSlot: extraSlot, stateRows: stateRows)
        let snapshots = GatedDeltaDecodeKernel.Snapshots(
            recurrent: MLXArray.zeros([verifyTokens - 1, 1, 1, 1, 1]),
            convWindow: MLXArray.zeros([1, stateRows + verifyTokens, width]))
        cache.saveSpeculativeSnapshots(snapshots)
        cache[extraSlot] = window[0..., (-stateRows)...]
        cache.advance(verifyTokens)
        return (cache, window)
    }

    @Test("A rollback restores an extra slot to the window rows after the accepted tokens")
    func rollbackRestoresTheExtraSlot() throws {
        let (cache, window) = Self.verifiedCache()
        let rejected = 1
        #expect(cache.selectSpeculativeSlot(rollingBack: rejected))
        let accepted = Self.verifyTokens - rejected
        let restored = try #require(cache[Self.extraSlot])
        #expect(
            restored.asArray(Float.self)
                == window[0..., accepted ..< accepted + Self.stateRows].asArray(Float.self))
    }

    @Test("A rollback keeps every slot of the cache")
    func rollbackKeepsTheSlots() {
        let (cache, _) = Self.verifiedCache()
        cache.selectSpeculativeSlot(rollingBack: 2)
        #expect(cache.slotCount == Self.slotCount)
    }

    @Test("A cache of extra slots counts the slots it was made with")
    func slotCountOfANewCache() {
        #expect(MambaCache(slotCount: Self.slotCount).slotCount == Self.slotCount)
    }
}
