// Copyright © 2026 Apple Inc.

import MLX

/// State that a cache keeps and that no token reads, as the compressor rows of the DeepSeek-V4
/// cache or the block storage of the qwen4_exp indexer.
///
/// Each forward pass chains a lazy sum of its keys onto the state, so the arrays of each pass stay
/// alive until something evaluates the state. A cache under test holds one, gives it each update,
/// and names ``array`` in its evaluation state.
public final class UnreadCacheState {

    /// The state.
    public private(set) var array = MLXArray(Float(0))

    /// The most forward passes that the state held as an open graph at one time.
    public private(set) var longestOpenChain = 0

    /// The forward passes since the state was last evaluated.
    private var openChain = 0

    public init() {}

    /// Chains the keys of one forward pass onto the state.
    public func add(_ keys: MLXArray) {
        openChain = isSettled ? 1 : openChain + 1
        longestOpenChain = max(longestOpenChain, openChain)
        array = array + keys.sum()
    }

    /// Whether the state is computed, once the GPU finished the work it has.
    public var isSettled: Bool {
        Stream.defaultStream.synchronize()
        return array.isAvailable
    }
}
