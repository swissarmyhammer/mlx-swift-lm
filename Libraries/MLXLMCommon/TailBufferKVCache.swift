// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// The keys and values of a ``TailBufferKVCache``: a main part and a tail part.
///
/// The tail part is the full tail buffer. Only its first ``tailCount`` rows hold keys.
public struct TailBufferKVParts {
    /// The keys of the main part, `[B, H, M, D]`.
    public let keys: MLXArray
    /// The values of the main part, `[B, H, M, Dv]`.
    public let values: MLXArray
    /// The tail buffer of the keys, `[B, H, capacity, D]`, or `nil` when there is no tail.
    public let tailKeys: MLXArray?
    /// The tail buffer of the values, `[B, H, capacity, Dv]`, or `nil` when there is no tail.
    public let tailValues: MLXArray?
    /// The rows of the tail buffers that hold keys.
    public let tailCount: Int

    /// One part that holds every key and value.
    public init(keys: MLXArray, values: MLXArray) {
        self.init(keys: keys, values: values, tailKeys: nil, tailValues: nil, tailCount: 0)
    }

    public init(
        keys: MLXArray, values: MLXArray, tailKeys: MLXArray?, tailValues: MLXArray?,
        tailCount: Int
    ) {
        self.keys = keys
        self.values = values
        self.tailKeys = tailKeys
        self.tailValues = tailValues
        self.tailCount = tailCount
    }

    /// Appends the keys and values of one step to `cache`.
    ///
    /// - Parameters:
    ///   - cache: A ``TailBufferKVCache``, another cache, or `nil` for no cache.
    ///   - keys: `[B, H, L, D]`.
    ///   - values: `[B, H, L, Dv]`.
    /// - Returns: Every key and value of the cache, or of the step when there is no cache.
    public static func appending(to cache: KVCache?, keys: MLXArray, values: MLXArray) -> Self {
        switch cache {
        case let split as TailBufferKVCache:
            return split.append(keys: keys, values: values)
        case let cache?:
            let all = cache.update(keys: keys, values: values)
            return Self(keys: all.0, values: all.1)
        case nil:
            return Self(keys: keys, values: values)
        }
    }

    /// All the keys, the main part and then the tail part.
    public var count: Int { keys.dim(TailBufferKVCache.rowAxis) + tailCount }

    /// The keys and values as one array each.
    ///
    /// When the tail holds rows, this joins the two parts and thus copies every row.
    public func joined() -> (keys: MLXArray, values: MLXArray) {
        guard tailCount > 0, let tailKeys, let tailValues else { return (keys, values) }
        let axis = TailBufferKVCache.rowAxis
        return (
            concatenated([keys, tailKeys[.ellipsis, ..<tailCount, 0...]], axis: axis),
            concatenated([values, tailValues[.ellipsis, ..<tailCount, 0...]], axis: axis)
        )
    }
}

/// A K/V cache for a layer that attends over a long context.
///
/// The cache writes the rows of a short step (a decode step or a verify) into a small tail
/// buffer, and it moves the tail into the main buffer when the tail is full. The main buffer
/// thus changes once in ``tailCapacity`` tokens, and not at each token.
///
/// The reason is the write of one row into a large buffer. MLX writes in place only when no
/// other array holds the buffer. The Metal back end holds the inputs of each command buffer
/// until the GPU completes it, and the step before is usually still on the GPU when the next
/// step writes its row. MLX then copies the full buffer for each row. At 50k keys this copy
/// takes approximately 95 µs in each NemoChonk attention layer and token, and approximately
/// 1 ms in each Muse Glimmer full-attention layer at 100k keys. A copy of the tail buffer takes
/// a few µs.
///
/// A reader that reads the two parts directly gets this gain: ``GroupedDecodeAttentionKernel``
/// does. A reader that joins them (``TailBufferKVParts/joined()``) copies every row again. A long
/// prefill writes into the main buffer, thus its tail is empty and the join costs nothing.
///
/// A prompt cache file keeps the keys and values as one array each, as a `KVCacheSimple` does,
/// under the class name `MLXLMCommon.TailBufferKVCache`.
public final class TailBufferKVCache: BaseKVCache, PromptCacheRestorable {
    /// The class name of the cache in a prompt cache file.
    public override class var serializedClassName: String? { "MLXLMCommon.TailBufferKVCache" }

    /// Registers the type for prompt cache files once, on first use, so that a file saved in
    /// another process loads.
    private static let registration: Void = {
        do {
            try registerKVCacheType(TailBufferKVCache.self)
        } catch {
            MLXLogger(label: "TailBufferKVCache").error(
                "Cannot register the tail buffer KV cache: \(error)")
        }
    }()

    /// The axis of the rows in a `[B, H, rows, D]` array.
    static let rowAxis = 2

    /// The number of axes of a key or value array.
    private static let axisCount = 4

    /// The rows of the tail buffer.
    public static let tailCapacity = 256

    /// The most rows of a write into the tail. A longer write goes into the main buffer.
    public static let mostTailWriteRows = 8

    /// The arrays of a saved state: the keys and the values.
    private static let stateCount = 2

    /// The keys of the main part, exactly the rows that it holds.
    private var keys: MLXArray?
    /// The values of the main part, exactly the rows that it holds.
    private var values: MLXArray?
    /// The tail buffer of the keys, ``tailCapacity`` rows.
    private var tailKeys: MLXArray?
    /// The tail buffer of the values, ``tailCapacity`` rows.
    private var tailValues: MLXArray?
    /// The rows of the tail buffers that hold keys.
    private var tailCount = 0

    public override init() {
        _ = Self.registration
        super.init()
    }

    /// The rows of the main part.
    private var mainCount: Int { keys?.dim(Self.rowAxis) ?? 0 }

    /// Appends the keys and values of one step.
    ///
    /// - Parameters:
    ///   - keys: `[B, H, L, D]`.
    ///   - values: `[B, H, L, Dv]`.
    /// - Returns: The parts that hold every key and value of the cache.
    public func append(keys newKeys: MLXArray, values newValues: MLXArray) -> TailBufferKVParts {
        let rows = newKeys.dim(Self.rowAxis)
        if rows <= Self.mostTailWriteRows, tailCount + rows <= Self.tailCapacity,
            fitsTail(newKeys, newValues)
        {
            if tailKeys == nil {
                tailKeys = Self.tailBuffer(like: newKeys)
                tailValues = Self.tailBuffer(like: newValues)
            }
            tailKeys?[.ellipsis, tailCount ..< (tailCount + rows), 0...] = newKeys
            tailValues?[.ellipsis, tailCount ..< (tailCount + rows), 0...] = newValues
            tailCount += rows
        } else {
            keys = Self.joined(keys, tail: tailKeys, tailCount: tailCount, new: newKeys)
            values = Self.joined(values, tail: tailValues, tailCount: tailCount, new: newValues)
            tailCount = 0
        }
        offset = mainCount + tailCount
        return parts
    }

    /// The parts of the cache. With no main part, the tail rows become the main part.
    private var parts: TailBufferKVParts {
        guard let keys, let values else {
            guard let tailKeys, let tailValues else {
                preconditionFailure("the cache holds no keys")
            }
            return TailBufferKVParts(
                keys: tailKeys[.ellipsis, ..<tailCount, 0...],
                values: tailValues[.ellipsis, ..<tailCount, 0...], tailKeys: nil,
                tailValues: nil, tailCount: 0)
        }
        return TailBufferKVParts(
            keys: keys, values: values, tailKeys: tailCount > 0 ? tailKeys : nil,
            tailValues: tailCount > 0 ? tailValues : nil, tailCount: tailCount)
    }

    /// Whether the tail buffers, if they exist, take rows of the shape and dtype of `keys` and
    /// `values`.
    private func fitsTail(_ keys: MLXArray, _ values: MLXArray) -> Bool {
        guard let tailKeys, let tailValues else { return true }
        return Self.fits(keys, tailKeys) && Self.fits(values, tailValues)
    }

    /// Whether `rows` has the batch, the heads, the width and the dtype of `buffer`.
    private static func fits(_ rows: MLXArray, _ buffer: MLXArray) -> Bool {
        rows.dtype == buffer.dtype && rows.dim(0) == buffer.dim(0) && rows.dim(1) == buffer.dim(1)
            && rows.dim(-1) == buffer.dim(-1)
    }

    /// A tail buffer of ``tailCapacity`` rows for rows like `rows`.
    private static func tailBuffer(like rows: MLXArray) -> MLXArray {
        var shape = rows.shape
        shape[rowAxis] = tailCapacity
        return MLXArray.zeros(shape, dtype: rows.dtype)
    }

    /// The main part, then the rows of the tail, then `new`, as one array.
    private static func joined(
        _ main: MLXArray?, tail: MLXArray?, tailCount: Int, new: MLXArray
    ) -> MLXArray {
        var pieces: [MLXArray] = []
        if let main { pieces.append(main) }
        if tailCount > 0, let tail { pieces.append(tail[.ellipsis, ..<tailCount, 0...]) }
        pieces.append(new)
        return pieces.count == 1 ? new : concatenated(pieces, axis: rowAxis)
    }

    /// Appends the keys and values of one step.
    ///
    /// - Returns: Every key and value of the cache, each as one array. The join copies every
    ///   row when the tail holds rows; the model reads ``append(keys:values:)`` instead.
    public override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let all = append(keys: keys, values: values).joined()
        return (all.keys, all.values)
    }

    public override func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? {
        guard offset > 0 else { return nil }
        let all = parts.joined()
        return (all.keys, all.values)
    }

    public override func innerState() -> [MLXArray] {
        [keys, values, tailKeys, tailValues].compactMap { $0 }
    }

    /// The buffers of the cache. The joined ``state`` would add a copy of every row to each
    /// evaluation.
    public override var evaluationState: [MLXArray] {
        innerState()
    }

    /// The keys and the values, each as one array of ``offset`` rows, as a `KVCacheSimple`
    /// saves them. Setting it puts every row into the main part.
    public override var state: [MLXArray] {
        get {
            guard let all = currentKeyValues() else { return [] }
            return [all.keys, all.values]
        }
        set {
            precondition(
                newValue.isEmpty || newValue.count == Self.stateCount,
                "a tail buffer KV cache state holds the keys and the values")
            keys = newValue.first
            values = newValue.last
            tailKeys = nil
            tailValues = nil
            tailCount = 0
            offset = mainCount
        }
    }

    public override var isTrimmable: Bool { true }

    @discardableResult
    public override func trim(_ n: Int) -> Int {
        let trimmed = min(offset, max(0, n))
        let fromTail = min(trimmed, tailCount)
        tailCount -= fromTail
        let fromMain = trimmed - fromTail
        if fromMain > 0 {
            let kept = mainCount - fromMain
            if kept == 0 {
                keys = nil
                values = nil
            } else {
                keys = keys?[.ellipsis, ..<kept, 0...]
                values = values?[.ellipsis, ..<kept, 0...]
            }
        }
        offset = mainCount + tailCount
        return trimmed
    }

    public override func copy() -> any KVCache {
        let copy = TailBufferKVCache()
        // A new array for each buffer: a write into the tail of one cache replaces the array
        // in place, and must not reach the other cache.
        copy.keys = keys?[.ellipsis]
        copy.values = values?[.ellipsis]
        copy.tailKeys = tailKeys?[.ellipsis]
        copy.tailValues = tailValues?[.ellipsis]
        copy.tailCount = tailCount
        copy.offset = offset
        return copy
    }

    // MARK: - Prompt cache files

    /// Checks that the saved values are no arrays, or the keys and the values of the same
    /// rows, with the empty meta state of a `KVCacheSimple`.
    ///
    /// - Throws: ``KVCacheError`` when the values do not fit.
    public func validatePromptCacheRestore(state: [MLXArray], metaState: [String]) throws {
        guard metaState.isEmpty || metaState == [""] else {
            throw KVCacheError(message: "The prompt cache holds a meta state for a KV cache.")
        }
        guard !state.isEmpty else { return }
        guard state.count == Self.stateCount,
            state.allSatisfy({ $0.ndim == Self.axisCount }),
            state[0].dim(Self.rowAxis) == state[1].dim(Self.rowAxis),
            state[0].dim(0) == state[1].dim(0), state[0].dim(1) == state[1].dim(1)
        else {
            throw KVCacheError(
                message: "The prompt cache holds keys and values that do not fit together.")
        }
    }

    public func restorePromptCache(state: [MLXArray], metaState: [String]) {
        self.state = state
    }

    /// Rebuilds the cache from the values that a prompt cache file saved.
    public override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache
    {
        let cache = TailBufferKVCache()
        try cache.validatePromptCacheRestore(state: state, metaState: metaState)
        cache.restorePromptCache(state: state, metaState: metaState)
        return cache
    }
}
