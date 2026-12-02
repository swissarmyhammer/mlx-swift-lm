// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// How many positions a cache can append and still rewind them, the answer of
/// ``KVCache/isTrimmable(after:)`` for every count at once.
public enum RemoteRewindLimit: Codable, Sendable, Hashable {

    /// The cache rewinds after any number of appended positions.
    case always

    /// The cache rewinds after at most this many appended positions.
    case within(Int)

    /// The cache cannot rewind, even before it appends.
    case never

    /// The largest count a probe asks about. A cache that still rewinds after this many
    /// positions rewinds after any count.
    static let probeLimit = Int(Int32.max)

    /// Each step of the binary search halves the counts still open.
    private static let bisection = 2

    /// The answer of ``KVCache/isTrimmable(after:)`` for `positions`.
    ///
    /// - Parameter positions: The positions the cache would append.
    /// - Returns: `true` when the cache could still rewind after them.
    public func allows(_ positions: Int) -> Bool {
        guard positions >= 0 else { return false }
        switch self {
        case .always: return true
        case .within(let limit): return positions <= limit
        case .never: return false
        }
    }

    /// The limit of a cache that holds the caches of this limit and of `other`: the largest count
    /// both accept.
    ///
    /// - Parameter other: The other limit.
    /// - Returns: The limit.
    func intersection(_ other: RemoteRewindLimit) -> RemoteRewindLimit {
        switch (self, other) {
        case (.never, _), (_, .never): .never
        case (.always, let limit), (let limit, .always): limit
        case (.within(let limit), .within(let otherLimit)): .within(Swift.min(limit, otherLimit))
        }
    }

    /// The limit of `caches`: the largest count each of them accepts.
    ///
    /// ``KVCache/isTrimmable(after:)`` holds up to some count and fails past it, thus a binary
    /// search finds that count.
    ///
    /// - Parameter caches: The cache of each layer.
    init(of caches: [any KVCache]) {
        let accepts = { (positions: Int) in caches.allSatisfy { $0.isTrimmable(after: positions) } }
        guard accepts(0) else {
            self = .never
            return
        }
        guard !accepts(Self.probeLimit) else {
            self = .always
            return
        }
        var (accepted, refused) = (0, Self.probeLimit)
        while refused - accepted > 1 {
            let middle = accepted + (refused - accepted) / Self.bisection
            if accepts(middle) {
                accepted = middle
            } else {
                refused = middle
            }
        }
        self = .within(accepted)
    }
}

/// The state of the caches of one handle, which every op that changes them returns.
///
/// ``RemoteKVCache`` mirrors it, so each read of the cache answers without a round trip.
public struct RemoteCacheStatus: Codable, Sendable, Hashable {

    /// The positions the cache holds: ``KVCache/offset``.
    public let offset: Int

    /// The smallest window of the caches, or nil when none is bounded: ``KVCache/maxSize``.
    public let maxSize: Int?

    /// The most positions any layer evicted: ``KVCache/evictedTokenCount``.
    public let evictedTokenCount: Int

    /// Whether every layer can trim: ``KVCache/isTrimmable``.
    public let isTrimmable: Bool

    /// The most positions every layer can rewind exactly: ``KVCache/maxTrimCount``.
    public let maxTrimCount: Int

    /// The answer of ``KVCache/isTrimmable(after:)``.
    public let rewindLimit: RemoteRewindLimit

    /// Whether some layer cannot rewind or can stop being able to, as a recurrent or a
    /// sliding-window layer does. The prompt cache then copies the cache to keep a position,
    /// rather than trim back to it.
    public let canLoseRewind: Bool

    /// The bytes the caches hold on the worker: ``KVCache/residentByteCount``.
    public let residentByteCount: Int

    /// Whether the caches carry a ``RemoteKVCacheQuantization`` that has a layer still to
    /// convert, which the next ``RemoteModelOp/quantize(_:)`` after its compression start
    /// converts. False for a cache of no quantization, and once every layer converted.
    public let awaitsQuantization: Bool

    /// How many positions one ``RemoteModelOp/decode(_:)`` may append and still rewind all but
    /// its first step. A recurrent or speculative convolution layer, whose state cannot rewind
    /// the steps of a decode, rewinds them through the checkpoint the worker keeps before each
    /// step after the first, thus such a cache allows one position more than its checkpoints,
    /// within the limit of its other layers. On a cache of no such layer it is ``rewindLimit``.
    ///
    /// A worker older than ``RemoteModelProtocol/decodeRewindVersion`` does not send it; its
    /// status decodes with ``rewindLimit`` in its place.
    public let decodeRewindLimit: RemoteRewindLimit

    /// Makes a status.
    ///
    /// - Parameters:
    ///   - offset: The positions the cache holds.
    ///   - maxSize: The smallest window of the caches, or nil.
    ///   - evictedTokenCount: The most positions any layer evicted.
    ///   - isTrimmable: Whether every layer can trim.
    ///   - maxTrimCount: The most positions every layer can rewind exactly.
    ///   - rewindLimit: How many positions the cache can append and still rewind.
    ///   - canLoseRewind: Whether some layer cannot rewind or can stop being able to.
    ///   - residentByteCount: The bytes the caches hold on the worker.
    ///   - awaitsQuantization: Whether the quantization of the caches has a layer to convert.
    ///   - decodeRewindLimit: How many positions one decode op may append and still rewind all
    ///     but its first step, or nil for `rewindLimit`.
    public init(
        offset: Int, maxSize: Int?, evictedTokenCount: Int, isTrimmable: Bool, maxTrimCount: Int,
        rewindLimit: RemoteRewindLimit, canLoseRewind: Bool, residentByteCount: Int,
        awaitsQuantization: Bool = false, decodeRewindLimit: RemoteRewindLimit? = nil
    ) {
        self.offset = offset
        self.maxSize = maxSize
        self.evictedTokenCount = evictedTokenCount
        self.isTrimmable = isTrimmable
        self.maxTrimCount = maxTrimCount
        self.rewindLimit = rewindLimit
        self.canLoseRewind = canLoseRewind
        self.residentByteCount = residentByteCount
        self.awaitsQuantization = awaitsQuantization
        self.decodeRewindLimit = decodeRewindLimit ?? rewindLimit
    }

    /// Decodes a status, also one of a worker older than
    /// ``RemoteModelProtocol/decodeRewindVersion``, which sends no ``decodeRewindLimit``.
    ///
    /// - Parameter decoder: The decoder.
    /// - Throws: The error of the decoder.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            offset: try container.decode(Int.self, forKey: .offset),
            maxSize: try container.decodeIfPresent(Int.self, forKey: .maxSize),
            evictedTokenCount: try container.decode(Int.self, forKey: .evictedTokenCount),
            isTrimmable: try container.decode(Bool.self, forKey: .isTrimmable),
            maxTrimCount: try container.decode(Int.self, forKey: .maxTrimCount),
            rewindLimit: try container.decode(RemoteRewindLimit.self, forKey: .rewindLimit),
            canLoseRewind: try container.decode(Bool.self, forKey: .canLoseRewind),
            residentByteCount: try container.decode(Int.self, forKey: .residentByteCount),
            awaitsQuantization: try container.decode(Bool.self, forKey: .awaitsQuantization),
            decodeRewindLimit: try container.decodeIfPresent(
                RemoteRewindLimit.self, forKey: .decodeRewindLimit))
    }

    /// The status of `caches`, the cache of each layer of one handle, as a worker reports it.
    ///
    /// - Parameters:
    ///   - caches: The cache of each layer, as ``LanguageModel/newCache(parameters:)`` made
    ///     them.
    ///   - awaitsQuantization: Whether the quantization of the caches has a layer to convert.
    public init(describing caches: [any KVCache], awaitsQuantization: Bool = false) {
        let rewindLimit = RemoteRewindLimit(of: caches)
        self.init(
            offset: caches.first?.offset ?? 0,
            maxSize: caches.compactMap(\.maxSize).min(),
            evictedTokenCount: KVCacheTree.maxEvictedTokenCount(in: caches),
            isTrimmable: canTrimPromptCache(caches),
            maxTrimCount: caches.map(\.maxTrimCount).min() ?? 0,
            rewindLimit: rewindLimit,
            canLoseRewind: PromptCacheCheckpoint.applies(to: caches),
            residentByteCount: caches.reduce(0) { $0 + $1.residentByteCount },
            awaitsQuantization: awaitsQuantization,
            decodeRewindLimit: Self.decodeRewindLimit(of: caches, rewindLimit: rewindLimit))
    }

    /// How many positions one decode op on `caches` may append and still rewind all but its
    /// first step: a cache that keeps decode-step checkpoints
    /// (``ArraysCache/keepingStepCheckpoints(_:)``) keeps one before each step after the first,
    /// up to ``MambaCache/mostStepCheckpoints``, and every other cache rewinds as it rewinds any
    /// positions.
    ///
    /// - Parameters:
    ///   - caches: The cache of each layer.
    ///   - rewindLimit: The rewind limit of `caches`, which a cache of no such layer keeps.
    /// - Returns: The limit.
    private static func decodeRewindLimit(
        of caches: [any KVCache], rewindLimit: RemoteRewindLimit
    ) -> RemoteRewindLimit {
        let keepsCheckpoints = KVCacheTree.leaves(in: caches).contains {
            ArraysCache.keepingStepCheckpoints($0.cache) != nil
        }
        guard keepsCheckpoints else { return rewindLimit }
        return stepRewindLimit(of: caches, isLayerList: true)
    }

    /// The decode rewind limit of `caches`: the limit every one of them accepts.
    ///
    /// A cache that keeps decode-step checkpoints rewinds the steps of an op when the rewind
    /// reaches it: one that rewinds them by a trim (a ``SpeculativeConvolutionCache``) anywhere,
    /// and one that rewinds them through its slots (a ``MambaCache``) only as an entry of the
    /// layer list itself, which ``rewindSpeculativePromptCache(_:numTokens:)`` walks. Every
    /// other cache, a ``CacheList`` of no such cache too, rewinds as it rewinds any positions.
    ///
    /// - Parameters:
    ///   - caches: The caches.
    ///   - isLayerList: Whether `caches` is the cache of each layer, rather than the children of
    ///     a ``CacheList``.
    /// - Returns: The limit.
    private static func stepRewindLimit(of caches: [any KVCache], isLayerList: Bool)
        -> RemoteRewindLimit
    {
        caches.map { entry in
            if let checkpointing = ArraysCache.keepingStepCheckpoints(entry),
                isLayerList || checkpointing.rewindsStepsByTrim
            {
                return .within(MambaCache.mostStepCheckpoints + 1)
            }
            if let list = entry as? CacheList {
                return stepRewindLimit(of: list.children, isLayerList: false)
            }
            return RemoteRewindLimit(of: [entry])
        }
        .reduce(.always) { $0.intersection($1) }
    }

    /// This status with `bytes` more on the worker, which state beside the caches holds, such
    /// as the drafter state of rank 0.
    ///
    /// - Parameter bytes: The bytes to add.
    /// - Returns: The status.
    func addingResidentBytes(_ bytes: Int) -> RemoteCacheStatus {
        RemoteCacheStatus(
            offset: offset, maxSize: maxSize, evictedTokenCount: evictedTokenCount,
            isTrimmable: isTrimmable, maxTrimCount: maxTrimCount, rewindLimit: rewindLimit,
            canLoseRewind: canLoseRewind, residentByteCount: residentByteCount + bytes,
            awaitsQuantization: awaitsQuantization, decodeRewindLimit: decodeRewindLimit)
    }
}

/// The element type of ``RemoteLogits``.
public enum RemoteLogitsElementType: String, Codable, Sendable, CaseIterable {
    /// Four-byte IEEE floats.
    case float32

    /// Two-byte IEEE floats.
    case float16

    /// Two-byte brain floats.
    case bfloat16

    /// The MLX element type.
    var dtype: DType {
        switch self {
        case .float32: .float32
        case .float16: .float16
        case .bfloat16: .bfloat16
        }
    }

    /// The type of `dtype`, which logits of any other type convert to.
    init(_ dtype: DType) {
        switch dtype {
        case .float16: self = .float16
        case .bfloat16: self = .bfloat16
        default: self = .float32
        }
    }
}

/// The logits of a forward, as the bytes of a row-major array.
///
/// The bytes keep the element type the model computed, so the app samples from exactly the
/// values a local model would give it.
public struct RemoteLogits: Codable, Sendable, Hashable {

    /// The shape of the logits, `[1, positions, vocabulary]`.
    public let shape: [Int]

    /// The element type of ``bytes``.
    public let elementType: RemoteLogitsElementType

    /// The elements, row-major and contiguous.
    public let bytes: Data

    /// Makes logits of their bytes.
    ///
    /// - Parameters:
    ///   - shape: The shape of the logits.
    ///   - elementType: The element type of `bytes`.
    ///   - bytes: The elements, row-major and contiguous.
    public init(shape: [Int], elementType: RemoteLogitsElementType, bytes: Data) {
        self.shape = shape
        self.elementType = elementType
        self.bytes = bytes
    }

    /// The logits of `array`, as a worker sends them. It evaluates `array`.
    ///
    /// An element type other than float32, float16 or bfloat16 converts to float32.
    ///
    /// - Parameter array: The logits of a forward.
    public init(_ array: MLXArray) {
        let elementType = RemoteLogitsElementType(array.dtype)
        let converted = array.dtype == elementType.dtype ? array : array.asType(elementType.dtype)
        self.init(
            shape: converted.shape, elementType: elementType,
            bytes: converted.asData(access: .copy).data)
    }

    /// The logits as an array, as the app samples them.
    ///
    /// - Returns: The array.
    /// - Throws: ``RemoteModelProtocolError/logitsByteCount(expected:found:)`` when the bytes
    ///   do not fill the shape.
    public func array() throws -> MLXArray {
        let expected = shape.reduce(1, *) * elementType.dtype.size
        guard bytes.count == expected else {
            throw RemoteModelProtocolError.logitsByteCount(expected: expected, found: bytes.count)
        }
        return MLXArray(bytes, shape, dtype: elementType.dtype)
    }
}
