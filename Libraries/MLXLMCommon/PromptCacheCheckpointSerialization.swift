// Copyright © 2026 Apple Inc.

import MLX

/// A ``PromptCacheCheckpoint`` as a prompt cache file keeps it beside the caches it was taken
/// from: a prompt cache of its own, in the same layout.
///
/// It holds only what those caches cannot give back. A cache that rewinds is not in it, and
/// neither is a sliding window that has not lost a token yet: the reader takes both from the main
/// caches of the file. The tokens are a prefix of the ledger of the main caches, thus their
/// number is enough.
// swiftlint:disable:next no_unchecked_sendable The value is immutable, and each MLXArray in it is a handle that no cache writes: preparePromptCacheSave gives new handles, and a prompt cache load evaluates the arrays it reads before it returns.
package struct SerializedPromptCacheCheckpoint: @unchecked Sendable {

    /// The start of every key of a checkpoint in a file. No key of the main caches starts with it.
    private static let reservedKeyPrefix = "__mlx_lm_checkpoint_"

    /// Ends the name of a checkpoint in a key.
    private static let nameSeparator: Character = "."

    /// The metadata keys beside those of the prompt cache layout.
    private enum MetadataKey {
        /// The number of tokens at the checkpoint.
        static let tokenCount = "token_count"

        /// The index of each saved cache among ``PromptCacheCheckpoint/leaves(of:)`` of the main
        /// caches.
        static let savedLeaves = "saved_leaves"
    }

    /// Separates the indexes of ``MetadataKey/savedLeaves``.
    private static let indexSeparator: Character = ","

    /// The arrays, in the prompt cache layout.
    let arrays: [String: MLXArray]

    /// The metadata of the prompt cache layout, and the ``MetadataKey`` entries.
    let metadata: [String: String]

    /// The start of the keys of the checkpoint `name` in a file.
    static func keyPrefix(of name: String) -> String {
        "\(reservedKeyPrefix)\(name)\(nameSeparator)"
    }

    /// Serializes a checkpoint of `caches`.
    ///
    /// - Parameters:
    ///   - checkpoint: The checkpoint.
    ///   - caches: The caches the same file holds, which moved on since the checkpoint.
    ///   - ledger: The tokens `caches` hold.
    ///   - drafterContinuation: The serialized drafter continuation of the checkpoint, or nil.
    /// - Throws: ``KVCacheError`` when the checkpoint does not belong to `caches`, or when a
    ///   cache class cannot be saved to a prompt cache.
    package init(
        _ checkpoint: PromptCacheCheckpoint, beside caches: [KVCache], holding ledger: [Int],
        drafterContinuation: SerializedMTPDrafterContinuation?
    ) throws {
        let live = PromptCacheCheckpoint.leaves(of: caches)
        guard live.count == checkpoint.copies.count, ledger.starts(with: checkpoint.tokens) else {
            throw KVCacheError(message: "The checkpoint does not belong to the prompt cache")
        }
        let copies = checkpoint.copies.enumerated().compactMap { index, saved in
            saved.fileCache.map { (index: index, cache: $0) }
        }
        let position = checkpoint.tokens.count
        let lost = copies.filter { !Self.keeps(position, in: live[$0.index]) }
        // The layout keeps no model state without a cache, thus one side always has caches.
        let saved = lost.isEmpty ? copies : lost
        let input = try preparePromptCacheSave(
            cache: saved.map(\.cache), state: checkpoint.state,
            drafterContinuation: drafterContinuation)
        arrays = input.arrays
        metadata = input.metadata.merging([
            MetadataKey.tokenCount: String(position),
            MetadataKey.savedLeaves: saved.map { String($0.index) }
                .joined(separator: String(Self.indexSeparator)),
        ]) { _, own in own }
    }

    private init(arrays: [String: MLXArray], metadata: [String: String]) {
        self.arrays = arrays
        self.metadata = metadata
    }

    /// Whether `cache` is a sliding window that still holds every token it took and stands at or
    /// past `position`, thus rewinds there, also after a trip to disk.
    private static func keeps(_ position: Int, in cache: KVCache) -> Bool {
        cache is RotatingKVCache && cache.offset >= position && cache.maxTrimCount == cache.offset
    }

    /// Restores the checkpoint of `caches`, which do not change.
    ///
    /// - Parameters:
    ///   - caches: The restored caches of the same file.
    ///   - ledger: The tokens `caches` hold.
    ///   - drafterContinuation: Restores the drafter continuation of a checkpoint at a position,
    ///     or gives nil.
    /// - Returns: The checkpoint.
    /// - Throws: ``KVCacheError`` when the saved values do not fit `caches`.
    package func restored(
        beside caches: [KVCache], holding ledger: [Int],
        drafterContinuation: (SerializedMTPDrafterContinuation?, Int) -> MTPDrafterContinuation?
    ) throws -> PromptCacheCheckpoint {
        let live = PromptCacheCheckpoint.leaves(of: caches)
        let position = metadata[MetadataKey.tokenCount].flatMap { Int($0) } ?? 0
        let indexes = (metadata[MetadataKey.savedLeaves] ?? "")
            .split(separator: Self.indexSeparator).compactMap { Int($0) }
        guard position > 0, position <= ledger.count, Set(indexes).count == indexes.count,
            indexes.allSatisfy(live.indices.contains)
        else {
            throw KVCacheError(message: "The checkpoint does not fit the prompt cache")
        }
        // A restore writes every saved value, thus a copy of the live cache is as good a template
        // as a fresh one.
        let snapshot = try restorePromptCacheSnapshot(
            arrays: arrays, metadata: metadata, into: indexes.map { live[$0].copy() })
        let stored = Dictionary(uniqueKeysWithValues: zip(indexes, snapshot.cache))
        let copies = try live.enumerated().map { index, cache in
            guard
                let saved = stored[index].map({
                    PromptCacheCheckpoint.Saved(fileCache: $0, at: position)
                }) ?? PromptCacheCheckpoint.saved(rewinding: cache, to: position)
            else {
                throw KVCacheError(message: "Cache \(index) has no state at the checkpoint")
            }
            return saved
        }
        return PromptCacheCheckpoint(
            tokens: Array(ledger.prefix(position)), copies: copies, state: snapshot.state,
            drafterContinuation: drafterContinuation(snapshot.drafterContinuation, position))
    }

    /// Removes the checkpoints from the flat arrays of a prompt cache file and reads them with
    /// the flat metadata of that file.
    ///
    /// - Parameters:
    ///   - fileArrays: The flat arrays of the file, which keep the entries of no checkpoint.
    ///   - fileMetadata: The flat metadata of the file.
    /// - Returns: The checkpoints, by name.
    static func removed(
        from fileArrays: inout [String: MLXArray], metadata fileMetadata: [String: String]
    ) -> [String: SerializedPromptCacheCheckpoint] {
        let arrays = fileArrays
        fileArrays = arrays.filter { !$0.key.hasPrefix(reservedKeyPrefix) }
        let names = fileMetadata.entries(underKeyPrefix: reservedKeyPrefix).keys.compactMap {
            $0.split(separator: nameSeparator).first.map(String.init)
        }
        return Dictionary(
            uniqueKeysWithValues: Set(names).map { name in
                let prefix = keyPrefix(of: name)
                return (
                    name,
                    SerializedPromptCacheCheckpoint(
                        arrays: arrays.entries(underKeyPrefix: prefix),
                        metadata: fileMetadata.entries(underKeyPrefix: prefix))
                )
            })
    }
}

extension PromptCacheCheckpoint.Saved {

    /// The cache that a file keeps for this value, or nil for a trim.
    fileprivate var fileCache: KVCache? {
        switch self {
        case .trim: nil
        case .copy(let copy): copy
        case .tile(let checkpoint): checkpoint.tailCache()
        }
    }

    /// The value whose ``fileCache`` is `cache`, at `position`, or nil when `cache` is a tail of
    /// another position.
    fileprivate init?(fileCache cache: KVCache, at position: Int) {
        if let tail = cache as? VarianceNormalizedKVCache {
            guard let checkpoint = tail.checkpoint(ofTailAt: position) else { return nil }
            self = .tile(checkpoint)
        } else {
            self = .copy(cache)
        }
    }
}
