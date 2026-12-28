// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import CryptoKit
import Foundation
import MLXLMCommon

/// Why a prompt cache file cannot give back the entry of a key.
enum ExecutorPromptCacheFileError: Error, Equatable {

    /// The file is not an executor prompt cache file of the format that this reader knows. The
    /// value is the format that the file names, or nil when it names none.
    case formatMismatch(String?)

    /// The file holds the cache of another model or of another session.
    case keyMismatch

    /// A token ledger of the file does not decode. The value is the metadata key of the ledger.
    case ledgerNotDecodable(String)

    /// A token ID of an entry does not fit in an Int32, thus the file cannot hold it.
    case tokenOutOfRange(Int)

    /// The restored caches do not stand at the end of the token ledger.
    case offsetMismatch(offsets: [Int], ledgerLength: Int)

    /// The file is shorter than its header says, thus a part of it is missing.
    case truncated(byteCount: UInt64, expectedByteCount: UInt64)
}

/// Writes one ``ExecutorPromptCacheEntry`` to one safetensors file and reads it back.
///
/// The file holds the caches, the model state, the two token ledgers, the uncommitted tokens, the
/// MTP drafter state and the checkpoints of the entry. The write has two steps:
/// ``prepare(_:key:report:)`` reads the caches while the caller owns them, and ``write(_:to:)``
/// writes the file later, on any task. The write goes to a partial file first and then takes the
/// real name, thus a crash never leaves a half file under the real name.
///
/// The drafter state goes in under ``MTPDrafterContinuation/reservedKeyPrefix``, beside the main
/// caches. The format name does not change with it or with the uncommitted tokens: a file
/// without the drafter keys, as the writer wrote before it kept drafter states, reads back with
/// no drafter state, and the next turn starts its drafter cold. A file without the uncommitted
/// tokens key, as the writer wrote before it kept them, reads back with no uncommitted tokens.
///
/// A checkpoint goes in as a prompt cache of its own beside the main caches
/// (``SerializedPromptCacheCheckpoint``), and only with the states that the main caches of the
/// file cannot give back. A checkpoint that cannot be written or read goes to the log, and the
/// entry goes without it.
enum ExecutorPromptCacheFile {

    /// The format that each file of this writer names.
    static let format = "executor-prompt-cache-1"

    /// The file extension. The safetensors writer selects the format from it and refuses every
    /// other extension.
    static let fileExtension = "safetensors"

    /// The marker between the name and the extension of a partial file:
    /// `<name>.partial.safetensors`.
    static let partialMarker = "partial"

    /// The metadata keys of the file.
    private enum MetadataKey {
        /// The format of the file.
        static let format = "format"

        /// The model of the key.
        static let modelID = "modelID"

        /// The session of the key.
        static let sessionID = "sessionID"

        /// The token ledger of the entry.
        static let tokens = "tokens"

        /// The whole prompt that the last pass rendered.
        static let renderTokens = "renderTokens"

        /// What the model said in the last turn, as JSON. A file without it reads back with no
        /// turn on record.
        static let committedTurn = "committedTurn"

        /// The tokens the last pass generated that the caches do not hold.
        static let uncommittedTokens = "uncommittedTokens"

        /// The bytes that the entry holds in memory.
        static let byteCount = "byteCount"
    }

    /// The names of the checkpoints of an entry in the file.
    private enum CheckpointName: String, CaseIterable {
        /// ``ExecutorPromptCacheEntry/checkpoint``.
        case message

        /// ``ExecutorPromptCacheEntry/instructionsCheckpoint``.
        case instructions

        /// The checkpoint of `entry` that goes under this name.
        func checkpoint(of entry: ExecutorPromptCacheEntry) -> PromptCacheCheckpoint? {
            switch self {
            case .message: entry.checkpoint
            case .instructions: entry.instructionsCheckpoint
            }
        }
    }

    /// Reads the caches, the model state, the ledgers, the drafter state and the checkpoints of
    /// `entry`, and makes the input of ``write(_:to:)``.
    ///
    /// The caller runs this function while it owns the caches of `entry`. The input holds new
    /// array handles and no reference to a cache, thus the caches can take more tokens before
    /// the write.
    ///
    /// - Parameters:
    ///   - entry: The entry to write.
    ///   - key: The session that the entry belongs to.
    ///   - report: Receives the log line of a drafter state or a checkpoint that cannot be
    ///     written. The file then goes without it.
    /// - Returns: The input of ``write(_:to:)``.
    /// - Throws: ``ExecutorPromptCacheFileError/tokenOutOfRange(_:)`` for a token ID that does
    ///   not fit in an Int32, or the `KVCacheError` of the prompt cache save.
    static func prepare(
        _ entry: ExecutorPromptCacheEntry, key: ExecutorPromptCacheKey,
        report: (String) -> Void = ExecutorPromptCacheLog.info
    ) throws -> PromptCacheSaveInput {
        var metadata = [
            MetadataKey.format: format,
            MetadataKey.modelID: key.modelID.rawValue,
            MetadataKey.sessionID: key.sessionID.rawValue,
            MetadataKey.tokens: try TokenLedger.encode(entry.tokens),
            MetadataKey.renderTokens: try TokenLedger.encode(entry.renderTokens),
            MetadataKey.uncommittedTokens: try TokenLedger.encode(entry.uncommittedTokens),
            MetadataKey.byteCount: String(entry.byteCount),
        ]
        if let committedTurn = entry.committedTurn {
            metadata[MetadataKey.committedTurn] = String(
                decoding: try JSONEncoder().encode(committedTurn), as: UTF8.self)
        }
        return try preparePromptCacheSave(
            cache: entry.caches, metadata: metadata, state: entry.state,
            drafterContinuation: serialized(entry.drafterState, key: key, report: report)
        ).adding(serializedCheckpoints(of: entry, key: key, report: report))
    }

    /// The serialized checkpoints of `entry`, by name.
    ///
    /// - Parameters:
    ///   - entry: The entry to write.
    ///   - key: The session that the entry belongs to.
    ///   - report: Receives the log line of a checkpoint that cannot be serialized, which the
    ///     result leaves out.
    /// - Returns: The checkpoints.
    private static func serializedCheckpoints(
        of entry: ExecutorPromptCacheEntry, key: ExecutorPromptCacheKey, report: (String) -> Void
    ) -> [String: SerializedPromptCacheCheckpoint] {
        var serializedCheckpoints: [String: SerializedPromptCacheCheckpoint] = [:]
        for name in CheckpointName.allCases {
            guard let checkpoint = name.checkpoint(of: entry) else { continue }
            do {
                serializedCheckpoints[name.rawValue] = try SerializedPromptCacheCheckpoint(
                    checkpoint, beside: entry.caches, holding: entry.tokens,
                    drafterContinuation: serialized(
                        checkpoint.drafterContinuation, key: key, report: report))
            } catch {
                report(
                    ExecutorPromptCacheReport.checkpointSpillFailureLine(
                        key: key, name: name.rawValue, error: error))
            }
        }
        return serializedCheckpoints
    }

    /// The serialized form of a drafter state of an entry.
    ///
    /// A drafter state is worth less than the main caches beside it, thus a drafter state that
    /// cannot be serialized goes to the log and the file keeps the main caches.
    ///
    /// - Parameters:
    ///   - drafterState: The drafter state of the entry or of a checkpoint, or nil.
    ///   - key: The session that the entry belongs to.
    ///   - report: Receives the log line of a drafter state that cannot be serialized.
    /// - Returns: The serialized drafter state, or nil when there is none or it cannot be
    ///   serialized.
    private static func serialized(
        _ drafterState: MTPDrafterContinuation?, key: ExecutorPromptCacheKey,
        report: (String) -> Void
    ) -> SerializedMTPDrafterContinuation? {
        guard let drafterState else { return nil }
        do {
            return try SerializedMTPDrafterContinuation(drafterState)
        } catch {
            report(ExecutorPromptCacheReport.drafterSpillFailureLine(key: key, error: error))
            return nil
        }
    }

    /// Writes a prepared entry to `url`.
    ///
    /// The function writes `<name>.partial.safetensors` beside `url` and then renames it to
    /// `url`, which replaces a file of that name. A failed write removes the partial file.
    ///
    /// - Parameters:
    ///   - input: The input that ``prepare(_:key:report:)`` made.
    ///   - url: The URL of the file.
    /// - Throws: The error of the safetensors writer, or a `POSIXError` when the rename fails.
    static func write(_ input: PromptCacheSaveInput, to url: URL) throws {
        let partialURL = partialURL(for: url)
        do {
            try writePromptCache(input, url: partialURL)
            try rename(partialURL, to: url)
        } catch {
            removeFile(at: partialURL)
            throw error
        }
    }

    /// Reads the entry of `key` from `url` into the fresh caches of the model.
    ///
    /// A file without the model or the session metadata throws
    /// ``ExecutorPromptCacheFileError/keyMismatch``, as a file of another key does. Every writer of
    /// this format wrote both keys, and a store reads only the files that its own process wrote,
    /// thus no file that a store hands out lacks them.
    ///
    /// - Parameters:
    ///   - url: The URL of the file.
    ///   - key: The session that the entry must belong to.
    ///   - templates: The fresh caches of the model, one for each layer. After a throw their
    ///     state is not defined. Discard them.
    ///   - drafter: The MTP drafter that reads the drafter state of the file, or nil. Without a
    ///     drafter the entry keeps no drafter state.
    ///   - parameters: The generation parameters of the turn, which decide the drafter caches.
    ///   - report: Receives the log line of a drafter state or a checkpoint that does not read
    ///     back. The entry then goes without it, and the main caches still read back.
    /// - Returns: The entry. Its caches are the templates, or the caches that the load made in
    ///   place of a template.
    /// - Throws: ``ExecutorPromptCacheFileError`` when the file is truncated, names another
    ///   format or another key, holds a ledger that does not decode, or holds caches that do not
    ///   stand at the end of the ledger. The error of the file system or of the prompt cache load
    ///   when the file is missing or is not a prompt cache that fits the templates.
    static func read(
        from url: URL, key: ExecutorPromptCacheKey, templates: [KVCache],
        drafter: (any ResumableMTPDrafterModel)? = nil, parameters: GenerateParameters? = nil,
        report: (String) -> Void = ExecutorPromptCacheLog.info
    ) throws -> ExecutorPromptCacheEntry {
        try SafetensorsLength.requireWholeFile(at: url)
        let snapshot = try loadPromptCacheSnapshot(url: url, into: templates)
        let metadata = snapshot.metadata
        guard metadata[MetadataKey.format] == format else {
            throw ExecutorPromptCacheFileError.formatMismatch(metadata[MetadataKey.format])
        }
        guard metadata[MetadataKey.modelID] == key.modelID.rawValue,
            metadata[MetadataKey.sessionID] == key.sessionID.rawValue
        else {
            throw ExecutorPromptCacheFileError.keyMismatch
        }
        let tokens = try TokenLedger.decode(metadata, key: MetadataKey.tokens)
        let renderTokens = try TokenLedger.decode(metadata, key: MetadataKey.renderTokens)
        let uncommittedTokens = try TokenLedger.decodeIfPresent(
            metadata, key: MetadataKey.uncommittedTokens)
        let committedTurn = try metadata[MetadataKey.committedTurn].map {
            try JSONDecoder().decode(ExecutorCommittedTurn.self, from: Data($0.utf8))
        }
        let offsets = snapshot.cache.map(\.offset)
        guard offsets.allSatisfy({ $0 == tokens.count }) else {
            throw ExecutorPromptCacheFileError.offsetMismatch(
                offsets: offsets, ledgerLength: tokens.count)
        }
        func drafterState(
            _ serialized: SerializedMTPDrafterContinuation?, at position: Int
        ) -> MTPDrafterContinuation? {
            restoredDrafterState(
                serialized, at: position, drafter: drafter, parameters: parameters, key: key,
                report: report)
        }
        func checkpoint(_ name: CheckpointName) -> PromptCacheCheckpoint? {
            do {
                return try snapshot.checkpoints[name.rawValue]?.restored(
                    beside: snapshot.cache, holding: tokens, drafterContinuation: drafterState)
            } catch {
                report(
                    ExecutorPromptCacheReport.checkpointRestoreFailureLine(
                        key: key, name: name.rawValue, error: error))
                return nil
            }
        }
        return ExecutorPromptCacheEntry(
            caches: snapshot.cache, tokens: tokens, renderTokens: renderTokens,
            committedTurn: committedTurn,
            uncommittedTokens: uncommittedTokens, state: snapshot.state,
            checkpoint: checkpoint(.message), instructionsCheckpoint: checkpoint(.instructions),
            drafterState: drafterState(snapshot.drafterContinuation, at: tokens.count))
    }

    /// The drafter state a file keeps with its caches or with a checkpoint, restored for
    /// `drafter`.
    ///
    /// - Parameters:
    ///   - serialized: The serialized drafter state of the file, or nil when the file keeps none.
    ///   - mainTokenCount: The length of the ledger of the file or of the checkpoint, where the
    ///     drafter state must stand.
    ///   - drafter: The drafter of the turn, or nil.
    ///   - parameters: The generation parameters of the turn.
    ///   - key: The session of the file.
    ///   - report: Receives the log line of a drafter state that does not read back.
    /// - Returns: The drafter state, or nil when the file keeps none, the turn has no drafter,
    ///   the drafter state does not read back, or another drafter made it or it stands at
    ///   another position. The drafter then starts cold.
    private static func restoredDrafterState(
        _ serialized: SerializedMTPDrafterContinuation?, at mainTokenCount: Int,
        drafter: (any ResumableMTPDrafterModel)?, parameters: GenerateParameters?,
        key: ExecutorPromptCacheKey, report: (String) -> Void
    ) -> MTPDrafterContinuation? {
        guard let serialized, let drafter else { return nil }
        let drafterState: MTPDrafterContinuation
        do {
            drafterState = try serialized.restored(by: drafter, parameters: parameters)
        } catch {
            report(ExecutorPromptCacheReport.drafterRestoreFailureLine(key: key, error: error))
            return nil
        }
        return drafterState.isAligned(
            withMainTokenCount: mainTokenCount, drafterID: drafter.drafterID)
            ? drafterState : nil
    }

    /// The file name of one entry of `key`.
    ///
    /// A model ID holds a `/`, thus no key string goes into a path. The name is the SHA-256
    /// digest of the model ID, a NUL and the session ID, in lowercase hexadecimal, then the
    /// generation.
    ///
    /// - Parameters:
    ///   - key: The session of the entry.
    ///   - generation: The generation of the entry, which makes each write of one key a new
    ///     name.
    /// - Returns: `<digest>-<generation>.safetensors`.
    static func fileName(for key: ExecutorPromptCacheKey, generation: UInt64) -> String {
        let keyBytes = Data("\(key.modelID.rawValue)\u{0}\(key.sessionID.rawValue)".utf8)
        let digest = SHA256.hash(data: keyBytes).map { String(format: "%02x", $0) }.joined()
        return "\(digest)-\(generation).\(fileExtension)"
    }

    /// The partial file of `url`: `<name>.partial.safetensors` in the same directory.
    ///
    /// - Parameter url: The URL of the real file.
    /// - Returns: The URL of the partial file.
    private static func partialURL(for url: URL) -> URL {
        url.deletingPathExtension()
            .appendingPathExtension(partialMarker)
            .appendingPathExtension(fileExtension)
    }

    /// Gives `source` the name `destination` in one step, and replaces a file of that name.
    ///
    /// - Parameters:
    ///   - source: The partial file.
    ///   - destination: The real file.
    /// - Throws: A `POSIXError` when the rename fails.
    private static func rename(_ source: URL, to destination: URL) throws {
        let status = Foundation.rename(
            source.path(percentEncoded: false), destination.path(percentEncoded: false))
        guard status == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }

    /// Removes a prompt cache file, when it is there: the partial file of a failed write, or a
    /// file that no session needs.
    ///
    /// A failed removal leaves a file that nobody reads, and the caller can do nothing about it.
    /// The error of a failed write is the error that the caller must see. Thus a failed removal
    /// goes to the log and is not thrown.
    ///
    /// - Parameters:
    ///   - url: The URL of the file.
    ///   - report: Receives the log line of a failed removal.
    static func removeFile(
        at url: URL, report: (String) -> Void = ExecutorPromptCacheLog.info
    ) {
        guard FileManager.default.fileExists(atPath: url.path(percentEncoded: false)) else {
            return
        }
        do {
            try FileManager.default.removeItem(at: url)
        } catch {
            report("prompt cache file cannot remove \(url.lastPathComponent): \(error)")
        }
    }
}

/// Encodes a token ledger as file metadata: the base64 text of the little-endian Int32 values.
private enum TokenLedger {

    /// The number of bytes of one token.
    private static let tokenByteCount = MemoryLayout<Int32>.size

    /// Encodes `tokens`.
    ///
    /// A token ID is an index into the vocabulary of the model, thus it never exceeds
    /// `Int32.max`. An ID that does exceed it throws, and is not silently changed.
    ///
    /// - Parameter tokens: The ledger.
    /// - Returns: The base64 text.
    /// - Throws: ``ExecutorPromptCacheFileError/tokenOutOfRange(_:)``.
    static func encode(_ tokens: [Int]) throws -> String {
        let values = try tokens.map { token in
            guard let value = Int32(exactly: token) else {
                throw ExecutorPromptCacheFileError.tokenOutOfRange(token)
            }
            return value.littleEndian
        }
        return values.withUnsafeBytes { Data($0) }.base64EncodedString()
    }

    /// Decodes the ledger under `key` of `metadata`.
    ///
    /// - Parameters:
    ///   - metadata: The user metadata of the file.
    ///   - key: The metadata key of the ledger.
    /// - Returns: The ledger.
    /// - Throws: ``ExecutorPromptCacheFileError/ledgerNotDecodable(_:)`` when the key is
    ///   missing, the text is not base64, or the bytes are not whole Int32 values.
    static func decode(_ metadata: [String: String], key: String) throws -> [Int] {
        guard let text = metadata[key], let bytes = Data(base64Encoded: text),
            bytes.count.isMultiple(of: tokenByteCount)
        else {
            throw ExecutorPromptCacheFileError.ledgerNotDecodable(key)
        }
        return bytes.withUnsafeBytes { raw in
            (0 ..< bytes.count / tokenByteCount).map { index in
                let value = raw.loadUnaligned(
                    fromByteOffset: index * tokenByteCount, as: Int32.self)
                return Int(Int32(littleEndian: value))
            }
        }
    }

    /// Decodes the ledger under `key` of `metadata`, or gives an empty ledger when the file has
    /// no metadata under `key`, as a file of an earlier writer that did not write that ledger.
    ///
    /// - Parameters:
    ///   - metadata: The user metadata of the file.
    ///   - key: The metadata key of the ledger.
    /// - Returns: The ledger, or an empty ledger when the key is missing.
    /// - Throws: ``ExecutorPromptCacheFileError/ledgerNotDecodable(_:)`` when the text is not
    ///   base64, or the bytes are not whole Int32 values.
    static func decodeIfPresent(_ metadata: [String: String], key: String) throws -> [Int] {
        guard metadata[key] != nil else { return [] }
        return try decode(metadata, key: key)
    }
}

/// Checks the length of a safetensors file against its header.
///
/// The safetensors load is lazy: it reads the header and makes an array for each tensor, and it
/// reads the tensor bytes only when the array is evaluated. A read past the end of the file at
/// that point stops the process. This check reads the header first, through
/// ``SafetensorsHeader``, thus a truncated file throws before any array is made.
private enum SafetensorsLength {

    /// Throws unless the file at `url` holds every byte that its header names.
    ///
    /// - Parameter url: The URL of the safetensors file.
    /// - Throws: ``ExecutorPromptCacheFileError/truncated(byteCount:expectedByteCount:)`` for a
    ///   short file, the error of the file system for a missing file, the error of the JSON
    ///   parser for a header that is not JSON, or ``SafetensorsHeaderError`` for a header that
    ///   is not an object or names a tensor without a valid byte range.
    static func requireWholeFile(at url: URL) throws {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let byteCount = try handle.seekToEnd()
        try handle.seek(toOffset: 0)

        let headerStart = UInt64(SafetensorsHeader.lengthPrefixByteCount)
        try require(byteCount, atLeast: headerStart)
        let headerLength = try SafetensorsHeader.readLength(from: handle)

        let dataStart = saturatingSum(headerStart, headerLength)
        try require(byteCount, atLeast: dataStart)
        let header = try SafetensorsHeader(
            json: try handle.read(upToCount: Int(headerLength)) ?? Data())
        try require(byteCount, atLeast: saturatingSum(dataStart, header.dataByteCount))
    }

    /// Throws unless the file holds `expected` bytes.
    ///
    /// - Parameters:
    ///   - byteCount: The size of the file.
    ///   - expected: The size that the file must have at least.
    /// - Throws: ``ExecutorPromptCacheFileError/truncated(byteCount:expectedByteCount:)``.
    private static func require(_ byteCount: UInt64, atLeast expected: UInt64) throws {
        guard byteCount >= expected else {
            throw ExecutorPromptCacheFileError.truncated(
                byteCount: byteCount, expectedByteCount: expected)
        }
    }

    /// The sum of two sizes, or `UInt64.max` when the sum overflows. A header of a damaged file
    /// can name any size, and no file holds `UInt64.max` bytes, thus the check then throws.
    ///
    /// - Parameters:
    ///   - lhs: The first size.
    ///   - rhs: The second size.
    /// - Returns: The sum, or `UInt64.max`.
    private static func saturatingSum(_ lhs: UInt64, _ rhs: UInt64) -> UInt64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? .max : sum
    }
}

#endif  // canImport(FoundationModels, _version: 2)
#endif  // FoundationModelsIntegration
