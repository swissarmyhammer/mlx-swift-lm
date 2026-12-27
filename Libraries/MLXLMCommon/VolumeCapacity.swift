// Copyright © 2026 Apple Inc.

import Foundation

/// The free space of one volume, as the file system reports it under two keys.
///
/// This is the one answer to "how many bytes can a file still take here", for a model
/// download as for a cache on disk:
///
/// ```swift
/// let free = VolumeCapacity.usableFreeSpace(at: modelFolder)?.bytes ?? 0
/// ```
///
/// Do not read `volumeAvailableCapacityForImportantUsage` alone: macOS can report zero for
/// it while the volume has terabytes free, for example in an SSH session.
public struct VolumeCapacity: Sendable {

    /// Reads the free space of the volume that holds a folder that exists.
    public typealias Reader = @Sendable (_ folder: URL) throws -> VolumeCapacity

    /// The value of `volumeAvailableCapacityForImportantUsage`: the free space for a file the
    /// system thinks important, purgeable space included. Nil when the system gives none.
    public let importantUsage: Int64?

    /// The value of `volumeAvailableCapacity`: the free space of the file system, without the
    /// purgeable space. Nil when the system gives none.
    public let available: Int?

    /// Makes a reading of its two values. A test gives a fixed volume with it.
    ///
    /// - Parameters:
    ///   - importantUsage: the value of `volumeAvailableCapacityForImportantUsage`.
    ///   - available: the value of `volumeAvailableCapacity`.
    public init(importantUsage: Int64?, available: Int?) {
        self.importantUsage = importantUsage
        self.available = available
    }

    /// The free space a caller can use, and the key it comes from.
    ///
    /// The important-usage value counts when it is positive. macOS can report zero for it,
    /// or no value, while the volume has room: in an SSH session, or after a restart, before
    /// it accounts for the purgeable space again. The plain value then counts. When neither
    /// key gives a value, there is no usable free space.
    public var usableFreeSpace: (bytes: Int, key: URLResourceKey)? {
        if let importantUsage, importantUsage > 0 {
            return (Int(clamping: importantUsage), .volumeAvailableCapacityForImportantUsageKey)
        }
        if let available {
            return (available, .volumeAvailableCapacityKey)
        }
        return importantUsage.map {
            (Int(clamping: $0), .volumeAvailableCapacityForImportantUsageKey)
        }
    }

    /// The ``usableFreeSpace`` of the volume that `url` is on, or will be on.
    ///
    /// - Parameters:
    ///   - url: a file or folder. It need not exist: see ``nearestExistingFolder(to:)``.
    ///   - reader: reads the volume. The default asks the file system.
    /// - Returns: the free space, or nil when the volume cannot be read.
    public static func usableFreeSpace(at url: URL, reading reader: Reader = read(of:)) -> (
        bytes: Int, key: URLResourceKey
    )? {
        try? reader(nearestExistingFolder(to: url)).usableFreeSpace
    }

    /// Reads the free space of the volume that holds `folder` under both keys. This is the
    /// default ``Reader``.
    ///
    /// - Parameter folder: a folder that exists.
    /// - Returns: the two values that the file system reports.
    /// - Throws: the error of the file system.
    public static func read(of folder: URL) throws -> VolumeCapacity {
        let values = try folder.resourceValues(forKeys: [
            .volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey,
        ])
        return VolumeCapacity(
            importantUsage: values.volumeAvailableCapacityForImportantUsage,
            available: values.volumeAvailableCapacity)
    }

    /// The nearest folder at or above `url` that exists, or the root of `url` when none does.
    ///
    /// A folder that is not made yet (a spool folder before its first write, the weights
    /// folder of a model before its download) has no volume to read, thus a reader reads
    /// the nearest folder above it that exists.
    ///
    /// - Parameter url: the folder whose volume a caller reads.
    /// - Returns: the folder to read.
    public static func nearestExistingFolder(to url: URL) -> URL {
        var folder = url
        while !FileManager.default.fileExists(atPath: folder.path(percentEncoded: false)),
            folder.pathComponents.count > 1
        {
            folder = folder.deletingLastPathComponent()
        }
        return folder
    }
}
