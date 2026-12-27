// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import Testing

@Suite("The free space of a volume")
struct VolumeCapacityTests {

    /// The free space of the fixed volumes under the plain key.
    private static let plainFreeSpace = 2_000_000_000_000

    @Test("a zero under the important-usage key is not a full disk: the plain free space counts")
    func aZeroForImportantUsageIsNotAFullDisk() throws {
        let free = try #require(
            VolumeCapacity.usableFreeSpace(at: FileManager.default.temporaryDirectory) { _ in
                VolumeCapacity(importantUsage: 0, available: Self.plainFreeSpace)
            })

        #expect(free.bytes == Self.plainFreeSpace)
        #expect(free.key == .volumeAvailableCapacityKey)
    }

    @Test("a folder that is not made yet has the free space of the folder above it")
    func aFolderToBeMadeHasTheFreeSpaceOfTheFolderAboveIt() throws {
        let existing = FileManager.default.temporaryDirectory
        let missing = existing.appending(path: UUID().uuidString).appending(path: "model")

        let free = try #require(
            VolumeCapacity.usableFreeSpace(at: missing) { folder in
                #expect(folder.standardizedFileURL.path == existing.standardizedFileURL.path)
                return VolumeCapacity(importantUsage: nil, available: Self.plainFreeSpace)
            })

        #expect(free.bytes == Self.plainFreeSpace)
    }

    @Test("a volume that cannot be read has no free space to report")
    func anUnreadableVolumeReportsNothing() {
        let free = VolumeCapacity.usableFreeSpace(at: FileManager.default.temporaryDirectory) {
            _ in throw CocoaError(.fileReadUnknown)
        }

        #expect(free == nil)
    }
}
