// Copyright © 2026 Apple Inc.

import Foundation
import MLX

#if canImport(Darwin)
import Darwin
#endif

/// The whole pages of a file that hold a run of its bytes.
struct FilePages {
    /// The bytes of a page.
    static let size = Int(getpagesize())

    /// The offset of the first page in the file.
    let offset: Int

    /// The bytes of the first page before the run.
    let leading: Int

    /// The bytes of the pages.
    let length: Int

    /// The pages that hold `byteCount` bytes at `offset`.
    ///
    /// - Throws: `POSIXError`: `EINVAL` for no bytes, `EOVERFLOW` for too many.
    init(offset: Int, byteCount: Int) throws {
        guard offset >= 0, byteCount > 0 else { throw POSIXError(.EINVAL) }
        leading = offset % Self.size
        self.offset = offset - leading
        let (end, overflow) = byteCount.addingReportingOverflow(leading + Self.size - 1)
        guard !overflow else { throw POSIXError(.EOVERFLOW) }
        length = end / Self.size * Self.size
    }
}

/// A range of addresses over pages of files. Its last reference unmaps it.
///
/// The mapping only reads, and shares the pages with every process that maps the file. A private
/// mapping, which could write, would count as memory of this process as soon as a GPU reads it.
/// The arrays that ``array(dtype:)`` returns keep the mapping. Everything else that reads the pages
/// must hold the mapping for as long as it reads.
final class FileMapping: @unchecked Sendable {
    /// How the pages of a file are read.
    enum Access {
        /// In single rows. The pages beside a row are no use, so the system reads none ahead.
        case rows
        /// Whole, and soon: the system starts to read the pages at once.
        case whole
    }

    /// The bytes of the range.
    let bytes: UnsafeMutableRawBufferPointer

    #if canImport(Darwin)
    /// Throws `EOVERFLOW` for a range of `length` bytes that no buffer of the GPU can hold.
    static func checkLength(_ length: Int) throws {
        guard length <= GPU.deviceInfo().maxBufferSize else { throw POSIXError(.EOVERFLOW) }
    }

    /// Reserves `length` bytes of addresses, over which ``map(_:of:at:)`` maps files.
    ///
    /// - Throws: `POSIXError`, also for a length that ``checkLength(_:)`` refuses.
    init(length: Int) throws {
        try Self.checkLength(length)
        bytes = UnsafeMutableRawBufferPointer(
            start: try Self.mapped(nil, length, MAP_PRIVATE | MAP_ANON, -1, 0), count: length)
    }

    deinit {
        munmap(bytes.baseAddress, bytes.count)
    }

    /// Maps the pages of a file over the range.
    ///
    /// - Parameters:
    ///   - pages: The pages.
    ///   - descriptor: The open file. The mapping outlives it.
    ///   - start: The page of the range that the first of them takes.
    ///   - access: How the pages are read.
    func map(
        _ pages: FilePages, of descriptor: Int32, at start: Int, reading access: Access = .rows
    ) throws {
        let target = UnsafeMutableRawBufferPointer(rebasing: bytes[start ..< start + pages.length])
        let pointer = try Self.mapped(
            target.baseAddress, pages.length, MAP_SHARED | MAP_FIXED, descriptor,
            off_t(pages.offset))
        switch access {
        case .rows: _ = madvise(pointer, pages.length, MADV_RANDOM)
        case .whole: _ = madvise(pointer, pages.length, MADV_WILLNEED)
        }
    }

    /// The range as an array, `[pages, elements of a page]`, that keeps the mapping.
    ///
    /// - Throws: `POSIXError`: `ENOTSUP` when MLX copied the memory, which it does for memory
    ///   that Metal does not take as a buffer.
    func array(dtype: DType) throws -> MLXArray {
        guard let base = bytes.baseAddress else { throw POSIXError(.EINVAL) }
        let array = MLXArray(
            rawPointer: base, [bytes.count / FilePages.size, FilePages.size / dtype.size],
            dtype: dtype
        ) {
            withExtendedLifetime(self) {}
        }
        guard
            array.asData(access: .noCopy).data.withUnsafeBytes({ $0.baseAddress })
                == UnsafeRawPointer(base)
        else { throw POSIXError(.ENOTSUP) }
        return array
    }

    /// `mmap` for reads.
    private static func mapped(
        _ address: UnsafeMutableRawPointer?, _ length: Int, _ flags: Int32, _ descriptor: Int32,
        _ offset: off_t
    ) throws -> UnsafeMutableRawPointer {
        guard
            let pointer = mmap(
                address, length, PROT_READ, flags, descriptor, offset),
            pointer != MAP_FAILED
        else { throw POSIXError.lastError }
        return pointer
    }
    #else
    init(length: Int) throws {
        throw POSIXError(.ENOTSUP)
    }
    #endif
}

#if canImport(Darwin)
extension POSIXError {
    /// The error for the current `errno`.
    static var lastError: POSIXError {
        POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
}
#endif
