// Copyright © 2026 Apple Inc.

import Foundation
import MLX

#if canImport(Darwin)
import Darwin
#endif

/// The whole pages of a file that hold a run of its bytes, and how to map them.
///
/// Every mapping is private, and expects reads of single rows: the system reads no pages ahead.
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

    #if canImport(Darwin)
    /// Throws `EOVERFLOW` for a mapping of `length` bytes that no buffer of the GPU can hold.
    static func checkBufferLength(_ length: Int) throws {
        guard length <= GPU.deviceInfo().maxBufferSize else { throw POSIXError(.EOVERFLOW) }
    }

    /// Reserves `length` bytes of addresses, over which ``map(_:at:)`` can map files.
    static func reserve(_ length: Int) throws -> UnsafeMutableRawPointer {
        try mapped(nil, length, MAP_PRIVATE | MAP_ANON, -1, 0)
    }

    /// Maps the pages.
    ///
    /// - Parameters:
    ///   - descriptor: The open file. The mapping outlives it.
    ///   - address: The page of a reserved range to map over, or `nil` for a new range.
    /// - Returns: The address of the first page.
    @discardableResult
    func map(_ descriptor: Int32, at address: UnsafeMutableRawPointer? = nil) throws
        -> UnsafeMutableRawPointer
    {
        let pointer = try Self.mapped(
            address, length, address == nil ? MAP_PRIVATE : MAP_PRIVATE | MAP_FIXED, descriptor,
            off_t(offset))
        // A lookup reads single rows, so the pages beside a row are no use to it.
        _ = madvise(pointer, length, MADV_RANDOM)
        return pointer
    }

    /// The pages of a mapping as an array, `[pages, elements of a page]`, that owns the mapping.
    ///
    /// - Throws: `POSIXError`: `ENOTSUP` when MLX copied the memory, which it does for memory
    ///   that Metal does not take as a buffer. The mapping is then gone.
    static func array(owning pointer: UnsafeMutableRawPointer, length: Int, dtype: DType) throws
        -> MLXArray
    {
        let array = MLXArray(
            rawPointer: pointer, [length / size, size / dtype.size], dtype: dtype
        ) {
            munmap(pointer, length)
        }
        guard
            array.asData(access: .noCopy).data.withUnsafeBytes({ $0.baseAddress })
                == UnsafeRawPointer(pointer)
        else { throw POSIXError(.ENOTSUP) }
        return array
    }

    /// `mmap` for reads and private writes.
    private static func mapped(
        _ address: UnsafeMutableRawPointer?, _ length: Int, _ flags: Int32, _ descriptor: Int32,
        _ offset: off_t
    ) throws -> UnsafeMutableRawPointer {
        guard
            let pointer = mmap(
                address, length, PROT_READ | PROT_WRITE, flags, descriptor, offset),
            pointer != MAP_FAILED
        else { throw POSIXError.lastError }
        return pointer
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
