// Copyright © 2026 Apple Inc.

import Foundation
import MLX

#if canImport(Darwin)
import Accelerate
import Darwin
#endif

/// Where the bytes of a tensor lie in a checkpoint file.
public struct CheckpointTensorLocation: Sendable, Equatable {
    /// The safetensors file.
    public let url: URL

    /// The first byte of the tensor in the file, at any alignment.
    public let byteOffset: Int

    /// The shape of the tensor.
    public let shape: [Int]

    /// The type of its elements.
    public let dtype: DType

    /// The bytes of the tensor.
    public var byteCount: Int { shape.reduce(dtype.size, *) }
}

/// A model that reads some of its tables row by row from the mapped checkpoint files, and so
/// never holds them in memory.
///
/// The loader leaves the tensors of ``mapsRows(ofTensor:)`` out of
/// ``ModelCheckpoint/weights`` and states where they lie in ``ModelCheckpoint/mappedTensors``,
/// unless the caller asks for ``EmbeddingStoragePolicy/resident`` tables. After
/// ``BaseLanguageModel/prepareCheckpoint(_:)`` it gives the model the prepared checkpoint, to
/// make its ``MappedRowTable``s.
public protocol MappedRowTablesProviding: BaseLanguageModel {
    /// Whether the model can read the rows of the tensor from the checkpoint file.
    ///
    /// - Parameter name: The name of the tensor as stored.
    func mapsRows(ofTensor name: String) -> Bool

    /// Replaces the tables in memory with tables over the ``ModelCheckpoint/mappedTensors`` of
    /// a prepared checkpoint.
    ///
    /// - Parameter checkpoint: The checkpoint that `prepareCheckpoint(_:)` returned.
    func adoptMappedRowTables(of checkpoint: ModelCheckpoint) throws

    /// The tables the model reads from the checkpoint files.
    var mappedRowTables: [MappedRowTable] { get }
}

/// The reasons checkpoint tensors do not make a ``MappedRowTable``.
public enum MappedRowTableError: Error, Equatable, LocalizedError {
    /// The parts of the table are not split into the same row shards, or the shards of a part
    /// have rows of other types or widths.
    case mismatchedShards

    /// A tensor reaches past the end of its file.
    case truncatedFile(URL)

    public var errorDescription: String? {
        switch self {
        case .mismatchedShards:
            "The parts of a mapped table are not split into the same row shards of one row type."
        case .truncatedFile(let url):
            "\(url.path) ends before a tensor that its header names."
        }
    }
}

/// A table whose rows a lookup reads from the mapped checkpoint files.
///
/// The table has one or more parts with the same rows, such as the weight, the scales and the
/// biases of a quantized embedding, and each part is stored as row shards at any byte offset of
/// any file. One address range maps the shards of all parts, so a lookup of a part is
/// one gather, whichever shards and files its rows are in.
///
/// The CPU does the gather, which pages in only the pages that hold the rows. The GPU cannot
/// take its place: Metal makes a whole buffer resident before a command reads any of it, which
/// would read and wire the table. The gather runs on a CPU stream while the GPU runs the layers
/// that do not need the rows.
///
/// The pages are clean pages of a file. They do not count in the footprint of the process, and
/// the system takes them back under memory pressure without writing them.
///
/// - Important: Do not rewrite or truncate a checkpoint file while a table maps it.
public final class MappedRowTable {
    /// The view and the row addresses of one part.
    private struct Part {
        /// Every run of `rowBytes` bytes of the region, by page and byte in the page.
        let runs: MLXArray

        /// The address of the first row of each shard in the region.
        let shardAddresses: MLXArray

        /// The bytes of a row.
        let rowBytes: Int

        /// The type of the elements of a row.
        let dtype: DType

        /// The address of the first byte of each row, int64.
        func addresses(shards: MLXArray, rows: MLXArray) -> MLXArray {
            shardAddresses[shards] + rows * MLXArray(Int64(rowBytes))
        }
    }

    /// The bytes of a shard, in its file and in the region.
    private struct FileRange: Sendable {
        let url: URL
        let offset: Int
        let byteCount: Int
        /// The address of the first byte in the region.
        let address: Int
    }

    /// The address range over every shard.
    let region: MLXArray

    /// The mapping under ``region``.
    let mapping: FileMapping

    /// The type that the floating-point parts come out in, or `nil` for the stored one. The parts
    /// are no parameters of the model, thus an update of its parameters does not reach them.
    public var precision: DType?

    /// Whether the end of the load starts ``readAhead()``.
    var readsAhead = false

    private let parts: [Part]
    private let fileRanges: [FileRange]

    /// Maps the shards of each part of a table. It reads none of them.
    ///
    /// - Parameter parts: For each part, its shards in row order. Shard `k` has the
    ///   same number of rows in every part, and the shards of a part have rows of one width and
    ///   type.
    /// - Throws: ``MappedRowTableError``, or a `POSIXError` for a file the system does not open or
    ///   map, or a table larger than the largest buffer of the GPU.
    public init(parts: [[CheckpointTensorLocation]]) throws {
        guard let first = parts.first, !first.isEmpty,
            first.allSatisfy({ $0.shape.count == 2 && $0.shape[0] > 0 }),
            parts.allSatisfy({ part in
                part.map(\.shape.first) == first.map(\.shape.first)
                    && part.allSatisfy {
                        $0.shape.dropFirst() == part[0].shape.dropFirst()
                            && $0.dtype == part[0].dtype
                    }
            })
        else { throw MappedRowTableError.mismatchedShards }
        let shardCount = first.count

        let tensors = try MappedTensors(parts.flatMap { $0 })
        region = tensors.region
        mapping = tensors.mapping
        fileRanges = zip(parts.joined(), tensors.addresses).map {
            FileRange(url: $0.url, offset: $0.byteOffset, byteCount: $0.byteCount, address: $1)
        }
        self.parts = parts.enumerated().map { index, shards in
            let start = index * shardCount
            let rowBytes = shards[0].byteCount / shards[0].shape[0]
            return Part(
                runs: tensors.runs(of: rowBytes),
                shardAddresses: MLXArray(
                    tensors.addresses[start ..< start + shardCount].map { Int64($0) }),
                rowBytes: rowBytes, dtype: shards[0].dtype)
        }
        eval(self.parts.flatMap { [$0.runs, $0.shardAddresses] })
    }

    /// The rows of each part at `rows` of `shards`, read on the CPU.
    ///
    /// The caller keeps the numbers in range: a read past the mapping stops the process.
    ///
    /// - Parameters:
    ///   - shards: The shard of each row, int64, of a shape that broadcasts with `rows`.
    ///   - rows: The rows in their shards, int64.
    /// - Returns: For each part, an array of the broadcast shape and one more axis with the
    ///   elements of the row.
    public func callAsFunction(shards: MLXArray, rows: MLXArray) -> [MLXArray] {
        Device.withDefaultDevice(.cpu) {
            let pageSize = MLXArray(Int64(FilePages.size))
            return parts.map { part in
                let address = part.addresses(shards: shards, rows: rows)
                let page = floorDivide(address, pageSize)
                return converted(
                    part.runs[page, address - page * pageSize].view(dtype: part.dtype))
            }
        }
    }

    /// The rows of each part at `rows` of `shards`, read by several threads before this returns.
    ///
    /// A row whose page is not in memory waits for the disk, which serves many reads at a time.
    /// The threads copy the rows themselves, so rows in memory cost no more than one gather.
    ///
    /// The caller keeps the numbers in range: a read past the mapping stops the process.
    ///
    /// - Parameters:
    ///   - shards: The shard of each row, int64, of a shape that broadcasts with `rows`.
    ///   - rows: The rows in their shards, int64.
    /// - Returns: The arrays of ``callAsFunction(shards:rows:)``, read from the files.
    public func read(shards: MLXArray, rows: MLXArray) -> [MLXArray] {
        let addresses = Device.withDefaultDevice(.cpu) {
            parts.map { $0.addresses(shards: shards, rows: rows) }
        }
        eval(addresses)
        return zip(parts, addresses).map { part, addresses in
            converted(
                copyRows(at: addresses.asArray(Int64.self), of: part, shape: addresses.shape))
        }
    }

    /// The `rows` of a part in ``precision``.
    private func converted(_ rows: MLXArray) -> MLXArray {
        guard let precision, rows.dtype.isFloatingPoint else { return rows }
        return rows.asType(precision)
    }

    /// The threads of a ``read(shards:rows:)``: half of the cores, so that the app and the thread
    /// that feeds the GPU keep the others. On the 30 cores of an M5 Ultra this also reads a prompt
    /// pass from the disk faster than 8 threads or 30 do.
    private static let readerCount = max(1, ProcessInfo.processInfo.activeProcessorCount / 2)

    /// The rows of `part` that start at `addresses` of the region, as an array of `shape` and one
    /// more axis with the elements of a row.
    private func copyRows(at addresses: [Int64], of part: Part, shape: [Int]) -> MLXArray {
        let rowBytes = part.rowBytes
        // Whole pages, which the GPU takes without a copy.
        let byteCount =
            (addresses.count * rowBytes + FilePages.size - 1)
            / FilePages.size * FilePages.size
        nonisolated(unsafe) let copy = UnsafeMutableRawBufferPointer.allocate(
            byteCount: byteCount, alignment: FilePages.size)
        nonisolated(unsafe) let table = UnsafeRawBufferPointer(mapping.bytes)
        // Each thread writes rows of its own, and `concurrentPerform` returns when all are done.
        DispatchQueue.concurrentPerform(iterations: Self.readerCount) { reader in
            let first = addresses.count * reader / Self.readerCount
            let end = addresses.count * (reader + 1) / Self.readerCount
            for row in first ..< end {
                let start = Int(addresses[row])
                UnsafeMutableRawBufferPointer(rebasing: copy[(row * rowBytes)...])
                    .copyMemory(
                        from: UnsafeRawBufferPointer(rebasing: table[start ..< start + rowBytes]))
            }
        }
        return MLXArray(
            rawPointer: copy.baseAddress!, shape + [rowBytes / part.dtype.size], dtype: part.dtype
        ) {
            copy.deallocate()
        }
    }

    /// Reads the table into the file cache of the system and maps its pages, in the background.
    ///
    /// A row that no lookup has read costs a read of the disk for each part, and the first
    /// touch of a cached page costs a page fault. A prefill step of 2048 tokens touches tens of
    /// thousands of pages, so without this the GPU waits for the faults of the CPU. The pages
    /// stay clean pages that the system takes back when it needs the memory.
    ///
    /// The read-ahead does not keep the table. It holds the mapping for one chunk at a time, and
    /// ends at the next chunk when the table and the arrays over it are gone.
    ///
    /// - Returns: The work, to wait for its end.
    @discardableResult
    public func readAhead() -> DispatchWorkItem {
        let work = DispatchWorkItem { [weak mapping, fileRanges] in
            #if canImport(Darwin)
            // The disk reads all of the table before the first touch, which waits for its page.
            for (url, ranges) in Dictionary(grouping: fileRanges, by: \.url) {
                guard let file = try? FileHandle(forReadingFrom: url) else { continue }
                for chunk in ranges.lazy.flatMap({ Self.chunks(at: $0.offset, of: $0) }) {
                    guard mapping != nil else { return }
                    Self.advise(chunk, of: file)
                }
            }
            for chunk in fileRanges.lazy.flatMap({ Self.chunks(at: $0.address, of: $0) }) {
                guard let mapping else { return }
                Self.touchPages(of: chunk, in: mapping)
            }
            #endif
        }
        DispatchQueue.global(qos: .userInitiated).async(execute: work)
        return work
    }

    #if canImport(Darwin)
    /// The bytes the read-ahead asks for or touches at a time: long reads for the disk, and a
    /// short wait for the end of the work.
    private static let chunkBytes = 32 << 20

    /// The pages of `range`, whose first byte is at `start` of its file or of the region, in chunks.
    private static func chunks(at start: Int, of range: FileRange) -> [Range<Int>] {
        guard let pages = try? FilePages(offset: start, byteCount: range.byteCount) else {
            return []
        }
        let end = pages.offset + pages.length
        return stride(from: pages.offset, to: end, by: chunkBytes).map {
            $0 ..< min($0 + chunkBytes, end)
        }
    }

    /// Asks the system to read `chunk` of `file`. The faults of ``touchPages(of:in:)`` alone would
    /// read page by page.
    private static func advise(_ chunk: Range<Int>, of file: FileHandle) {
        var advice = radvisory(ra_offset: off_t(chunk.lowerBound), ra_count: Int32(chunk.count))
        _ = fcntl(file.fileDescriptor, F_RDADVISE, &advice)
    }

    /// Reads the first word of each page of `chunk`, which maps the page.
    private static func touchPages(of chunk: Range<Int>, in mapping: FileMapping) {
        withExtendedLifetime(mapping) {
            let words = UnsafeRawBufferPointer(rebasing: mapping.bytes[chunk])
                .bindMemory(to: Float.self)
            guard let start = words.baseAddress else { return }
            // Nothing uses the sum. The compiler would remove a loop of its own, but not the call.
            var sum: Float = 0
            vDSP_sve(
                start, FilePages.size / MemoryLayout<Float>.stride, &sum,
                vDSP_Length(chunk.count / FilePages.size))
        }
    }
    #endif
}

/// One address range that maps checkpoint tensors one after the other, each from the start of
/// the page that holds its first byte.
private struct MappedTensors {
    /// The addresses, over the pages of the tensors.
    let mapping: FileMapping

    /// The bytes of the range, `[pages, page size]` uint8.
    let region: MLXArray

    /// The address of the first byte of each tensor, from the start of the range.
    let addresses: [Int]

    /// - Parameter tensors: The tensors to map.
    init(_ tensors: [CheckpointTensorLocation]) throws {
        #if canImport(Darwin)
        let pages = try tensors.map {
            try FilePages(offset: $0.byteOffset, byteCount: $0.byteCount)
        }
        // A run may start at the last byte of a page and end in the next one, so the range ends
        // with a page that no tensor uses.
        let length = pages.reduce(FilePages.size) { $0 + $1.length }
        mapping = try FileMapping(length: length)
        var addresses: [Int] = []
        var files: [URL: (handle: FileHandle, byteCount: UInt64)] = [:]
        var start = 0
        for (tensor, pages) in zip(tensors, pages) {
            if files[tensor.url] == nil {
                let handle = try FileHandle(forReadingFrom: tensor.url)
                files[tensor.url] = (handle, try handle.seekToEnd())
            }
            guard let file = files[tensor.url],
                tensor.byteOffset + tensor.byteCount <= file.byteCount
            else { throw MappedRowTableError.truncatedFile(tensor.url) }
            try mapping.map(pages, of: file.handle.fileDescriptor, at: start)
            addresses.append(start + pages.leading)
            start += pages.length
        }
        region = try mapping.array(dtype: .uint8)
        self.addresses = addresses
        #else
        throw POSIXError(.ENOTSUP)
        #endif
    }

    /// Every run of `count` bytes of the range, by page and byte in the page.
    func runs(of count: Int) -> MLXArray {
        let page = region.dim(1)
        return asStrided(
            region, [region.dim(0) - 1, page, count], strides: [page, 1, 1], stream: .cpu)
    }
}
