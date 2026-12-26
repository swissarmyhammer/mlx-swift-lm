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

    /// The table is larger than the largest buffer of the GPU.
    case tooLarge(bytes: Int)

    /// The system did not open or map a checkpoint file.
    case unmappable(errno: Int32)

    public var errorDescription: String? {
        switch self {
        case .mismatchedShards:
            "The parts of a mapped table are not split into the same row shards of one row type."
        case .truncatedFile(let url):
            "\(url.path) ends before a tensor that its header names."
        case .tooLarge(let bytes):
            "A mapped table of \(bytes) bytes is larger than the largest buffer of the GPU."
        case .unmappable(let code):
            "A checkpoint file cannot be mapped: \(String(cString: strerror(code)))."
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
    }

    /// The bytes of a shard, in its file and in the region.
    private struct FileRange {
        let url: URL
        let offset: Int
        let byteCount: Int
        /// The address of the first byte in the region.
        let address: Int
    }

    /// The address range over every shard. It owns the mapping.
    let region: MLXArray

    /// Whether the end of the load starts ``readAhead()``.
    var readsAhead = false

    private let parts: [Part]
    private let fileRanges: [FileRange]

    /// Maps the shards of each part of a table. It reads none of them.
    ///
    /// - Parameter parts: For each part, its shards in row order. Shard `k` has the
    ///   same number of rows in every part, and the shards of a part have rows of one width and
    ///   type.
    /// - Throws: ``MappedRowTableError``.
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

        let mapping = try Mapping(parts.flatMap { $0 })
        region = mapping.region
        fileRanges = zip(parts.joined(), mapping.addresses).map {
            FileRange(url: $0.url, offset: $0.byteOffset, byteCount: $0.byteCount, address: $1)
        }
        self.parts = parts.enumerated().map { index, shards in
            let start = index * shardCount
            let rowBytes = shards[0].byteCount / shards[0].shape[0]
            return Part(
                runs: mapping.runs(of: rowBytes),
                shardAddresses: MLXArray(
                    mapping.addresses[start ..< start + shardCount].map { Int64($0) }),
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
            let pageSize = MLXArray(Int64(MappedPages.size))
            return parts.map { part in
                let address = part.shardAddresses[shards] + rows * MLXArray(Int64(part.rowBytes))
                let page = floorDivide(address, pageSize)
                return part.runs[page, address - page * pageSize].view(dtype: part.dtype)
            }
        }
    }

    /// Reads the table into the file cache of the system and maps its pages, in the background.
    ///
    /// A row that no lookup has read costs a read of the disk for each part, and the first
    /// touch of a cached page costs a page fault. A prefill step of 2048 tokens touches tens of
    /// thousands of pages, so without this the GPU waits for the faults of the CPU. The pages
    /// stay clean pages that the system takes back when it needs the memory.
    public func readAhead() {
        #if canImport(Darwin)
        let files = Dictionary(grouping: fileRanges, by: \.url)
        let region = SendableBox(region)
        DispatchQueue.global(qos: .userInitiated).async {
            // The disk reads all of the table before the first touch, which waits for its page.
            for (url, ranges) in files {
                guard let file = try? FileHandle(forReadingFrom: url) else { continue }
                ranges.forEach { Self.readAhead($0, of: file) }
            }
            region.consume().asData(access: .noCopy).data.withUnsafeBytes { bytes in
                files.values.joined().forEach { Self.touchPages(of: $0, in: bytes) }
            }
        }
        #endif
    }

    #if canImport(Darwin)
    /// Asks the system to read `range` of `file`, in requests that it fills with long reads. The
    /// faults of ``touchPages(of:in:)`` alone would read page by page.
    private static func readAhead(_ range: FileRange, of file: FileHandle) {
        let end = range.offset + range.byteCount
        for start in stride(from: range.offset, to: end, by: MappedPages.readAheadBytes) {
            var advice = radvisory(
                ra_offset: off_t(start),
                ra_count: Int32(min(MappedPages.readAheadBytes, end - start)))
            _ = fcntl(file.fileDescriptor, F_RDADVISE, &advice)
        }
    }

    /// Reads the first word of each page of `range`, which maps the page.
    private static func touchPages(of range: FileRange, in region: UnsafeRawBufferPointer) {
        let first = range.address / MappedPages.size * MappedPages.size
        let length = MappedPages.roundedUp(range.address + range.byteCount) - first
        let words = UnsafeRawBufferPointer(rebasing: region[first ..< first + length])
            .bindMemory(to: Float.self)
        guard let start = words.baseAddress else { return }
        // Nothing uses the sum. The compiler would remove a loop of its own, but not the call.
        var sum: Float = 0
        vDSP_sve(
            start, MappedPages.size / MemoryLayout<Float>.stride, &sum,
            vDSP_Length(length / MappedPages.size))
    }
    #endif
}

/// The pages of a mapping.
private enum MappedPages {
    /// The bytes of a page.
    static let size = Int(getpagesize())

    /// The bytes one read-ahead request asks for.
    static let readAheadBytes = 32 << 20

    /// `bytes` rounded up to whole pages.
    static func roundedUp(_ bytes: Int) -> Int { (bytes + size - 1) / size * size }
}

/// One address range that maps checkpoint tensors one after the other, each from the start of
/// the page that holds its first byte.
private struct Mapping {
    /// The bytes of the range, `[pages, page size]` uint8.
    let region: MLXArray

    /// The address of the first byte of each tensor, from the start of the range.
    let addresses: [Int]

    /// - Parameter tensors: The tensors to map.
    init(_ tensors: [CheckpointTensorLocation]) throws {
        #if canImport(Darwin)
        let page = MappedPages.size
        var addresses: [Int] = []
        var length = 0
        for tensor in tensors {
            addresses.append(length + tensor.byteOffset % page)
            length = MappedPages.roundedUp(addresses[addresses.count - 1] + tensor.byteCount)
        }
        // A run may start at the last byte of a page and end in the next one, so the range ends
        // with a page that no tensor uses.
        length += page
        guard length <= GPU.deviceInfo().maxBufferSize else {
            throw MappedRowTableError.tooLarge(bytes: length)
        }
        guard
            let base = mmap(
                nil, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0),
            base != MAP_FAILED
        else { throw MappedRowTableError.unmappable(errno: errno) }
        do {
            try Self.map(tensors, at: addresses.map { base + $0 / page * page })
        } catch {
            munmap(base, length)
            throw error
        }
        region = MLXArray(rawPointer: base, [length / page, page], dtype: .uint8) {
            munmap(base, length)
        }
        // MLX copies memory that Metal does not take as a buffer.
        guard
            region.asData(access: .noCopy).data.withUnsafeBytes({ $0.baseAddress })
                == UnsafeRawPointer(base)
        else { throw MappedRowTableError.unmappable(errno: ENOTSUP) }
        self.addresses = addresses
        #else
        throw MappedRowTableError.unmappable(errno: ENOTSUP)
        #endif
    }

    #if canImport(Darwin)
    /// Maps the pages of each tensor over the reserved range.
    private static func map(
        _ tensors: [CheckpointTensorLocation], at pointers: [UnsafeMutableRawPointer]
    ) throws {
        var files: [URL: (handle: FileHandle, byteCount: UInt64)] = [:]
        defer { files.values.forEach { try? $0.handle.close() } }
        for (tensor, pointer) in zip(tensors, pointers) {
            if files[tensor.url] == nil {
                let handle = try FileHandle(forReadingFrom: tensor.url)
                files[tensor.url] = (handle, try handle.seekToEnd())
            }
            guard let file = files[tensor.url],
                tensor.byteOffset + tensor.byteCount <= file.byteCount
            else { throw MappedRowTableError.truncatedFile(tensor.url) }
            let leading = tensor.byteOffset % MappedPages.size
            let length = MappedPages.roundedUp(leading + tensor.byteCount)
            guard
                mmap(
                    pointer, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED,
                    file.handle.fileDescriptor, off_t(tensor.byteOffset - leading)) != MAP_FAILED
            else { throw MappedRowTableError.unmappable(errno: errno) }
            // A lookup reads single rows, so the pages beside a row are no use to it.
            _ = madvise(pointer, length, MADV_RANDOM)
        }
    }
    #endif

    /// Every run of `count` bytes of the range, by page and byte in the page.
    func runs(of count: Int) -> MLXArray {
        let page = region.dim(1)
        return asStrided(
            region, [region.dim(0) - 1, page, count], strides: [page, 1, 1], stream: .cpu)
    }
}
