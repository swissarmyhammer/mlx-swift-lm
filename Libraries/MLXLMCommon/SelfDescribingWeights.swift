// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// The header of a weights file that carries the configuration of its model: the container in
/// which Fermion Research publishes Neutrino-2.
///
/// The file starts with a magic of eight bytes, a little-endian `UInt64` length and a JSON header
/// of that length. The header holds the configuration of the model the weights were made from, and
/// for each tensor its name, type, shape and place in the file. A load maps the tensors where they
/// are (``mappedTensors(of:)``).
struct SelfDescribingWeights {
    /// The first bytes of a file.
    static let magic = Data("FV51MAC1".utf8)

    /// The extension of the files, which other formats have too: the magic tells them apart.
    static let fileExtension = "weights"

    /// The parts of the configuration that are not true of the file: the towers it leaves out and
    /// the quantization of the model it was made from.
    private static let foreignConfiguration = [
        "vision_config", "mtp_config", "quantization_config",
    ]

    private struct Entry: Decodable {
        let name: String
        let offset: Int
        let nbytes: Int
        let dtype: String
        let shape: [Int]

        /// The part of the model the tensor belongs to: the first component of its name.
        var part: Substring { name.prefix { $0 != "." } }
        var bytes: Range<Int> { offset ..< offset + nbytes }
    }

    private struct Entries: Decodable {
        let entries: [Entry]
    }

    /// The keys that only the header of such a file has.
    private static let configurationKey = "config"
    private static let entriesKey = "entries"

    /// The configuration of the model, a JSON object.
    let configuration: Data
    /// The bytes of the header, without the magic and the length.
    let headerByteCount: Int
    private let entries: [Entry]

    /// The bytes before the header.
    private static var prefixByteCount: Int {
        magic.count + SafetensorsHeader.lengthPrefixByteCount
    }

    /// Whether `object` is the header of such a file, and not of a safetensors file.
    static func describes(_ object: [String: Any]) -> Bool {
        object[configurationKey] is [String: Any] && object[entriesKey] is [Any]
    }

    /// Whether the file at `url` starts with the magic.
    static func isFile(_ url: URL) -> Bool {
        guard url.pathExtension == fileExtension,
            let handle = try? FileHandle(forReadingFrom: url)
        else { return false }
        defer { try? handle.close() }
        return (try? handle.read(upToCount: magic.count)) == magic
    }

    /// Parses the JSON header.
    init(json: Data) throws {
        guard let object = try JSONSerialization.jsonObject(with: json) as? [String: Any],
            var configuration = object[Self.configurationKey] as? [String: Any]
        else { throw SafetensorsHeaderError.headerNotAnObject }
        Self.foreignConfiguration.forEach { configuration[$0] = nil }
        self.configuration = try JSONSerialization.data(withJSONObject: configuration)
        entries = try JSONDecoder().decode(Entries.self, from: json).entries
            .sorted { $0.offset < $1.offset }
        headerByteCount = json.count
        let dataStart = Self.prefixByteCount + json.count
        if let entry = entries.first(where: { $0.offset < dataStart || $0.nbytes < 0 }) {
            throw SafetensorsHeaderError.malformedTensor(entry.name)
        }
    }

    /// The tensors as a safetensors header counts them, from the end of the header.
    var tensors: [SafetensorsHeader.Tensor] {
        entries.map {
            let start = UInt64($0.offset - Self.prefixByteCount - headerByteCount)
            return .init(name: $0.name, dataOffsets: start ..< start + UInt64($0.nbytes))
        }
    }

    /// `config.json` with what the header adds. A key of `config.json` wins.
    func completed(_ configuration: Data) throws -> Data {
        guard
            let stated = try JSONSerialization.jsonObject(
                with: configuration, options: .json5Allowed) as? [String: Any],
            let described = try JSONSerialization.jsonObject(with: self.configuration)
                as? [String: Any]
        else { throw SafetensorsHeaderError.headerNotAnObject }
        return try JSONSerialization.data(
            withJSONObject: described.merging(stated) { _, stated in stated })
    }
}

/// The configuration of the checkpoint in `directory`: its `config.json`, completed by a weights
/// file that describes its model itself.
package func checkpointConfiguration(in directory: URL) throws -> Data {
    let configuration = try Data(contentsOf: directory.appending(component: "config.json"))
    let described = try contentsOfModelDirectory(directory)
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
        .first(where: SelfDescribingWeights.isFile)
    guard let described else { return configuration }
    let handle = try FileHandle(forReadingFrom: described)
    defer { try? handle.close() }
    return try SafetensorsHeader.read(from: handle).selfDescription?.completed(configuration)
        ?? configuration
}

// MARK: - Mapped tensors

extension SelfDescribingWeights {
    /// The most bytes one buffer maps, unless a single tensor has more. A GPU holds a whole buffer
    /// in memory, and some Macs take none as large as the file.
    private static let mappedByteCount = 256 << 20

    /// The arrays of the tensors of the file at `url` that pass `isRead`, over the pages of the
    /// file. Nothing is copied: the arrays keep the mappings.
    ///
    /// Every pass reads the tensors whole, so the system reads the pages ahead.
    ///
    /// - Throws: ``MappedRowTableError/truncatedFile(_:)``, ``SafetensorsHeaderError``, or a
    ///   `POSIXError`.
    static func mappedTensors(of url: URL, isRead: (String) -> Bool) throws -> [String: MLXArray] {
        #if canImport(Darwin)
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let header = try SafetensorsHeader.read(from: handle).selfDescription else {
            throw SafetensorsHeaderError.headerNotAnObject
        }
        let end = header.entries.map(\.bytes.upperBound).max() ?? 0
        guard try handle.seekToEnd() >= UInt64(end) else {
            throw MappedRowTableError.truncatedFile(url)
        }
        var arrays: [String: MLXArray] = [:]
        for run in header.runs(isRead: isRead) {
            let pages = try FilePages(offset: run.bytes.lowerBound, byteCount: run.bytes.count)
            let mapping = try FileMapping(length: pages.length)
            try mapping.map(pages, of: handle.fileDescriptor, at: 0, reading: .whole)
            let region = try mapping.array(dtype: .uint8).reshaped(-1, stream: .cpu)
            for entry in run.entries {
                guard let dtype = Self.dtypes[entry.dtype],
                    entry.shape.reduce(dtype.size, *) == entry.nbytes
                else { throw SafetensorsHeaderError.malformedTensor(entry.name) }
                let start = entry.offset - pages.offset
                arrays[entry.name] = region[start ..< start + entry.nbytes, stream: .cpu]
                    .view(dtype: dtype, stream: .cpu).reshaped(entry.shape, stream: .cpu)
            }
        }
        eval(Array(arrays.values))
        return arrays
        #else
        throw CocoaError(.featureUnsupported)
        #endif
    }

    /// The tensors that pass `isRead` in runs that one buffer maps.
    ///
    /// A run has the tensors of one part only. A model that converts a whole part to its own types
    /// then lets go of the pages.
    private func runs(isRead: (String) -> Bool) -> [(bytes: Range<Int>, entries: [Entry])] {
        var runs: [(bytes: Range<Int>, entries: [Entry])] = []
        for entry in entries where entry.nbytes > 0 && isRead(entry.name) {
            if let last = runs.last, last.entries[0].part == entry.part,
                entry.bytes.upperBound - last.bytes.lowerBound <= Self.mappedByteCount
            {
                runs[runs.count - 1].bytes =
                    last.bytes.lowerBound
                    ..< max(entry.bytes.upperBound, last.bytes.upperBound)
                runs[runs.count - 1].entries.append(entry)
            } else {
                runs.append((entry.bytes, [entry]))
            }
        }
        return runs
    }

    /// The names of the element types.
    private static let dtypes: [String: DType] = [
        "<f2": .float16, "<f4": .float32, "|u1": .uint8, "|i1": .int8, "<u4": .uint32,
    ]
}
