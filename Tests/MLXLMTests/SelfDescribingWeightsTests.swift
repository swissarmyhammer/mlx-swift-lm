// Copyright © 2026 Apple Inc.

#if canImport(Darwin)
import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension SelfDescribingWeights {
    /// Writes `tensors` in the container, 64 bytes apart, with `configuration` in the header.
    static func write(
        _ tensors: [String: MLXArray], configuration: String, to url: URL
    ) throws {
        let dataStart = 1 << 20
        let types: [DType: String] = [
            .float16: "<f2", .float32: "<f4", .uint8: "|u1", .int8: "|i1", .uint32: "<u4",
        ]
        var data = Data()
        let entries = try tensors.sorted { $0.key < $1.key }.map { name, tensor in
            data.append(Data(count: -data.count & 63))
            let bytes = tensor.asData(access: .copy).data
            defer { data.append(bytes) }
            return [
                "name": name, "offset": dataStart + data.count, "nbytes": bytes.count,
                "dtype": try #require(types[tensor.dtype]), "shape": tensor.shape,
            ] as [String: Any]
        }
        let header = try JSONSerialization.data(withJSONObject: [
            "format": "test", "entries": entries,
            "config": try JSONSerialization.jsonObject(with: Data(configuration.utf8)),
        ])
        var file = magic
        withUnsafeBytes(of: UInt64(header.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(header)
        file.append(Data(count: dataStart - file.count))
        file.append(data)
        try file.write(to: url)
    }
}

/// A weights file that carries the configuration of its model.
struct SelfDescribingWeightsTests {
    private static let configuration = """
        {
          "model_type": "source", "text_config": {"hidden_size": 8},
          "vision_config": {}, "mtp_config": {}, "quantization_config": {"bits": 4}
        }
        """

    private let tensors: [String: MLXArray] = [
        "L00.codes": MLXArray((0 ..< 200).map { UInt8($0) }, [10, 20]),
        "L00.scales": MLXArray([0.5, 1.5, -2] as [Float]).asType(.float16),
        "L01.offsets": MLXArray([7, 1 << 31] as [UInt32], [2, 1]),
        "lut": MLXArray([-3, 4] as [Int8]),
        "side.weight": MLXArray([1.25, -8] as [Float]),
    ]

    /// Calls `body` with a directory that holds such a file and a `config.json`.
    private func withDirectory(_ body: (_ directory: URL, _ file: URL) throws -> Void) throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "self-describing-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"model_type": "packed"}"#.utf8)
            .write(to: directory.appending(component: "config.json"))
        let file = directory.appending(component: "tiny-mac.weights")
        try SelfDescribingWeights.write(tensors, configuration: Self.configuration, to: file)
        try body(directory, file)
    }

    @Test("The header states the tensors and the size of the file")
    func header() throws {
        try withDirectory { _, file in
            let handle = try FileHandle(forReadingFrom: file)
            defer { try? handle.close() }
            let header = try SafetensorsHeader.read(from: handle)
            #expect(Set(header.tensors.map(\.name)) == Set(tensors.keys))
            for tensor in header.tensors {
                #expect(tensor.dataOffsets.count == tensors[tensor.name]?.nbytes)
            }
            #expect(try handle.seekToEnd() == UInt64(header.fileByteCount))
        }
    }

    @Test("The first bytes of the file say where its header is")
    func headerRange() throws {
        try withDirectory { _, file in
            let bytes = try Data(contentsOf: file)
            let prefix = bytes.prefix(SafetensorsHeader.maximumPrefixByteCount)
            let header = try SafetensorsHeader(
                json: bytes[SafetensorsHeader.headerRange(prefix: prefix)])
            #expect(header.configuration != nil)
            #expect(header.fileByteCount == bytes.count)
        }
    }

    @Test(
        "A repository has its weights in safetensors files or in a file for Macs",
        arguments: [
            ("model-00001-of-00002.safetensors", true), ("tiny-mac.weights", true),
            ("tiny-server.weights", false), ("config.json", false),
        ])
    func weightFiles(name: String, isWeights: Bool) {
        #expect(CheckpointManifest.isWeightFile(name) == isWeights)
    }

    @Test("The file completes config.json, without the parts the file does not have")
    func configuration() throws {
        try withDirectory { directory, _ in
            let expected: NSDictionary = [
                "model_type": "packed", "text_config": ["hidden_size": 8],
            ]
            for data in [
                try checkpointConfiguration(in: directory),
                try CheckpointManifest(modelDirectory: directory).configuration,
            ] {
                #expect(try JSONSerialization.jsonObject(with: data) as? NSDictionary == expected)
            }
        }
    }

    @Test("A load maps the tensors, and leaves out what the model does not read")
    func load() throws {
        try withDirectory { directory, file in
            #expect(try WeightFileListing(modelDirectory: directory).all() == ["tiny-mac.weights"])
            let loaded = try loadModelCheckpoint(
                urls: [file], evaluation: .atLoad, leavesUnread: { _, _ in false },
                isRead: { $0 != "lut" }
            ).weights
            #expect(Set(loaded.keys) == Set(tensors.keys).subtracting(["lut"]))
            for (name, tensor) in loaded {
                let expected = try #require(tensors[name])
                #expect(tensor.dtype == expected.dtype)
                #expect(tensor.shape == expected.shape)
                #expect(tensor.asData().data == expected.asData().data)
            }
            // The tensors of a part are views of one buffer. Another part has its own.
            func bytes(_ names: String...) throws -> Int {
                Memory.bufferSize(try names.map { try #require(loaded[$0]) })
            }
            #expect(try bytes("L00.codes", "L00.scales") == bytes("L00.codes"))
            #expect(try bytes("L00.codes", "side.weight") > bytes("L00.codes"))
        }
    }

    @Test("A file that ends before its last tensor does not load")
    func truncated() throws {
        try withDirectory { _, file in
            let handle = try FileHandle(forUpdating: file)
            try handle.truncate(atOffset: handle.seekToEnd() - 1)
            try handle.close()
            #expect(throws: MappedRowTableError.truncatedFile(file)) {
                try SelfDescribingWeights.mappedTensors(of: file) { _ in true }
            }
        }
    }

    @Test("A tensor whose shape or type does not fit its bytes does not load")
    func malformed() throws {
        func header(dtype: String, offset: Int = 4096) -> Data {
            Data(
                """
                {"config": {}, "entries": [{"name": "a", "offset": \(offset), "nbytes": 4,
                 "dtype": "\(dtype)", "shape": [2]}]}
                """.utf8)
        }
        #expect(throws: SafetensorsHeaderError.malformedTensor("a")) {
            try SafetensorsHeader(json: header(dtype: "<f2", offset: 8))
        }
        try withDirectory { directory, _ in
            for dtype in ["<f4", "<c8"] {
                let json = header(dtype: dtype)
                var data = SelfDescribingWeights.magic
                withUnsafeBytes(of: UInt64(json.count).littleEndian) { data.append(contentsOf: $0) }
                data.append(json)
                data.append(Data(count: 8192))
                let file = directory.appending(component: "malformed.weights")
                try data.write(to: file)
                #expect(throws: SafetensorsHeaderError.malformedTensor("a")) {
                    try SelfDescribingWeights.mappedTensors(of: file) { _ in true }
                }
            }
        }
    }

    @Test("A file of another format with the same extension is no weights file")
    func otherFormat() throws {
        try withDirectory { directory, _ in
            let other = directory.appending(component: "other.weights")
            try Data("something else".utf8).write(to: other)
            #expect(!SelfDescribingWeights.isFile(other))
            #expect(try WeightFileListing(modelDirectory: directory).all() == ["tiny-mac.weights"])
        }
    }

    @Test("A checkpoint without a tokenizer configuration loads through a folder that has one")
    func tokenizerFolder() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let configurationName = "tokenizer_config.json"
        for name in ["tokenizer.json", "chat_template.jinja"] {
            try Data(name.utf8).write(to: directory.appending(component: name))
        }

        let standIn = try await withTokenizerFolder(of: directory) { folder in
            for name in ["tokenizer.json", "chat_template.jinja"] {
                let text = try String(
                    contentsOf: folder.appending(component: name), encoding: .utf8)
                #expect(text == name)
            }
            let configuration = try JSONDecoder().decode(
                [String: String].self,
                from: Data(contentsOf: folder.appending(component: configurationName)))
            #expect(configuration == ["tokenizer_class": "PreTrainedTokenizer"])
            return folder
        }
        #expect(!FileManager.default.fileExists(atPath: standIn.path))

        try Data("{}".utf8).write(to: directory.appending(component: configurationName))
        let own = try await withTokenizerFolder(of: directory) { $0 }
        #expect(own == directory)
    }
}
#endif
