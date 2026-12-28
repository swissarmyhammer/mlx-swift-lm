// Copyright © 2026 Apple Inc.

#if canImport(Darwin)
import Foundation
import MLX
import MLXNN
import MachO
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The `qwen4_exp` n-gram tables read from the mapped checkpoint against the same tables in
/// memory, on the tiny checkpoint of ``Qwen4ExpTinyFixture``.
struct Qwen4ExpMappedNGramTablesTests {
    /// The tokens a test decodes one by one after the prompt.
    private static let decodeSteps = 8

    /// The logits of the golden prompt and of ``decodeSteps`` greedy tokens after it.
    private static func logits(of model: Qwen4ExpModel) throws -> [MLXArray] {
        let cache = try model.newCache(parameters: nil)
        var logits = [model(try Qwen4ExpTinyFixture.golden("ids"), cache: cache)]
        for _ in 0 ..< decodeSteps {
            let token = argMax(logits[logits.count - 1][0..., -1, 0...], axis: -1)
            logits.append(model(token.expandedDimensions(axis: 1), cache: cache))
        }
        return logits
    }

    /// The n-gram embedding of the first PLE layer of `model`.
    private static func embedding(of model: Qwen4ExpModel) throws -> Qwen4ExpNGramEmbedding {
        try #require(model.model.layers.compactMap(\.ple).first).pleEmbedding
    }

    @Test("a load keeps the n-gram tables out of the parameters of the model")
    func theLoadLeavesTheTablesInTheFile() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()

        #expect(try Self.embedding(of: model).tables.isEmpty)
        #expect(model.mappedRowTables.count == model.ngramHashers.count)
        #expect(!model.parameters().flattened().contains { $0.0.contains("ngram_embedding") })
    }

    @Test("a model released during the read-ahead of its tables loads again, with the same bits")
    func aReleasedModelLoadsAgain() async throws {
        let expected = try Self.logits(of: await Qwen4ExpTinyFixture.loadModel())
        for _ in 0 ..< 50 {
            let model = try await Qwen4ExpTinyFixture.loadModel()
            let table = try #require(model.mappedRowTables.first)
            let isUnmapped = { [weak mapping = table.mapping] in mapping == nil }
            _ = consume table
            let readAheads = model.mappedRowTables.map { $0.readAhead() }
            _ = consume model
            readAheads.forEach { $0.wait() }
            #expect(isUnmapped())
        }

        let actual = try Self.logits(of: await Qwen4ExpTinyFixture.loadModel())

        for (actual, expected) in zip(actual, expected) {
            #expect(arrayEqual(actual, expected).item(Bool.self))
        }
    }

    @Test("resident storage keeps the n-gram tables in memory")
    func residentStorageKeepsTheTables() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel(embeddingStorage: .resident)

        #expect(try !Self.embedding(of: model).tables.isEmpty)
        #expect(model.mappedRowTables.isEmpty)
    }

    @Test("mapped tables give the bits of the tables in memory for every row")
    func everyRowIsTheSame() async throws {
        let mapped = try Self.embedding(of: await Qwen4ExpTinyFixture.loadModel())
        let resident = try Self.embedding(
            of: await Qwen4ExpTinyFixture.loadModel(embeddingStorage: .resident))
        let sizes = mapped.hasher.headVocabularySizes
        let rows =
            MLXArray(0 ..< Int64(sizes.max() ?? 0)).reshaped(1, -1, 1)
            % MLXArray(sizes.map { Int64($0) })

        let expected = resident.lookup(rows: rows)
        let actual = mapped.lookup(rows: rows)

        #expect(actual.dtype == expected.dtype)
        #expect(arrayEqual(actual, expected).item(Bool.self))
    }

    @Test(
        "a prompt pass has read its rows before the GPU gets it, and a verify leaves them to its graph",
        arguments: [
            (tokens: GatedDeltaDecodeKernel.mostTokens + 1, isPrompt: true),
            (tokens: GatedDeltaDecodeKernel.mostTokens, isPrompt: false),
        ])
    func aPromptPassReadsItsRowsFirst(tokens: Int, isPrompt: Bool) async throws {
        try await Qwen4ExpTinyFixture.withCheckpoint(.perHeadTables) { directory in
            let model = try await Qwen4ExpTinyFixture.loadModel(from: directory)
            let tables = try Self.embedding(of: model)
            let rows =
                MLXArray(0 ..< Int64(tokens)).reshaped(1, -1, 1)
                + MLXArray.zeros([1, 1, tables.hasher.configuration.headCount], dtype: .int64)
            let stored = tables.lookup(rows: rows)
            eval(stored)

            let embedding = tables.lookup(rows: rows)
            try Self.clearTensors(in: directory)

            #expect(arrayEqual(embedding, stored).item(Bool.self) == isPrompt)
        }
    }

    /// Writes zeros over the tensors of each weights file in `directory`, in place, so that a
    /// mapping of the file shows them.
    private static func clearTensors(in directory: URL) throws {
        let files = try FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil)
        for url in files where url.pathExtension == "safetensors" {
            let file = try FileHandle(forUpdating: url)
            defer { try? file.close() }
            // The header follows its byte count, a little-endian UInt64.
            let count = try #require(try file.read(upToCount: MemoryLayout<UInt64>.size))
            let start = UInt64(count.count) + count.reversed().reduce(0) { $0 << 8 | UInt64($1) }
            let end = try file.seekToEnd()
            try file.seek(toOffset: start)
            try file.write(contentsOf: Data(count: Int(end - start)))
        }
    }

    /// The shared libraries that MLX built with a C++ compiler and loaded: those of the system
    /// end in `.dylib`.
    private static var generatedLibraries: [String] {
        (0 ..< _dyld_image_count())
            .compactMap { _dyld_get_image_name($0).map { String(cString: $0) } }
            .filter { $0.hasSuffix(".so") }
    }

    /// An app in the App Sandbox may not start a compiler, so the n-gram hash and the table
    /// reads, which run on the CPU, must do without one.
    @Test("a compiled decode loads no code that a C++ compiler made for its CPU operations")
    func aCompiledDecodeLoadsNoGeneratedCode() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()

        eval(try Self.logits(of: model))

        #expect(!model.mappedRowTables.isEmpty)
        #expect(model.model.compiledDecodeSegmentCount > 0)
        #expect(Self.generatedLibraries.isEmpty)
    }

    @Test("a prefill and a compiled decode give the bits of the tables in memory")
    func theLogitsAreTheSame() async throws {
        let mapped = try Self.logits(of: await Qwen4ExpTinyFixture.loadModel())
        let resident = try Self.logits(
            of: await Qwen4ExpTinyFixture.loadModel(embeddingStorage: .resident))

        for (actual, expected) in zip(mapped, resident) {
            #expect(arrayEqual(actual, expected).item(Bool.self))
        }
    }

    @Test(
        "a checkpoint in another layout reads its tables from the file, with the same bits",
        arguments: Qwen4ExpTinyFixture.Layout.allCases)
    func everyLayoutIsMapped(layout: Qwen4ExpTinyFixture.Layout) async throws {
        let (mapped, resident) = try await Qwen4ExpTinyFixture.withCheckpoint(layout) {
            (
                try await Qwen4ExpTinyFixture.loadModel(from: $0),
                try await Qwen4ExpTinyFixture.loadModel(from: $0, embeddingStorage: .resident)
            )
        }

        #expect(mapped.mappedRowTables.count == mapped.ngramHashers.count)
        #expect(try Self.embedding(of: mapped).mappedTables?.quantization?.bits == layout.tableBits)
        for (actual, expected) in try zip(Self.logits(of: mapped), Self.logits(of: resident)) {
            #expect(arrayEqual(actual, expected).item(Bool.self))
        }
    }

    @Test("a model turned to float32 reads its mapped rows in float32, as from memory")
    func aFloat32ModelReadsFloat32Rows() async throws {
        let (mapped, resident) = try await Qwen4ExpTinyFixture.withCheckpoint(.affine8) {
            (
                try await Qwen4ExpTinyFixture.loadModel(from: $0),
                try await Qwen4ExpTinyFixture.loadModel(from: $0, embeddingStorage: .resident)
            )
        }
        for model in [mapped, resident] {
            model.update(
                parameters: model.parameters().mapValues {
                    $0.dtype == .bfloat16 ? $0.asType(.float32) : $0
                })
            model.mappedRowTables.forEach { $0.precision = .float32 }
        }

        for (actual, expected) in try zip(Self.logits(of: mapped), Self.logits(of: resident)) {
            #expect(actual.dtype == .float32)
            #expect(arrayEqual(actual, expected).item(Bool.self))
        }
    }

    @Test("quantized tables without a quantization in the config do not load")
    func refusesQuantizedTablesWithoutSettings() async throws {
        let model = try Qwen4ExpTinyFixture.model()
        let directory = try Qwen4ExpTinyFixture.directory()

        let error = await #expect(throws: Qwen4ExpCheckpointError.self) {
            try await loadWeights(modelDirectory: directory, model: model)
        }

        guard case .ngramQuantizationMissing(let layer) = error else {
            Issue.record("unexpected error \(String(describing: error))")
            return
        }
        #expect(layer.hasSuffix(".ngram_embedding.0"))
    }

    @Test("a converted model keeps its n-gram tables")
    func aConversionSavesTheTables() async throws {
        try await Qwen4ExpTinyFixture.withCheckpoint(.floatingPoint) { directory in
            let output = directory.deletingLastPathComponent()
                .appending(component: "qwen4-converted-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: output) }
            _ = try await convert(
                modelDirectory: directory, model: Qwen4ExpTinyFixture.model(), to: output,
                bits: 4, groupSize: 32)

            let converted = try await Qwen4ExpTinyFixture.loadModel(from: output)

            #expect(converted.mappedRowTables.count == converted.ngramHashers.count)
            #expect(try Self.embedding(of: converted).mappedTables?.quantization?.bits == 4)
        }
    }

    @Test("per-head tables with too few rows do not load")
    func refusesShortHeadTables() throws {
        let hasher = try #require(try Qwen4ExpTinyFixture.model().ngramHashers.first)
        let rows = hasher.value.headVocabularySizes.enumerated().map { head, size in
            (
                "model.layers.\(hasher.key).ple.ple_embedding.ngram_embedding.\(head).weight",
                head == 1 ? size - 1 : size
            )
        }

        #expect(
            throws: Qwen4ExpCheckpointError.ngramRowsMissing(key: rows[0].0)
        ) {
            try Qwen4ExpCheckpoint.storedNGramTables(
                .heads, in: Dictionary(uniqueKeysWithValues: rows), rows: { $0 },
                hashers: [hasher.key: hasher.value], shardCount: nil, paddingMultiple: 1)
        }
    }
}

/// ``MappedRowTable`` over small files with shards at odd offsets.
struct MappedRowTableTests {
    /// The rows of each shard.
    private static let rowsPerShard = 5000

    /// The shards of each part.
    private static let shardCount = 3

    /// A directory that the end of `body` removes.
    private static func withDirectory<R>(_ body: (URL) throws -> R) throws -> R {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        return try body(directory)
    }

    /// Writes each shard of `table` to a file of its own after `padding` bytes.
    private static func write(
        _ table: MLXArray, named name: String, padding: Int, in directory: URL
    )
        throws -> [CheckpointTensorLocation]
    {
        try table.split(parts: shardCount).enumerated().map { index, shard in
            let url = directory.appendingPathComponent("\(name)-\(index)")
            try (Data(count: padding) + shard.asData(access: .copy).data).write(to: url)
            return CheckpointTensorLocation(
                url: url, byteOffset: padding, shape: shard.shape, dtype: shard.dtype)
        }
    }

    @Test("a lookup reads the rows of every part at any byte offset", arguments: [0, 1, 16_383])
    func readsRowsAtAnyOffset(padding: Int) throws {
        try Self.withDirectory { directory in
            let rowCount = Self.rowsPerShard * Self.shardCount
            let wide = MLXArray(0 ..< Int32(rowCount * 16)).reshaped(rowCount, 16)
            let narrow = MLXArray(0 ..< Int32(rowCount)).asType(.float16).reshaped(rowCount, 1)
            let table = try MappedRowTable(parts: [
                Self.write(wide, named: "wide", padding: padding, in: directory),
                Self.write(narrow, named: "narrow", padding: padding, in: directory),
            ])
            let shards = MLXArray([0, 0, 1, 1, 0, 2].map { Int64($0) }).reshaped(2, 3)
            let last = Self.rowsPerShard - 1
            let rowsInShards = MLXArray([0, last, 0, 2777, 1, last].map { Int64($0) })
                .reshaped(2, 3)
            let rows = shards * MLXArray(Int64(Self.rowsPerShard)) + rowsInShards

            for found in [
                table(shards: shards, rows: rowsInShards),
                table.read(shards: shards, rows: rowsInShards),
            ] {
                #expect(found.map(\.shape) == [[2, 3, 16], [2, 3, 1]])
                for (actual, expected) in zip(found, [wide, narrow]) {
                    #expect(actual.dtype == expected.dtype)
                    #expect(arrayEqual(actual, expected[rows]).item(Bool.self))
                }
            }
        }
    }

    @Test("a table released while it reads ahead unmaps its files, and stops the read-ahead")
    func releasesDuringTheReadAhead() throws {
        try Self.withDirectory { directory in
            let shards = try Self.write(
                MLXArray.zeros([Self.rowsPerShard * Self.shardCount, 1024], dtype: .uint8),
                named: "table", padding: 1, in: directory)
            for _ in 0 ..< 200 {
                let table = try MappedRowTable(parts: [shards])
                let isUnmapped = { [weak mapping = table.mapping] in mapping == nil }
                let readAhead = table.readAhead()
                _ = consume table
                readAhead.wait()
                #expect(isUnmapped())
            }
        }
    }

    @Test("a tensor past the end of its file does not map")
    func refusesATruncatedFile() throws {
        try Self.withDirectory { directory in
            let table = MLXArray.zeros([Self.rowsPerShard * Self.shardCount, 4], dtype: .uint8)
            var shards = try Self.write(table, named: "table", padding: 0, in: directory)
            let last = shards.removeLast()
            shards.append(
                CheckpointTensorLocation(
                    url: last.url, byteOffset: 1, shape: last.shape, dtype: last.dtype))

            #expect(throws: MappedRowTableError.truncatedFile(last.url)) {
                try MappedRowTable(parts: [shards])
            }
        }
    }

    @Test("a table takes shards of other row counts, but no parts with other shards")
    func refusesMismatchedShards() throws {
        try Self.withDirectory { directory in
            let url = directory.appendingPathComponent("table")
            try Data(count: 64).write(to: url)
            func shard(_ rows: Int, columns: Int = 4) -> CheckpointTensorLocation {
                CheckpointTensorLocation(
                    url: url, byteOffset: 0, shape: [rows, columns], dtype: .uint8)
            }

            #expect(throws: Never.self) {
                try MappedRowTable(parts: [
                    [shard(2), shard(3)], [shard(2, columns: 1), shard(3, columns: 1)],
                ])
            }
            for parts in [
                [], [[]], [[shard(2), shard(2)], [shard(2)]],
                [[shard(2), shard(3)], [shard(3), shard(2)]],
                [[shard(2), shard(2, columns: 1)]],
            ] {
                #expect(throws: MappedRowTableError.mismatchedShards) {
                    try MappedRowTable(parts: parts)
                }
            }
        }
    }
}
#endif
