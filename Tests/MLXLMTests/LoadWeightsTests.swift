// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

/// A model with a head whose weights may live outside the selected weight files.
private class TwoLayerModel: Module, BaseLanguageModel {
    @ModuleInfo(key: "layer") var layer: Linear
    @ModuleInfo(key: "projector") var projector: Linear

    override init() {
        _layer.wrappedValue = Linear(2, 2, bias: false)
        _projector.wrappedValue = Linear(2, 2, bias: false)
    }
}

/// The same model, declaring the sidecar its checkpoint ships the head in — like
/// `JinaRerankerModel` and `projector.safetensors`.
private final class SidecarDeclaringModel: TwoLayerModel, AdditionalWeightFilesProviding {
    var additionalWeightFiles: [String] { ["projector.safetensors"] }
}

/// A model of the head alone, which names the one file that holds it, as an MTP drafter names
/// the MTP file of its target's checkpoint.
private final class HeadOnlyModel: Module, BaseLanguageModel, ExclusiveWeightFilesProviding {
    @ModuleInfo(key: "projector") var projector: Linear

    override init() {
        _projector.wrappedValue = Linear(weight: MLXArray.zeros([2, 2]))
    }

    var exclusiveWeightFiles: [String] { ["model-mtp-00001-of-00001.safetensors"] }
}

/// A model of the head alone, which names its keys, as an MTP drafter does whose tensors share
/// files with its target.
private final class HeadKeysModel: Module, BaseLanguageModel, IndexedWeightKeyPrefixesProviding {
    @ModuleInfo(key: "projector") var projector: Linear

    override init() {
        _projector.wrappedValue = Linear(weight: MLXArray.zeros([2, 2]))
    }

    var indexedWeightKeyPrefixes: [String] { ["projector."] }

    /// Drops the target, as a drafter does with the names it does not know.
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights.filter { $0.key.hasPrefix("projector.") }
    }
}

private final class PreparedSidecarDeclaringModel: TwoLayerModel,
    AdditionalWeightFilesProviding, LanguageModel, KVCacheDimensionProvider
{
    var additionalWeightFiles: [String] { ["projector.safetensors"] }
    let kvHeads: [Int] = []
    var kvCacheStart: KVCacheStart { .deferred }
    private(set) var preparationCount = 0
    private(set) var projectorValuesAtPreparation: [Float] = []

    func prepare() throws {
        preparationCount += 1
        projectorValuesAtPreparation = projector.weight.asArray(Float.self)
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        layer(inputs)
    }
}

private final class FailingInferenceStateModel: Module, LanguageModel,
    KVCacheDimensionProvider
{
    enum ExpectedFailure: Error { case preparation }

    let kvHeads: [Int] = []
    var kvCacheStart: KVCacheStart { .deferred }

    func prepare() throws {
        throw ExpectedFailure.preparation
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        inputs
    }
}

/// A model whose `sanitize` raises an MLX error and passes on the failed result.
private final class MLXErrorSanitizingModel: Module, BaseLanguageModel {
    @ModuleInfo(key: "layer") var layer = Linear(2, 2, bias: false)

    func sanitize(weights: [String: MLXArray], metadata: [String: String]) throws
        -> [String: MLXArray]
    {
        var weights = weights
        weights["layer.weight"] = weights["layer.weight"]?.transposed(0, 2, 1)
        return weights
    }
}

/// Drops `unused` from its checkpoint and replaces its weight in `prepare()`, the way Qwen 3.5
/// fuses its input projections.
private final class ReplacingModel: Module, LanguageModel, KVCacheDimensionProvider {
    static let size = 2048
    @ModuleInfo(key: "layer") var layer = Linear(size, size, bias: false)
    let kvHeads: [Int] = []
    var kvCacheStart: KVCacheStart { .deferred }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights.filter { $0.key != "unused" }
    }

    func prepare() throws {
        try layer.update(
            parameters: ModuleParameters.unflattened([
                "weight": MLXArray.zeros([Self.size, Self.size])
            ]), verify: .none)
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        layer(inputs)
    }
}

final class LoadWeightsTests: XCTestCase {

    // MARK: - MLX errors on the loader's threads

    /// Called directly, so no other error scope covers the worker.
    func testAnMLXErrorOnALoadWorkerThreadIsThrown() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // A sparse file holding one tensor of at least 256 GiB, more than one
        // Metal buffer holds and more than the physical memory: reading it
        // fails on a load worker thread. The size grows with the physical
        // memory, because a machine with 512 GiB can hold a 256 GiB tensor.
        var side = 1 << 19
        while UInt64(side) * UInt64(side) <= ProcessInfo.processInfo.physicalMemory {
            side *= 2
        }
        let shape = [side, side]
        let count = shape.reduce(1, *)
        let header = try JSONSerialization.data(withJSONObject: [
            "layer.weight": ["dtype": "U8", "shape": shape, "data_offsets": [0, count]]
        ])
        let url = directory.appendingPathComponent("model.safetensors")
        var file = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
        file.append(header)
        try file.write(to: url)
        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: UInt64(file.count + count))
        try handle.close()

        XCTAssertThrowsError(try loadModelCheckpoint(urls: [url])) {
            XCTAssertTrue($0 is MLXError, "\($0)")
        }
    }

    /// The MLX error is thrown, not the shape mismatch its failed result causes later.
    func testAnMLXErrorInSanitizeOnTheLoadThreadIsThrown() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(
            arrays: ["layer.weight": MLXArray.zeros([2, 2])],
            url: directory.appendingPathComponent("model.safetensors"))

        do {
            try await loadWeights(modelDirectory: directory, model: MLXErrorSanitizingModel())
            XCTFail("expected the MLX error from sanitize")
        } catch {
            XCTAssertTrue(error is MLXError, "\(error)")
        }
    }

    // MARK: - Concurrent loading

    func testContiguousLoadGroupsBalanceBytesAndPreserveOrder() {
        // one huge tensor between small ones: boundaries land after the bytes, never inside
        let groups = contiguousLoadGroups(byteCounts: [1, 1, 100, 1, 1], groupCount: 2)
        XCTAssertEqual(groups, [0 ..< 3, 3 ..< 5])

        let even = contiguousLoadGroups(byteCounts: [10, 10, 10, 10], groupCount: 2)
        XCTAssertEqual(even, [0 ..< 2, 2 ..< 4])

        // every index appears exactly once, in order
        let many = contiguousLoadGroups(byteCounts: Array(repeating: 7, count: 100), groupCount: 16)
        XCTAssertEqual(many.flatMap { Array($0) }, Array(0 ..< 100))
    }

    func testContiguousLoadGroupsDegenerateInputs() {
        XCTAssertEqual(contiguousLoadGroups(byteCounts: [], groupCount: 4), [])
        XCTAssertEqual(contiguousLoadGroups(byteCounts: [5], groupCount: 4), [0 ..< 1])
        XCTAssertEqual(contiguousLoadGroups(byteCounts: [0, 0], groupCount: 4), [0 ..< 2])
        XCTAssertEqual(contiguousLoadGroups(byteCounts: [1, 2, 3], groupCount: 1), [0 ..< 3])
    }

    func testSafetensorSpansComeBackInFileOrder() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let url = directory.appendingPathComponent("model.safetensors")
        try save(
            arrays: [
                "a": MLXArray.zeros([4, 4]),
                "b": MLXArray.zeros([2]),
                "c": MLXArray.zeros([8, 8]),
            ], url: url)

        let spans = try safetensorSpansInFileOrder(url: url)

        XCTAssertEqual(Set(spans.map(\.name)), ["a", "b", "c"])
        XCTAssertEqual(
            spans.first { $0.name == "a" }?.byteCount, 4 * 4 * 4, "float32 4x4")
        // the order is the file's own layout, whatever it is, and covers each tensor once
        XCTAssertEqual(spans.count, 3)
    }

    func testSafetensorSpansRejectsAFileThatIsNotSafetensors() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let url = directory.appendingPathComponent("weights.safetensors")
        try Data("not a safetensors file at all".utf8).write(to: url)

        XCTAssertThrowsError(try safetensorSpansInFileOrder(url: url))
    }

    func testLoadWeightArraysMatchesTheSerialLoader() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // two shards with enough tensors to split, plus a duplicate name whose
        // later-file-wins resolution must match the serial loop
        var first = [String: MLXArray]()
        for i in 0 ..< 8 {
            first["layers.\(i).weight"] = MLXArray(Float(i)) * MLXArray.ones([16, 16])
        }
        first["shared.weight"] = MLXArray.zeros([4])
        var second = [String: MLXArray]()
        for i in 8 ..< 12 {
            second["layers.\(i).weight"] = MLXArray(Float(i)) * MLXArray.ones([16, 16])
        }
        second["shared.weight"] = MLXArray.ones([4])

        let urls = [
            directory.appendingPathComponent("model-00001-of-00002.safetensors"),
            directory.appendingPathComponent("model-00002-of-00002.safetensors"),
        ]
        try save(arrays: first, url: urls[0])
        try save(arrays: second, url: urls[1])

        let (weights, _) = try loadWeightArrays(urls: urls)

        var serial = [String: MLXArray]()
        for url in urls {
            let (w, _) = try loadArraysAndMetadata(url: url)
            serial.merge(w) { _, new in new }
        }

        XCTAssertEqual(Set(weights.keys), Set(serial.keys))
        for (name, expected) in serial {
            let actual = try XCTUnwrap(weights[name])
            XCTAssertEqual(actual.shape, expected.shape, name)
            XCTAssertTrue(
                allClose(actual, expected).item(Bool.self), "\(name) differs from serial load")
        }
        // the duplicate resolves to the later file, as the serial loop does
        XCTAssertEqual(weights["shared.weight"]?.asArray(Float.self), [1, 1, 1, 1])
    }

    func testLoadWeightArraysSurfacesAMissingFile() {
        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent("LoadWeightsTests-missing-\(UUID().uuidString).safetensors")
        XCTAssertThrowsError(try loadWeightArrays(urls: [missing]))
    }

    func testWeightLoadConcurrencyIsClamped() {
        XCTAssertEqual(weightLoadConcurrency(processorCount: 2), 4)
        XCTAssertEqual(weightLoadConcurrency(processorCount: 8), 8)
        XCTAssertEqual(weightLoadConcurrency(processorCount: 14), 14)
        XCTAssertEqual(weightLoadConcurrency(processorCount: 32), 16)
    }

    func testInferencePreparationFailureIsReportedWithoutEscaping() {
        let report = prepareInferenceState(in: FailingInferenceStateModel())

        XCTAssertFalse(report.succeeded)
        XCTAssertEqual(report.failures.count, 1)
        XCTAssertTrue(report.failures[0].modelType.contains("FailingInferenceStateModel"))
        XCTAssertTrue(
            report.failures[0].error is FailingInferenceStateModel.ExpectedFailure)
    }

    // MARK: - Index

    func testIndexSelectsOnlyTheFilesItNames() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model.safetensors", in: directory)
        try writeEmptyFile("model-extra.safetensors", in: directory)
        try writeIndex(["model.norm.weight": "model.safetensors"], in: directory)

        let names = try safetensorWeightURLs(in: directory).map(\.lastPathComponent)

        XCTAssertEqual(names, ["model.safetensors"])
    }

    func testIndexMayNameFilesInSubdirectories() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // An index naming a nested file is a deliberate statement about where this model's
        // weights live, unlike a nested file nobody claims.
        try writeEmptyFile("shards/model-00001-of-00001.safetensors", in: directory)
        try writeIndex(
            ["model.norm.weight": "shards/model-00001-of-00001.safetensors"], in: directory)

        let names = try safetensorWeightURLs(in: directory).map(\.lastPathComponent)

        XCTAssertEqual(names, ["model-00001-of-00001.safetensors"])
    }

    // MARK: - Convention fallback

    func testStaleIndexFallsBackToTheConventionalNames() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // mlx-community/Qwen3-VL-4B-Instruct-4bit: one `model.safetensors`, but an index
        // carried over from the unquantized source repo that names two shards it never shipped.
        try writeEmptyFile("model.safetensors", in: directory)
        try writeEmptyFile("head.safetensors", in: directory)
        try writeIndex(
            [
                "model.norm.weight": "model-00001-of-00002.safetensors",
                "model.embed_tokens.weight": "model-00002-of-00002.safetensors",
            ], in: directory)

        let names = try safetensorWeightURLs(in: directory).map(\.lastPathComponent)

        // the convention picks the weights back up without dragging in an unrelated file
        XCTAssertEqual(names, ["model.safetensors"])
    }

    func testPartiallyStaleIndexFallsBackToTheConventionalNames() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model-00001-of-00002.safetensors", in: directory)
        try writeIndex(
            [
                "model.norm.weight": "model-00001-of-00002.safetensors",
                "model.embed_tokens.weight": "model-00002-of-00002.safetensors",
            ], in: directory)

        let names = try safetensorWeightURLs(in: directory).map(\.lastPathComponent)

        XCTAssertEqual(names, ["model-00001-of-00002.safetensors"])
    }

    func testNoIndexUsesTheConventionalNames() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model-00001-of-00002.safetensors", in: directory)
        try writeEmptyFile("model-00002-of-00002.safetensors", in: directory)
        try writeEmptyFile("mtp.safetensors", in: directory)

        let names = try safetensorWeightURLs(in: directory).map(\.lastPathComponent)

        XCTAssertEqual(
            names, ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
    }

    func testSymlinkedDirectoryLoadsUnindexedWeights() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let checkpoint = directory.appendingPathComponent("snapshot", isDirectory: true)
        try FileManager.default.createDirectory(at: checkpoint, withIntermediateDirectories: true)
        try save(
            arrays: [
                "layer.weight": MLXArray.zeros([2, 2]),
                "projector.weight": MLXArray(converting: [1.0, 2.0, 3.0, 4.0]).reshaped(2, 2),
            ], url: directory.appendingPathComponent("blob.safetensors"))
        try FileManager.default.createSymbolicLink(
            at: checkpoint.appendingPathComponent("model.safetensors"),
            withDestinationURL: directory.appendingPathComponent("blob.safetensors"))
        let link = directory.appendingPathComponent("link", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: checkpoint)

        XCTAssertEqual(
            try safetensorWeightURLs(in: link, additionalFiles: ["model.safetensors"]).count, 1)
        for selection in [WeightFileSelection.automatic, .allFilesPresent] {
            let model = TwoLayerModel()
            try await loadWeights(
                modelDirectory: link, model: model, weightFileSelection: selection)
            XCTAssertEqual(model.projector.weight.asArray(Float.self), [1, 2, 3, 4])
        }
        try writeIndex(["layer.weight": "model.safetensors"], in: checkpoint)
        let indexedModel = TwoLayerModel()
        try await loadWeights(modelDirectory: link, model: indexedModel)
        XCTAssertEqual(indexedModel.projector.weight.asArray(Float.self), [1, 2, 3, 4])
    }

    func testFallsBackToWeightNamesThenToEverythingPresent() throws {
        let weightPrefixed = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: weightPrefixed) }
        try writeEmptyFile("weights.safetensors", in: weightPrefixed)
        try writeEmptyFile("prerotated_cache.safetensors", in: weightPrefixed)

        XCTAssertEqual(
            try safetensorWeightURLs(in: weightPrefixed).map(\.lastPathComponent),
            ["weights.safetensors"])

        let unconventional = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: unconventional) }
        try writeEmptyFile("adapters.safetensors", in: unconventional)

        // nothing conventional to go on: load what is there rather than nothing at all
        XCTAssertEqual(
            try safetensorWeightURLs(in: unconventional).map(\.lastPathComponent),
            ["adapters.safetensors"])
    }

    func testSafetensorWeightURLsGivesAnEmptyListForADirectoryWithNoWeightFiles() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("config.json", in: directory)

        XCTAssertEqual(try safetensorWeightURLs(in: directory), [])
    }

    /// Records what the function does when the directory is absent.
    ///
    /// The listing of the directory is what names the weight files, and a
    /// listing that fails gives no name. An absent directory is thus an empty
    /// list and not an error, which is the behaviour every model on the load
    /// path sees today.
    func testSafetensorWeightURLsGivesAnEmptyListForADirectoryThatIsAbsent() throws {
        let directory = try makeTemporaryDirectory()
        try FileManager.default.removeItem(at: directory)

        XCTAssertEqual(try safetensorWeightURLs(in: directory), [])
    }

    // MARK: - Subdirectories

    func testNestedWeightFilesAreNeverSelectedOnTheirOwn() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // mlx-community/Qwen3.5-4B-OptiQ-4bit ships its auxiliary weights under `optiq/`.
        // Loading those into the model corrupts generation silently (#408), so they must stay
        // out however the weight files are chosen -- including a nested HF snapshot cache under
        // a local checkpoint directory.
        try writeEmptyFile("model.safetensors", in: directory)
        try writeEmptyFile("optiq/mtp.safetensors", in: directory)
        try writeEmptyFile("optiq/optiq_vision.safetensors", in: directory)

        for selection in [WeightFileSelection.automatic, .allFilesPresent] {
            XCTAssertEqual(
                try safetensorWeightURLs(in: directory, selection: selection)
                    .map(\.lastPathComponent),
                ["model.safetensors"],
                "\(selection) must not descend into subdirectories")
        }

        // ... and the same with an index that no longer matches the shipped files
        try writeIndex(
            ["model.norm.weight": "model-00001-of-00002.safetensors"], in: directory)
        XCTAssertEqual(
            try safetensorWeightURLs(in: directory).map(\.lastPathComponent),
            ["model.safetensors"])
    }

    // MARK: - Untrusted paths

    func testSafetensorWeightURLsRejectsAnIndexEntryThatClimbsOutOfTheModelDirectory() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let entry = "../outside.safetensors"
        try writeIndex(["model.norm.weight": entry], in: directory)

        XCTAssertThrowsError(try safetensorWeightURLs(in: directory)) { error in
            XCTAssertEqual(
                error as? WeightLoadingError,
                .weightFileOutsideModelDirectory(entry: entry, modelDirectory: directory))
        }
    }

    func testSafetensorWeightURLsRejectsAnIndexEntryThatClimbsOutFromASubdirectory() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let entry = "shards/../../outside.safetensors"
        try writeIndex(["model.norm.weight": entry], in: directory)

        XCTAssertThrowsError(try safetensorWeightURLs(in: directory)) { error in
            XCTAssertEqual(
                error as? WeightLoadingError,
                .weightFileOutsideModelDirectory(entry: entry, modelDirectory: directory))
        }
    }

    func testSafetensorWeightURLsRejectsAnIndexEntryThatGivesAnAbsolutePath() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let entry = "/etc/passwd"
        try writeIndex(["model.norm.weight": entry], in: directory)

        XCTAssertThrowsError(try safetensorWeightURLs(in: directory)) { error in
            XCTAssertEqual(
                error as? WeightLoadingError,
                .weightFileOutsideModelDirectory(entry: entry, modelDirectory: directory))
        }
    }

    /// Records that `FileManager` reads only the path of a URL.
    ///
    /// The scheme and the host get no attention, thus a `https:` URL whose path
    /// is a local directory listed that local directory.
    func testSafetensorWeightURLsRejectsAURLThatDoesNotNameAFile() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model.safetensors", in: directory)
        let webURL = try XCTUnwrap(URL(string: "https://example.com\(directory.path)"))

        XCTAssertThrowsError(try safetensorWeightURLs(in: webURL)) { error in
            XCTAssertEqual(error as? WeightLoadingError, .modelDirectoryIsNotAFileURL(webURL))
        }
    }

    // MARK: - Additional files

    func testAdditionalFilesAreAppendedAndDeduplicated() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model.safetensors", in: directory)
        try writeEmptyFile("projector.safetensors", in: directory)
        try writeIndex(["model.norm.weight": "model.safetensors"], in: directory)

        // the selected file comes first so its metadata wins
        XCTAssertEqual(
            try safetensorWeightURLs(
                in: directory,
                additionalFiles: ["projector.safetensors", "missing.safetensors"]
            ).map(\.lastPathComponent),
            ["model.safetensors", "projector.safetensors"])

        // an already-selected file is not loaded twice
        XCTAssertEqual(
            try safetensorWeightURLs(
                in: directory, additionalFiles: ["model.safetensors"]
            ).map(\.lastPathComponent),
            ["model.safetensors"])
    }

    // MARK: - Named files

    func testNamedSelectionReadsOnlyTheNamedFileAndNotTheIndex() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model-00001-of-00001.safetensors", in: directory)
        try writeEmptyFile(Self.headFile, in: directory)
        try writeIndex(
            [
                "layer.weight": "model-00001-of-00001.safetensors",
                "projector.weight": Self.headFile,
            ],
            in: directory)

        XCTAssertEqual(
            try safetensorWeightURLs(in: directory, selection: .named([Self.headFile]))
                .map(\.lastPathComponent),
            [Self.headFile])
    }

    func testNamedSelectionThrowsForAFileTheDirectoryDoesNotHold() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        XCTAssertThrowsError(
            try safetensorWeightURLs(in: directory, selection: .named([Self.headFile]))
        ) { error in
            XCTAssertEqual(
                error as? WeightLoadingError,
                .namedWeightFileMissing(name: Self.headFile, modelDirectory: directory))
        }
    }

    func testNamedSelectionRejectsANameThatClimbsOutOfTheModelDirectory() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        XCTAssertThrowsError(
            try safetensorWeightURLs(in: directory, selection: .named(["../head.safetensors"]))
        ) { error in
            XCTAssertEqual(
                error as? WeightLoadingError,
                .weightFileOutsideModelDirectory(
                    entry: "../head.safetensors", modelDirectory: directory))
        }
    }

    // MARK: - Indexed key prefixes

    func testIndexedKeyPrefixesSelectTheFilesThatHoldThoseKeys() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        for file in [
            "model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ] {
            try writeEmptyFile(file, in: directory)
        }
        try writeIndex(
            [
                "language_model.model.norm.weight": "model-00001-of-00003.safetensors",
                "mtp.fc.weight": "model-00002-of-00003.safetensors",
                "mtp.norm.weight": "model-00003-of-00003.safetensors",
                "language_model.lm_head.weight": "model-00003-of-00003.safetensors",
            ],
            in: directory)

        XCTAssertEqual(
            try safetensorWeightURLs(in: directory, selection: .indexedKeyPrefixes(["mtp."]))
                .map(\.lastPathComponent),
            ["model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"])
    }

    // The head shares its file with a large tensor of the target. The load of the head must not
    // read that tensor: a drafter that read its target's shards held 13 GiB beside the target.
    func testIndexedKeyPrefixesLoadReadsNoOtherTensorOfItsFiles() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = "model-00001-of-00001.safetensors"
        let targetBytes = 64 << 20
        try save(
            arrays: [
                "layer.weight": MLXArray.zeros([targetBytes], type: UInt8.self),
                "projector.weight": MLXArray(converting: [1, 2, 3, 4]).reshaped(2, 2),
            ],
            url: directory.appendingPathComponent(file))
        try writeIndex(["layer.weight": file, "projector.weight": file], in: directory)
        let model = HeadKeysModel()
        Memory.clearCache()
        let baseline = Memory.activeMemory
        Memory.peakMemory = 0

        try await loadWeights(modelDirectory: directory, model: model)

        XCTAssertLessThan(Memory.peakMemory - baseline, targetBytes / 2)
        XCTAssertEqual(model.projector.weight.asArray(Float.self), [1, 2, 3, 4])
    }

    func testIndexedKeyPrefixesWithoutAnIndexUseTheConventionalNames() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile(Self.headFile, in: directory)

        XCTAssertEqual(
            try safetensorWeightURLs(in: directory, selection: .indexedKeyPrefixes(["mtp."]))
                .map(\.lastPathComponent),
            [Self.headFile])
    }

    func testIndexedKeyPrefixesThrowWhenTheIndexMapsNoSuchKey() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model.safetensors", in: directory)
        try writeIndex(["model.norm.weight": "model.safetensors"], in: directory)

        XCTAssertThrowsError(
            try safetensorWeightURLs(in: directory, selection: .indexedKeyPrefixes(["mtp."]))
        ) { error in
            XCTAssertEqual(
                error as? WeightLoadingError,
                .indexedKeyPrefixesUnmapped(prefixes: ["mtp."], modelDirectory: directory))
        }
    }

    func testIndexedKeyPrefixesThrowWhenAMappedFileIsMissing() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeIndex(["mtp.fc.weight": Self.headFile], in: directory)

        XCTAssertThrowsError(
            try safetensorWeightURLs(in: directory, selection: .indexedKeyPrefixes(["mtp."]))
        ) { error in
            XCTAssertEqual(
                error as? WeightLoadingError,
                .namedWeightFileMissing(name: Self.headFile, modelDirectory: directory))
        }
    }

    func testLoadWeightsReadsOnlyTheFilesAnExclusiveModelNames() async throws {
        for selection in [WeightFileSelection.automatic, .allFilesPresent] {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            try writeIndexedCheckpointWithHead(in: directory)

            // The index names both files, so reading through it would install `layer.weight`
            // as well, which the head-only model has no parameter for.
            let model = HeadOnlyModel()
            try await loadWeights(
                modelDirectory: directory, model: model, weightFileSelection: selection)

            XCTAssertEqual(
                model.projector.weight.asArray(Float.self), [1, 2, 3, 4], "\(selection)")
        }
    }

    func testLoadWeightsSkipsAnExclusiveModelWhenTheCallerSkipsTheWeights() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try writeIndexedCheckpointWithHead(in: directory)

        let model = HeadOnlyModel()
        try await loadWeights(
            modelDirectory: directory, model: model, weightFileSelection: .skipped)

        XCTAssertEqual(model.projector.weight.asArray(Float.self), [0, 0, 0, 0])
    }

    // MARK: - Caller policy

    func testAllFilesPresentOverridesTheIndex() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model.safetensors", in: directory)
        try writeEmptyFile("head.safetensors", in: directory)
        try writeIndex(["model.norm.weight": "model.safetensors"], in: directory)

        XCTAssertEqual(
            try safetensorWeightURLs(in: directory, selection: .allFilesPresent)
                .map(\.lastPathComponent),
            ["head.safetensors", "model.safetensors"])
    }

    // MARK: - loadWeights end to end

    func testLoadWeightsReadsSidecarWeightsDeclaredByTheModel() async throws {
        // Lazy weights read the checkpoint when they evaluate, so a deferred load installs the
        // same values.
        for evaluation in [WeightEvaluation.atLoad, .deferred] {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }

            try writeSidecarCheckpoint(in: directory)

            let model = SidecarDeclaringModel()
            try await loadWeights(
                modelDirectory: directory, model: model, weightEvaluation: evaluation)

            XCTAssertEqual(
                model.projector.weight.asArray(Float.self), [1, 2, 3, 4], "\(evaluation)")
        }
    }

    func testLoadWeightsPreparesInferenceStateAfterInstallingParameters() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        let model = PreparedSidecarDeclaringModel()
        try await loadWeights(modelDirectory: directory, model: model)

        XCTAssertEqual(model.preparationCount, 1)
        XCTAssertEqual(model.projectorValuesAtPreparation, [1, 2, 3, 4])
    }

    func testDeferredLoadLeavesThePreparationToTheCaller() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        // A sharded load prepares the model after its layers split, so the load must not.
        let model = PreparedSidecarDeclaringModel()
        try await loadWeights(modelDirectory: directory, model: model, weightEvaluation: .deferred)

        XCTAssertEqual(model.preparationCount, 0)
    }

    func testLoadWeightsFailsWhenTheSidecarIsNotDeclared() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        // Neither the index nor the `model*` convention covers `projector.safetensors`, so the
        // head is never loaded -- `verify: [.all]` is what turns that into the keyNotFound
        // error from #560 instead of a silently untrained head.
        let model = TwoLayerModel()
        do {
            try await loadWeights(modelDirectory: directory, model: model)
            XCTFail("loadWeights must fail when the head is never loaded")
        } catch {
            // expected
        }
    }

    func testLoadWeightsHonorsTheCallerSelectionPolicy() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        // The escape hatch for a checkpoint no model in the registry knows about.
        let model = TwoLayerModel()
        try await loadWeights(
            modelDirectory: directory, model: model, weightFileSelection: .allFilesPresent)

        XCTAssertEqual(model.projector.weight.asArray(Float.self), [1, 2, 3, 4])
    }

    func testAsyncLoadWeightsInstallsTheWeightsFromTheGlobalQueue() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        // loadWeights suspends the caller and runs the load on a global queue instead of
        // blocking a cooperative thread; the result must be the same as a direct load.
        let model = SidecarDeclaringModel()
        try await loadWeights(modelDirectory: directory, model: model)

        XCTAssertEqual(model.projector.weight.asArray(Float.self), [1, 2, 3, 4])
    }

    func testAsyncLoadWeightsPropagatesErrors() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        // the undeclared-sidecar failure must cross the global queue back to the caller
        let model = TwoLayerModel()
        do {
            try await loadWeights(modelDirectory: directory, model: model)
            XCTFail("expected the keyNotFound error from the undeclared sidecar")
        } catch {
            // expected
        }
    }

    // Tensors the model drops or replaces must not stay in the buffer cache after the load.
    func testLoadWeightsReleasesTheTensorsTheModelDoesNotKeep() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let size = ReplacingModel.size
        try save(
            arrays: [
                "layer.weight": MLXArray.ones([size, size]),
                "unused": MLXArray.ones([size, size]),
            ],
            url: directory.appendingPathComponent("model.safetensors"))

        let model = ReplacingModel()
        try await loadWeights(modelDirectory: directory, model: model)

        XCTAssertLessThan(Memory.cacheMemory, size * size * 4 / 2)
        XCTAssertEqual(model.layer.weight.sum().item(Float.self), 0)
    }

    // A prepared checkpoint whose tensors join evaluated parts, the way Flint fuses its
    // projections, must free each group of parts before the next group evaluates, so the
    // joined copies never all stand beside the parts.
    func testMaterializingAPreparedCheckpointFreesEachGroupOfReplacedParts() {
        let layerCount = 8
        let partElements = 4 * 1024 * 1024
        let fusedBytes = 2 * partElements * MemoryLayout<Float>.size
        Memory.clearCache()
        let checkpoint = ModelCheckpoint(
            weights: Dictionary(
                uniqueKeysWithValues: (0 ..< layerCount).map { layer in
                    let parts = [
                        MLXRandom.uniform(0 ..< 1, [partElements]),
                        MLXRandom.uniform(0 ..< 1, [partElements]),
                    ]
                    eval(parts)
                    return ("layers.\(layer).fused.weight", concatenated(parts))
                }))
        let partsMemory = Memory.activeMemory
        Memory.peakMemory = 0

        checkpoint.materializeWeights(groupByteLimit: fusedBytes)

        XCTAssertLessThan(Memory.peakMemory - partsMemory, layerCount * fusedBytes / 2)
    }

    // The parts that preparation cuts from one tensor must evaluate near each other: a part that
    // still waits holds the whole tensor.
    func testMaterializingAPreparedCheckpointFreesEachTensorItSplits() {
        let layerCount = 16
        let rowElements = 4 * 1024 * 1024
        let tensorBytes = 2 * rowElements * MemoryLayout<Float>.size
        Memory.clearCache()
        var weights = [String: MLXArray]()
        for layer in 0 ..< layerCount {
            let tensor = MLXRandom.uniform(0 ..< 1, [2, rowElements])
            eval(tensor)
            for (name, column) in [("gate", 0), ("up", 1)] {
                weights["layers.\(layer).\(name).weight"] = contiguous(
                    tensor.reshaped(rowElements, 2)[0..., column])
            }
        }
        let checkpoint = ModelCheckpoint(weights: weights)
        weights = [:]
        let tensorMemory = Memory.activeMemory
        Memory.peakMemory = 0

        checkpoint.materializeWeights(groupByteLimit: tensorBytes / 2)

        XCTAssertLessThan(Memory.peakMemory - tensorMemory, 2 * tensorBytes)
    }

    /// Writes a checkpoint whose index names only `model.safetensors` while the head lives in
    /// `projector.safetensors`, the `jinaai/jina-reranker-v3-mlx` layout.
    private func writeSidecarCheckpoint(in directory: URL) throws {
        try save(
            arrays: ["layer.weight": MLXArray.zeros([2, 2])],
            url: directory.appendingPathComponent("model.safetensors"))
        try save(
            arrays: [
                "projector.weight": MLXArray(converting: [1.0, 2.0, 3.0, 4.0]).reshaped(2, 2)
            ],
            url: directory.appendingPathComponent("projector.safetensors"))
        try writeIndex(["layer.weight": "model.safetensors"], in: directory)
    }

    /// The file a head-only model names, as a drafter names the MTP file of its target.
    private static let headFile = "model-mtp-00001-of-00001.safetensors"

    /// Writes a checkpoint whose index names the main file and the head file, the layout of a
    /// target that ships its MTP head beside its own weights.
    private func writeIndexedCheckpointWithHead(in directory: URL) throws {
        let mainFile = "model-00001-of-00001.safetensors"
        try save(
            arrays: ["layer.weight": MLXArray.ones([2, 2])],
            url: directory.appendingPathComponent(mainFile))
        try save(
            arrays: [
                "projector.weight": MLXArray(converting: [1.0, 2.0, 3.0, 4.0]).reshaped(2, 2)
            ],
            url: directory.appendingPathComponent(Self.headFile))
        try writeIndex(
            ["layer.weight": mainFile, "projector.weight": Self.headFile], in: directory)
    }

    private func makeTemporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("LoadWeightsTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func writeEmptyFile(_ name: String, in directory: URL) throws {
        let url = directory.appendingPathComponent(name)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data().write(to: url)
    }

    private func writeIndex(_ weightMap: [String: String], in directory: URL) throws {
        let index: [String: Any] = [
            "metadata": ["total_size": 1],
            "weight_map": weightMap,
        ]
        let data = try JSONSerialization.data(withJSONObject: index)
        try data.write(to: directory.appendingPathComponent("model.safetensors.index.json"))
    }
}
