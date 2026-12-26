// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

// MARK: - Concurrent weight loading

// MLX's safetensors loader is lazy: `loadArraysAndMetadata` reads only the header, and a
// tensor's bytes are read when its array is evaluated. A single `eval` of everything
// serializes that I/O and the copies into unified memory no matter how fast the disk is.
// Splitting each file into contiguous byte-balanced ranges and evaluating the ranges from
// concurrent `eval` calls overlaps read, copy, and allocation. Measured on an M4 Pro
// (14 cores, 5 GB shards, NVMe at ~6.1 GB/s sequential): the serial loader moves ~3-4.5 GB/s
// while the concurrent one reaches the disk ceiling cold (~5.9 GB/s) and >10 GB/s from the
// page cache -- a 30-45% faster cold load, about 2x warm. `F_RDADVISE`/read-ahead variants
// measured *slower* than the serial baseline because the advised I/O competes with the
// loader's own reads.

/// One tensor's byte range in a safetensors file, from the file's own header.
struct SafetensorSpan: Sendable {
    let name: String
    let byteCount: Int64
    let byteOffset: Int64
}

/// Where the tensors whose names pass `isIncluded` lie in the safetensors files at `urls`, by
/// name.
private func checkpointSpans(in urls: [URL], where isIncluded: (String) -> Bool) throws
    -> [String: (url: URL, span: SafetensorSpan)]
{
    try urls.reduce(into: [:]) { spans, url in
        for span in try safetensorSpansInFileOrder(url: url) where isIncluded(span.name) {
            spans[span.name] = (url, span)
        }
    }
}

extension ModelCheckpoint {
    /// Replaces the unread tensors that `spans` names with their places in the files.
    fileprivate mutating func mapTensors(at spans: [String: (url: URL, span: SafetensorSpan)]) {
        for (name, place) in spans {
            guard let tensor = weights.removeValue(forKey: name) else { continue }
            mappedTensors[name] = CheckpointTensorLocation(
                url: place.url, byteOffset: Int(place.span.byteOffset), shape: tensor.shape,
                dtype: tensor.dtype)
        }
    }
}

/// The tensors of the safetensors file at `url`, ordered by their position in the file.
///
/// Reads the 8-byte header length and the JSON header only, through ``SafetensorsHeader``.
/// Throws when the file is not a well-formed safetensors file; callers fall back to loading
/// the file whole.
func safetensorSpansInFileOrder(url: URL) throws -> [SafetensorSpan] {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    let header = try SafetensorsHeader.read(from: handle)
    // The handle now sits at the end of the header, where the data offsets count from.
    let dataStart = Int64(try handle.offset())
    return header.tensors.map {
        SafetensorSpan(
            name: $0.name, byteCount: Int64($0.dataOffsets.count),
            byteOffset: dataStart + Int64($0.dataOffsets.lowerBound))
    }
}

/// Contiguous index ranges of `byteCounts` whose byte totals are balanced around
/// `total / groupCount`, preserving order.
func contiguousLoadGroups(byteCounts: [Int64], groupCount: Int) -> [Range<Int>] {
    guard !byteCounts.isEmpty else { return [] }
    let total = byteCounts.reduce(0, +)
    guard groupCount > 1, total > 0 else { return [0 ..< byteCounts.count] }

    let groups = Int64(groupCount)
    var ranges = [Range<Int>]()
    var start = 0
    var cumulative: Int64 = 0
    var boundary: Int64 = 1
    for (index, byteCount) in byteCounts.enumerated() {
        cumulative += byteCount
        if boundary < groups, cumulative >= total * boundary / groups {
            ranges.append(start ..< index + 1)
            start = index + 1
            boundary += 1
        }
    }
    if start < byteCounts.count {
        ranges.append(start ..< byteCounts.count)
    }
    return ranges
}

/// How many concurrent evaluations to spread a model's weight loading across.
///
/// Throughput rises with concurrent readers until the disk (cold) or the memory system (warm)
/// saturates -- around 8-16 in-flight readers on Apple silicon. More workers than cores only
/// adds contention.
func weightLoadConcurrency(processorCount: Int = ProcessInfo.processInfo.activeProcessorCount)
    -> Int
{
    max(4, min(16, processorCount))
}

/// Below this size a file is loaded whole: splitting cannot beat a single sequential read.
private let minimumBytesPerLoadGroup: Int64 = 256 * 1024 * 1024

/// Lock-guarded shared state for the concurrent load.
private final class ConcurrentLoadState: @unchecked Sendable {
    private let lock = NSLock()
    private var perFile: [[String: MLXArray]]
    private var perFileMetadata: [[String: String]]
    private var firstError: Error?

    init(fileCount: Int) {
        perFile = Array(repeating: [:], count: fileCount)
        perFileMetadata = Array(repeating: [:], count: fileCount)
    }

    func merge(file: Int, weights: [String: MLXArray], metadata: [String: String]) {
        lock.lock()
        defer { lock.unlock() }
        perFile[file].merge(weights) { _, new in new }
        perFileMetadata[file] = metadata
    }

    func record(error: Error) {
        lock.lock()
        defer { lock.unlock() }
        if firstError == nil { firstError = error }
    }

    /// Preserve file order and tensor metadata, including later-file-wins duplicates.
    func result() throws -> ModelCheckpoint {
        lock.lock()
        defer { lock.unlock() }
        if let firstError { throw firstError }
        var weights = [String: MLXArray]()
        var weightMetadata = [String: [String: String]]()
        for (index, fileWeights) in perFile.enumerated() {
            weights.merge(fileWeights) { _, new in new }
            for name in fileWeights.keys {
                weightMetadata[name] = perFileMetadata[index]
            }
        }
        let metadata = perFileMetadata.first { !$0.isEmpty } ?? [:]
        return ModelCheckpoint(weights: weights, metadata: metadata, weightMetadata: weightMetadata)
    }
}

/// Load and materialize the weights of every file in `urls`, evaluating contiguous byte
/// ranges of each file concurrently.
///
/// Each work item lazily opens its file, evaluates only its assigned tensors (forcing that
/// range's I/O inside the work item), and the results are merged in file order. A file whose
/// header cannot be parsed is loaded whole by one work item, which is exactly the serial
/// loader's behavior for that file.
func loadWeightArrays(urls: [URL]) throws -> (
    weights: [String: MLXArray], metadata: [String: String]
) {
    let checkpoint = try loadModelCheckpoint(urls: urls)
    return (checkpoint.weights, checkpoint.metadata)
}

/// Tensors under `excludedNamespaces` are never read. A file that holds only excluded tensors
/// still supplies its metadata.
///
/// With ``WeightEvaluation/deferred`` every tensor stays lazy: it reads its bytes when it
/// evaluates. Tensors that pass `leavesUnread` are returned unevaluated in either mode.
func loadModelCheckpoint(
    urls: [URL], excludedNamespaces: [String] = [], keyPrefixes: [String]? = nil,
    evaluation: WeightEvaluation = .atLoad,
    leavesUnread: @escaping @Sendable (String, MLXArray) -> Bool = { _, _ in false }
) throws -> ModelCheckpoint {
    let exclusions = CheckpointNameMapping(excludedNamespaces.map { .excludePrefix($0) })
    return try loadModelCheckpoint(urls: urls, evaluation: evaluation, leavesUnread: leavesUnread) {
        name in
        exclusions.mapName(name) != nil && keyPrefixes?.contains(where: name.hasPrefix) ?? true
    }
}

/// Only tensors whose names pass `isRead` are read. With ``WeightEvaluation/atLoad`` each work
/// item evaluates its tensors; with ``WeightEvaluation/deferred`` they stay lazy. Tensors that
/// pass `leavesUnread` are returned unevaluated, so they are read only if they are used.
///
/// The tensors of a file that describes itself (``SelfDescribingWeights``) are mapped, not read.
func loadModelCheckpoint(
    urls: [URL], evaluation: WeightEvaluation = .atLoad,
    leavesUnread: @escaping @Sendable (String, MLXArray) -> Bool = { _, _ in false },
    isRead: @escaping @Sendable (String) -> Bool
) throws -> ModelCheckpoint {
    let mapped = try urls.filter(SelfDescribingWeights.isFile).map {
        try SelfDescribingWeights.mappedTensors(of: $0, isRead: isRead)
    }
    let urls = mapped.isEmpty ? urls : urls.filter { !SelfDescribingWeights.isFile($0) }
    struct WorkItem {
        let file: Int
        let url: URL
        /// tensors this item evaluates; nil evaluates every tensor in the file that is read
        let names: [String]?
    }

    let items: [WorkItem] = {
        var spansPerFile = [[SafetensorSpan]?]()
        var totalBytes: Int64 = 0
        for url in urls {
            let spans = (try? safetensorSpansInFileOrder(url: url))?.filter { isRead($0.name) }
            spansPerFile.append(spans)
            totalBytes += spans?.reduce(0) { $0 + $1.byteCount } ?? 0
        }

        let concurrency = weightLoadConcurrency()
        let groupBytes = max(minimumBytesPerLoadGroup, totalBytes / Int64(concurrency))
        var items = [WorkItem]()
        for (file, url) in urls.enumerated() {
            if let spans = spansPerFile[file], !spans.isEmpty {
                let bytes = spans.reduce(0) { $0 + $1.byteCount }
                let groupCount = max(1, Int(bytes / groupBytes))
                for range in contiguousLoadGroups(
                    byteCounts: spans.map(\.byteCount), groupCount: groupCount)
                {
                    items.append(
                        WorkItem(file: file, url: url, names: spans[range].map(\.name)))
                }
            } else {
                // An empty list reads only the metadata of a file with nothing to read.
                let names: [String]? = spansPerFile[file] == nil ? nil : []
                items.append(WorkItem(file: file, url: url, names: names))
            }
        }
        return items
    }()

    let state = ConcurrentLoadState(fileCount: urls.count)
    // A lazy tensor reads its bytes after the load returns, outside the scope of the reporter.
    let progress = evaluation == .atLoad ? ModelLoadProgressScope.reporter : nil
    let cancellation = ModelLoadCancellation.current
    DispatchQueue.concurrentPerform(iterations: items.count) { index in
        let item = items[index]
        do {
            try cancellation?.check()
            // A caller's withError does not reach this worker thread.
            try withLoaderThreadError {
                // Explicitly the CPU stream: `Load` has no GPU implementation and the arrays
                // land in unified memory either way. The concurrency comes from evaluating
                // disjoint groups from many threads, not from the stream itself.
                let all: [String: MLXArray]
                let metadata: [String: String]
                if let progress {
                    let worker = UUID()
                    (all, metadata) = try loadArraysAndMetadata(url: item.url, stream: .cpu) {
                        progress.update($0, worker: worker)
                    }
                } else {
                    (all, metadata) = try loadArraysAndMetadata(url: item.url, stream: .cpu)
                }

                var selected = [String: MLXArray]()
                if let names = item.names {
                    for name in names {
                        if let array = all[name] { selected[name] = array }
                    }
                } else {
                    selected = all.filter { isRead($0.key) }
                }

                // force this range's I/O here, on this stream, in file-offset order
                if evaluation == .atLoad {
                    let read = selected.filter { !leavesUnread($0.key, $0.value) }.map(\.value)
                    if !read.isEmpty { eval(read) }
                }
                state.merge(file: item.file, weights: selected, metadata: metadata)
            }
        } catch {
            state.record(error: error)
        }
    }
    var checkpoint = try state.result()
    mapped.forEach { checkpoint.weights.merge($0) { _, mapped in mapped } }
    return checkpoint
}

// MARK: - Weight file selection

/// The `model.safetensors.index.json` file, which maps each checkpoint key to
/// the weight file that holds it.
private struct SafetensorsIndex: Decodable {
    /// The name of the weight file that holds each checkpoint key.
    let weightMap: [String: String]

    /// The name each property has in the index file.
    enum CodingKeys: String, CodingKey {
        /// The `weight_map` object of the index file.
        case weightMap = "weight_map"
    }
}

/// A failure that stops the weight files of a model from being read.
package enum WeightLoadingError: LocalizedError, Equatable {
    /// The URL of the model directory does not name a file.
    case modelDirectoryIsNotAFileURL(URL)

    /// An entry of the safetensors index names a file that is not in the model
    /// directory.
    case weightFileOutsideModelDirectory(entry: String, modelDirectory: URL)

    /// A file that ``WeightFileSelection/named(_:)`` names is not in the model directory.
    case namedWeightFileMissing(name: String, modelDirectory: URL)

    /// The safetensors index maps no key with any of the prefixes that
    /// ``WeightFileSelection/indexedKeyPrefixes(_:)`` gives.
    case indexedKeyPrefixesUnmapped(prefixes: [String], modelDirectory: URL)

    /// The localized description of the error, which this type gives through
    /// its `LocalizedError` conformance.
    ///
    /// Each case gives one sentence that names the directory, or the index
    /// entry, in the failure.
    package var errorDescription: String? {
        switch self {
        case .modelDirectoryIsNotAFileURL(let modelDirectory):
            return "The model directory '\(modelDirectory.absoluteString)' is not a file URL."
        case .weightFileOutsideModelDirectory(let entry, let modelDirectory):
            return """
                The safetensors index entry '\(entry)' does not name a file in the model \
                directory '\(modelDirectory.path)'.
                """
        case .namedWeightFileMissing(let name, let modelDirectory):
            return """
                The weight file '\(name)' that the model names is not in the model directory \
                '\(modelDirectory.path)'.
                """
        case .indexedKeyPrefixesUnmapped(let prefixes, let modelDirectory):
            return """
                The safetensors index in '\(modelDirectory.path)' maps no key that starts with \
                \(prefixes.map { "'\($0)'" }.joined(separator: ", ")).
                """
        }
    }
}

/// How the safetensors files holding a model's weights are chosen.
///
/// ## See Also
/// - ``ModelConfiguration/weightFileSelection``
public enum WeightFileSelection: Sendable, Equatable {
    /// Use `model.safetensors.index.json` when it names files that exist, otherwise the
    /// conventional `model*.safetensors` (then `weight*.safetensors`) names.
    ///
    /// This is what a well-packaged checkpoint wants and it is the default.
    case automatic

    /// Load every safetensors file in the model directory.
    ///
    /// This is an escape hatch for a checkpoint whose index is known to be wrong in a way
    /// ``automatic`` cannot detect -- an index that names files that all exist but omits
    /// weights the model needs. It loads files that may not belong to this model, and a
    /// stray tensor whose name collides with one the model's `sanitize(weights:)` rewrites
    /// is loaded silently rather than reported, so prefer a model that declares its own
    /// extra files (see ``AdditionalWeightFilesProviding``) where that is possible.
    case allFilesPresent

    /// Load no weights: the model keeps the parameters its initializer made, unevaluated.
    ///
    /// For a context whose forward pass runs elsewhere, such as a ``ClusterLanguageModel``:
    /// the load reads the configuration, the tokenizer and the processor, and no weight file.
    case skipped

    /// Load exactly these files, relative to the model directory, and read neither
    /// `model.safetensors.index.json` nor the naming conventions. Each file must exist.
    ///
    /// A model that conforms to ``ExclusiveWeightFilesProviding`` loads this way.
    case named([String])

    /// Load the files that `model.safetensors.index.json` maps a key with one of these prefixes
    /// to. Without an index, load the conventional files, as ``automatic`` does. An index that
    /// maps no such key, or that maps one to a missing file, is an error.
    ///
    /// A model that conforms to ``IndexedWeightKeyPrefixesProviding`` loads this way.
    case indexedKeyPrefixes([String])
}

/// When the weights of a load evaluate.
///
/// ## See Also
/// - ``ResolvedModelConfiguration/weightEvaluation``
public enum WeightEvaluation: Sendable, Equatable {
    /// The load evaluates every weight and prepares the model before it returns.
    case atLoad

    /// The load installs lazy weights, which read their bytes from the files when they
    /// evaluate, and neither evaluates nor prepares the model. The caller then evaluates it
    /// part by part and calls `prepare()`, as
    /// ``loadShardedModelContext(from:using:group:willShardLayer:)`` does layer by layer.
    case deferred
}

/// The safetensors files in `modelDirectory` that hold the model's weights.
///
/// Only the top level of the directory is considered. Checkpoints keep auxiliary weights that
/// belong to a different module in subdirectories (for example `mlx-community/Qwen3.5-4B-OptiQ-4bit`
/// and its `optiq/mtp.safetensors`), and a nested Hugging Face snapshot cache under a local
/// checkpoint directory would otherwise be pulled in as well.
///
/// With ``WeightFileSelection/automatic`` the files are chosen in this order:
///
/// 1. The files named by `model.safetensors.index.json`, when it exists and every file it names
///    exists. The index is precise about which of several weight files belong to the model, which
///    matters for a repo that ships both a consolidated file and shards.
/// 2. The conventional `model*.safetensors` names, matching `mlx_lm.utils.load_model`. Uploads
///    regularly ship an index carried over from an unquantized source repo that names shards the
///    repo does not contain, and the convention is what those repos actually follow.
/// 3. `weight*.safetensors`, then every safetensors file present, so a directory that follows no
///    convention at all still loads.
///
/// `additionalFiles` names files the model requires that no rule above selects, for example the
/// Jina reranker's `projector.safetensors`. They are appended, so a file the index already names
/// is not loaded twice, and names that are not present are ignored.
///
/// The index comes from outside, thus each path this function gives to `FileManager` must stay
/// in the model directory. `FileManager` reads the path of a URL and gives no attention to the
/// scheme or the host, thus a URL that does not name a file walks the local file system, and an
/// index entry that holds `..` leaves the model directory. This function rejects both.
///
/// - Parameters:
///   - modelDirectory: directory holding the weight files
///   - selection: how to choose the files, see ``WeightFileSelection``
///   - additionalFiles: file names, relative to `modelDirectory`, to load in addition to the
///     selected ones. See ``AdditionalWeightFilesProviding/additionalWeightFiles``.
/// - Throws: ``WeightLoadingError/modelDirectoryIsNotAFileURL(_:)`` when the directory does not
///   name a file,
///   ``WeightLoadingError/weightFileOutsideModelDirectory(entry:modelDirectory:)`` when an index
///   entry leaves the directory, or an error when the index file cannot be read or decoded.
package func safetensorWeightURLs(
    in modelDirectory: URL,
    selection: WeightFileSelection = .automatic,
    additionalFiles: [String] = []
) throws -> [URL] {
    guard modelDirectory.isFileURL else {
        throw WeightLoadingError.modelDirectoryIsNotAFileURL(modelDirectory)
    }
    return try WeightFileListing(modelDirectory: modelDirectory)
        .files(selection: selection, additional: additionalFiles)
        .map(modelDirectory.appendingPathComponent)
}

/// The weight files of a checkpoint and its index, from which a ``WeightFileSelection`` chooses:
/// those of a directory on disk, or those a ``CheckpointManifest`` lists.
struct WeightFileListing {
    /// The name of the file that maps each checkpoint key to its weight file.
    static let indexName = "model.safetensors.index.json"

    /// Where the checkpoint is, which errors name.
    private let location: URL

    /// The safetensors files at the top level of the checkpoint, ordered by name.
    private let topLevel: [String]

    /// The contents of the index, or `nil` when there is none.
    let index: () throws -> Data?

    /// Whether the checkpoint has the file at a path.
    private let contains: (String) -> Bool

    /// The files in `modelDirectory`.
    init(modelDirectory: URL) {
        let contents = (try? contentsOfModelDirectory(modelDirectory)) ?? []
        func path(_ name: String) -> String {
            modelDirectory.appendingPathComponent(name).path
        }
        location = modelDirectory
        topLevel = contents.filter {
            $0.pathExtension == "safetensors" || SelfDescribingWeights.isFile($0)
        }
        .map(\.lastPathComponent).sorted()
        contains = { FileManager.default.fileExists(atPath: path($0)) }
        index = {
            guard FileManager.default.fileExists(atPath: path(Self.indexName)) else { return nil }
            return try Data(contentsOf: modelDirectory.appendingPathComponent(Self.indexName))
        }
    }

    /// The files that `manifest` lists.
    init(_ manifest: CheckpointManifest) {
        location = manifest.location
        topLevel = manifest.headers.keys.filter { !$0.contains("/") }.sorted()
        contains = { manifest.headers[$0] != nil }
        index = { manifest.index }
    }

    /// The files `selection` chooses, then the `additional` ones that are present.
    func files(selection: WeightFileSelection, additional: [String]) throws -> [String] {
        let selected: [String]
        switch selection {
        case .skipped:
            return []
        case .allFilesPresent:
            selected = topLevel
        case .automatic:
            selected = try indexed() ?? conventional
        case .named(let names):
            selected = try named(names)
        case .indexedKeyPrefixes(let prefixes):
            selected = try indexed(forKeyPrefixes: prefixes) ?? conventional
        }
        var seen = Set(selected)
        return selected + additional.filter { contains($0) && seen.insert($0).inserted }
    }

    /// Every weight file of the checkpoint: those at its top level and those its index names.
    func all() throws -> Set<String> {
        try Set(topLevel).union(indexed() ?? [])
    }

    /// The files the index names, or `nil` when there is no index or it names a file the
    /// checkpoint does not contain.
    ///
    /// An index may map weights into a subdirectory, which is a deliberate statement about where
    /// this model's weights live rather than an unrelated file that happens to be nearby.
    private func indexed() throws -> [String]? {
        guard let weightMap = try weightMap() else { return nil }
        let names = Set(weightMap.values).sorted()
        try names.forEach(checkEntry)
        return names.isEmpty || !names.allSatisfy(contains) ? nil : names
    }

    /// The files the index maps a key with one of `prefixes` to, for
    /// ``WeightFileSelection/indexedKeyPrefixes(_:)``, or `nil` when there is no index.
    private func indexed(forKeyPrefixes prefixes: [String]) throws -> [String]? {
        guard let weightMap = try weightMap() else { return nil }
        let names = Set(
            weightMap.compactMap { key, file in
                prefixes.contains(where: key.hasPrefix) ? file : nil
            })
        guard !names.isEmpty else {
            throw WeightLoadingError.indexedKeyPrefixesUnmapped(
                prefixes: prefixes, modelDirectory: location)
        }
        return try named(names.sorted())
    }

    /// The files `names` names, for ``WeightFileSelection/named(_:)``. Each must be present.
    private func named(_ names: [String]) throws -> [String] {
        for name in names {
            try checkEntry(name)
            guard contains(name) else {
                throw WeightLoadingError.namedWeightFileMissing(
                    name: name, modelDirectory: location)
            }
        }
        return names
    }

    /// The conventionally named files, matching `mlx_lm.utils.load_model`'s `model*.safetensors`
    /// glob, with `weight*.safetensors` and then everything as fallbacks.
    private var conventional: [String] {
        ["model", "weight"].lazy
            .map { prefix in topLevel.filter { $0.hasPrefix(prefix) } }
            .first { !$0.isEmpty } ?? topLevel
    }

    /// The name of the weight file that holds each checkpoint key, or `nil` without an index.
    private func weightMap() throws -> [String: String]? {
        try index().map { try JSONDecoder().decode(SafetensorsIndex.self, from: $0).weightMap }
    }

    /// Throws for an entry of the index that can name a file outside the checkpoint.
    ///
    /// The index comes inside a model repository that a person downloads, thus it is input from
    /// outside. A good entry is the relative path of a file in the checkpoint. An entry that
    /// starts at the root of the file system, and one that holds a `..` component, are rejected
    /// by their text alone.
    private func checkEntry(_ entry: String) throws {
        let components = entry.split(separator: "/", omittingEmptySubsequences: false)
        guard !entry.isEmpty, !entry.hasPrefix("/"), !components.contains("..") else {
            throw WeightLoadingError.weightFileOutsideModelDirectory(
                entry: entry, modelDirectory: location)
        }
    }
}

extension WeightFileSelection {
    /// The files `model` names in place of the selection of the caller:
    /// ``indexedKeyPrefixes(_:)`` of the prefixes of an ``IndexedWeightKeyPrefixesProviding``
    /// model, or ``named(_:)`` of the files of an ``ExclusiveWeightFilesProviding`` model.
    fileprivate static func required(by model: BaseLanguageModel) -> WeightFileSelection? {
        if let model = model as? any IndexedWeightKeyPrefixesProviding {
            return .indexedKeyPrefixes(model.indexedWeightKeyPrefixes)
        }
        return (model as? any ExclusiveWeightFilesProviding).map { .named($0.exclusiveWeightFiles) }
    }

    /// The selection of a load whose model requires `required`, which overrides every selection
    /// but ``skipped``.
    func overridden(by required: WeightFileSelection?) -> WeightFileSelection {
        self == .skipped ? self : required ?? self
    }
}

func contentsOfModelDirectory(
    _ directory: URL, includingPropertiesForKeys keys: [URLResourceKey]? = nil,
    options: FileManager.DirectoryEnumerationOptions = []
) throws -> [URL] {
    try FileManager.default.contentsOfDirectory(
        at: directory.resolvingSymlinksInPath(), includingPropertiesForKeys: keys, options: options)
}

/// Decides how
/// ``loadWeights(modelDirectory:model:quantization:perLayerQuantization:weightFileSelection:weightEvaluation:excludedComponents:componentLoading:embeddingStorage:)``
/// quantizes one layer.
///
/// This is the filter that ``applyCheckpoint(_:to:)`` hands to `quantize(model:filter:)`, and it
/// is a gate of two parts:
///
/// 1. The weight files must hold a `<path>.scales` array for the layer. A
///    layer with no such array keeps its high precision, whatever the
///    configuration states.
/// 2. A layer that passes part 1 takes its parameters from the per-layer plan,
///    which gives its own default to every path it does not name. A model with
///    no per-layer plan takes the single default quantization instead.
///
/// - Parameters:
///   - path: The flattened module path of the layer.
///   - weights: The loaded and sanitized weights, keyed by checkpoint key.
///   - quantization: The default quantization, when the configuration states one.
///   - perLayerQuantization: The per-layer plan, when the configuration states one.
/// - Returns: The group size, bit width and mode to quantize the layer with, or
///   `nil` to leave the layer in high precision.
package func quantizationParameters(
    forPath path: String,
    weights: [String: MLXArray],
    quantization: BaseConfiguration.Quantization?,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization?
) -> (groupSize: Int, bits: Int, mode: QuantizationMode)? {
    guard weights["\(path).scales"] != nil else { return nil }
    if let perLayerQuantization {
        return perLayerQuantization.quantization(layer: path)?.asTuple
    }
    return quantization?.asTuple
}

/// The total size of the given weight files, in bytes.
///
/// The sizes come from the file system, thus this reads no weight into memory
/// and it can run before the first weight buffer is made. A file whose size the
/// file system does not report counts as zero.
///
/// Each path is resolved first, because a `huggingface_hub` snapshot holds a
/// symbolic link to a blob for each weight file. `URLResourceValues` reads the
/// LINK, thus an unresolved path answers the size of the link and not the size
/// of the weights: measured on a snapshot of
/// `mlx-community/Llama-3.2-1B-Instruct-4bit`, 76 bytes against 745,270,382.
///
/// - Parameter weightURLs: The URL of each weight file.
/// - Returns: The sum of the sizes of the files, in bytes.
package func weightFileBytes(of weightURLs: [URL]) -> Int {
    weightURLs.reduce(0) { total, url in
        let values = try? url.resolvingSymlinksInPath()
            .resourceValues(forKeys: [.fileSizeKey])
        return total + (values?.fileSize ?? 0)
    }
}

/// Load model weights.
///
/// This is typically called via ``GenericModelFactory/load(from:using:configuration:useLatest:progress:)``.
/// This function loads model weight `safetensor` files in the given `modelDirectory`,
/// calls ``BaseLanguageModel/prepareCheckpoint(_:)`` to allow per-model preprocessing,
/// evaluates the prepared tensors in groups so that the tensors preparation replaces are freed
/// group by group, applies optional quantization, and
/// updates the model with the weights. Derived inference-only state is prepared after the
/// checkpoint update and before the model is evaluated and returned to callers.
///
/// The function first raises the Metal wired-memory limit so that it covers the
/// weight files, through ``ModelWeightResidency``. A weight buffer joins the
/// Metal residency set when it is made, thus the limit must stand before the
/// first file is read. Without that, each decode step makes the whole weight
/// set resident again, which costs 2.10 s for each token of a 141 GiB model
/// against 0.068 s with the limit raised.
///
/// The weight files are chosen from `model.safetensors.index.json` when it names files that
/// exist, and otherwise by the conventional `model*.safetensors` names. A model can name extra
/// files it needs by conforming to ``AdditionalWeightFilesProviding``, or name the only files it
/// reads by conforming to ``ExclusiveWeightFilesProviding``, and a caller can override
/// the choice with ``ModelConfiguration/weightFileSelection``. With
/// ``WeightFileSelection/skipped`` the function reads no file and returns at once. With
/// ``WeightEvaluation/deferred`` the weights stay lazy, and the model is neither evaluated nor
/// prepared.
///
/// The model loads without the `excludedComponents` it supports, see
/// ``ModelComponentsProviding``. Its on-demand components load the first time an input
/// needs them, unless `componentLoading` is ``ComponentLoading/immediate``. Tensors of components
/// that do not load now and of the model's ``BaseLanguageModel/excludedCheckpointNamespaces`` are
/// not read, nor is a tensor outside the prefixes of an ``IndexedWeightKeyPrefixesProviding``
/// model, such as a target's in the files that also hold its drafter.
///
/// Supported frozen tables declared by ``InputOnlyEmbeddingsProviding`` use file-backed
/// storage when the checkpoint is larger than the recommended GPU working set. Select
/// ``EmbeddingStoragePolicy/backed`` or ``EmbeddingStoragePolicy/resident`` to choose.
///
/// The tables of a ``MappedRowTablesProviding`` model are read row by row from the files at any
/// size of the checkpoint, unless `embeddingStorage` is ``EmbeddingStoragePolicy/resident``.
///
/// - Important: Do not rewrite or truncate mapped checkpoint files while the model is in use.
///
/// Loading blocks its thread on file I/O and fans out with `DispatchQueue.concurrentPerform`.
/// Swift concurrency's cooperative threads must never block, thus the load runs on a global
/// queue and this function suspends the caller until it is complete.
///
/// Cancelling the task stops the load before its next read and throws `CancellationError`.
/// A model whose load was cancelled may be partly prepared; discard it.
public func loadWeights(
    modelDirectory: URL, model: BaseLanguageModel,
    quantization: BaseConfiguration.Quantization? = nil,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization? = nil,
    weightFileSelection: WeightFileSelection = .automatic,
    weightEvaluation: WeightEvaluation = .atLoad,
    excludedComponents: Set<ModelComponent> = [],
    componentLoading: ComponentLoading = .onFirstUse,
    embeddingStorage: EmbeddingStoragePolicy = .automatic
) async throws {
    guard weightFileSelection != .skipped else { return }
    let additionalFiles = (model as? any AdditionalWeightFilesProviding)?.additionalWeightFiles
    let weightURLs = try safetensorWeightURLs(
        in: modelDirectory,
        selection: weightFileSelection.overridden(by: .required(by: model)),
        additionalFiles: additionalFiles ?? [])
    await ModelWeightResidency.shared.raise(
        toCoverWeightBytes: weightFileBytes(of: weightURLs))

    let model = SendableBox(model)
    let progress = ModelLoadProgressScope.reporter
    let cancellation = ModelLoadCancellation()
    try await withTaskCancellationHandler {
        try await withCheckedThrowingContinuation {
            (continuation: CheckedContinuation<Void, any Error>) in
            DispatchQueue.global(qos: .userInitiated).async {
                // The caller's withError, task locals and cancellation do not reach this thread.
                continuation.resume(
                    with: Result {
                        try ModelLoadProgressScope.$reporter.withValue(progress) {
                            try ModelLoadCancellation.$current.withValue(cancellation) {
                                try withLoaderThreadError {
                                    try installWeights(
                                        from: weightURLs, into: model.consume(),
                                        quantization: quantization,
                                        perLayerQuantization: perLayerQuantization,
                                        evaluation: weightEvaluation,
                                        excludedComponents: excludedComponents,
                                        componentLoading: componentLoading,
                                        embeddingStorage: embeddingStorage)
                                }
                            }
                        }
                    })
            }
        }
    } onCancel: {
        cancellation.cancel()
    }
}

/// The blocking part of
/// ``loadWeights(modelDirectory:model:quantization:perLayerQuantization:weightFileSelection:weightEvaluation:excludedComponents:componentLoading:embeddingStorage:)``.
///
/// Prepares the components of the model, reads the weight files into a checkpoint, lets the
/// model prepare it, applies the optional quantization, installs the parameters, and then
/// prepares the derived inference state, unless `evaluation` defers both. Runs on the global
/// queue that `loadWeights` dispatches to, never on a cooperative thread.
private func installWeights(
    from weightURLs: [URL], into model: BaseLanguageModel,
    quantization: BaseConfiguration.Quantization?,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization?,
    evaluation: WeightEvaluation,
    excludedComponents: Set<ModelComponent>,
    componentLoading: ComponentLoading,
    embeddingStorage: EmbeddingStoragePolicy
) throws {
    let perLayerQuantization =
        perLayerQuantization
        ?? quantization.map { .init(quantization: $0, perLayerQuantization: [:]) }
    try ModelLoadCancellation.current?.check()
    let excludedNamespaces =
        try prepareComponents(
            of: model, urls: weightURLs, excluded: excludedComponents,
            loading: componentLoading, perLayerQuantization: perLayerQuantization)
        + model.excludedCheckpointNamespaces
    // The checkpoint goes out of scope before materialization, so tensors that preparation
    // replaces are freed by then. The prepared tensors evaluate in groups first, so the
    // results of preparation never all stand beside the tensors they replace.
    //
    // A deferred load keeps every table resident: its weights evaluate later, after the model
    // is split, and file-backed tables would bypass that split. Mapped row tables need no
    // split: every process reads the rows it needs from its own checkpoint files.
    let rowTables =
        embeddingStorage == .resident ? nil : model as? any MappedRowTablesProviding
    let resolvedStorage = embeddingStorage.resolved(
        checkpointBytes: weightFileBytes(of: weightURLs),
        workingSetBytes: GPU.maxRecommendedWorkingSetBytes())
    let embeddingStorage = evaluation == .atLoad ? resolvedStorage : .resident
    var checkpointStorage = CheckpointTensorStorage(
        model: model, policy: embeddingStorage, urls: weightURLs)
    let mappedSpans =
        try rowTables.map { model in
            try checkpointSpans(in: weightURLs) { model.mapsRows(ofTensor: $0) }
        } ?? [:]
    let mappedNames = Set(mappedSpans.keys)
    do {
        var checkpoint = try loadModelCheckpoint(
            urls: weightURLs, excludedNamespaces: excludedNamespaces,
            keyPrefixes: (model as? any IndexedWeightKeyPrefixesProviding)?
                .indexedWeightKeyPrefixes,
            evaluation: evaluation,
            leavesUnread: { [isCandidate = checkpointStorage?.isCandidate] name, tensor in
                mappedNames.contains(name) || isCandidate?(tensor) ?? false
            })
        checkpoint.mapTensors(at: mappedSpans)
        checkpointStorage?.record(checkpoint.weights)
        checkpoint.perLayerQuantization = perLayerQuantization
        checkpoint = try model.prepareCheckpoint(checkpoint)
        try ModelLoadCancellation.current?.check()
        // Back the tables before the grouped evaluation, which would otherwise read them.
        if let checkpointStorage {
            checkpoint = checkpointStorage.backTables(in: checkpoint, of: model)
        }
        if evaluation == .atLoad {
            checkpoint.materializeWeights()
        }
        if let rowTables, !checkpoint.mappedTensors.isEmpty {
            try rowTables.adoptMappedRowTables(of: checkpoint)
            // A checkpoint past the working set leaves no memory to keep its tables cached.
            rowTables.mappedRowTables.forEach { $0.readsAhead = resolvedStorage == .resident }
        }
        try applyCheckpoint(checkpoint, to: model)
    }
    guard evaluation == .atLoad else { return }

    // Runs after the checkpoint is released, so old embedding buffers can be reclaimed.
    let preparedEmbeddings = prepareEmbeddingStorage(
        in: model, policy: embeddingStorage, checkpoint: checkpointStorage)
    checkpointStorage = nil

    // Build derived inference-only state and realize the model while the loader
    // still has exclusive access. Forward passes must remain read-only.
    materializeModelForInference(model)
    if preparedEmbeddings > 0 { Memory.clearCache() }
}

/// Quantizes the layers that `checkpoint` has scales for, with the filter of
/// ``quantizationParameters(forPath:weights:quantization:perLayerQuantization:)``, then
/// updates `module` with strict validation.
///
/// - Parameters:
///   - checkpoint: The prepared checkpoint of the module.
///   - module: The module that receives the weights.
/// - Throws: The error of the update, for example when a weight has no parameter.
func applyCheckpoint(_ checkpoint: ModelCheckpoint, to module: Module) throws {
    let weights = checkpoint.weights
    if let perLayerQuantization = checkpoint.perLayerQuantization {
        quantize(model: module) { path, _ in
            quantizationParameters(
                forPath: path, weights: weights, quantization: nil,
                perLayerQuantization: perLayerQuantization)
        }
    }
    try module.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
}

/// Set when the task awaiting an async load is cancelled. The loader runs on other threads, so
/// it checks this flag instead of the task.
final class ModelLoadCancellation: @unchecked Sendable {
    @TaskLocal static var current: ModelLoadCancellation?

    private let lock = NSLock()
    private var cancelled = false

    func cancel() {
        lock.withLock { cancelled = true }
    }

    /// Throws `CancellationError` once cancelled.
    func check() throws {
        if lock.withLock({ cancelled }) { throw CancellationError() }
    }
}

/// Run `body` in an MLX error scope on the current thread. An MLX error is thrown
/// in place of a later error it caused in `body`, such as a shape mismatch.
func withLoaderThreadError<R>(_ body: () throws -> R) throws -> R {
    try withError { mlxError in
        do {
            return try body()
        } catch {
            try mlxError.check()
            throw error
        }
    }
}
