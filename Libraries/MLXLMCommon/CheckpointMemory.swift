// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// The options of a load that decide which tensors it holds in memory.
public struct CheckpointLoadOptions: Sendable {
    /// Where the embedding tables live.
    public var embeddingStorage: EmbeddingStoragePolicy
    /// How the weight files are chosen.
    public var weightFileSelection: WeightFileSelection
    /// When the weights evaluate. A deferred load backs no embedding table with its file.
    public var weightEvaluation: WeightEvaluation
    /// The on-demand components the model loads without.
    public var excludedComponents: Set<ModelComponent>
    /// When the on-demand components load.
    public var componentLoading: ComponentLoading
    /// The GPU working set that ``EmbeddingStoragePolicy/automatic`` compares the checkpoint
    /// with, or `nil` when it is unknown.
    public var workingSetBytes: Int?

    /// The options of a load on this Mac, with the defaults of
    /// ``loadWeights(modelDirectory:model:quantization:perLayerQuantization:weightFileSelection:weightEvaluation:excludedComponents:componentLoading:embeddingStorage:)``.
    public init(
        embeddingStorage: EmbeddingStoragePolicy = .automatic,
        weightFileSelection: WeightFileSelection = .automatic,
        weightEvaluation: WeightEvaluation = .atLoad,
        excludedComponents: Set<ModelComponent> = [],
        componentLoading: ComponentLoading = .onFirstUse,
        workingSetBytes: Int? = GPU.maxRecommendedWorkingSetBytes()
    ) {
        self.embeddingStorage = embeddingStorage
        self.weightFileSelection = weightFileSelection
        self.weightEvaluation = weightEvaluation
        self.excludedComponents = excludedComponents
        self.componentLoading = componentLoading
        self.workingSetBytes = workingSetBytes
    }
}

/// The memory a model will hold for its checkpoint, estimated before the load.
///
/// ``ModelMemory`` measures the same two numbers after the load, in buffers, which end on whole
/// pages. A tensor counts at its stored size, so a model that casts one to a narrower type holds
/// less than its estimate.
public struct CheckpointMemory: Sendable, Equatable {
    /// Where the bytes of a tensor are after a load.
    public enum Residence: Sendable, Equatable {
        /// In memory, for as long as the model lives.
        case held
        /// In the checkpoint file. Lookups read rows of it, and the system can reclaim the pages.
        case backed
        /// Nowhere: the model does not read the tensor, or drops it.
        case unread
    }

    /// One tensor of the weight files the model reads.
    public struct Tensor: Sendable, Equatable {
        /// The name of the tensor as stored.
        public let name: String
        /// The bytes of the tensor after the load.
        public let byteCount: Int
        /// Where they are after the load.
        public let residence: Residence
    }

    /// The tensors, ordered by name.
    public let tensors: [Tensor]

    /// The bytes of the buffers into which the model decodes a part of its packed weights for one
    /// step of a prefill: ``CheckpointPlan/unpackedBytes``. They come on top of ``held`` while a
    /// step runs.
    public let unpacked: Int

    /// The tokens the model reads in one step of a prefill, which the memory of a generation
    /// grows with.
    public let prefillStepSize: Int

    /// The attention caches the model makes for a conversation: ``CheckpointPlan/keyValueCaches``,
    /// or `nil` when the model does not state them.
    public let keyValueCaches: [KeyValueCacheShape]?

    /// The bytes the model holds in memory.
    ///
    /// Packed weights that a model computes on over the mapped file count as held too. The system
    /// can take back their pages, but every pass reads all of them, so a Mac without room for
    /// them would read the file again for every token.
    public var held: Int { bytes(.held) }

    /// The bytes the model reads from the files.
    public var backed: Int { bytes(.backed) }

    private func bytes(_ residence: Residence) -> Int {
        tensors.reduce(0) { $0 + ($1.residence == residence ? $1.byteCount : 0) }
    }
}

/// What a checkpoint says about itself without its tensor data: `config.json`, the index of the
/// weight files, and their headers. A few megabytes, which a caller can read from a model
/// repository before it downloads the weights.
public struct CheckpointManifest: Sendable {
    /// Where the checkpoint is, which errors name.
    public let location: URL
    /// The contents of `config.json`.
    public let configuration: Data
    /// The contents of `model.safetensors.index.json`, or `nil` when there is none.
    public let index: Data?
    /// The header of each safetensors file, by its path in the checkpoint.
    public let headers: [String: SafetensorsHeader]

    /// The patterns of the weight files in a model repository.
    ///
    /// `*-mac.weights` is the file for Macs of a repository whose weights describe their model
    /// (``SelfDescribingWeights``), which holds those for other machines beside it.
    public static let weightFilePatterns = ["*.safetensors", "*-mac.weights"]

    /// Whether the file at `path` of a model repository is a weight file, by its name.
    public static func isWeightFile(_ path: String) -> Bool {
        weightFilePatterns.contains { fnmatch($0, path, 0) == 0 }
    }

    /// A header that describes its model completes `configuration`.
    public init(
        location: URL, configuration: Data, index: Data?, headers: [String: SafetensorsHeader]
    ) {
        self.location = location
        self.configuration =
            headers.values.lazy.compactMap(\.selfDescription).first
            .flatMap { try? $0.completed(configuration) } ?? configuration
        self.index = index
        self.headers = headers
    }

    /// Reads the manifest of the checkpoint in `modelDirectory`.
    ///
    /// - Throws: ``SafetensorsHeaderError`` for a file with no whole header, ``WeightLoadingError``
    ///   for an index that leaves the directory, or the error of the file system.
    public init(modelDirectory: URL) throws {
        let files = WeightFileListing(modelDirectory: modelDirectory)
        self.init(
            location: modelDirectory,
            configuration: try Data(contentsOf: modelDirectory.appending(component: "config.json")),
            index: try files.index(),
            headers: Dictionary(
                uniqueKeysWithValues: try files.all().map { name in
                    let handle = try FileHandle(
                        forReadingFrom: modelDirectory.appendingPathComponent(name))
                    defer { try? handle.close() }
                    return (name, try SafetensorsHeader.read(from: handle))
                }))
    }

    /// The memory a load of this checkpoint will hold, for the model that the registered model
    /// factories would make of it.
    ///
    /// No model is made and no weight is read.
    ///
    /// ```swift
    /// let memory = try await CheckpointManifest(modelDirectory: directory).memory()
    /// print(memory.held, memory.backed)
    /// ```
    ///
    /// - Throws: ``ModelFactoryError/unsupportedModelType(_:)`` when no factory has the model
    ///   type, a decoding error of `config.json`, or ``WeightLoadingError``.
    public func memory(options: CheckpointLoadOptions = .init()) async throws -> CheckpointMemory {
        // The factories in the order a load tries them.
        try await load { try await memory(for: $0, options: options) }
    }

    /// The memory a load of this checkpoint by `factory` will hold.
    public func memory(
        for factory: any GenericModelFactory, options: CheckpointLoadOptions = .init()
    ) async throws -> CheckpointMemory {
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configuration)
        let plan = try await factory.checkpointPlan(
            configuration: configuration, modelType: base.modelType)
        return try memory(
            of: plan, quantization: base.perLayerQuantization, options: options)
    }

    /// The caches that a generation with `parameters` starts with, for the model that the
    /// registered model factories would make of this checkpoint.
    ///
    /// The model is made without weights and reads no token, and nothing is evaluated.
    ///
    /// - Throws: ``ModelFactoryError/unsupportedModelType(_:)`` when no factory has the model
    ///   type, or a decoding error of `config.json`.
    public func cacheStatus(parameters: GenerateParameters? = nil) async throws -> KVCacheStatus {
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configuration)
        return try await load {
            try await $0.cacheStatus(
                configuration: configuration, modelType: base.modelType, parameters: parameters)
        }
    }

    /// The memory a load by `plan` will hold.
    func memory(
        of plan: CheckpointPlan, quantization: BaseConfiguration.PerLayerQuantization?,
        options: CheckpointLoadOptions
    ) throws -> CheckpointMemory {
        let files = try WeightFileListing(self).files(
            selection: options.weightFileSelection.overridden(by: plan.requiredFiles),
            additional: plan.additionalFiles
        ).compactMap { headers[$0] }
        let storage = options.embeddingStorage.resolved(
            checkpointBytes: files.reduce(0) { $0 + $1.fileByteCount },
            workingSetBytes: options.workingSetBytes)
        let backsEmbeddings = storage == .backed && options.weightEvaluation == .atLoad
        // As in a load, a later file replaces a tensor of an earlier one.
        let sizes = files.reduce(into: [String: Int]()) { sizes, header in
            for tensor in header.tensors { sizes[tensor.name] = tensor.dataOffsets.count }
        }

        /// Whether the tensor is a part of an input-only table that can live in the file: a
        /// frozen one, as the loader makes only of affine quantized tables.
        func isBackedEmbedding(_ name: String) -> Bool {
            let path = name.split(separator: ".")
            guard backsEmbeddings, let part = path.last, let table = path.dropLast().last,
                plan.inputOnlyTables.contains(String(table)),
                ["weight", "scales", "biases"].contains(part)
            else { return false }
            let layer = path.dropLast().joined(separator: ".")
            return sizes["\(layer).scales"] != nil
                && quantization?.quantization(layer: layer)?.mode == .affine
        }

        let leavesOut = plan.leavesOut(options: options)
        func residence(of name: String) -> CheckpointMemory.Residence {
            if leavesOut(name) { return .unread }
            if options.embeddingStorage != .resident, plan.mapsRows(name) { return .backed }
            return isBackedEmbedding(name) ? .backed : .held
        }
        return CheckpointMemory(
            tensors: sizes.sorted { $0.key < $1.key }.map {
                .init(
                    name: $0.key, byteCount: plan.widens($0.key) ? 2 * $0.value : $0.value,
                    residence: residence(of: $0.key))
            },
            unpacked: plan.unpackedBytes,
            prefillStepSize: plan.prefillStepSize, keyValueCaches: plan.keyValueCaches)
    }
}
