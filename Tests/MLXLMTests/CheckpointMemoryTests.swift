// Copyright © 2026 Apple Inc.

#if canImport(Darwin)
import Foundation
import MLX
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// The memory a ``CheckpointManifest`` estimates against the memory a load of the checkpoint
/// holds.
struct CheckpointMemoryTests {
    /// Checks the estimate of the checkpoint in `directory` against `memory()` of the model that
    /// the registered factories make of it, loaded with `options`.
    ///
    /// - Parameter castsTensors: Whether the model casts a part of its tensors to a narrower
    ///   type, and so holds less than the estimate.
    /// - Returns: The estimate.
    @discardableResult
    private func expectEstimateMatchesLoad(
        of directory: URL, options: CheckpointLoadOptions = .init(), castsTensors: Bool = false
    ) async throws -> CheckpointMemory {
        let manifest = try CheckpointManifest(modelDirectory: directory)
        let base = try JSONDecoder().decode(
            BaseConfiguration.self, from: manifest.configuration)
        // The registries in the order a load tries their factories.
        var model = try? await VLMTypeRegistry.shared.createModel(
            configuration: manifest.configuration, modelType: base.modelType)
        if model == nil {
            model = try await LLMTypeRegistry.shared.createModel(
                configuration: manifest.configuration, modelType: base.modelType)
        }
        let estimate = try await manifest.memory(options: options)
        try await expect(
            estimate, matchesLoadOf: try #require(model), from: directory,
            quantization: base.perLayerQuantization, options: options, castsTensors: castsTensors)
        if let languageModel = model as? any LanguageModel {
            #expect(estimate.prefillStepSize == languageModel.defaultPrefillStepSize)
        }
        return estimate
    }

    /// Checks `estimate` against `memory()` of `model` after it loads `directory`.
    private func expect(
        _ estimate: CheckpointMemory, matchesLoadOf model: any BaseLanguageModel,
        from directory: URL, quantization: BaseConfiguration.PerLayerQuantization?,
        options: CheckpointLoadOptions, castsTensors: Bool = false
    ) async throws {
        try await loadWeights(
            modelDirectory: directory, model: model, perLayerQuantization: quantization,
            weightFileSelection: options.weightFileSelection,
            weightEvaluation: options.weightEvaluation,
            excludedComponents: options.excludedComponents,
            componentLoading: options.componentLoading, embeddingStorage: options.embeddingStorage)

        // The tensors themselves, whose bytes the estimate states exactly.
        let backed = fileBackedArrays(in: model)
        let components = (model as? any ModelComponentsProviding)?.onDemandComponents ?? []
        let tensors =
            model.parameters().flattened().map(\.1)
            + components.flatMap { $0.loadedTensors() ?? [] }
        let loaded = tensors.reduce(0) { $0 + $1.nbytes }
        let tables = model.namedModules().map(\.1).filter { $0 is FileBackedQuantizedEmbedding }
            .reduce(0) { $0 + $1.parameters().flattened().reduce(0) { $0 + $1.1.nbytes } }
        let memory = try model.memory()
        if castsTensors {
            let distinct = Self.distinctBytes(of: tensors) - tables
            #expect(distinct < estimate.held)
            #expect(Double(distinct) > 0.9 * Double(estimate.held))
            #expect(memory.held >= distinct)
        } else {
            #expect(loaded - tables == estimate.held)
            #expect(memory.held >= loaded - tables)
        }

        // The buffers that hold them. The allocator can give a tensor a used buffer that is up to
        // two pages larger, and a mapped region has a page to spare.
        func roundingBytes(_ residence: CheckpointMemory.Residence, pages: Int) -> Int {
            estimate.tensors.count { $0.residence == residence } * pages * Int(getpagesize())
        }
        #expect(memory.held <= estimate.held + roundingBytes(.held, pages: 2))
        #expect(memory.backed >= estimate.backed)
        #expect(memory.backed <= estimate.backed + roundingBytes(.backed, pages: 2))
        #expect(backed.isEmpty == (estimate.backed == 0))
        #expect(memory.held + memory.backed == memory.total)
    }

    /// The bytes of `tensors`, where those at one address count once, because modules can share a
    /// tensor. The size of their buffers would not do: it depends on the used buffers that earlier
    /// work left in the pool of the allocator.
    private static func distinctBytes(of tensors: [MLXArray]) -> Int {
        let sizes = tensors.map { tensor in
            (
                tensor.asData(access: .noCopy).data.withUnsafeBytes { $0.baseAddress },
                tensor.nbytes
            )
        }
        return Dictionary(sizes, uniquingKeysWith: max).values.reduce(0, +)
    }

    /// Writes a checkpoint of `model`, with every part it has, and calls `body` with its
    /// directory.
    private func withCheckpoint<R>(
        of model: any LanguageModel, json: String, _ body: (URL) async throws -> R
    ) async throws -> R {
        try await withCheckpoint(
            of: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), json: json, body)
    }

    /// Writes a checkpoint of `weights` and calls `body` with its directory.
    private func withCheckpoint<R>(
        of weights: [String: MLXArray], json: String, _ body: (URL) async throws -> R
    ) async throws -> R {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "checkpoint-memory-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(arrays: weights, url: directory.appending(component: "model.safetensors"))
        try Data(json.utf8).write(to: directory.appending(component: "config.json"))
        return try await body(directory)
    }

    // MARK: - Packed weights

    @Test("the estimate of a weights file that describes its model is what its load holds")
    func selfDescribingWeights() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "checkpoint-memory-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"model_type": "neutrino2"}"#.utf8)
            .write(to: directory.appending(component: "config.json"))
        try SelfDescribingWeights.write(
            Inkling2CodedCheckpoint.tensors(seed: 6),
            configuration: Inkling2CodedCheckpoint.configuration,
            to: directory.appending(component: "tiny-mac.weights"))

        let estimate = try await expectEstimateMatchesLoad(of: directory, castsTensors: true)
        #expect(estimate.backed == 0)
        #expect(estimate.unpacked == 8 * 2 * (1152 * 2304 + 576 * 2304))
    }

    @Test("the plan of Inkling 2 states the caches that its prefill fills")
    func inkling2Caches() throws {
        let configuration = try JSONDecoder().decode(
            Inkling2Configuration.self, from: Data(Inkling2CodedCheckpoint.configuration.utf8))
        let shapes = try #require(Inkling2.checkpointPlan(for: configuration).keyValueCaches)
        let model = Inkling2(configuration)
        let caches = try model.newCache(parameters: nil)
        #expect(shapes.count == caches.count)

        let step = 6
        for context in stride(from: step, through: 5 * step, by: step) {
            eval(model(MLXArray(0 ..< Int32(step)).reshaped(1, step), cache: caches))
            for (shape, cache) in zip(shapes, caches) {
                let attention = try #require(cache as? CacheList)[0]
                let numbers = attention.state.reduce(0) { $0 + $1.size }
                #expect(
                    numbers == 2 * shape.heads * shape.headDim
                        * shape.tokenCount(context: context, step: step))
            }
        }
    }

    // MARK: - Mapped row tables

    @Test(
        "the estimate of a qwen4 checkpoint is what its load holds, in every layout",
        arguments: Qwen4ExpTinyFixture.Layout.allCases,
        [EmbeddingStoragePolicy.automatic, .resident])
    func qwen4Layouts(
        layout: Qwen4ExpTinyFixture.Layout, storage: EmbeddingStoragePolicy
    ) async throws {
        try await Qwen4ExpTinyFixture.withCheckpoint(layout) { directory in
            let estimate = try await expectEstimateMatchesLoad(
                of: directory, options: .init(embeddingStorage: storage))
            #expect((estimate.backed > 0) == (storage == .automatic))
        }
    }

    @Test("a deferred load, such as a sharded one, still maps the row tables")
    func deferredLoadMapsRowTables() async throws {
        try await Qwen4ExpTinyFixture.withCheckpoint(.affine8) { directory in
            let manifest = try CheckpointManifest(modelDirectory: directory)
            let atLoad = try await manifest.memory()
            let deferred = try await manifest.memory(
                options: .init(embeddingStorage: .backed, weightEvaluation: .deferred))
            #expect(deferred == atLoad)
        }
    }

    // MARK: - File-backed embeddings

    /// The families that cast a part of their float32 tensors to a 16-bit type at load.
    private static let castingFamilies = ["inkling2_loop", "prism_hadamard_qwen35"]

    @Test(
        "the estimate of each shardable family is what its load holds",
        arguments: RemoteModelExecutor.shardableModelFamilies.sorted(),
        [EmbeddingStoragePolicy.automatic, .backed, .resident])
    func shardableFamilies(family: String, storage: EmbeddingStoragePolicy) async throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "checkpoint-memory-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try await TinyShardCheckpoint.write(family: family, to: directory)
        try await expectEstimateMatchesLoad(
            of: directory, options: .init(embeddingStorage: storage),
            castsTensors: Self.castingFamilies.contains(family))
    }

    /// The `config.json` of a tiny dense decoder of `modelType`.
    private static func denseJSON(_ modelType: String, tied: Bool, quantized: Bool) -> String {
        let quantization =
            quantized ? #""quantization": {"group_size": 64, "bits": 4, "mode": "affine"},"# : ""
        return """
            {"model_type": "\(modelType)", \(quantization)
             "hidden_size": 256, "num_hidden_layers": 2, "intermediate_size": 512,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
             "rms_norm_eps": 1e-6, "vocab_size": 512, "rope_theta": 10000,
             "max_position_embeddings": 1024, "tie_word_embeddings": \(tied)}
            """
    }

    @Test(
        "a table lives in the file only when it is quantized and no head reads it",
        arguments: ["llama", "qwen2", "qwen3"], [false, true])
    func denseDecoders(modelType: String, tied: Bool) async throws {
        for quantized in [false, true] {
            let json = Self.denseJSON(modelType, tied: tied, quantized: quantized)
            let model = try await LLMTypeRegistry.shared.createModel(
                configuration: Data(json.utf8), modelType: modelType)
            if quantized { quantize(model: model, groupSize: 64, bits: 4) }
            try await withCheckpoint(of: model, json: json) { directory in
                let estimate = try await expectEstimateMatchesLoad(
                    of: directory, options: .init(embeddingStorage: .backed))
                #expect((estimate.backed > 0) == (quantized && !tied))
            }
        }
    }

    @Test("the automatic policy backs a table only when the checkpoint fills the working set")
    func automaticPolicyReadsTheWorkingSet() async throws {
        let json = Self.denseJSON("llama", tied: false, quantized: true)
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(json.utf8), modelType: "llama")
        quantize(model: model, groupSize: 64, bits: 4)
        try await withCheckpoint(of: model, json: json) { directory in
            let manifest = try CheckpointManifest(modelDirectory: directory)
            let roomy = try await manifest.memory(options: .init(workingSetBytes: 1 << 40))
            let tight = try await manifest.memory(options: .init(workingSetBytes: 1))
            #expect(roomy.backed == 0)
            #expect(tight.backed > 0)
            #expect(tight.held + tight.backed == roomy.held)
        }
    }

    // MARK: - Components

    @Test("a component that loads on first use is not held until then")
    func onDemandComponents() async throws {
        let json = LFM3VLComponentTests.configurationJSON
        let model = LFM3VL(
            try JSONDecoder().decode(LFM3VLConfiguration.self, from: Data(json.utf8)))
        try await withCheckpoint(of: model, json: json) { directory in
            let onFirstUse = try await expectEstimateMatchesLoad(of: directory)
            let immediate = try await expectEstimateMatchesLoad(
                of: directory, options: .init(componentLoading: .immediate))
            let excluded = try await expectEstimateMatchesLoad(
                of: directory, options: .init(excludedComponents: [.vision]))
            #expect(onFirstUse == excluded)
            #expect(immediate.held > onFirstUse.held)
            #expect(immediate.tensors.allSatisfy { $0.residence == .held })
        }
    }

    // MARK: - Drafters

    @Test(
        "the drafter a checkpoint carries is no part of the target, and has an estimate of its own")
    func checkpointDrafter() async throws {
        try await Qwen4ExpTinyFixture.withCheckpoint(.affine8) { directory in
            let target = try await CheckpointManifest(modelDirectory: directory).memory()
            try save(
                arrays: Qwen4ExpMTPFixtures.checkpointWeights(),
                url: directory.appending(component: Qwen4ExpMTPCheckpointLayout.fileName))
            let beside = try await CheckpointManifest(modelDirectory: directory).memory()
            #expect(beside.held == target.held)
            #expect(beside.backed == target.backed)
        }
        let drafter = try Qwen4ExpMTPFixtures.drafter()
        try await withCheckpoint(
            of: Qwen4ExpMTPFixtures.checkpointWeights(), json: Qwen4ExpMTPReferenceValues.configJSON
        ) { directory in
            let manifest = try CheckpointManifest(modelDirectory: directory)
            let estimate = try #require(
                try await MTPDrafterRegistration.qwen4Exp.memory(of: manifest))
            #expect(estimate.held > 0)
            try await expect(
                estimate, matchesLoadOf: drafter, from: directory, quantization: nil,
                options: .init())
        }
    }

    @Test("a checkpoint with no drafter has no drafter memory")
    func noDrafter() async throws {
        let json = Self.denseJSON("llama", tied: true, quantized: false)
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(json.utf8), modelType: "llama")
        try await withCheckpoint(of: model, json: json) { directory in
            let manifest = try CheckpointManifest(modelDirectory: directory)
            #expect(try await MTPDrafterRegistration.qwen4Exp.memory(of: manifest) == nil)
        }
    }

    // MARK: - Manifests

    @Test("the index of the weight files leaves out a file it does not name")
    func indexSelectsTheFiles() async throws {
        let json = Self.denseJSON("llama", tied: true, quantized: false)
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(json.utf8), modelType: "llama")
        try await withCheckpoint(of: model, json: json) { directory in
            let alone = try await CheckpointManifest(modelDirectory: directory).memory()
            try save(
                arrays: ["stray.weight": MLXArray.zeros([1024])],
                url: directory.appending(component: "model-stray.safetensors"))
            let unindexed = try await CheckpointManifest(modelDirectory: directory).memory()
            #expect(unindexed.held > alone.held)
            let map = Dictionary(
                uniqueKeysWithValues: alone.tensors.map { ($0.name, "model.safetensors") })
            try JSONSerialization.data(withJSONObject: ["weight_map": map])
                .write(to: directory.appending(component: "model.safetensors.index.json"))
            try await #expect(expectEstimateMatchesLoad(of: directory) == alone)
        }
    }

    /// A manifest of `configuration` alone, as a repository gives it before a download.
    private static func manifest(_ configuration: String) -> CheckpointManifest {
        CheckpointManifest(
            location: URL(filePath: "org/model"), configuration: Data(configuration.utf8),
            index: nil, headers: [:])
    }

    @Test("a model type that no factory has gives no estimate")
    func unknownModelType() async throws {
        let manifest = Self.manifest(#"{"model_type": "nothing"}"#)
        await #expect(throws: ModelFactoryError.self) { try await manifest.memory() }
        await #expect(throws: ModelFactoryError.self) { try await manifest.cacheStatus() }
    }

    // MARK: - Caches

    /// How the caches of one model start at one number of bits.
    struct CacheStart {
        /// The `config.json` of the model.
        let configuration: String

        /// The bits of the quantized cache.
        let kvBits: Int

        /// Whether a prefill stores full precision and quantizes afterwards.
        let growsInFullPrecision: Bool
    }

    /// A model that attends to a quantized cache from its first token, one that does not, and one
    /// whose kernels read 8-bit rows only.
    private static let cacheStarts = [
        CacheStart(
            configuration: denseJSON("llama", tied: true, quantized: false), kvBits: 8,
            growsInFullPrecision: false),
        CacheStart(
            configuration: denseJSON("starcoder2", tied: true, quantized: false), kvBits: 8,
            growsInFullPrecision: true),
        CacheStart(
            configuration: Inkling2TinyModels.targetJSON, kvBits: 8,
            growsInFullPrecision: false),
        CacheStart(
            configuration: Inkling2TinyModels.targetJSON, kvBits: 4, growsInFullPrecision: true),
    ]

    @Test(
        "the prefill of a quantized cache grows in full precision unless the cache starts packed",
        arguments: cacheStarts)
    func cacheStart(_ start: CacheStart) async throws {
        let manifest = Self.manifest(start.configuration)
        let quantized = GenerateParameters(kvBits: start.kvBits, kvGroupSize: 32)

        let status = try await manifest.cacheStatus(parameters: quantized)
        #expect(status.growsInFullPrecision == start.growsInFullPrecision)
        #expect((status.compressedLayerCount == 0) == start.growsInFullPrecision)
        #expect(try await manifest.cacheStatus().growsInFullPrecision)
    }
}
#endif
