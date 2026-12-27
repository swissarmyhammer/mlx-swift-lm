// Copyright © 2026 Apple Inc.

import Foundation

/// The keys and values that one attention cache of a model holds for each token.
public struct KeyValueCacheShape: Sendable, Hashable, Codable {
    /// The key and value heads.
    public let heads: Int
    /// The width of one head.
    public let headDim: Int
    /// The newest tokens the cache keeps, or `nil` when it keeps them all.
    public let window: Int?

    public init(heads: Int, headDim: Int, window: Int? = nil) {
        self.heads = heads
        self.headDim = headDim
        self.window = window
    }

    /// The most tokens the cache holds while a prefill reads `context` tokens in steps of `step`.
    ///
    /// Every token of a step needs its own window, so a cache with a window lets go of the tokens
    /// before it only when the next step comes.
    public func tokenCount(context: Int, step: Int) -> Int {
        window.map { min(context, $0 - 1 + step) } ?? context
    }
}

/// What a model does with each tensor of its checkpoint, as its configuration decides it.
///
/// The plan is known before a model is made or a weight is read. ``CheckpointManifest/memory(options:)``
/// applies it to the headers of the weight files to say how much memory a load will hold.
///
/// The default plan holds every tensor of the selected files. A model that leaves tensors
/// unread, or reads some from the files, states it through ``CheckpointPlanProviding``.
public struct CheckpointPlan: Sendable {
    /// The namespaces the model never reads: its
    /// ``BaseLanguageModel/excludedCheckpointNamespaces``.
    public var unreadNamespaces: [String] = []

    /// The parts that make up each component: ``ModelComponentsProviding/modelComponents``.
    public var components: [ModelComponent: [CheckpointComponent]] = [:]

    /// The components that load on first use: ``ModelComponentsProviding/onDemandComponents``.
    public var onDemandComponents: Set<ModelComponent> = []

    /// The destinations of the parts that load with the model. A part that is neither built in
    /// nor on demand is absent from the model, and is not read.
    public var builtInModules: Set<String> = []

    /// Whether the model has no head of its own, and so drops the head of a checkpoint.
    public var tiedWordEmbeddings = false

    /// The module names of the tables ``InputOnlyEmbeddingsProviding`` declares.
    public var inputOnlyTables: Set<String> = []

    /// Whether the model reads the rows of a tensor from the file, by its name as stored:
    /// ``MappedRowTablesProviding/mapsRows(ofTensor:)``.
    public var mapsRows: @Sendable (String) -> Bool = { _ in false }

    /// Whether the model drops a tensor after it is read, by its name as stored.
    public var drops: @Sendable (String) -> Bool = { _ in false }

    /// Whether the model keeps a tensor that is stored in half precision in float32, by its name as
    /// stored.
    public var widens: @Sendable (String) -> Bool = { _ in false }

    /// The bytes of the buffers into which the model decodes packed weights for a step of a
    /// prefill, or 0 when it decodes none.
    public var unpackedBytes = 0

    /// The files the model names in place of the selection of the caller. See
    /// ``IndexedWeightKeyPrefixesProviding`` and ``ExclusiveWeightFilesProviding``.
    public var requiredFiles: WeightFileSelection?

    /// The files the model reads beside the selected ones. See ``AdditionalWeightFilesProviding``.
    public var additionalFiles: [String] = []

    /// The tokens the model reads in one step of a prefill:
    /// ``LanguageModel/defaultPrefillStepSize``.
    public var prefillStepSize = PrefillParameters.defaultStepSize

    /// The attention caches the model makes for a conversation, one for each visit of a layer, or
    /// `nil` when the model does not state them.
    public var keyValueCaches: [KeyValueCacheShape]?

    /// The plan that holds every tensor.
    public init() {}

    /// The module name of the token embeddings.
    private static let tokenEmbeddings = "embed_tokens"

    /// Declares the token embeddings: the output projection when tied, else an input-only table.
    mutating func setTokenEmbeddings(tied: Bool) {
        tiedWordEmbeddings = tied
        if !tied { inputOnlyTables.insert(Self.tokenEmbeddings) }
    }

    /// The plan of a model whose token embeddings are input-only unless they are `tied`.
    package static func tokenEmbeddings(tied: Bool) -> CheckpointPlan {
        var plan = CheckpointPlan()
        plan.setTokenEmbeddings(tied: tied)
        return plan
    }

    /// The plan of a model that reads all but some namespaces.
    package static func leavingOut(namespaces: [String]) -> CheckpointPlan {
        var plan = CheckpointPlan()
        plan.unreadNamespaces = namespaces
        return plan
    }

    /// The plan of a drafter that keeps only the tensors whose names start with one of
    /// `prefixes`, and drops the target's in the same files.
    package static func keeping(prefixes: [String]) -> CheckpointPlan {
        var plan = CheckpointPlan()
        plan.requiredFiles = .indexedKeyPrefixes(prefixes)
        plan.drops = { name in !prefixes.contains(where: name.hasPrefix) }
        return plan
    }

    /// The plan of a model whose `components` all load on first use.
    package static func onDemand(_ components: [ModelComponent: [CheckpointComponent]])
        -> CheckpointPlan
    {
        var plan = CheckpointPlan()
        plan.components = components
        plan.onDemandComponents = Set(components.keys)
        return plan
    }

    /// The namespaces of the components a load does not read now.
    private func unloadedNamespaces(excluded: Set<ModelComponent>, loading: ComponentLoading)
        -> [String]
    {
        components.flatMap { component, parts in
            let loadsNow =
                onDemandComponents.contains(component)
                && loading == .immediate && !excluded.contains(component)
            return loadsNow
                ? []
                : parts.filter { !builtInModules.contains($0.destination) }.flatMap(\.namespaces)
        }
    }

    /// Whether a load with `options` drops a tensor or does not read it, by its name.
    func leavesOut(options: CheckpointLoadOptions) -> (String) -> Bool {
        let unread = CheckpointNameMapping(
            (unreadNamespaces
                + unloadedNamespaces(
                    excluded: options.excludedComponents, loading: options.componentLoading))
                .map { .excludePrefix($0) })
        return { [self] name in
            unread.mapName(name) == nil || drops(name)
                || tiedWordEmbeddings && isLanguageModelHead(name)
        }
    }
}

/// A model that does not hold every tensor of its checkpoint, and says so from its configuration.
///
/// The plan states before a load what the loader asks the model during it, so a type states both
/// from the same constants:
///
/// ```swift
/// extension CaptionerModel: CheckpointPlanProviding {
///     public static func checkpointPlan(for _: CaptionerConfiguration) -> CheckpointPlan {
///         var plan = CheckpointPlan()
///         plan.components = CaptionerCheckpoint.components
///         plan.onDemandComponents = [.vision]
///         return plan
///     }
/// }
/// ```
public protocol CheckpointPlanProviding: BaseLanguageModel {
    /// The configuration the model is made from.
    associatedtype PlanConfiguration

    /// The plan of the model that `configuration` makes.
    static func checkpointPlan(for configuration: PlanConfiguration) -> CheckpointPlan
}

extension CheckpointPlanProviding {
    /// The plan for a configuration of an unknown type, or `nil` when the model has another.
    fileprivate static func checkpointPlan(forAny configuration: Any) -> CheckpointPlan? {
        (configuration as? PlanConfiguration).map(checkpointPlan(for:))
    }
}

/// A model that never reads some namespaces of its checkpoint, whatever its configuration, such
/// as a multi-token prediction head that generation does not use.
///
/// The names are both what the loader skips and what the plan leaves out.
public protocol UnreadNamespacesProviding: CheckpointPlanProviding {
    /// The namespaces the model never reads, as the checkpoint names them.
    static var unreadNamespaces: [String] { get }
}

extension UnreadNamespacesProviding {
    public var excludedCheckpointNamespaces: [String] { Self.unreadNamespaces }

    public static func checkpointPlan(for _: PlanConfiguration) -> CheckpointPlan {
        .leavingOut(namespaces: unreadNamespaces)
    }
}

/// How a registry makes a model from a `config.json`, and what the model does with its
/// checkpoint.
public struct ModelCreator<T> {
    /// Makes the model of a `config.json`.
    package let create: (Data) throws -> T

    /// The plan of the model of a `config.json`, without making the model.
    package let checkpointPlan: (Data) throws -> CheckpointPlan

    /// A creator with a plan of its own. Without one, the model holds every tensor.
    public init(
        create: @escaping (Data) throws -> T,
        checkpointPlan: @escaping (Data) throws -> CheckpointPlan = { _ in CheckpointPlan() }
    ) {
        self.create = create
        self.checkpointPlan = checkpointPlan
    }

    /// The creator of a model type from a `config.json` that decodes as `Configuration`, which is
    /// validated when it is ``ModelConfigurationValidating``.
    ///
    /// - Parameters:
    ///   - configuration: The configuration of the model.
    ///   - model: The type of the model.
    ///   - checkpointPlan: The plan of a configuration that is not the
    ///     ``CheckpointPlanProviding/PlanConfiguration`` of `model`, or `nil` for the plan of
    ///     `model`.
    ///   - make: Makes the model of a validated configuration.
    package init<Configuration: Decodable, Model>(
        _ configuration: Configuration.Type, _ model: Model.Type,
        checkpointPlan: ((Configuration) -> CheckpointPlan)? = nil,
        make: @escaping (Configuration) throws -> T
    ) {
        func decoded(_ data: Data) throws -> Configuration {
            let configuration = try JSONDecoder.json5().decode(Configuration.self, from: data)
            try (configuration as? any ModelConfigurationValidating)?.validateModelConfiguration()
            return configuration
        }
        create = { try make(decoded($0)) }
        self.checkpointPlan = { data in
            let configuration = try decoded(data)
            return checkpointPlan?(configuration)
                ?? (model as? any CheckpointPlanProviding.Type)?
                .checkpointPlan(forAny: configuration)
                ?? CheckpointPlan()
        }
    }
}
