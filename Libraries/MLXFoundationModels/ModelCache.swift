// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import Foundation
import MLX
import MLXGuidedGeneration
import MLXLMCommon

// MARK: - Constraint Cache Kind

/// Selects which xgrammar constructor a cached template was compiled
/// with. Used by the constraint cache so a JSON-schema source and a
/// structural-tag source can never alias even if their text collides.
enum ConstraintKind {
    case json
    case structuralTag
}

// MARK: - Tokenizer Bias Cache Entry

/// Tokenizer-derived logit biases and token sets, cached per model. Each field
/// is a pure function of the tokenizer, so it is identical for a model's
/// lifetime.
///
/// `@unchecked Sendable` covers the two `MLXArray` fields only, which are not
/// `Sendable`: every field is `let` and read-only after construction (the
/// arrays are only *added* to logits in `GuidedGenerationLoop`, never
/// mutated), and the entry is shared across actors via `ModelCache` — the same
/// pattern as `GrammarTokenizer`/`GrammarConstraint` in `XGrammarBridge.swift`.
/// The token sets and ``stringTokens`` are `Sendable` values themselves.
final class TokenizerBias: @unchecked Sendable {
    let closing: MLXArray
    let whitespace: MLXArray
    let whitespaceTokenIDs: Set<Int>
    /// The tokens that move the JSON string state, with the tokens that close a string.
    let stringTokens: JSONStringTokens

    init(
        closing: MLXArray, whitespace: MLXArray, whitespaceTokenIDs: Set<Int>,
        stringTokens: JSONStringTokens
    ) {
        self.closing = closing
        self.whitespace = whitespace
        self.whitespaceTokenIDs = whitespaceTokenIDs
        self.stringTokens = stringTokens
    }
}

// MARK: - Model Cache Actor

/// Thread-safe model cache using Swift actor isolation.
/// Prevents race conditions when multiple concurrent requests try to load the model.
/// Supports caching multiple models by their identifiers.
actor ModelCache {
    /// Class wrapper around `Task` so actor-reentrancy supersession guards can
    /// use `===` identity comparison. `Task` is a value type; a wrapper lets us
    /// detect whether `evictAll()` replaced a loading entry mid-flight.
    private final class LoadTask<Value: Sendable> {
        let task: Task<Value, Error>
        init(_ task: Task<Value, Error>) { self.task = task }
    }

    /// The identity of an MTP drafter in the cache: the model it drafts for, and the drafter.
    /// Two models that name the same drafter checkpoint load it each for itself, thus evicting
    /// one model frees its own drafter only.
    struct DrafterKey: Hashable {

        /// The identity of the model the drafter drafts for.
        let modelID: String

        /// The identity of the drafter checkpoint.
        ///
        /// Read by the synthesized `Hashable` conformance, which keeps two drafters of one
        /// model apart in ``drafters`` and ``drafterLoadingTasks``; periphery sees no caller.
        // periphery:ignore
        let drafterID: String
    }

    private var containers: [String: ModelContainer] = [:]
    private var loadingTasks: [String: LoadTask<ModelContainer>] = [:]
    /// The loaded MTP drafters, one for each model and drafter checkpoint.
    private var drafters: [DrafterKey: MTPDrafterContainer] = [:]
    /// In-flight drafter loads, so that concurrent callers share one load.
    private var drafterLoadingTasks: [DrafterKey: LoadTask<MTPDrafterContainer>] = [:]
    /// In-flight loads tagged as a warmup of an already-present model, which
    /// must NOT surface as `.downloading` (there is no user-facing download).
    /// A subset of `loadingTasks`' keys. See `load` and `isDownloading`.
    private var suppressedLoadIDs: Set<String> = []
    private var grammarTokenizers: [String: GrammarTokenizer] = [:]
    /// Compiled grammars keyed by model, kind, fast-forward setting and source.
    /// Each request takes a fresh matcher over one instead of recompiling.
    private var constraintTemplates: [String: GrammarConstraint] = [:]
    /// Template keys from least to most recently used.
    private var constraintTemplateOrder: [String] = []
    /// Upper bound on cached templates across all models. A compiled grammar
    /// for a large vocabulary costs tens of MB, so the cache stays small.
    static let maxConstraintTemplates = 8
    /// Number of grammars compiled so far. Test seam for the template cache.
    private(set) var constraintCompilationCount = 0
    /// Cached per-model logit biases (closing + whitespace). Pure functions of
    /// the tokenizer, so computed once per model and reused across requests.
    private var tokenizerBiases: [String: TokenizerBias] = [:]
    /// Most recent load error per model. Cleared on a subsequent successful
    /// load. Surfaced through `MLXLanguageModel.availability` so callers can
    /// distinguish "never tried" from "tried and failed".
    private var lastErrors: [String: any Error] = [:]

    /// Gets the cached model container for the given model ID, loading it if necessary.
    /// Concurrent callers for the same model will share the same loading task, preventing duplicate loads.
    ///
    /// The `loader` closure carries the transport types (downloader, tokenizer
    /// loader). Keeping them out of the cache means the cache itself stays
    /// agnostic of how a container is acquired -- first caller wins; later
    /// callers reuse the cached container regardless of which loader they
    /// brought along.
    ///
    /// The loader must honor cancellation while it is suspended: `evictAll()` and
    /// `remove(modelID:)` cancel the registered load task, and a loader that
    /// ignores cancellation keeps running and keeps its awaiter waiting.
    func load(
        modelID: String,
        suppressDownloadingState: Bool = false,
        loader: @Sendable @escaping () async throws -> ModelContainer
    ) async throws -> ModelContainer {
        if let cached = containers[modelID] {
            return cached
        }

        if let existingLoadTask = loadingTasks[modelID] {
            // Coalesced onto an in-flight load: the first caller's
            // classification (downloading vs. suppressed) stands — we do not
            // re-tag. This collision is benign because the suppress decision is
            // conditioned on disk-presence: a warmup and a genuine download for
            // a not-yet-present model both classify as downloading, so they
            // agree; when the model IS present, `availability` resolves to
            // `.available` regardless of the in-flight load.
            return try await existingLoadTask.task.value
        }

        let loadTask = LoadTask(
            Task<ModelContainer, Error> {
                try await loader()
            })
        loadingTasks[modelID] = loadTask
        // Tag a warmup-of-an-already-present model out of the `.downloading`
        // signal (computed by the caller as warmup AND modelExistsOnDisk()).
        if suppressDownloadingState {
            suppressedLoadIDs.insert(modelID)
        }

        do {
            let loaded = try await loadTask.task.value
            // Supersession guard: `evict()`/`evictAll()` may have removed this
            // load while it was suspended (actor reentrancy). If we are no longer
            // the registered task, hand the awaiter its container but do NOT
            // re-populate the cache — ARC frees the weights when the awaiter
            // releases it.
            guard loadingTasks[modelID] === loadTask else { return loaded }
            containers[modelID] = loaded
            loadingTasks[modelID] = nil
            suppressedLoadIDs.remove(modelID)
            lastErrors[modelID] = nil
            return loaded
        } catch {
            // Same guard on the failure path: a superseded load must not re-add a
            // stale lastErrors entry for a model nobody holds.
            if loadingTasks[modelID] === loadTask {
                loadingTasks[modelID] = nil
                suppressedLoadIDs.remove(modelID)
                lastErrors[modelID] = error
            }
            throw error
        }
    }

    /// Gets the cached MTP drafter for `key`, loading it if necessary.
    ///
    /// Concurrent callers for the same key share one load, as concurrent model loads do. A
    /// load that `remove(modelID:)` or `evictAll()` superseded while it ran hands its awaiter
    /// the drafter but does not cache it, and the loader must honor the cancellation that
    /// eviction sends.
    ///
    /// - Parameters:
    ///   - key: the model and the drafter checkpoint.
    ///   - loader: loads the drafter.
    /// - Returns: the drafter.
    /// - Throws: the error of the load.
    func loadDrafter(
        _ key: DrafterKey,
        loader: @Sendable @escaping () async throws -> MTPDrafterContainer
    ) async throws -> MTPDrafterContainer {
        if let cached = drafters[key] {
            return cached
        }
        if let existingLoadTask = drafterLoadingTasks[key] {
            return try await existingLoadTask.task.value
        }
        let loadTask = LoadTask(Task<MTPDrafterContainer, Error> { try await loader() })
        drafterLoadingTasks[key] = loadTask
        defer {
            if drafterLoadingTasks[key] === loadTask {
                drafterLoadingTasks[key] = nil
            }
        }
        let loaded = try await loadTask.task.value
        if drafterLoadingTasks[key] === loadTask {
            drafters[key] = loaded
        }
        return loaded
    }

    /// Whether a *genuine download* is in flight for the given model: a load
    /// task is running and it was not tagged as a warmup of an already-present
    /// model. Drives `availability`'s `.downloading` state, so a background
    /// warmup of an already-downloaded model does not spuriously report
    /// `.downloading`. (A warmup that triggers a real fetch is not tagged and
    /// does report here.)
    func isDownloading(modelID: String) -> Bool {
        loadingTasks[modelID] != nil && !suppressedLoadIDs.contains(modelID)
    }

    /// The most recent load error for the given model, if a previous attempt
    /// failed and no successful load has happened since.
    func lastError(modelID: String) -> (any Error)? {
        lastErrors[modelID]
    }

    /// Gets or creates a cached GrammarTokenizer for the given model.
    func makeGrammarTokenizer(
        modelID: String,
        tokenizer: any Tokenizer
    ) throws -> GrammarTokenizer {
        if let cached = grammarTokenizers[modelID] {
            return cached
        }
        let vocabulary = TokenizerVocabExtractor.extractForGrammar(from: tokenizer)
        let grammarTokenizer = try GrammarTokenizer(
            vocab: vocabulary.vocab,
            vocabType: vocabulary.vocabType,
            eosTokenId: Int32(tokenizer.eosTokenId ?? 0)
        )
        grammarTokenizers[modelID] = grammarTokenizer
        return grammarTokenizer
    }

    /// Whether an `GrammarTokenizer` is already cached for the given model.
    /// Used by `MLXLanguageModel.hasCachedGrammarTokenizer` so tests can assert
    /// that `warmUp()` pre-created it (a genuine cache hit) rather than only
    /// that a later guided respond happens to succeed.
    func hasCachedGrammarTokenizer(modelID: String) -> Bool {
        grammarTokenizers[modelID] != nil
    }

    /// Gets or creates the cached tokenizer-derived logit biases for a model.
    func makeTokenizerBias(
        modelID: String,
        tokenizer: any Tokenizer
    ) -> TokenizerBias {
        if let cached = tokenizerBiases[modelID] {
            return cached
        }
        let closing = ClosingTokenBias.compute(
            tokenizer: tokenizer,
            eosTokenId: tokenizer.eosTokenId
        )
        let (whitespace, whitespaceTokenIDs) = WhitespaceTokenBias.compute(
            tokenizer: tokenizer
        )
        let bias = TokenizerBias(
            closing: closing,
            whitespace: whitespace,
            whitespaceTokenIDs: whitespaceTokenIDs,
            stringTokens: JSONStringTokens.compute(tokenizer: tokenizer)
        )
        tokenizerBiases[modelID] = bias
        return bias
    }

    /// Gets a constraint at the grammar's initial state, compiling and caching
    /// the grammar on first use.
    ///
    /// Compiling a grammar takes ~5-20ms; a new matcher over a compiled grammar
    /// takes ~0.1ms. The template itself is never handed out, so it never
    /// advances. The cache keeps the `maxConstraintTemplates` most recently
    /// used templates and drops the rest.
    func makeConstraint(
        modelID: String,
        kind: ConstraintKind,
        source: String,
        tokenizer: GrammarTokenizer,
        hostTokenizer: any Tokenizer,
        fastForward: Bool
    ) throws -> GrammarConstraint {
        let cacheKey = "\(modelID):\(kind):\(fastForward):\(source)"
        if let template = constraintTemplates[cacheKey] {
            markConstraintTemplateUsed(cacheKey)
            return try template.freshMatcher()
        }
        let template: GrammarConstraint
        switch kind {
        case .json:
            template = try GrammarConstraint(
                tokenizer: tokenizer,
                jsonSchema: source,
                fastForward: fastForward,
                hostTokenizer: hostTokenizer
            )
        case .structuralTag:
            template = try GrammarConstraint(
                tokenizer: tokenizer,
                structuralTag: source,
                fastForward: fastForward,
                hostTokenizer: hostTokenizer
            )
        }
        constraintCompilationCount += 1
        constraintTemplates[cacheKey] = template
        markConstraintTemplateUsed(cacheKey)
        while constraintTemplateOrder.count > Self.maxConstraintTemplates {
            constraintTemplates.removeValue(forKey: constraintTemplateOrder.removeFirst())
        }
        return try template.freshMatcher()
    }

    private func markConstraintTemplateUsed(_ cacheKey: String) {
        constraintTemplateOrder.removeAll { $0 == cacheKey }
        constraintTemplateOrder.append(cacheKey)
    }

    /// Number of cached constraint templates for the model. Test seam.
    func cachedConstraintTemplateCount(modelID: String) -> Int {
        constraintTemplates.keys.filter { $0.hasPrefix("\(modelID):") }.count
    }

    /// Evicts all cached state: model containers, MTP drafters, tokenizers,
    /// constraint templates, and per-model tokenizer biases. Cancels every
    /// registered load task, as `remove(modelID:)` does for a single model. No
    /// GPU-stream synchronization is required — in-flight callers retain their
    /// own `ModelContainer` and drafter and free them via ARC on completion.
    ///
    /// - Returns: The containers the cache held, for the caller to tear down.
    func evictAll() -> [ModelContainer] {
        let evicted = Array(containers.values)
        containers.removeAll()
        for loadTask in loadingTasks.values {
            loadTask.task.cancel()
        }
        loadingTasks.removeAll()
        drafters.removeAll()
        for loadTask in drafterLoadingTasks.values {
            loadTask.task.cancel()
        }
        drafterLoadingTasks.removeAll()
        suppressedLoadIDs.removeAll()
        grammarTokenizers.removeAll()
        constraintTemplates.removeAll()
        constraintTemplateOrder.removeAll()
        tokenizerBiases.removeAll()
        lastErrors.removeAll()
        return evicted
    }

    /// Evicts a single model's state across every per-model cache: its container,
    /// its MTP drafters, xgrammar tokenizer, all compiled constraint templates,
    /// tokenizer bias, last load error, the suppressed-download tag, and any
    /// in-flight load registration.
    ///
    /// Cancels an in-flight load and drops its registration. A loader that honors
    /// cancellation stops early. The load-completion guards in `load()` and
    /// `loadDrafter()` are what prevent any superseded load from re-populating
    /// after removal.
    ///
    /// - Parameter modelID: The model to evict.
    /// - Returns: The container the cache held, for the caller to tear down, or `nil`.
    func remove(modelID: String) -> ModelContainer? {
        // `loadingTasks` holds a `LoadTask` box; cancel the wrapped `Task`.
        loadingTasks[modelID]?.task.cancel()
        loadingTasks.removeValue(forKey: modelID)
        suppressedLoadIDs.remove(modelID)
        let evicted = containers.removeValue(forKey: modelID)
        drafters = drafters.filter { $0.key.modelID != modelID }
        for (key, loadTask) in drafterLoadingTasks where key.modelID == modelID {
            loadTask.task.cancel()
            drafterLoadingTasks.removeValue(forKey: key)
        }
        grammarTokenizers.removeValue(forKey: modelID)
        constraintTemplates = constraintTemplates.filter {
            !$0.key.hasPrefix("\(modelID):")
        }
        constraintTemplateOrder.removeAll { $0.hasPrefix("\(modelID):") }
        tokenizerBiases.removeValue(forKey: modelID)
        lastErrors.removeValue(forKey: modelID)
        return evicted
    }
}

#endif  // canImport(FoundationModels)
#endif  // FoundationModelsIntegration
