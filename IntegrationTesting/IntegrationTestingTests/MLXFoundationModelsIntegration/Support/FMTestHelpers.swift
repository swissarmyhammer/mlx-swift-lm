// Copyright © 2025 Apple Inc.

import Foundation
import FoundationModels
import HuggingFace
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXLMCommon
import Testing
import Tokenizers

@testable import MLXFoundationModels
@testable import MLXGuidedGeneration

// MARK: - Resource Bundle
//
// `Bundle.module` is synthesized only for SwiftPM resource-bearing targets; the
// hand-authored IntegrationTesting xcodeproj test target has no such accessor.
// The golden-fixture tests resolve their resources through this instead.
private final class FixturesBundleToken {}

/// The test bundle carrying the golden `Fixtures/` resources. The hand-authored
/// xcodeproj test target has no synthesized `Bundle.module`, so resources resolve
/// through this bundle token instead.
var fixturesBundle: Bundle { Bundle(for: FixturesBundleToken.self) }

// MARK: - Model Construction
//
// Model download + tokenizer wiring uses the SAME production path the
// `#huggingFaceLanguageModel` macro synthesizes: `#hubDownloader()` (a
// `HuggingFace.HubClient` bridge) paired with a `HubCache.default`-backed
// `weightsLocation:` closure (see `testLoad()` / `testWeightsLocation(modelID:)`).
// Both resolve against the same HubClient cache, so a downloaded model is seen
// by `MLXLanguageModel.modelExistsOnDisk()` — the shipping behavior. The
// `IntegrationTestingTests` target links swift-huggingface (`HuggingFace` +
// `MLXHuggingFace`), so the macros are available here.
//
// The rest of this file is gated on FoundationModelsIntegration. Consumers
// building the test target with `--disable-default-traits` (or the FM-trait
// explicitly turned off) can still use TestFixtures, ByteTokenizer, and
// SmallTokenizer — all of which live outside the gate — for tests that
// exercise xgrammar / MLXLMCommon directly.

// MARK: - Duration convenience

extension Duration {
    /// The attoseconds in one second.
    private static let attosecondsPerSecond = 1e18

    /// Total seconds as a Double, combining the seconds and attoseconds components.
    var seconds: Double {
        Double(components.seconds) + Double(components.attoseconds) / Self.attosecondsPerSecond
    }
}

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

/// Constructs an `MLXLanguageModel` using the production test downloader /
/// tokenizer loader and a `HubCache.default`-backed `weightsLocation:` closure.
///
/// Capabilities default to `[.guidedGeneration, .toolCalling]` (the common
/// case for tests that do not exercise reasoning). Pass an explicit set for
/// reasoning models or any other shape: capabilities are authoritative.
/// `kvCache` is the KV-cache configuration of every generation of the model;
/// the default of `nil` keeps full-precision caches. A `configuration` that
/// pins a revision reads its weights from the snapshot of that revision.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func makeTestModel(
    _ configuration: ModelConfiguration,
    capabilities: [LanguageModelCapabilities.Capability]? = nil,
    resolver: (any ModelConfigurationResolver)? = nil,
    kvCache: KVCacheConfiguration? = nil
) -> MLXLanguageModel {
    let resolved = capabilities ?? defaultTestCapabilities()
    let weightsLocation: @Sendable (String) -> URL = {
        testWeightsLocation(modelID: $0, revision: configuration.pinnedRevision)
    }
    if let resolver {
        return MLXLanguageModel(
            configuration: configuration,
            capabilities: resolved,
            configurationResolver: resolver,
            kvCache: kvCache,
            weightsLocation: weightsLocation,
            load: testLoad())
    }
    return MLXLanguageModel(
        configuration: configuration,
        capabilities: resolved,
        kvCache: kvCache,
        weightsLocation: weightsLocation,
        load: testLoad())
}

/// Constructs an `MLXLanguageModel` for the default revision of a model id.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func makeTestModel(
    _ id: String,
    capabilities: [LanguageModelCapabilities.Capability]? = nil,
    resolver: (any ModelConfigurationResolver)? = nil,
    kvCache: KVCacheConfiguration? = nil
) -> MLXLanguageModel {
    makeTestModel(
        ModelConfiguration(id: id), capabilities: capabilities, resolver: resolver,
        kvCache: kvCache)
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private func defaultTestCapabilities() -> [LanguageModelCapabilities.Capability] {
    [.guidedGeneration, .toolCalling]
}

/// Constructs an `MLXLanguageModel` for a reasoning-capable checkpoint, declaring
/// `.reasoning` on top of the default capability set. Use for Qwen3 / R1-Distill
/// tests where `.reasoning` is load-bearing.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func makeReasoningTestModel(
    _ configuration: ModelConfiguration,
    resolver: (any ModelConfigurationResolver)? = nil,
    kvCache: KVCacheConfiguration? = nil
) -> MLXLanguageModel {
    makeTestModel(
        configuration,
        capabilities: [.reasoning, .guidedGeneration, .toolCalling],
        resolver: resolver, kvCache: kvCache)
}

/// Constructs a reasoning `MLXLanguageModel` for the default revision of a model id.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func makeReasoningTestModel(
    _ id: String,
    resolver: (any ModelConfigurationResolver)? = nil
) -> MLXLanguageModel {
    makeReasoningTestModel(ModelConfiguration(id: id), resolver: resolver)
}

/// A `ProgressContainerLoader` backed by the production Hugging Face wiring: the same
/// `#hubDownloader()` (a `HuggingFace.HubClient` bridge) and
/// `#huggingFaceTokenizerLoader()` the `#huggingFaceLanguageModel` macro
/// synthesizes. Paired with `testWeightsLocation(modelID:)`, so downloading
/// and on-disk availability resolve against the same HubClient cache — exactly
/// as they do in shipping code.
///
/// Loads go through `TestModelManager`, so a container is shared with other
/// tests until another model is needed. Unloading also evicts the model from
/// the `MLXLanguageModel` cache, which holds its own reference.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func testLoad() -> MLXLanguageModel.ProgressContainerLoader {
    { configuration, progress in
        try await TestModelManager.shared.load(
            "fm", configuration,
            onUnload: { await makeTestModel(configuration.name).evict() }
        ) {
            try await loadModelContainer(
                from: #hubDownloader(),
                using: #huggingFaceTokenizerLoader(),
                configuration: configuration, progress: progress)
        }
    }
}

/// Loads a `ModelContainer` for the given model identifier using the production
/// downloader/tokenizer pair (`#hubDownloader()` / `#huggingFaceTokenizerLoader()`).
///
/// On device (iOS 27), this MUST be invoked from a single xctest worker
/// process. xcodebuild's default `-parallel-testing-enabled YES` splits test
/// methods of one test target across N concurrent xctest processes. Each
/// worker has its own `MLXLanguageModel.cache` (`ModelCache` actor) singleton,
/// so cross-process dedup of the HubClient snapshot download does not exist.
/// Workers then race on the shared on-disk HubClient cache for the same repo,
/// and the losers can fail while moving a partially downloaded file into place.
///
/// `ModelCache.load` is correct, so the race is purely cross-process. Run the
/// model-dependent tests with parallel testing disabled
/// (`-parallel-testing-enabled NO`, a single worker) to avoid it.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func loadTestModelContainer(id: String) async throws -> ModelContainer {
    try await makeTestModel(id).loadContainer()
}

// MARK: - Weights Location

/// Resolves the on-disk weights directory for a HuggingFace repo through the
/// same `HubCache.default` lookup the `#huggingFaceLanguageModel` macro
/// synthesizes, so it matches the cache `#hubDownloader()`'s `HubClient` writes
/// into — the two must agree so `MLXLanguageModel.modelExistsOnDisk()` can
/// probe for `config.json`.
func testWeightsLocation(modelID: String) -> URL {
    testWeightsLocation(modelID: modelID, revision: nil)
}

/// The weights directory of `modelID` at `revision`, through the lookup of
/// ``testWeightsLocation(modelID:)``: the `weightsLocation:` of a suite that pins its checkpoint.
///
/// - Parameters:
///   - modelID: The Hugging Face id of the checkpoint.
///   - revision: The commit hash a suite pins, or `nil` for the snapshot `main` resolves to.
/// - Returns: The snapshot directory, or the repo directory when the cache holds no snapshot.
func testWeightsLocation(modelID: String, revision: String?) -> URL {
    let cache = HuggingFace.HubCache.default
    guard let repo = HuggingFace.Repo.ID(rawValue: modelID) else {
        return cache.cacheDirectory
    }
    if let commit = revision ?? cache.resolveRevision(repo: repo, kind: .model, ref: "main"),
        let snapshot = try? cache.snapshotPath(repo: repo, kind: .model, commitHash: commit)
    {
        return snapshot
    }
    return cache.repoDirectory(repo: repo, kind: .model)
}

// MARK: - Executor Helpers

/// Creates an MLX executor for the given model.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func makeMLXExecutor(for model: MLXLanguageModel) throws -> MLXLanguageModel.Executor {
    try MLXLanguageModel.Executor(
        configuration: MLXLanguageModel.Executor.Configuration(
            modelID: model.modelID)
    )
}

/// Reproducible sampling for live tests that assert on what the model generates.
///
/// The default samples at temperature 0.6 with no seed, so these tests fail now
/// and then. Thinking models use a fixed seed instead of greedy, because greedy
/// decoding can loop while Qwen3 is thinking.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func reproducibleSampling(thinking: Bool = false) -> GenerationOptions.SamplingMode {
    thinking ? .random(probabilityThreshold: 0.95, seed: 42) : .greedy
}

/// Creates a LanguageModelExecutorGenerationRequest with sensible defaults.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func makeExecutorRequest(
    id: UUID = UUID(),
    transcript: Transcript,
    enabledTools: [Transcript.ToolDefinition] = [],
    schema: GenerationSchema? = nil,
    generationOptions: GenerationOptions = GenerationOptions(),
    contextOptions: ContextOptions = ContextOptions(),
    metadata: [String: any ConvertibleToGeneratedContent] = [:]
) -> LanguageModelExecutorGenerationRequest {
    LanguageModelExecutorGenerationRequest(
        id: id,
        transcript: transcript,
        enabledTools: enabledTools,
        schema: schema,
        generationOptions: generationOptions,
        contextOptions: contextOptions,
        metadata: metadata
    )
}

/// Bundles the framework channel + respond task into a single AsyncSequence.
///
/// Termination strategy: `LanguageModelExecutorGenerationChannel` has no
/// public `finish()`. In production the framework closes the channel after
/// respond returns; tests bypass the framework, so iterating the channel
/// directly hangs forever. We relay events into an `AsyncThrowingStream`
/// that we own. A producer task attaches an observer that yields readable
/// `GenerationEvent`s into our stream, then runs `respond()` and cancels a
/// collector task that drains and discards the channel's opaque events (just
/// enough to keep `respond()`'s sends from stalling). Our stream's
/// continuation is finished once both tasks settle, so `for try await`
/// terminates naturally. Tests that must prove cancellation can call
/// `cancelAndWait()`; ordinary early breaks still cancel both tasks via `deinit`.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
final class TestResponseStream: AsyncSequence, @unchecked Sendable {
    typealias Element = MLXLanguageModel.Executor.GenerationEvent
    typealias AsyncIterator = AsyncThrowingStream<Element, Error>.AsyncIterator

    private let stream: AsyncThrowingStream<Element, Error>
    private let producerTask: Task<Void, Never>
    private let collectorTask: Task<Void, Never>

    init(
        executor: MLXLanguageModel.Executor,
        request: LanguageModelExecutorGenerationRequest,
        model: MLXLanguageModel,
        cancelProducerWhen: (@Sendable (Element) -> Bool)? = nil,
        guidedGenerationSink: GuidedGenerationDiagnosticSink? = nil
    ) {
        let channel = LanguageModelExecutorGenerationChannel()
        let (stream, continuation) = AsyncThrowingStream<Element, Error>.makeStream()
        self.stream = stream

        // The SDK's channel events are opaque, so we read generated content via
        // the executor's observation hook instead. We still must drain the
        // channel: respond() sends into it, and without a consumer those sends
        // would stall. The drained events are discarded; content comes from the
        // observer below.
        let collector = Task<Void, Never> {
            do {
                for try await _ in channel {}
            } catch {
                // Including CancellationError; we don't depend on cancellation here.
            }
        }
        self.collectorTask = collector

        // Producer: attach the observer (task-local, so it also reaches the
        // guided-path forwarder child task), run respond(), then finish our
        // stream so the test's iteration terminates.
        self.producerTask = Task<Void, Never> {
            defer { collector.cancel() }
            let resolvedGuidedGenerationSink =
                guidedGenerationSink ?? GuidedGenerationDiagnosticSink.current
            await GuidedGenerationDiagnosticSink.$current.withValue(
                resolvedGuidedGenerationSink
            ) {
                await MLXLanguageModel.Executor.$generationObserver.withValue({ event in
                    continuation.yield(event)
                    if cancelProducerWhen?(event) == true {
                        withUnsafeCurrentTask { $0?.cancel() }
                    }
                }) {
                    do {
                        try await executor.respond(
                            to: request, model: model, streamingInto: channel)
                        continuation.finish()
                    } catch {
                        continuation.finish(throwing: error)
                    }
                }
            }
        }
    }

    deinit {
        producerTask.cancel()
        collectorTask.cancel()
    }

    func makeAsyncIterator() -> AsyncIterator {
        stream.makeAsyncIterator()
    }

    /// Cancels an in-flight response and waits until both the producer and its
    /// channel collector have unwound. The stream continuation is finished by
    /// the producer with the cancellation error from `respond()`.
    func cancelAndWait() async {
        producerTask.cancel()
        await producerTask.value
        collectorTask.cancel()
        await collectorTask.value
    }
}

/// Starts executor.respond(...) on a background task and returns a wrapper that
/// iterates the generation channel. Errors from respond() surface when iteration ends.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func executeResponse(
    _ executor: MLXLanguageModel.Executor,
    request: LanguageModelExecutorGenerationRequest,
    model: MLXLanguageModel
) async throws -> TestResponseStream {
    TestResponseStream(executor: executor, request: request, model: model)
}

/// Test-only variant that binds guided-generation diagnostics to the producer
/// task, including its synchronous guided emit closure.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func executeResponse(
    _ executor: MLXLanguageModel.Executor,
    request: LanguageModelExecutorGenerationRequest,
    model: MLXLanguageModel,
    guidedGenerationSink: GuidedGenerationDiagnosticSink
) async throws -> TestResponseStream {
    TestResponseStream(
        executor: executor,
        request: request,
        model: model,
        guidedGenerationSink: guidedGenerationSink)
}

/// Test-only variant that synchronously cancels the producer from its event
/// observer, allowing cancellation tests to avoid racing buffered output.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func executeResponse(
    _ executor: MLXLanguageModel.Executor,
    request: LanguageModelExecutorGenerationRequest,
    model: MLXLanguageModel,
    cancelProducerWhen: @escaping @Sendable (MLXLanguageModel.Executor.GenerationEvent) -> Bool
) async throws -> TestResponseStream {
    TestResponseStream(
        executor: executor,
        request: request,
        model: model,
        cancelProducerWhen: cancelProducerWhen)
}

/// Drains `executor.respond(...)`'s event stream, returning the concatenated
/// response text plus the prompt/cached/output token counts from the last
/// `.updateUsage` event -- last-write-wins (the framework's usage aggregator
/// replaces totals wholesale on each event; see `UpdateUsageEmissionTests`'
/// `collectFinalUsage`).
///
/// Shared by every `PromptCache*Tests` file that needs some subset of
/// `(text, promptTokenCount, cachedTokenCount, outputTokenCount)` -- a
/// caller that only cares about the text (or doesn't care about
/// `cachedTokenCount`/`outputTokenCount`) simply ignores the fields it
/// doesn't need, rather than each file hand-rolling its own near-identical
/// stream-draining variant. `outputTokenCount` in particular lets a caller
/// compute a PRIOR round's full stored slot length
/// (`promptTokenCount + outputTokenCount`) to distinguish a later round's
/// `.trimTo` (partial reuse: `0 < cachedTokenCount < priorFullLength`) from
/// `.reuseSuffix` (full-prefix reuse: `cachedTokenCount == priorFullLength`)
/// -- see `PromptCacheEquivalenceTests.editedEarlierTurnForcesTrimAndMatchesFreshRebuild`.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func respondCollectingTextAndUsage(
    _ executor: MLXLanguageModel.Executor,
    request: LanguageModelExecutorGenerationRequest,
    model: MLXLanguageModel
) async throws -> (
    text: String, promptTokenCount: Int, cachedTokenCount: Int, outputTokenCount: Int
) {
    let collected = try await respondCollectingReasoningTextAndUsage(
        executor, request: request, model: model)
    return (
        collected.text, collected.promptTokenCount, collected.cachedTokenCount,
        collected.outputTokenCount
    )
}

/// The reasoning-aware superset of `respondCollectingTextAndUsage`: also
/// accumulates `.reasoning` appendText deltas, for tests that must replay a
/// round's chain-of-thought into the next round's transcript (the
/// history-preservation prompt-cache tests) or assert on it directly.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func respondCollectingReasoningTextAndUsage(
    _ executor: MLXLanguageModel.Executor,
    request: LanguageModelExecutorGenerationRequest,
    model: MLXLanguageModel
) async throws -> (
    reasoning: String, text: String, promptTokenCount: Int, cachedTokenCount: Int,
    outputTokenCount: Int
) {
    let stream = try await executeResponse(executor, request: request, model: model)
    var reasoning = ""
    var text = ""
    var promptTokenCount: Int?
    var cachedTokenCount = 0
    var outputTokenCount = 0
    for try await event in stream {
        if let reasoningEvent = reflectedChannelPayload(
            of: event, caseLabel: "reasoning",
            as: LanguageModelExecutorGenerationChannel.Reasoning.self),
            let fragment = reflectedChannelPayload(
                of: reasoningEvent.action, caseLabel: "appendText",
                as: LanguageModelExecutorGenerationChannel.TextFragment.self)
        {
            reasoning += fragment.content
            continue
        }
        guard
            let response = reflectedChannelPayload(
                of: event, caseLabel: "response",
                as: LanguageModelExecutorGenerationChannel.Response.self)
        else {
            continue
        }
        if let fragment = reflectedChannelPayload(
            of: response.action, caseLabel: "appendText",
            as: LanguageModelExecutorGenerationChannel.TextFragment.self)
        {
            text += fragment.content
        }
        if let usage = reflectedChannelPayload(
            of: response.action, caseLabel: "updateUsage",
            as: LanguageModelExecutorGenerationChannel.Usage.self)
        {
            promptTokenCount = usage.input.totalTokenCount
            cachedTokenCount = usage.input.cachedTokenCount
            outputTokenCount = usage.output.totalTokenCount
        }
    }
    let count = try #require(
        promptTokenCount, "Expected at least one .updateUsage event before stream completion")
    return (reasoning, text, count, cachedTokenCount, outputTokenCount)
}

/// Reflectively extracts a channel event/action's associated value.
///
/// The macOS 27 SDK made `LanguageModelExecutorGenerationChannel`'s `Event`
/// and `Action` types opaque on the consume side: each is a struct whose only
/// public surface is static factory functions, with the discriminating enum
/// held in an internal `kind` property — there is no public pattern-matching
/// or accessor API for a test to observe what an executor emitted. The
/// payload TYPES themselves (`Response`, `TextFragment`, `Usage`) remain
/// public, so one `Mirror` hop through `kind` to the labeled case payload
/// recovers a value we can cast back to its real public type. Runtime layout
/// verified against the macOS 27 SDK (`kind:` → `.<caseLabel>: <payload>`);
/// if Apple reshapes the internals this returns `nil` and the consuming
/// test fails loudly at its `#require`/assertion rather than miscounting.
///
/// - Parameters:
///   - value: The opaque `Event` or `Action` struct to inspect.
///   - caseLabel: The internal enum case label to match (e.g. `"response"`,
///     `"appendText"`, `"updateUsage"`).
///   - type: The public payload type to cast the matched value to.
/// - Returns: The payload when `value`'s kind matches `caseLabel`, else `nil`.
func reflectedChannelPayload<T>(of value: Any, caseLabel: String, as type: T.Type) -> T? {
    guard
        let kind = Mirror(reflecting: value).children.first(where: { $0.label == "kind" })?.value,
        let payload = Mirror(reflecting: kind).children.first,
        payload.label == caseLabel
    else { return nil }
    return payload.value as? T
}

// MARK: - GPU Memory Management

/// Releases all GPU memory: synchronizes pending GPU work, unloads the
/// `TestModelManager` model, evicts cached models, then clears the Metal buffer pool.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
func releaseAllGPUMemory() async {
    Stream.gpu.synchronize()
    await TestModelManager.shared.unload()
    await MLXLanguageModel.evictAll()
    Stream.gpu.synchronize()
    Memory.clearCache()
}

// MARK: - Local Weights

/// The error of a model that is not in the local Hugging Face cache.
struct MissingLocalModelError: Error, CustomStringConvertible {
    /// The model that is not in the cache.
    let modelID: String

    /// The message, which names the model.
    var description: String {
        "The model \(modelID) is not in the local Hugging Face cache. This suite downloads "
            + "nothing: download the model, then run the suite again."
    }
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
extension MLXLanguageModel {
    /// Throws when the weights of this model are not in the local Hugging Face cache.
    ///
    /// A suite that downloads nothing calls it before it loads the model, thus a missing
    /// model gives an error that names the model, and not a download.
    ///
    /// - Throws: ``MissingLocalModelError``, which names the model.
    func requireLocalWeights() throws {
        guard modelExistsOnDisk() else {
            throw MissingLocalModelError(modelID: modelID)
        }
    }
}

extension Comment {
    /// The issue that a test records on a system that has no executor.
    static let unsupportedSystem: Comment =
        "The model loader needs iOS 27, macOS 27 or visionOS 27."
}

#endif  // FoundationModelsIntegration

// MARK: - Shared Test Fixtures

enum TestFixtures {

    /// The exact JSON schema emitted by `@Generable Itinerary` in the TripPlanner sample app.
    static let itinerarySchemaProduction = """
        {"properties":{"rationale":{"type":"string","description":"An explanation of how the itinerary meets the person's special requests."},"days":{"type":"array","items":{"$ref":"#/$defs/DayPlan"},"maxItems":3,"description":"A list of day-by-day plans.","minItems":3},"title":{"type":"string","description":"An exciting name for the trip."},"destinationName":{"type":"string","enum":["Sahara Desert","Serengeti","Deadvlei","Grand Canyon","Niagara Falls","Joshua Tree","Rocky Mountains","Monument Valley","Muir Woods","Amazon Rainforest","Lençóis Maranhenses","Uyuni Salt Flat","White Cliffs of Dover","Alps","Mount Fuji","Wulingyuan","Mount Everest","Great Barrier Reef","South Shetland Islands"]},"description":{"type":"string"}},"type":"object","required":["title","destinationName","description","rationale","days"],"x-order":["title","destinationName","description","rationale","days"],"title":"Itinerary","$defs":{"Activity":{"additionalProperties":false,"title":"Activity","type":"object","properties":{"type":{"type":"string","enum":["sightseeing","foodAndDining","shopping","hotelAndLodging"]},"title":{"type":"string"},"description":{"type":"string"}},"x-order":["type","title","description"],"required":["type","title","description"]},"DayPlan":{"properties":{"activities":{"type":"array","minItems":3,"items":{"$ref":"#/$defs/Activity"},"maxItems":3},"subtitle":{"type":"string"},"destination":{"type":"string"},"title":{"description":"A unique and exciting title for this day plan.","type":"string"}},"required":["title","subtitle","destination","activities"],"additionalProperties":false,"x-order":["title","subtitle","destination","activities"],"type":"object","title":"DayPlan"}},"additionalProperties":false}
        """

    /// Variant with maxLength constraints on all string fields, suitable for generation tests
    /// where bounded output keeps test time reasonable.
    static let itinerarySchemaConstrained = """
        {
            "type": "object",
            "properties": {
                "title": { "type": "string", "maxLength": 100 },
                "destinationName": {
                    "type": "string",
                    "enum": ["Sahara Desert", "Serengeti", "Deadvlei", "Grand Canyon", "Niagara Falls", "Joshua Tree", "Rocky Mountains", "Monument Valley", "Muir Woods", "Amazon Rainforest", "White Cliffs of Dover", "Alps", "Mount Fuji", "Wulingyuan", "Mount Everest", "Great Barrier Reef", "South Shetland Islands"]
                },
                "description": { "type": "string", "maxLength": 100 },
                "rationale": { "type": "string", "maxLength": 100 },
                "days": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/DayPlan" },
                    "minItems": 3,
                    "maxItems": 3
                }
            },
            "required": ["title", "destinationName", "description", "rationale", "days"],
            "additionalProperties": false,
            "$defs": {
                "Activity": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["sightseeing", "foodAndDining", "shopping", "hotelAndLodging"]
                        },
                        "title": { "type": "string", "maxLength": 40 },
                        "description": { "type": "string", "maxLength": 40 }
                    },
                    "required": ["type", "title", "description"],
                    "additionalProperties": false,
                    "x-order": ["type", "title", "description"]
                },
                "DayPlan": {
                    "type": "object",
                    "properties": {
                        "title": { "type": "string", "maxLength": 60 },
                        "subtitle": { "type": "string", "maxLength": 60 },
                        "destination": { "type": "string", "maxLength": 60 },
                        "activities": {
                            "type": "array",
                            "items": { "$ref": "#/$defs/Activity" },
                            "minItems": 3,
                            "maxItems": 3
                        }
                    },
                    "required": ["title", "subtitle", "destination", "activities"],
                    "additionalProperties": false,
                    "x-order": ["title", "subtitle", "destination", "activities"]
                }
            },
            "x-order": ["title", "destinationName", "description", "rationale", "days"]
        }
        """

    static let itineraryPrompt =
        "Generate a 3-day travel itinerary to Mount Fuji with 3 activities per day. Respond as JSON."

    static let gemmaModelID = "mlx-community/gemma-3-270m-it-4bit"

    /// Llama 3.2 (1B) instruction-tuned. Small, and its chat template renders an
    /// assistant turn of history with the same header it writes to prime a
    /// generation, thus one turn's render is a true prefix of the next turn's
    /// render and the prompt cache can be reused across turns.
    static let llamaModelID = "mlx-community/Llama-3.2-1B-Instruct-4bit"

    /// Gemma 4 (E2B) instruction-tuned. Its chat template natively renders
    /// tool calls and `tool` responses, so it exercises the multi-turn
    /// tool-calling replay path (assistant tool-call + tool result).
    static let gemma4ModelID = "mlx-community/gemma-4-e2b-it-4bit"

    /// Qwen3 (4B) instruction-tuned. A second model family whose chat template
    /// renders tool calls and `tool` responses, used alongside `gemma4ModelID`
    /// to verify the multi-turn tool-calling path is model-agnostic rather than
    /// tuned to any one template dialect.
    static let qwen3ModelID = "mlx-community/Qwen3-4B-4bit"

    /// Default model ID for tests that don't care which specific MLX model runs,
    /// but do need a model known to exercise the full guided-generation and
    /// tool-calling paths.
    static let defaultModelID = "mlx-community/Qwen2.5-3B-Instruct-4bit"

    /// A real hybrid Mamba/attention model (`model_type: qwen3_5` ->
    /// `Qwen35Model`, per `Libraries/MLXLLM/LLMModelFactory.swift`), for tests
    /// that need genuine hybrid-checkpoint behavior end-to-end -- unlike
    /// `defaultModelID`, which is pure attention. Must already be present in
    /// the local HuggingFace cache (`models--mlx-community--Qwen3.6-27B-mxfp4`);
    /// this repo does not download it on demand for tests.
    static let qwen36HybridModelID = "mlx-community/Qwen3.6-27B-mxfp4"
}

// MARK: - Test Tokenizers

/// Minimal 256 single-byte tokenizer for tests.
/// Each byte is its own token ID, enabling exact character-to-ID mapping.
///
/// Conforms to `MLXLMCommon.Tokenizer` because every consumer (`GrammarTokenizer`
/// initialiser, `ClosingTokenBias.compute`, `WhitespaceTokenBias.compute`)
/// expects that protocol.
struct ByteTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        Array(text.utf8).map { Int($0) }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(bytes: tokenIds.map { UInt8($0 & 0xFF) }, encoding: .utf8) ?? ""
    }

    func convertTokenToId(_ token: String) -> Int? {
        guard let byte = token.utf8.first, token.utf8.count == 1 else { return nil }
        return Int(byte)
    }

    func convertIdToToken(_ id: Int) -> String? {
        guard id >= 0 && id < 256 else { return nil }
        return String(UnicodeScalar(UInt8(id)))
    }

    var bosToken: String? { nil }
    var eosToken: String? { String(UnicodeScalar(UInt8(255))) }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// Configurable tokenizer with an arbitrary token list.
/// Token at index i has ID i. No EOS token.
struct SmallTokenizer: MLXLMCommon.Tokenizer {
    let tokens: [String]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }

    func convertTokenToId(_ token: String) -> Int? {
        self.tokens.firstIndex(of: token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        guard id >= 0, id < self.tokens.count else { return nil }
        return self.tokens[id]
    }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}
