// Copyright © 2025 Apple Inc.

import Foundation
import MLX

#if canImport(CoreGraphics)
import CoreGraphics
#endif

/// Validation failures for speculative-decoding configuration.
public enum SpeculativeDecodingConfigurationError: Error, Sendable, Equatable, LocalizedError {
    case invalidMTPBlockSize(Int)

    /// The MTP confidence floor is not a probability from 0 to 1.
    case invalidMTPMinimumDraftProbability(Float)

    public var errorDescription: String? {
        switch self {
        case .invalidMTPBlockSize(let value):
            "MTP verification block size must be at least 2; received \(value)."
        case .invalidMTPMinimumDraftProbability(let value):
            "MTP minimum draft probability must be from 0 to 1; received \(value)."
        }
    }
}

/// Configuration for speculative decoding in a `ChatSession`.
///
/// Speculative decoding uses a small draft model to propose candidate tokens
/// that the main model then verifies in a single forward pass, providing a
/// speedup with no quality degradation when both models fit comfortably in memory.
///
/// Both models must share the same tokenizer vocabulary.
///
/// Example usage:
/// ```swift
/// let main  = try await LLMModelFactory.shared.loadContainer(configuration: mainConfig)
/// let draft = try await LLMModelFactory.shared.loadContainer(configuration: draftConfig)
///
/// let session = ChatSession(
///     main,
///     speculativeDecoding: SpeculativeDecodingConfig(draftModel: draft, numDraftTokens: 5)
/// )
/// ```
///
/// To avoid loading a draft model that would exceed a memory policy, pass a
/// byte estimate and a loader closure:
///
/// ```swift
/// let session = ChatSession(
///     main,
///     speculativeDecoding: SpeculativeDecodingConfig(
///         draftModelBytes: estimatedDraftBytes,
///         memoryPolicy: .recommendedWorkingSet
///     ) {
///         try await LLMModelFactory.shared.loadContainer(configuration: draftConfig)
///     }
/// )
/// ```
public struct SpeculativeDecodingConfig: Sendable {

    /// Loads a drafter.
    package typealias DrafterLoader<Drafter> = @Sendable () async throws -> Drafter

    /// Where a drafter comes from: given loaded, or loaded by a closure when a turn first
    /// speculates, after the memory policy admits the byte estimate. A drafter that matches the
    /// target takes the loader that the session's model picks.
    package enum DrafterSource<Drafter: Sendable>: Sendable {
        case loaded(Drafter)
        case deferred(bytes: Int, DrafterLoader<Drafter>)
        case deferredMatchingTarget(
            bytes: Int, @Sendable (any LanguageModel) -> DrafterLoader<Drafter>)

        /// The drafter, when it was given loaded.
        package var loadedDrafter: Drafter? {
            guard case .loaded(let drafter) = self else { return nil }
            return drafter
        }

        /// The byte estimate of a deferred drafter, which the memory policy weighs before the
        /// drafter loads, or nil when the drafter was given loaded.
        package var estimatedBytes: Int? {
            switch self {
            case .loaded:
                return nil
            case .deferred(let bytes, _), .deferredMatchingTarget(let bytes, _):
                return bytes
            }
        }

        /// The loader of the drafter that drafts for `target`: one that hands out the loaded
        /// drafter, the deferred loader, or the loader `target` picks.
        ///
        /// - Parameter target: The model the drafter speculates for.
        /// - Returns: The loader.
        package func loader(for target: any LanguageModel) -> DrafterLoader<Drafter> {
            switch self {
            case .loaded(let drafter):
                return { drafter }
            case .deferred(_, let load):
                return load
            case .deferredMatchingTarget(_, let pick):
                return pick(target)
            }
        }
    }

    /// The source of a separate draft model.
    package typealias DraftModelSource = DrafterSource<ModelContainer>

    /// The source of an MTP drafter.
    package typealias MTPDrafterSource = DrafterSource<MTPDrafterContainer>

    package enum Strategy: Sendable {
        case draftModel(DraftModelSource)
        /// An MTP drafter; a `nil` block size takes the drafter's preferred block
        /// (``mtpBlockSize(_:for:)``), and a `nil` floor its preferred floor
        /// (``mtpMinimumDraftProbability(_:for:)``).
        case mtp(MTPDrafterSource, blockSize: Int?, minimumDraftProbability: Float?)
    }

    /// The default block size of an MTP configuration: the tokens of each round, its drafts and
    /// the bonus token. Four, with ``defaultMTPMinimumDraftProbability``: on an M5 Ultra this
    /// decodes Qwen3.8-27B-4bit fastest over math, code and prose combined among the settings
    /// that decode no prompt slower than one draft for each round. A block of five decodes math
    /// and code faster still, but prose about 1% slower than one draft, in each of two
    /// quiet-load sweeps.
    ///
    /// A configuration that sets no block size takes the drafter's
    /// ``MTPDrafterModel/preferredBlockSize`` first, and this default only for a drafter with no
    /// preference (``mtpBlockSize(_:for:)``).
    public static let defaultMTPBlockSize = 4

    /// The default confidence floor of an MTP configuration: a chained round drafts while the
    /// drafter's top-1 probability reaches 0.75, as llama.cpp users report fastest at five drafts
    /// (`--spec-draft-p-min 0.75`), and a seed below it drafts alone.
    ///
    /// A configuration that sets no floor takes the drafter's
    /// ``MTPDrafterModel/preferredMinimumDraftProbability`` first
    /// (``mtpMinimumDraftProbability(_:for:)``).
    public static let defaultMTPMinimumDraftProbability: Float = 0.75

    /// The default ``GenerateParameters/mtpDrafterAttentionWindow``: the whole context.
    ///
    /// On an M5 Ultra, Qwen3.8-27B-4bit with its MTP head decoded 1024 greedy tokens after 32k,
    /// 64k and 100k tokens of an agent transcript faster with the whole context than with a
    /// drafter window of 2k, 4k, 8k or 16k tokens at 29 of 30 measured points, on the text and
    /// the vision-language load paths: a window cuts a five-token proposal at 100k from about
    /// 25 ms to 5–7 ms, but the target accepts fewer drafts, and that costs more than it saves.
    public static let defaultMTPDrafterAttentionWindow: KVCacheConfiguration.Capacity? = nil

    /// The probabilities a confidence floor can take.
    private static let minimumDraftProbabilityRange: ClosedRange<Float> = 0 ... 1

    /// The block of an MTP generation: `requested` when the caller set one, else the drafter's
    /// ``MTPDrafterModel/preferredBlockSize``, else ``defaultMTPBlockSize``.
    ///
    /// - Parameters:
    ///   - requested: the block the caller set, or `nil`.
    ///   - drafter: the drafter of the generation.
    /// - Returns: the tokens of each round.
    public static func mtpBlockSize(_ requested: Int?, for drafter: any MTPDrafterModel) -> Int {
        requested ?? drafter.preferredBlockSize ?? defaultMTPBlockSize
    }

    /// The confidence floor of an MTP generation: `requested` when the caller set one, else the
    /// drafter's ``MTPDrafterModel/preferredMinimumDraftProbability``, else
    /// ``defaultMTPMinimumDraftProbability``.
    ///
    /// - Parameters:
    ///   - requested: the floor the caller set, or `nil`.
    ///   - drafter: the drafter of the generation.
    /// - Returns: the top-1 probability below which a round drafts no further.
    public static func mtpMinimumDraftProbability(
        _ requested: Float?, for drafter: any MTPDrafterModel
    ) -> Float {
        requested ?? drafter.preferredMinimumDraftProbability ?? defaultMTPMinimumDraftProbability
    }

    /// The smallest MTP block: one draft and the bonus token.
    private static let minimumMTPBlockSize = 2

    /// Checks that `blockSize` holds at least one draft beside the bonus token.
    ///
    /// - Parameter blockSize: The tokens of each MTP round.
    /// - Throws: ``SpeculativeDecodingConfigurationError/invalidMTPBlockSize(_:)`` when it does
    ///   not.
    package static func validate(mtpBlockSize blockSize: Int) throws {
        guard blockSize >= minimumMTPBlockSize else {
            throw SpeculativeDecodingConfigurationError.invalidMTPBlockSize(blockSize)
        }
    }

    /// Checks that `minimumDraftProbability` is a probability from 0 to 1.
    ///
    /// - Parameter minimumDraftProbability: The confidence floor of a chaining MTP drafter.
    /// - Throws: ``SpeculativeDecodingConfigurationError/invalidMTPMinimumDraftProbability(_:)``
    ///   when it is not.
    package static func validate(minimumDraftProbability: Float) throws {
        guard minimumDraftProbabilityRange.contains(minimumDraftProbability) else {
            throw SpeculativeDecodingConfigurationError.invalidMTPMinimumDraftProbability(
                minimumDraftProbability)
        }
    }

    package let strategy: Strategy

    /// The lightweight model used to propose candidate tokens, when it was provided eagerly.
    ///
    /// Configurations initialized with a loader closure return `nil` because the
    /// draft model is loaded asynchronously by ``ChatSession`` only when speculation
    /// is admitted by the memory policy. MTP configurations also return `nil`
    /// because their drafter uses ``MTPDrafterContainer`` instead.
    public var draftModel: ModelContainer? {
        guard case .draftModel(let source) = strategy else { return nil }
        return source.loadedDrafter
    }

    /// The MTP drafter, when it was provided eagerly.
    ///
    /// Configurations initialized with an MTP drafter loader return `nil`, because
    /// ``ChatSession`` loads that drafter only when a turn first speculates. Draft-model
    /// configurations also return `nil`.
    package var mtpDrafter: MTPDrafterContainer? {
        mtpDrafterSource?.loadedDrafter
    }

    /// The source of the MTP drafter, or nil for a draft-model configuration.
    package var mtpDrafterSource: MTPDrafterSource? {
        guard case .mtp(let source, _, _) = strategy else { return nil }
        return source
    }

    /// Number of candidate tokens proposed per verification cycle.
    ///
    /// The draft-model initializers default to 5. For MTP configurations this
    /// is `blockSize - 1`, because the verification block also includes the
    /// target model's current token. An MTP configuration that sets no block size
    /// counts the drafts of ``defaultMTPBlockSize``: its drafter, which may prefer
    /// another block, has not loaded yet.
    public let numDraftTokens: Int

    /// Optional memory policy used to decide whether auxiliary-model speculation should run.
    /// Pass `.recommendedWorkingSet` to fall back to regular generation when
    /// the combined main and draft model parameters exceed the recommended
    /// working set.
    public let memoryPolicy: SpeculativeDecodingMemoryPolicy?

    public init(
        draftModel: ModelContainer,
        numDraftTokens: Int = 5,
        memoryPolicy: SpeculativeDecodingMemoryPolicy? = nil
    ) {
        self.strategy = .draftModel(.loaded(draftModel))
        self.numDraftTokens = numDraftTokens
        self.memoryPolicy = memoryPolicy
    }

    /// Initialize speculative decoding with a draft model loader.
    ///
    /// When a memory policy is present, `draftModelBytes` lets `ChatSession`
    /// decide whether to use speculative decoding before it loads the draft
    /// model. This is the preferred initializer when the draft model may not fit
    /// comfortably beside the main model.
    ///
    /// - Parameters:
    ///   - draftModelBytes: estimated resident parameter bytes for the draft model
    ///   - numDraftTokens: number of tokens proposed by the draft model per verification cycle
    ///   - memoryPolicy: optional memory policy used before loading the draft model
    ///   - loadDraftModel: closure that loads the draft model only if speculation is admitted
    public init(
        draftModelBytes: Int,
        numDraftTokens: Int = 5,
        memoryPolicy: SpeculativeDecodingMemoryPolicy? = nil,
        loadDraftModel: @escaping @Sendable () async throws -> ModelContainer
    ) {
        self.strategy = .draftModel(
            .deferred(bytes: max(0, draftModelBytes), loadDraftModel))
        self.numDraftTokens = numDraftTokens
        self.memoryPolicy = memoryPolicy
    }

    /// Initialize speculative decoding with an MTP drafter.
    ///
    /// A drafter that cannot draft for the session's model does not stop the session: each
    /// turn decodes without speculation and reports
    /// ``SpeculativeDecodingFallbackReason/incompatibleDrafter``. Call
    /// ``MTPDrafterContainer/validateCompatibility(with:)`` first to learn why.
    ///
    /// - Parameters:
    ///   - mtpDrafter: drafter that proposes up to `blockSize - 1` tokens per verification cycle
    ///   - blockSize: total number of tokens in each verification block, or `nil` for the
    ///     drafter's ``MTPDrafterModel/preferredBlockSize``, else ``defaultMTPBlockSize``. A
    ///     drafter caps it at its ``MTPDrafterModel/maximumBlockSize``.
    ///   - minimumDraftProbability: the drafter top-1 probability below which a chaining drafter
    ///     (Qwen MTP) stops a round's chain early, as llama.cpp's `--spec-draft-p-min`; 0 drafts
    ///     the whole block every round, and `nil` takes the floor the drafter prefers.
    ///   - memoryPolicy: optional memory policy that each turn checks before it speculates.
    ///     The drafter bytes it weighs are the drafter's parameters and the drafter state the
    ///     session carries from the previous turn.
    /// - Throws: ``SpeculativeDecodingConfigurationError/invalidMTPBlockSize(_:)``
    ///   when `blockSize` is smaller than 2, and
    ///   ``SpeculativeDecodingConfigurationError/invalidMTPMinimumDraftProbability(_:)`` when
    ///   `minimumDraftProbability` is not from 0 to 1.
    public init(
        mtpDrafter: MTPDrafterContainer,
        blockSize: Int? = nil,
        minimumDraftProbability: Float? = nil,
        memoryPolicy: SpeculativeDecodingMemoryPolicy? = nil
    ) throws {
        try self.init(
            mtpDrafterSource: .loaded(mtpDrafter), blockSize: blockSize,
            minimumDraftProbability: minimumDraftProbability, memoryPolicy: memoryPolicy)
    }

    /// Initialize speculative decoding with an MTP drafter loader.
    ///
    /// ``ChatSession`` calls `loadMTPDrafter` on the first turn that speculates, and only when
    /// the memory policy admits `mtpDrafterBytes` beside the session's model; the session and
    /// its forks then share the loaded drafter. A policy that does not admit the drafter falls
    /// back to decoding without speculation, or throws ``SpeculativeDecodingMemoryError``, as its
    /// action says, without loading it. This is the preferred initializer when the drafter may
    /// not fit comfortably beside the model.
    ///
    /// - Parameters:
    ///   - mtpDrafterBytes: estimated resident parameter bytes of the drafter
    ///   - blockSize: total number of tokens in each verification block, or `nil` for the
    ///     drafter's ``MTPDrafterModel/preferredBlockSize``, else ``defaultMTPBlockSize``. A
    ///     drafter caps it at its ``MTPDrafterModel/maximumBlockSize``.
    ///   - minimumDraftProbability: the drafter top-1 probability below which a chaining drafter
    ///     (Qwen MTP) stops a round's chain early; 0 drafts the whole block every round, and `nil`
    ///     takes the floor the drafter prefers.
    ///   - memoryPolicy: optional memory policy that each turn checks before it speculates: on
    ///     `mtpDrafterBytes` before the drafter loads, then on the loaded drafter's parameters
    ///     and the drafter state the session carries.
    ///   - loadMTPDrafter: closure that loads the drafter only if speculation is admitted
    /// - Throws: ``SpeculativeDecodingConfigurationError/invalidMTPBlockSize(_:)``
    ///   when `blockSize` is smaller than 2, and
    ///   ``SpeculativeDecodingConfigurationError/invalidMTPMinimumDraftProbability(_:)`` when
    ///   `minimumDraftProbability` is not from 0 to 1.
    public init(
        mtpDrafterBytes: Int,
        blockSize: Int? = nil,
        minimumDraftProbability: Float? = nil,
        memoryPolicy: SpeculativeDecodingMemoryPolicy? = nil,
        loadMTPDrafter: @escaping @Sendable () async throws -> MTPDrafterContainer
    ) throws {
        try self.init(
            mtpDrafterSource: .deferred(bytes: max(0, mtpDrafterBytes), loadMTPDrafter),
            blockSize: blockSize, minimumDraftProbability: minimumDraftProbability,
            memoryPolicy: memoryPolicy)
    }

    /// Initialize speculative decoding with an MTP drafter that the factory of `registration`
    /// loads from `configuration` on the first turn that speculates.
    ///
    /// The deferred load follows
    /// ``init(mtpDrafterBytes:blockSize:minimumDraftProbability:memoryPolicy:loadMTPDrafter:)``:
    /// ``ChatSession`` loads the drafter only once the memory policy admits `mtpDrafterBytes`.
    /// The load first registers the drafter model types of `registration` with the registry of
    /// its factory. Pass `.qwen35Text` of MLXLLM for a Qwen3.5-family text drafter,
    /// `.qwen35VLM` of MLXVLM for a multimodal one whose target `VLMModelFactory` loaded, or
    /// `.matchingTarget(.qwen35Text, .qwen35VLM)` to load the one that drafts for the session's
    /// model however it loaded: `loadModelContainer` loads a Qwen3.5-family target as a
    /// vision-language model whenever MLXVLM is linked.
    ///
    /// - Parameters:
    ///   - configuration: the drafter checkpoint, as a model id or a local directory
    ///   - mtpDrafterBytes: estimated resident parameter bytes of the drafter
    ///   - downloader: the downloader that fetches a remote checkpoint
    ///   - tokenizerLoader: the tokenizer loader the factory takes; an MTP drafter borrows the
    ///     tokenizer of its target, so the load reads no tokenizer
    ///   - registration: the factory that loads the drafter, and the registration of its drafter
    ///     model types that runs before the load
    ///   - blockSize: total number of tokens in each verification block, or `nil` for the
    ///     drafter's ``MTPDrafterModel/preferredBlockSize``, else ``defaultMTPBlockSize``
    ///   - minimumDraftProbability: the drafter top-1 probability below which a chaining drafter
    ///     stops a round's chain early; 0 drafts the whole block every round, and `nil`
    ///     takes the floor the drafter prefers.
    ///   - memoryPolicy: optional memory policy that each turn checks before it speculates
    /// - Throws: ``SpeculativeDecodingConfigurationError/invalidMTPBlockSize(_:)``
    ///   when `blockSize` is smaller than 2, and
    ///   ``SpeculativeDecodingConfigurationError/invalidMTPMinimumDraftProbability(_:)`` when
    ///   `minimumDraftProbability` is not from 0 to 1.
    public init(
        mtpDrafterConfiguration configuration: ModelConfiguration,
        mtpDrafterBytes: Int,
        from downloader: any Downloader,
        using tokenizerLoader: any TokenizerLoader,
        registration: MTPDrafterRegistration = MTPDrafterRegistration(),
        blockSize: Int? = nil,
        minimumDraftProbability: Float? = nil,
        memoryPolicy: SpeculativeDecodingMemoryPolicy? = nil
    ) throws {
        try self.init(
            mtpDrafterSource: .deferredMatchingTarget(bytes: max(0, mtpDrafterBytes)) { target in
                let load = registration.drafterLoader(
                    for: target, from: downloader, using: tokenizerLoader)
                return { try await load(configuration) }
            },
            blockSize: blockSize, minimumDraftProbability: minimumDraftProbability,
            memoryPolicy: memoryPolicy)
    }

    /// Initialize speculative decoding with the MTP drafter of `source`, after checking the
    /// block size and the confidence floor.
    private init(
        mtpDrafterSource source: MTPDrafterSource, blockSize: Int?,
        minimumDraftProbability: Float?, memoryPolicy: SpeculativeDecodingMemoryPolicy?
    ) throws {
        if let blockSize {
            try Self.validate(mtpBlockSize: blockSize)
        }
        if let minimumDraftProbability {
            try Self.validate(minimumDraftProbability: minimumDraftProbability)
        }

        self.strategy = .mtp(
            source, blockSize: blockSize, minimumDraftProbability: minimumDraftProbability)
        self.numDraftTokens = (blockSize ?? Self.defaultMTPBlockSize) - 1
        self.memoryPolicy = memoryPolicy
    }

    /// The byte estimate of a deferred draft model or MTP drafter, which the memory policy
    /// weighs before the drafter loads, or nil when the drafter was provided loaded.
    package var estimatedDraftModelBytes: Int? {
        switch strategy {
        case .draftModel(let source):
            source.estimatedBytes
        case .mtp(let source, _, _):
            source.estimatedBytes
        }
    }

    /// The loader of the draft model that drafts for `target`.
    ///
    /// - Parameter target: The model the draft model speculates for.
    /// - Returns: The loader.
    package func draftModelLoader(
        for target: any LanguageModel
    ) -> DrafterLoader<ModelContainer> {
        guard case .draftModel(let source) = strategy else {
            preconditionFailure("MTP speculation does not use a draft ModelContainer")
        }
        return source.loader(for: target)
    }
}

/// Simplified API for multi-turn conversations with LLMs and VLMs.
///
/// For example:
///
/// ```swift
/// let modelContainer = try await loadModelContainer(id: "mlx-community/Qwen3-4B-4bit")
/// let session = ChatSession(modelContainer)
/// print(try await session.respond(to: "What are two things to see in San Francisco?"))
/// print(try await session.respond(to: "How about a great place to eat?"))
/// ```
///
/// To enable speculative decoding for faster generation, pass a `SpeculativeDecodingConfig`:
///
/// ```swift
/// let draft = try await LLMModelFactory.shared.loadContainer(configuration: draftConfig)
/// let session = ChatSession(
///     modelContainer,
///     speculativeDecoding: SpeculativeDecodingConfig(draftModel: draft)
/// )
/// ```
///
/// - Note: `ChatSession` is not thread-safe. Each session should be used from a single
///   task/thread at a time. The underlying `ModelContainer` handles thread safety for
///   model operations.
/// - Note: A session retains its structured transcript, including referenced media,
///   until ``clear()`` is called. Long-running VLM sessions should clear or replace
///   the session when that retained context is no longer needed.
public final class ChatSession {

    private struct Conversation {
        var messages: [Chat.Message]
        /// Exact tokens represented by the main KV cache when its count
        /// matches the model-cache progress. An empty value paired with
        /// nonzero progress is an invalidated ledger and forces a rebuild.
        var cachedTokens: [Int]

        /// Tokens returned by the previous generation but not yet represented
        /// by `cachedTokens`. This is normally empty; a speculative round can
        /// leave its final verifier sample here.
        var uncommittedTokens: [Int] = []

        /// `false` after ``ChatSession/fork(history:)`` pairs the cache with a
        /// transcript it was not built from. Until the next prompt is reconciled,
        /// only an exact token match can reuse it.
        var transcriptBuiltCache = true

        /// The whole prompt the last prefill rendered, which is not the same as
        /// `cachedTokens`: the ledger also holds the tokens the model generated
        /// after that render.
        ///
        /// A response protocol whose generated tokens a render cannot reproduce
        /// compares this with the new render to prove that the template rewrote
        /// no already-cached rendered region. An empty value means no render is
        /// on record, thus no such rule may splice.
        var renderedTokens: [Int] = []

        /// What the model said in the last recorded turn, which `messages` holds
        /// too. A committed-turn rule compares the two before it keeps the
        /// tokens of that turn.
        var writtenTurn: CommittedTurn?

        /// The checkpoints of a hybrid model that the last prefill took: one at
        /// the end of the last message and one at the end of the prompt, plus
        /// one at the end of the instructions that later prefills keep, and in
        /// a tool loop those of the pass that answered the last user message. A next
        /// render that parts from `cachedTokens` where the recurrent caches
        /// cannot rewind goes back to the longest one it starts with.
        var checkpoints = PromptCacheCheckpoints()

        /// Forgets what the caches represent, which forces the next turn to
        /// rebuild from the retained messages.
        mutating func invalidate() {
            cachedTokens.removeAll()
            uncommittedTokens.removeAll()
            renderedTokens.removeAll()
            checkpoints.removeAll()
        }

        /// Records the assistant turn of a generation, and advances the token
        /// ledger by the tokens the caches now hold.
        ///
        /// - Parameters:
        ///   - assistant: what the generation wrote.
        ///   - reasoningHistory: how the history keeps the reasoning of the
        ///     turn.
        ///   - generatedTokens: the tokens the generation returned.
        ///   - processedTokenCount: the tokens the main caches now hold.
        /// - Returns: whether the turn was recorded.
        @discardableResult
        mutating func record(
            _ assistant: AssistantGeneration,
            reasoningHistory: ReasoningHistory,
            generatedTokens: [Int],
            processedTokenCount: Int
        ) -> Bool {
            guard assistant.shouldRecord else {
                // A cancelled or semantically empty generation has no
                // assistant turn to replay. Its cache may nevertheless
                // contain generated or lookahead tokens, so invalidate
                // the ledger and rebuild from the retained messages.
                invalidate()
                return false
            }

            let cachedTokenCount = cachedTokens.count
            if processedTokenCount >= cachedTokenCount,
                processedTokenCount - cachedTokenCount <= generatedTokens.count
            {
                let committedGeneratedTokenCount = processedTokenCount - cachedTokenCount
                cachedTokens.append(
                    contentsOf: generatedTokens.prefix(committedGeneratedTokenCount))
                uncommittedTokens = Array(
                    generatedTokens.dropFirst(committedGeneratedTokenCount))
            } else {
                // The iterator/cache relationship could not be proven
                // (for example, a speculative iterator retained
                // un-emitted lookahead).
                invalidate()
            }

            let message = assistant.message(reasoningHistory: reasoningHistory)
            writtenTurn = CommittedTurn(message)
            messages.append(message)
            return true
        }
    }

    /// How the history keeps the reasoning of a generated turn.
    ///
    /// The token loop routes the reasoning of a model with a
    /// ``ModelConfiguration/reasoningConfig`` to ``Generation/reasoning(_:)``, thus
    /// the content of the turn is the answer alone. The reasoning the model
    /// finished goes beside the message, for the chat templates that replay it.
    ///
    /// A model whose protocol replays reasoning into history
    /// (``ReasoningConfig/replaysReasoningIntoHistory``) has a chat template that
    /// writes the `reasoning_content` of a past turn inside its think block. The
    /// history render of the turn then holds the text the model read while it
    /// wrote, thus the render of the next turn extends the tokens the caches
    /// hold. Card `^z4aax33` measured that on Qwen 3.8.
    ///
    /// Such a protocol, and one that replays only a turn that stopped inside its
    /// reasoning (``ReasoningConfig/replaysUnclosedReasoningIntoHistory``), also
    /// replays the reasoning of a turn that stopped before it closed the block.
    /// The template closes the block after the text the model wrote, thus the
    /// render still extends the cached tokens. Card `^mf1mwaw` measured that on
    /// DeepSeek-V4. Every other protocol drops an unfinished thought, which a
    /// replay would present as complete.
    private struct ReasoningHistory {
        /// Whether the history replays the reasoning of a turn that stopped
        /// inside its reasoning block.
        let replaysOpenReasoning: Bool

        /// The opening reasoning delimiter the generation prompt supplied, or
        /// nil when the prompt did not end inside an open reasoning block.
        let prefilledReasoningStartDelimiter: String?

        /// The history of a turn of a model with `configuration`.
        ///
        /// - Parameters:
        ///   - configuration: the configuration of the model.
        ///   - primedInside: whether the prompt of the turn ended inside an open
        ///     reasoning block.
        init(configuration: ModelConfiguration, primedInside: Bool) {
            let config = configuration.reasoningConfig
            self.replaysOpenReasoning =
                config?.replaysReasoningIntoHistory == true
                || config?.replaysUnclosedReasoningIntoHistory == true
            self.prefilledReasoningStartDelimiter =
                primedInside ? config?.startDelimiter : nil
        }
    }

    private struct AssistantGeneration {
        var content = ""
        var toolCalls: [ToolCall] = []
        var rejectedToolCalls: [RejectedToolCall] = []
        var stopReason: GenerateStopReason?
        var wasTerminatedByConsumer = false

        /// Whether any `.reasoning` arrived.
        ///
        /// Reasoning stays out of ``content``. It is tracked so a turn that produced
        /// only thinking, such as one that hit `maxTokens` mid-thought, is not mistaken
        /// for an empty generation and rolled back along with the user's message.
        var producedReasoning = false

        /// Reasoning the model finished: an answer or a tool call followed it, or the
        /// step ended at a safe point. Recorded beside the message for templates that
        /// replay it.
        var finishedReasoning = ""

        /// Reasoning with nothing after it yet. A turn that ends here was cut off
        /// mid-thought, and replaying it would present the thought as complete.
        var openReasoning = ""

        var shouldRecord: Bool {
            (!content.isEmpty || !toolCalls.isEmpty || producedReasoning)
                && rejectedToolCalls.isEmpty
                && !wasTerminatedByConsumer
                && stopReason != .cancelled
        }

        /// The assistant message that records this generation in the history.
        ///
        /// A turn that produced only reasoning records an empty assistant message.
        /// That is deliberate: it keeps user/assistant alternation for strict
        /// templates and keeps the user's turn in the transcript.
        ///
        /// - Parameter reasoningHistory: how the history keeps the reasoning of
        ///   the turn.
        /// - Returns: the message, with the reasoning the history keeps beside
        ///   the content.
        func message(reasoningHistory: ReasoningHistory) -> Chat.Message {
            let reasoning =
                reasoningHistory.replaysOpenReasoning
                ? finishedReasoning + openReasoning : finishedReasoning
            var message = Chat.Message.assistant(
                content, toolCalls: toolCalls.isEmpty ? nil : toolCalls,
                reasoning: reasoning.isEmpty ? nil : reasoning)
            message.prefilledReasoningStartDelimiter =
                reasoningHistory.prefilledReasoningStartDelimiter
            return message
        }

        mutating func consume(_ item: Generation) {
            // A step that ends at a safe point stops where its cache does, so its thought is
            // complete as far as the cache goes. Recording it lets the next step continue.
            if item.chunk != nil || item.toolCall != nil
                || item.info?.stopReason.isSafePoint == true
            {
                finishedReasoning += openReasoning
                openReasoning = ""
            }
            if let chunk = item.chunk {
                content += chunk
            }
            if let reasoning = item.reasoning {
                producedReasoning = true
                openReasoning += reasoning
            }
            if let toolCall = item.toolCall {
                toolCalls.append(toolCall)
            }
            if let rejection = item.rejectedToolCall {
                rejectedToolCalls.append(rejection)
            }
            if let info = item.info {
                stopReason = info.stopReason
            }
        }
    }

    /// All mutable continuation state for one realized model cache.
    ///
    /// `KVCacheStorage` provides shared ownership of the cache array because
    /// dynamic compression replaces array elements. Conversation state lives
    /// at the same boundary so cache progress and its exact token ledger cannot
    /// be accidentally separated when the session is carried across turns.
    private struct RealizedCache {
        let main: KVCacheStorage
        var draft: KVCacheStorage?
        var state: LMOutput.State?
        var mtpDrafterContinuation: MTPDrafterContinuation?
        /// The MTP drafter continuation a prompt cache file saved beside `main`, which the
        /// drafter of the next turn restores. A turn that stores the caches back drops it.
        let savedDrafterContinuation: SerializedMTPDrafterContinuation?
        var conversation: Conversation?

        init(
            cache: consuming [KVCache],
            draft: consuming [KVCache]? = nil,
            state: LMOutput.State? = nil,
            mtpDrafterContinuation: MTPDrafterContinuation? = nil,
            savedDrafterContinuation: SerializedMTPDrafterContinuation? = nil,
            conversation: Conversation? = nil,
            plan: KVCachePlan
        ) {
            self.init(
                main: KVCacheStorage(cache, plan: plan),
                draft: draft.map { KVCacheStorage($0, plan: plan) }, state: state,
                mtpDrafterContinuation: mtpDrafterContinuation,
                savedDrafterContinuation: savedDrafterContinuation, conversation: conversation)
        }

        init(
            main: KVCacheStorage,
            draft: KVCacheStorage? = nil,
            state: LMOutput.State? = nil,
            mtpDrafterContinuation: MTPDrafterContinuation? = nil,
            savedDrafterContinuation: SerializedMTPDrafterContinuation? = nil,
            conversation: Conversation? = nil
        ) {
            self.main = main
            self.draft = draft
            self.state = state
            self.mtpDrafterContinuation = mtpDrafterContinuation
            self.savedDrafterContinuation = savedDrafterContinuation
            self.conversation = conversation
        }

        func requirePlan(_ requested: KVCachePlan) throws {
            guard main.plan == requested,
                draft.map({ $0.plan == requested }) ?? true
            else {
                throw ChatSessionError.kvCacheConfigurationChanged(
                    previous: main.plan.configuration,
                    requested: requested.configuration)
            }
        }

        /// A copy that shares no mutable state with this cache.
        func copy() -> RealizedCache {
            RealizedCache(
                main: main.copy(), draft: draft?.copy(), state: state,
                mtpDrafterContinuation: mtpDrafterContinuation?.copy(),
                savedDrafterContinuation: savedDrafterContinuation, conversation: conversation)
        }
    }

    private enum Cache {
        /// `state` is the per-call model state (e.g. M-RoPE rope deltas)
        /// from the last prefill against this cache. It must survive across
        /// turns: without it, a model that anchors positions on carried
        /// state re-derives them from a cold start on the next turn.
        case empty
        case kvcache(RealizedCache)
        case history([Chat.Message])

        /// The transcript alone, from which the next response builds new caches, or nothing for a
        /// raw cache that has no transcript.
        var withoutInferenceState: Cache {
            guard case .kvcache(let stored) = self else { return self }
            return stored.conversation.map { .history($0.messages) } ?? .empty
        }

        /// A copy that shares no mutable state with this cache.
        func copy() -> Cache {
            guard case .kvcache(let stored) = self else { return self }
            return .kvcache(stored.copy())
        }

        /// A copy of this cache paired with `history`, a transcript it was not built from.
        ///
        /// Equal tokens prove equal cache contents only for text: a media
        /// placeholder renders the same tokens for different pixels. A
        /// transcript with media on either side therefore starts cold, and
        /// nothing is copied.
        func replacingTranscript(with history: [Chat.Message]) -> Cache {
            let carriesMedia = { (messages: [Chat.Message]) in
                messages.contains {
                    !$0.images.isEmpty || !$0.videos.isEmpty || !$0.audios.isEmpty
                }
            }
            guard case .kvcache(let stored) = self,
                var conversation = stored.conversation,
                !carriesMedia(conversation.messages), !carriesMedia(history)
            else {
                return .history(history)
            }
            conversation.messages = history
            conversation.transcriptBuiltCache = false
            // The render on record is the render of the old transcript. A rule
            // that splices generated tokens compares it with the new render,
            // thus without a record of this transcript no such rule may splice.
            conversation.renderedTokens.removeAll()
            var copied = stored.copy()
            copied.conversation = conversation
            return .kvcache(copied)
        }
    }

    /// Updates `cache` with the reply that `body` generates.
    ///
    /// An MLX error of the reply leaves the KV cache, the model state and the drafter state half
    /// written, thus only the transcript stays.
    ///
    /// - Throws: The error of `body`, or the MLX error in its place.
    private static func updateForReply(
        _ cache: SerialAccessContainer<Cache>,
        _ body: @Sendable (inout Cache) async throws -> Void
    ) async throws {
        try await cache.update { cache in
            do {
                try await MLXFailureScope.run { try await body(&cache) }
            } catch let error as MLXError {
                cache = cache.withoutInferenceState
                throw error
            }
        }
    }

    private let model: ModelContainer
    public var instructions: String?
    private let steeringRequests = SessionSteering()
    private let cache: SerialAccessContainer<Cache>
    private let loadedDraftModel: SerialAccessContainer<ModelContainer?>
    /// The MTP drafter of the session: the one the configuration provided, or the one the first
    /// speculative turn loaded. The session's forks share it, so it loads once for all of them.
    private let loadedMTPDrafter: SerialAccessContainer<MTPDrafterContainer?>
    public var processing: UserInput.Processing
    public var generateParameters: GenerateParameters

    /// Optional behavioral components (e.g. a custom ``LogitProcessor``) applied
    /// on each generation. The `logitProcessorFactory` is invoked fresh for
    /// every ``respond(to:role:images:videos:audios:)`` so stateful processors
    /// do not leak state across turns.
    public var components: GenerationComponents

    public var additionalContext: [String: any Sendable]?

    /// The thinking switch of the session: `true` turns thinking on, `false`
    /// turns it off, and `nil` (the default) keeps the default of the chat
    /// template.
    ///
    /// The switch is the same for each model. The session applies the prompt
    /// strategy of the reasoning protocol of the model
    /// (``ReasoningConfig/promptStrategy``) through ``ThinkingRender``, as the
    /// executor of `MLXFoundationModels` does. A strategy with a template flag
    /// gets its own flag. A strategy that renders thinking off as a closed
    /// block (``ThinkingOffRender/closedBlock(_:)``, Qwen 3.5 and Qwen 3.8)
    /// keeps the flag on and ends the prompt with the closed block, thus the
    /// prompt cache of the session carries across turns with thinking on and
    /// off.
    ///
    /// The switch applies only when the model declares a reasoning protocol
    /// (``ModelConfiguration/reasoningConfig``). For a model with no reasoning
    /// protocol, the switch does nothing: set the template key of that model in
    /// ``additionalContext``.
    ///
    /// When the switch is set, the template key that it states replaces the
    /// same key in ``additionalContext``. When the switch is `nil`,
    /// ``additionalContext`` goes to the template unchanged.
    ///
    /// A turn with the switch `false` throws
    /// ``ReasoningError/cannotDisableReasoning`` when the reasoning protocol of
    /// the model cannot turn thinking off.
    public var thinkingEnabled: Bool?

    public var tools: [ToolSpec]?

    /// Optional automatic dispatcher for accepted tool calls.
    ///
    /// Automatic dispatch is fail-closed: only calls naming a function declared
    /// in ``tools`` can reach this callback. If `tools` is `nil` or empty, every
    /// tool-call-shaped model output is rejected without invoking the callback.
    public var toolDispatch: (@Sendable (ToolCall) async throws -> String)?

    /// Speculative decoding configuration, nil if disabled.
    public let speculativeDecoding: SpeculativeDecodingConfig?

    /// Unified KV / recurrent-cache status for this session.
    ///
    /// If the session owns a realized cache, this reports its actual request,
    /// topology, strategy state, and progress. Otherwise it reports the cache
    /// planned by the current ``generateParameters``.
    public func cacheStatus() async throws -> KVCacheStatus {
        let parameters = generateParameters
        if let realized = await cache.read({ cache -> KVCacheStatus? in
            guard case .kvcache(let stored) = cache else { return nil }
            return KVCacheStatus(
                cache: stored.main.cache,
                plan: stored.main.plan,
                phase: .realized,
                processedTokenCount: stored.main.processedTokenCount,
                checkpoint: stored.conversation.flatMap { conversation in
                    let checkpoints = conversation.checkpoints.all
                    return checkpoints.map(\.tokens.count).max().map {
                        .init(tokens: $0, memory: checkpoints.map(\.byteCount).reduce(0, +))
                    }
                })
        }) {
            return realized
        }
        return try await model.cacheStatus(parameters: parameters)
    }

    /// Initialize the `ChatSession`.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContainer``
    ///   - instructions: optional system instructions for the session
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public init(
        _ model: ModelContainer,
        instructions: String? = nil,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.model = model
        self.instructions = instructions
        self.cache = .init(.empty)
        self.loadedDraftModel = .init(speculativeDecoding?.draftModel)
        self.loadedMTPDrafter = .init(speculativeDecoding?.mtpDrafter)
        self.processing = processing
        self.generateParameters = generateParameters
        self.components = components
        self.tools = tools
        self.toolDispatch = toolDispatch
        self.additionalContext = additionalContext
        self.speculativeDecoding = speculativeDecoding
    }

    /// Initialize the `ChatSession`.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContext``
    ///   - instructions: optional system instructions for the session
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public init(
        _ model: ModelContext,
        instructions: String? = nil,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.model = ModelContainer(context: model)
        self.instructions = instructions
        self.cache = .init(.empty)
        self.loadedDraftModel = .init(speculativeDecoding?.draftModel)
        self.loadedMTPDrafter = .init(speculativeDecoding?.mtpDrafter)
        self.processing = processing
        self.generateParameters = generateParameters
        self.components = components
        self.tools = tools
        self.toolDispatch = toolDispatch
        self.additionalContext = additionalContext
        self.speculativeDecoding = speculativeDecoding
    }

    /// Initialize the `ChatSession` with an existing message history.
    ///
    /// This enables "Prompt Re-hydration" for persistent chat applications.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContainer``
    ///   - instructions: optional system instructions for the session
    ///   - history: The full array of messages to restore (including system prompt)
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public init(
        _ model: ModelContainer,
        instructions: String? = nil,
        history: [Chat.Message],
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.model = model
        self.instructions = instructions
        self.cache = .init(.history(history))
        self.loadedDraftModel = .init(speculativeDecoding?.draftModel)
        self.loadedMTPDrafter = .init(speculativeDecoding?.mtpDrafter)
        self.processing = processing
        self.generateParameters = generateParameters
        self.components = components
        self.tools = tools
        self.toolDispatch = toolDispatch
        self.additionalContext = additionalContext
        self.speculativeDecoding = speculativeDecoding
    }

    /// Initialize the `ChatSession` with an existing message history.
    ///
    /// This enables "Prompt Re-hydration" for persistent chat applications.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContext``
    ///   - instructions: optional system instructions for the session
    ///   - history: The full array of messages to restore (including system prompt)
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public init(
        _ model: ModelContext,
        instructions: String? = nil,
        history: [Chat.Message],
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.model = ModelContainer(context: model)
        self.instructions = instructions
        self.cache = .init(.history(history))
        self.loadedDraftModel = .init(speculativeDecoding?.draftModel)
        self.loadedMTPDrafter = .init(speculativeDecoding?.mtpDrafter)
        self.processing = processing
        self.generateParameters = generateParameters
        self.components = components
        self.tools = tools
        self.toolDispatch = toolDispatch
        self.additionalContext = additionalContext
        self.speculativeDecoding = speculativeDecoding
    }

    /// Initialize the `ChatSession` with a pre-built KV cache.
    ///
    /// This enables prefix caching: build a KV cache from a long shared context (e.g. a
    /// system prompt and document) once, save it via ``saveCache(to:)``, and restore it
    /// across multiple sessions to avoid re-prefilling the same tokens each time.
    ///
    /// > Important: If the cache was built from a session that already included system
    /// > instructions, do not pass the same `instructions` here — they would be
    /// > re-tokenized on each call to ``respond(to:role:images:videos:audios:)`` without matching
    /// > KV state, producing incoherent output.
    ///
    /// > Important: Prefer the initializer that takes a `promptCache`. A cache and the model state
    /// > that belongs with it must travel together: passing `cache: snapshot.cache` while dropping
    /// > `snapshot.state` compiles, but positions later tokens as if the cached prefix contained no
    /// > images. Models that carry a position anchor throw ``ContinuationStateError`` rather than
    /// > continue without it.
    ///
    /// > Important: A raw cache does not carry the structured chat transcript.
    /// > This initializer therefore preserves fragment-based continuation behavior.
    /// > Use a history initializer when later turns must re-render the full conversation.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContainer``
    ///   - instructions: optional system instructions for the session — leave `nil` if the
    ///     cache already encodes a system prompt
    ///   - cache: a non-empty `[KVCache]`, matching the given model — from
    ///     ``loadPromptCacheSnapshot(url:)`` if it was saved to disk
    ///   - state: the model state captured with that cache; pass `snapshot.state` whenever the
    ///     cache came from a snapshot
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public convenience init(
        _ model: ModelContainer,
        instructions: String? = nil,
        cache: consuming [KVCache],
        state: LMOutput.State? = nil,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.init(
            model,
            instructions: instructions,
            cache: cache,
            state: state,
            savedDrafterContinuation: nil,
            speculativeDecoding: speculativeDecoding,
            generateParameters: generateParameters,
            components: components,
            processing: processing,
            additionalContext: additionalContext,
            tools: tools,
            toolDispatch: toolDispatch)
    }

    /// A session that starts from a raw cache, its model state, and the MTP drafter continuation
    /// a prompt cache file saved beside it. The drafter of the first turn restores the
    /// continuation, and cold-starts when it cannot.
    private init(
        _ model: ModelContainer,
        instructions: String?,
        cache: consuming [KVCache],
        state: LMOutput.State?,
        savedDrafterContinuation: SerializedMTPDrafterContinuation?,
        speculativeDecoding: SpeculativeDecodingConfig?,
        generateParameters: GenerateParameters,
        components: GenerationComponents,
        processing: UserInput.Processing,
        additionalContext: [String: any Sendable]?,
        tools: [ToolSpec]?,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)?
    ) {
        self.model = model
        self.instructions = instructions
        // Each response uses the cache on another thread, and a fork shares its arrays.
        eval(cache)
        self.cache = .init(
            .kvcache(
                .init(
                    cache: cache,
                    state: state,
                    savedDrafterContinuation: savedDrafterContinuation,
                    plan: (try? generateParameters.kvCachePlan()) ?? .disabled)))
        self.loadedDraftModel = .init(speculativeDecoding?.draftModel)
        self.loadedMTPDrafter = .init(speculativeDecoding?.mtpDrafter)
        self.processing = processing
        self.generateParameters = generateParameters
        self.components = components
        self.tools = tools
        self.toolDispatch = toolDispatch
        self.additionalContext = additionalContext
        self.speculativeDecoding = speculativeDecoding
    }

    /// Initialize the `ChatSession` with a pre-built KV cache.
    ///
    /// This enables prefix caching: build a KV cache from a long shared context (e.g. a
    /// system prompt and document) once, save it via ``saveCache(to:)``, and restore it
    /// across multiple sessions to avoid re-prefilling the same tokens each time.
    ///
    /// > Important: If the cache was built from a session that already included system
    /// > instructions, do not pass the same `instructions` here — they would be
    /// > re-tokenized on each call to ``respond(to:role:images:videos:audios:)`` without matching
    /// > KV state, producing incoherent output.
    ///
    /// > Important: Prefer the initializer that takes a `promptCache`. A cache and the model state
    /// > that belongs with it must travel together: passing `cache: snapshot.cache` while dropping
    /// > `snapshot.state` compiles, but positions later tokens as if the cached prefix contained no
    /// > images. Models that carry a position anchor throw ``ContinuationStateError`` rather than
    /// > continue without it.
    ///
    /// > Important: A raw cache does not carry the structured chat transcript.
    /// > This initializer therefore preserves fragment-based continuation behavior.
    /// > Use a history initializer when later turns must re-render the full conversation.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContext``
    ///   - instructions: optional system instructions for the session — leave `nil` if the
    ///     cache already encodes a system prompt
    ///   - cache: a non-empty `[KVCache]`, matching the given model — from
    ///     ``loadPromptCacheSnapshot(url:)`` if it was saved to disk
    ///   - state: the model state captured with that cache; pass `snapshot.state` whenever the
    ///     cache came from a snapshot
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public convenience init(
        _ model: ModelContext,
        instructions: String? = nil,
        cache: consuming [KVCache],
        state: LMOutput.State? = nil,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.init(
            ModelContainer(context: model),
            instructions: instructions,
            cache: cache,
            state: state,
            speculativeDecoding: speculativeDecoding,
            generateParameters: generateParameters,
            components: components,
            processing: processing,
            additionalContext: additionalContext,
            tools: tools,
            toolDispatch: toolDispatch)
    }

    /// Initialize the `ChatSession` with a prompt cache and the model state that belongs with it.
    ///
    /// This is the preferred way to start a session from a saved cache: the snapshot keeps the KV
    /// arrays and the model state together, so neither can be dropped. Read one from disk with
    /// ``loadPromptCacheSnapshot(url:)``, or build one in process with
    /// ``PromptCacheSnapshot/init(cache:metadata:state:drafterContinuation:)``.
    ///
    /// Models that do not carry model state simply ignore it, so this works for any model.
    ///
    /// With an MTP `speculativeDecoding` configuration, the drafter of the first turn resumes the
    /// drafter continuation the snapshot carries, without a feed over the cached prefix. A
    /// snapshot without one, or with one the drafter cannot restore (another drafter, or damaged
    /// values), makes the drafter cold-start at the cached position instead.
    ///
    /// > Important: A snapshot carries the cache and model state, not the structured chat
    /// > transcript, so this initializer uses fragment-based continuation. A later
    /// > image-bearing turn continues warm from the cached prefix rather than rebuilding and
    /// > re-rendering earlier messages. Positions stay correct, but the prompt differs — and on
    /// > vision encoders that attend across image boundaries so do the new
    /// > image's features, since it is encoded alone rather than beside the cached one.
    /// > Use a history initializer when later turns must re-render the full conversation.
    public convenience init(
        _ model: ModelContainer,
        instructions: String? = nil,
        promptCache: consuming PromptCacheSnapshot,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.init(
            model,
            instructions: instructions,
            cache: promptCache.cache,
            state: promptCache.state,
            savedDrafterContinuation: promptCache.drafterContinuation,
            speculativeDecoding: speculativeDecoding,
            generateParameters: generateParameters,
            components: components,
            processing: processing,
            additionalContext: additionalContext,
            tools: tools,
            toolDispatch: toolDispatch)
    }

    /// Initialize the `ChatSession` with a prompt cache and the model state that belongs with it.
    ///
    /// See ``init(_:instructions:promptCache:speculativeDecoding:generateParameters:components:processing:additionalContext:tools:toolDispatch:)-(ModelContainer,_,_,_,_,_,_,_,_,_)``
    /// for the continuation behavior a snapshot implies.
    public convenience init(
        _ model: ModelContext,
        instructions: String? = nil,
        promptCache: consuming PromptCacheSnapshot,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.init(
            ModelContainer(context: model),
            instructions: instructions,
            promptCache: promptCache,
            speculativeDecoding: speculativeDecoding,
            generateParameters: generateParameters,
            components: components,
            processing: processing,
            additionalContext: additionalContext,
            tools: tools,
            toolDispatch: toolDispatch)
    }

    /// A session configured like `source` that starts from `cache`.
    private init(forking source: ChatSession, cache: Cache) {
        self.model = source.model
        self.instructions = source.instructions
        self.cache = .init(cache)
        // The same configuration loads the same draft model or MTP drafter, so the sessions
        // share it.
        self.loadedDraftModel = source.loadedDraftModel
        self.loadedMTPDrafter = source.loadedMTPDrafter
        self.processing = source.processing
        self.generateParameters = source.generateParameters
        self.components = source.components
        self.tools = source.tools
        self.toolDispatch = source.toolDispatch
        self.additionalContext = source.additionalContext
        self.thinkingEnabled = source.thinkingEnabled
        self.speculativeDecoding = source.speculativeDecoding
    }

    /// Produces a response to a prompt.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - role: the message role (defaults to `.user`)
    ///   - images: list of images (for use with VLMs)
    ///   - videos: list of videos (for use with VLMs)
    ///   - audios: list of audios (for use with VLMs)
    /// - Returns: the model's response
    nonisolated(nonsending) public func respond(
        to prompt: String,
        role: Chat.Message.Role = .user,
        images: [UserInput.Image],
        videos: [UserInput.Video],
        audios: [UserInput.Audio]
    ) async throws -> String {
        var output = ""
        for try await chunk in streamResponse(
            to: prompt, role: role, images: images, videos: videos, audios: audios
        ) {
            output += chunk
        }
        return output
    }

    /// Produces a response to a prompt.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - role: the message role (defaults to `.user`)
    ///   - image: optional image (for use with VLMs)
    ///   - video: optional video (for use with VLMs)
    ///   - audio: optional audio (for use with VLMs)
    /// - Returns: the model's response
    nonisolated(nonsending) public func respond(
        to prompt: String,
        role: Chat.Message.Role = .user,
        image: UserInput.Image? = nil,
        video: UserInput.Video? = nil,
        audio: UserInput.Audio? = nil
    ) async throws -> String {
        try await respond(
            to: prompt,
            role: role,
            images: image.map { [$0] } ?? [],
            videos: video.map { [$0] } ?? [],
            audios: audio.map { [$0] } ?? []
        )
    }

    /// Produces a response after appending a batch of structured chat messages.
    ///
    /// Use this to continue an existing session with non-user roles, such as one
    /// or more tool results, while preserving the session's KV cache.
    ///
    /// - Important: Initializing a new session from history must prefill that
    ///   history once. Reuse the same session with this method for subsequent
    ///   tool or agent turns to avoid repeatedly pre-filling the accumulated
    ///   transcript.
    ///
    /// - Parameter messages: chat messages to append before generation
    /// - Returns: the model's response
    nonisolated(nonsending) public func respond(
        to messages: [Chat.Message]
    ) async throws -> String {
        var output = ""
        for try await chunk in streamResponse(to: messages) {
            output += chunk
        }
        return output
    }

    /// Produces a streaming response to a prompt as Strings.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - role: the message role (defaults to `.user`)
    ///   - images: list of images (for use with VLMs)
    ///   - videos: list of videos (for use with VLMs)
    ///   - audios: list of audios (for use with VLMs)
    /// - Returns: a stream of string chunks from the model
    /// - Throws: ``RejectedToolCallError`` if the model emits a rejected tool
    ///   call, or an error produced during generation.
    public func streamResponse(
        to prompt: String,
        role: Chat.Message.Role = .user,
        images: [UserInput.Image] = [],
        videos: [UserInput.Video] = [],
        audios: [UserInput.Audio] = []
    ) -> AsyncThrowingStream<String, Error> {
        streamMap(
            to: prompt, role: role, images: images, videos: videos, audios: audios,
            failOnRejectedToolCall: true
        ) { $0.chunk }
    }

    /// Produces a streaming response after appending a batch of structured chat messages.
    ///
    /// Use this to continue an existing session with non-user roles, such as one
    /// or more tool results, while preserving the session's KV cache.
    ///
    /// - Parameter messages: chat messages to append before generation
    /// - Returns: a stream of string chunks from the model
    /// - Throws: ``RejectedToolCallError`` if the model emits a rejected tool
    ///   call, or an error produced during generation.
    public func streamResponse(
        to messages: [Chat.Message]
    ) -> AsyncThrowingStream<String, Error> {
        streamMap(messages: messages, failOnRejectedToolCall: true) { $0.chunk }
    }

    /// Produces a streaming response to a prompt as `Generation`.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - role: the message role (defaults to `.user`)
    ///   - images: list of images (for use with VLMs)
    ///   - videos: list of videos (for use with VLMs)
    ///   - audios: list of audios (for use with VLMs)
    /// - Returns: a stream of `Generation` from the model
    ///
    /// Rejected calls are emitted as ``Generation/rejectedToolCall(_:)``. When
    /// automatic tool dispatch is configured, the stream instead throws
    /// ``RejectedToolCallError`` before dispatching any call from that turn.
    public func streamDetails(
        to prompt: String,
        role: Chat.Message.Role = .user,
        images: [UserInput.Image] = [],
        videos: [UserInput.Video] = [],
        audios: [UserInput.Audio] = [],
    ) -> AsyncThrowingStream<Generation, Error> {
        streamMap(to: prompt, role: role, images: images, videos: videos, audios: audios) {
            $0
        }
    }

    /// Produces a streaming response after appending a batch of structured chat messages as `Generation`.
    ///
    /// Use this to continue an existing session with non-user roles, such as one
    /// or more tool results, while preserving the session's KV cache.
    ///
    /// - Parameter messages: chat messages to append before generation
    /// - Returns: a stream of `Generation` from the model
    ///
    /// Rejected calls are emitted as ``Generation/rejectedToolCall(_:)``. When
    /// automatic tool dispatch is configured, the stream instead throws
    /// ``RejectedToolCallError`` before dispatching any call from that turn.
    public func streamDetails(
        to messages: [Chat.Message]
    ) -> AsyncThrowingStream<Generation, Error> {
        streamMap(messages: messages) {
            $0
        }
    }

    /// Errors from a generation observation request.
    public enum ObservationError: LocalizedError {
        /// The selected speculative iterator cannot report token log probabilities.
        case unsupportedSpeculativeDecoding

        public var errorDescription: String? {
            switch self {
            case .unsupportedSpeculativeDecoding:
                "Token log probabilities are unavailable with active speculative decoding. Use standard decoding for observation."
            }
        }
    }

    /// Stream details through a fresh composed handler for each generation pass.
    ///
    /// The transformer configures a copy of the session's parameters for this
    /// request, including automatic tool restarts. Its output must forward all
    /// base generation events so the session can maintain its transcript and cache.
    /// Log-probability reporting with active speculative decoding throws
    /// ``ObservationError/unsupportedSpeculativeDecoding``.
    public func observe<T: GenerationTransformer>(
        to prompt: String,
        role: Chat.Message.Role = .user,
        images: [UserInput.Image] = [],
        videos: [UserInput.Video] = [],
        audios: [UserInput.Audio] = [],
        using transformer: T
    ) -> AsyncThrowingStream<T.Handler.Output, Error> {
        streamMap(
            messages: [
                .init(role: role, content: prompt, images: images, videos: videos, audios: audios)
            ],
            transformer: transformer, requiresLogProbabilitySupport: true
        ) { $0 }
    }

    /// Stream transformed details after appending structured messages.
    ///
    /// The transformer applies only to this request. The session retains its
    /// transcript and KV cache, including across automatic tool restarts.
    public func observe<T: GenerationTransformer>(
        to messages: [Chat.Message],
        using transformer: T
    ) -> AsyncThrowingStream<T.Handler.Output, Error> {
        streamMap(
            messages: messages, transformer: transformer, requiresLogProbabilitySupport: true
        ) { $0 }
    }

    /// Identifies one response created by this session.
    ///
    /// Read ``ChatSession/latestResponse`` immediately after creating a response
    /// to capture its ID, then pass it to ``ChatSession/steer(_:policy:response:)``.
    public struct ResponseID: Hashable, Sendable {
        let rawValue: UUID
    }

    /// The response created most recently by this session, or `nil` when none
    /// is outstanding.
    ///
    /// Stream creation registers the response synchronously, before inference
    /// starts. `respond` registers its response when the async method begins.
    public var latestResponse: ResponseID? {
        steeringRequests.latestResponse
    }

    /// Whether the response is open to steering.
    ///
    /// Input validation and queue limits still apply. The answer can change
    /// before the next call because a response can finish at any time.
    ///
    /// - Parameter response: a response to test, or `nil` for the response
    ///   ``steer(_:policy:response:)`` would target by default.
    public func canSteer(_ response: ResponseID? = nil) -> Bool {
        steeringRequests.canSteer(response)
    }

    /// Add an instruction to a running response without waiting for inference.
    ///
    /// Use with `respond`, `streamResponse`, `streamDetails`, or `observe`. Call from the
    /// session's isolation domain, just like its other methods. Instructions are
    /// accepted in order and joined with blank lines into one user message.
    /// A ``SteeringPolicy/nextSafeBoundary`` request promotes the pending batch;
    /// emitted output is retained.
    ///
    /// - Parameters:
    ///   - text: the instruction. Whitespace-only text throws
    ///     ``SteeringError/emptyInstruction``.
    ///   - policy: when the instruction may enter the model's context.
    ///   - response: the response to steer. The default targets the response
    ///     that owns the cache, then the oldest response still accepting input.
    ///     Pass a ``ResponseID`` from ``latestResponse`` when a session can have
    ///     more than one response outstanding.
    /// - Returns: an acceptance ID. `streamDetails` and `observe` report
    ///   ``SteeringEvent/applied(_:)`` once the instruction reaches the
    ///   model, or ``SteeringEvent/failed(_:)`` if it cannot.
    /// - Throws: ``SteeringError`` when the instruction is not accepted.
    ///   Acceptance failures never affect a running response.
    ///
    /// At most ``SteeringLimits/maxPendingInstructions`` instructions and
    /// ``SteeringLimits/maxPendingBytes`` bytes may be pending.
    @discardableResult
    public func steer(
        _ text: String, policy: SteeringPolicy = .nextSafeBoundary, response: ResponseID? = nil
    ) throws -> UUID {
        try steeringRequests.steer(text, policy: policy, response: response)
    }

    /// End a running response at its next safe point and keep what it generated.
    ///
    /// Cancelling the stream's consumer rolls the turn back: the prompt and the
    /// partial reply leave the transcript, and the next call prefills the whole
    /// conversation again. An interrupted response instead records the reply up to
    /// that point, so the next call continues the same cache. Its stream finishes
    /// normally, and the step it ends reports ``GenerateStopReason/interrupted``.
    ///
    /// The response stops as a steered step does, inside a thought too. With
    /// `toolDispatch`, calls the model already made run first, and the step that
    /// answers their results stops at its first safe point. Instructions the
    /// response has not applied are reported as ``SteeringEvent/failed(_:)``.
    ///
    /// - Parameter response: the response to interrupt. The default targets the
    ///   response ``steer(_:policy:response:)`` would target.
    /// - Throws: ``SteeringError/noActiveResponse`` or ``SteeringError/responseEnded``
    ///   when no response is running.
    public func interrupt(response: ResponseID? = nil) throws {
        try steeringRequests.interrupt(response)
    }

    /// Produces a streaming response to a prompt by transforming the
    /// raw `Generation` values.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - images: list of images (for use with VLMs)
    ///   - videos: list of videos (for use with VLMs)
    ///   - audios: list of audios (for use with VLMs)
    /// - Returns: a stream of transformed values from the model
    private func streamMap<R: Sendable>(
        to prompt: String,
        role: Chat.Message.Role,
        images: [UserInput.Image] = [],
        videos: [UserInput.Video] = [],
        audios: [UserInput.Audio] = [],
        failOnRejectedToolCall: Bool = false,
        transform: @Sendable @escaping (Generation) -> R?
    ) -> AsyncThrowingStream<R, Error> {
        streamMap(
            messages: [
                .init(role: role, content: prompt, images: images, videos: videos, audios: audios)
            ],
            failOnRejectedToolCall: failOnRejectedToolCall,
            transform: transform
        )
    }

    private func streamMap<R: Sendable>(
        messages: [Chat.Message],
        failOnRejectedToolCall: Bool = false,
        transform: @Sendable @escaping (Generation) -> R?
    ) -> AsyncThrowingStream<R, Error> {
        streamMap(
            messages: messages, failOnRejectedToolCall: failOnRejectedToolCall,
            transformer: TextGenerationTransformer(), transform: transform)
    }

    private func streamMap<T: GenerationTransformer, R: Sendable>(
        messages: [Chat.Message],
        failOnRejectedToolCall: Bool = false,
        transformer: T,
        requiresLogProbabilitySupport: Bool = false,
        transform: @Sendable @escaping (T.Handler.Output) -> R?
    ) -> AsyncThrowingStream<R, Error> {
        let (stream, continuation) = AsyncThrowingStream<R, Error>.makeStream()
        let steering = SteeringControl()
        steeringRequests.register(steering)

        var parameters = generateParameters
        transformer.configure(&parameters)

        let task = Task {
            [
                model,
                instructions, processing, tools, toolDispatch,
                additionalContext, thinkingEnabled, cache, loadedDraftModel, loadedMTPDrafter,
                generateParameters = parameters, components, speculativeDecoding, steeringRequests
            ] in
            defer {
                steering.finish()
                steeringRequests.remove(steering)
            }
            do {
                // Automatic dispatch must always be schema-authorized. Treat a missing
                // declaration list as an empty allowlist when a dispatcher is installed,
                // rather than allowing the processor's schema-less parsing mode.
                let toolValidationSchemas: [ToolSpec]? =
                    toolDispatch == nil ? tools : (tools ?? [])

                try await Self.updateForReply(cache) { cache in
                    steeringRequests.start(steering)

                    // these are all Sendable
                    let processor = await model.processor
                    let tokenizer = await model.tokenizer
                    let modelConfiguration = await model.configuration

                    // The prompt and the checkpoint probe render through this one
                    // closure, thus the probe sees the render of the prompt: the
                    // same template variables and the same closed block.
                    let thinkingRender = try ThinkingRender(
                        thinkingSwitch: thinkingEnabled,
                        config: modelConfiguration.reasoningConfig)
                    let render = { (messages: [Chat.Message]) async throws -> LMInput in
                        try await thinkingRender.prepare(
                            UserInput(
                                chat: messages, processing: processing, tools: tools,
                                additionalContext: additionalContext),
                            processor: processor, tokenizer: tokenizer)
                    }

                    var leadingMessages: [Chat.Message] = []
                    if let instructions {
                        leadingMessages.append(.system(instructions))
                    }

                    // prepare the cache, if needed.  note:
                    // this is using the LanguageModel (not Sendable) outside
                    // the protective lock.  Assuming the weights are not
                    // being mutated behind the scenes, this will obey the MLXArray
                    // contract that they be evaluated if used across threads.
                    // This is internal to the implementation and this technique
                    // should not be used in calling code.
                    //
                    // The benefit is that callers can be running multiple
                    // ChatSessions in parallel, as long as the instances
                    // are distinct.  In particular the KVCache cannot
                    // be shared and that is the lock that is held here.

                    let model = try await model.perform { context in
                        SendableBox(context.model)
                    }.consume()
                    let kvCachePlan = try generateParameters.kvCachePlan()

                    var kvCache: KVCacheStorage
                    var draftKVCache: KVCacheStorage?
                    // Per-call model state (e.g. M-RoPE rope deltas) carried
                    // across turns alongside the KV cache; updated after each
                    // model step and stored back at the end of the turn.
                    var lmState: LMOutput.State?
                    var mtpDrafterContinuation: MTPDrafterContinuation?
                    // The drafter continuation a prompt cache file saved, which the first pass
                    // restores with its drafter.
                    var savedDrafterContinuation: SerializedMTPDrafterContinuation?
                    var conversation: Conversation?
                    switch cache {
                    case .empty:
                        kvCache = KVCacheStorage(
                            try model.newCache(parameters: generateParameters), plan: kvCachePlan)
                        conversation = Conversation(messages: [], cachedTokens: [])
                        cache = .kvcache(
                            .init(main: kvCache, conversation: conversation))

                    case .kvcache(let stored):
                        let realizedStatus = KVCacheStatus(
                            cache: stored.main.cache,
                            plan: stored.main.plan,
                            phase: .realized,
                            processedTokenCount: stored.main.processedTokenCount)
                        let desiredStatus = try model.cacheStatus(
                            parameters: generateParameters)

                        // The plan captures the typed/legacy strategy and capacity; the
                        // realized layer kinds additionally catch layout changes the plan
                        // alone cannot see.
                        if var restored = stored.conversation,
                            stored.main.plan != kvCachePlan
                                || realizedStatus.layers.map(\.kind)
                                    != desiredStatus.layers.map(\.kind)
                        {
                            // Cache-affecting generation parameters changed. Because a
                            // structured transcript is retained, rebuild the cache from it
                            // rather than silently continuing with the old cache policy.
                            restored.invalidate()
                            kvCache = KVCacheStorage(
                                try model.newCache(parameters: generateParameters),
                                plan: kvCachePlan)
                            draftKVCache = nil
                            lmState = nil
                            mtpDrafterContinuation = nil
                            conversation = restored
                        } else {
                            // Either the realized policy is unchanged, or this is a
                            // restored raw cache with no transcript to rebuild from.
                            // In the latter case, requirePlan rejects a changed policy.
                            try stored.requirePlan(kvCachePlan)
                            kvCache = stored.main
                            draftKVCache = stored.draft
                            lmState = stored.state
                            mtpDrafterContinuation = stored.mtpDrafterContinuation
                            savedDrafterContinuation = stored.savedDrafterContinuation
                            conversation = stored.conversation
                        }

                    case .history(let history):
                        // the KVCache is represented by a chat history
                        kvCache = KVCacheStorage(
                            try model.newCache(parameters: generateParameters), plan: kvCachePlan)
                        conversation = Conversation(messages: history, cachedTokens: [])
                        cache = .kvcache(
                            .init(main: kvCache, conversation: conversation))
                    }

                    let executionStream = StreamOrDevice.default.stream
                    var needsExecutionFence = false
                    defer {
                        if needsExecutionFence { executionStream.synchronize() }
                    }
                    var pendingMessages = messages
                    var applyingSteering: [SteeringControl.Request] = []

                    // Reports instructions this response accepted but will not apply.
                    // Steering is an input channel: a failure here reports the
                    // instruction and leaves the response to finish normally.
                    @Sendable func reportSteeringFailure(
                        _ requests: [SteeringControl.Request], _ reason: SteeringError
                    ) {
                        guard !requests.isEmpty else { return }
                        let failure = SteeringFailure(
                            ids: requests.map(\.id), instructions: requests.map(\.text),
                            reason: reason)
                        if let value = transform(.init(generation: .steering(.failed(failure)))) {
                            _ = continuation.yield(value)
                        }
                    }

                    // A raw restored cache has no transcript to continue from, so this
                    // response cannot be steered. Answer future callers immediately and
                    // report anything accepted before the cache was known.
                    reportSteeringFailure(
                        steering.setSteerable(conversation != nil), .notSteerable)

                    // How this model's generated token stream relates to a chat
                    // template re-render is a property of its response protocol,
                    // not of the session.
                    let promptCachePolicy = PromptCacheReusePolicy(
                        protocolRules: modelConfiguration.toolCallFormat?
                            .promptCacheReuseRules(tokenizer: tokenizer) ?? [])

                    // loop can restart on tool calls
                    restart: while !pendingMessages.isEmpty {
                        var speculativeDecodingFallbackReason: SpeculativeDecodingFallbackReason?
                        let messageCheckpoint = conversation?.messages.count
                        let committedToolResults =
                            Array(pendingMessages.prefix { $0.role == .tool })
                        var dispatchedResults: [Chat.Message] = []
                        var recordedStep = false
                        var finishedStep = false
                        defer {
                            if !recordedStep, let messageCheckpoint {
                                conversation?.messages.removeSubrange(messageCheckpoint...)
                                conversation?.messages.append(contentsOf: committedToolResults)
                                mtpDrafterContinuation = nil
                                conversation?.cachedTokens.removeAll()
                                conversation?.uncommittedTokens.removeAll()
                            }
                            if recordedStep && !finishedStep {
                                conversation?.messages.append(contentsOf: dispatchedResults)
                            }
                            cache = .kvcache(
                                .init(
                                    main: kvCache, draft: draftKVCache,
                                    state: lmState, mtpDrafterContinuation: mtpDrafterContinuation,
                                    conversation: conversation))
                        }
                        let isToolResultContinuation =
                            pendingMessages.contains { $0.role == .tool }
                            && conversation?.messages.last?.tool?.calls?.isEmpty == false
                            && conversation?.transcriptBuiltCache == true
                        let templateMessages: [Chat.Message]
                        let conversationMessageCountBeforePending: Int?
                        if var currentConversation = conversation {
                            conversationMessageCountBeforePending =
                                currentConversation.messages.count
                            currentConversation.messages.append(contentsOf: pendingMessages)
                            templateMessages = leadingMessages + currentConversation.messages
                            conversation = currentConversation
                        } else {
                            conversationMessageCountBeforePending = nil
                            // A cache restored without its transcript cannot be reconciled
                            // against a complete chat template. Preserve the legacy prefix
                            // continuation behavior for this explicitly low-level API.
                            templateMessages = leadingMessages + pendingMessages
                        }
                        try Task.checkCancellation()
                        let containsNewMedia = pendingMessages.contains {
                            !$0.images.isEmpty || !$0.videos.isEmpty || !$0.audios.isEmpty
                        }
                        let structuredToolCallCount = modelConfiguration.toolCallFormat?
                            .promptCacheStructuredToolCallCount(in: templateMessages)

                        needsExecutionFence = true
                        let preparedInput = try await render(templateMessages)
                        try await loadOnDemandComponents(
                            pendingOnDemandComponents(
                                of: model, among: ModelComponent.needed(by: preparedInput)))
                        var input = preparedInput
                        // The whole prompt, not `input`: the cache may leave less than the
                        // prefill to prefill. Read before the prefill is queued.
                        let reasoningPrimedInside = promptPrimesReasoning(
                            input: preparedInput, modelConfiguration: modelConfiguration,
                            tokenizer: tokenizer)
                        pendingMessages.removeAll()
                        let reasoningHistory = ReasoningHistory(
                            configuration: modelConfiguration,
                            primedInside: reasoningPrimedInside)

                        // The memory policy's verdict on a deferred draft model, from its byte
                        // estimate before it loads. The error of a fail action is kept until
                        // the draft-model branch is taken.
                        let draftAdmissionBeforeLoading: Result<Bool, any Error>?
                        if let speculativeDecoding,
                            let memoryPolicy = speculativeDecoding.memoryPolicy,
                            let draftModelBytes = speculativeDecoding.estimatedDraftModelBytes
                        {
                            draftAdmissionBeforeLoading = Result {
                                try memoryPolicy.admitsSpeculation(
                                    mainModelBytes:
                                        SpeculativeDecodingMemoryPolicy.modelWeightBytes(model),
                                    draftModelBytes: draftModelBytes)
                            }
                        } else {
                            draftAdmissionBeforeLoading = nil
                        }
                        let willFallBackBeforeLoadingDraft =
                            (try? draftAdmissionBeforeLoading?.get()) == false

                        // An MTP turn loads a deferred drafter only once the memory policy
                        // admits its byte estimate; a fail action throws here, before the load.
                        let usesMTP = speculativeDecoding?.mtpDrafterSource != nil
                        let mtpDrafter: (any MTPDrafterModel)?
                        if let cluster = model as? ClusterLanguageModel {
                            // A cluster model drafts with the drafter its rank 0 holds, and the
                            // session loads none.
                            mtpDrafter = usesMTP ? cluster.mtpDrafter : nil
                        } else if let source = speculativeDecoding?.mtpDrafterSource,
                            try draftAdmissionBeforeLoading?.get() != false
                        {
                            mtpDrafter = try await Self.mtpDrafterModel(
                                loading: source.loader(for: model),
                                sharedThrough: loadedMTPDrafter)
                        } else {
                            mtpDrafter = nil
                        }
                        // Whether the MTP drafter can draft for `model`, decided once for
                        // the continuation restore, the fallback reason, and the stated reason
                        // the plain iterator reports.
                        let mtpIncompatibility = mtpDrafter.flatMap {
                            MTPDrafterFallback.incompatibility(of: $0, with: model)
                        }
                        let mtpDrafterIsCompatible = mtpDrafter != nil && mtpIncompatibility == nil
                        if let saved = savedDrafterContinuation {
                            mtpDrafterContinuation = Self.restoredDrafterContinuation(
                                saved, drafter: mtpDrafter,
                                drafterIsCompatible: mtpDrafterIsCompatible,
                                parameters: generateParameters)
                            savedDrafterContinuation = nil
                        }
                        // Why an MTP turn decodes plainly, decided before any cache work.
                        let mtpFallbackReason =
                            try usesMTP
                            ? Self.mtpFallbackReason(
                                drafter: mtpDrafter, drafterIsCompatible: mtpDrafterIsCompatible,
                                model: model, parameters: generateParameters,
                                memoryPolicy: speculativeDecoding?.memoryPolicy,
                                continuation: mtpDrafterContinuation)
                            : nil
                        let speculationIsEligible =
                            usesMTP ? mtpFallbackReason == nil : speculativeDecoding != nil

                        let mtpIsStateful = mtpDrafter is any StatefulMTPDrafterModel
                        // The identity a drafter continuation must carry for this turn to
                        // resume it, or nil when the drafter does not resume one.
                        let resumableDrafterID =
                            (mtpDrafter as? any ResumableMTPDrafterModel)?.drafterID
                        // A resumable drafter continues an aligned continuation, and otherwise
                        // cold-starts at the cached position, so its state is always ready.
                        let mtpSpeculativeStateIsReady =
                            !mtpIsStateful || mtpDrafter is any ResumableMTPDrafterModel

                        var reusedMainCacheWithoutDraft = false
                        // A raw prompt cache has no transcript from which a stateful MTP drafter
                        // can rebuild private state. Preserve the authoritative target cache and
                        // continue target-only unless the drafter can resume or cold-start.
                        var requiresMainOnlyContinuation =
                            usesMTP && mtpIsStateful && conversation == nil
                            && kvCache.processedTokenCount > 0
                            && !mtpSpeculativeStateIsReady
                        // Prompt tokens this turn does not prefill because the cache
                        // already represents them. Reported to the caller on `.info`.
                        var cachedPromptTokenCount = 0
                        // Read off the prepared input, not `input`: the latter may be narrowed to
                        // a token-only suffix below, which would hide media the model still sees.
                        let carriesPreparedMedia =
                            preparedInput.image != nil || preparedInput.video != nil
                            || preparedInput.audio != nil
                        // A hybrid or sliding-window model keeps checkpoints of the caches
                        // that can lose their rewind, for a text prompt that it generates
                        // from without a draft model, or with an MTP drafter that can start
                        // at the warm position a checkpoint feed leaves. An explicit
                        // `.unchunked` or `.remainder` prefill keeps its own forwards, which
                        // a checkpoint feed would split.
                        let keepsCheckpoints =
                            (speculativeDecoding == nil || (usesMTP && mtpSpeculativeStateIsReady))
                            && generateParameters.prefill.chunking == .balanced
                            && !carriesPreparedMedia
                            && !containsNewMedia && preparedInput.text.mask == nil
                            // No checkpoint keeps caches that cannot lose their rewind, so
                            // only such caches are asked about the positions of this pass.
                            && PromptCacheCheckpoint.applies(to: kvCache.cache)
                            && PromptCacheCheckpoint.applies(
                                to: kvCache.cache,
                                adding: preparedInput.text.tokens.size
                                    + (generateParameters.maxTokens ?? Int.max / 2))
                        var checkpointBoundary: Int?
                        if keepsCheckpoints {
                            checkpointBoundary = await PromptCacheCheckpoint.lastMessageEnd(
                                of: preparedInput, messages: templateMessages, render: render)
                        }
                        var checkpointPrefill: CheckpointPrefill?
                        var leadingPrefill: CheckpointPrefill?
                        // The tokens the previous generation returned and the caches miss,
                        // which a splice feeds ahead of the prompt from
                        // `cachedPromptTokenCount`: the end of the previous answer, which
                        // the model must read before the commit that closes it.
                        var unfedGeneratedTokens: [Int] = []
                        if var currentConversation = conversation {
                            let promptTokenIds = preparedInput.text.tokens.asArray(Int.self)
                            let cachedTokenIds = currentConversation.cachedTokens
                            assert(
                                kvCache.nativeAttentionOffsetsAreAligned,
                                "Main attention cache offsets diverged from model-cache progress")
                            let mainCacheIsAligned =
                                kvCache.processedTokenCount == cachedTokenIds.count
                            let ordinaryDraftCacheIsAligned: Bool
                            if let draftKVCache {
                                assert(
                                    draftKVCache.nativeAttentionOffsetsAreAligned,
                                    "Draft attention cache offsets diverged from model-cache progress"
                                )
                                ordinaryDraftCacheIsAligned =
                                    draftKVCache.processedTokenCount == cachedTokenIds.count
                            } else {
                                // Tentatively reuse the main cache. If speculative
                                // decoding is admitted below, both caches are rebuilt
                                // from `preparedInput`; a fallback can keep this suffix.
                                ordinaryDraftCacheIsAligned = true
                            }

                            let speculativeReuseCapability: SpeculativeCacheReuseCapability
                            if usesMTP {
                                if !mtpSpeculativeStateIsReady {
                                    speculativeReuseCapability = .mainOnlyFallback
                                } else if mtpIsStateful {
                                    speculativeReuseCapability = .restartsOnRewind
                                } else {
                                    speculativeReuseCapability = .reusable
                                }
                            } else if draftKVCache != nil {
                                speculativeReuseCapability =
                                    ordinaryDraftCacheIsAligned ? .reusable : .unavailable
                            } else if speculativeDecoding != nil {
                                speculativeReuseCapability = .rebuildableFromPrompt
                            } else {
                                speculativeReuseCapability = .unavailable
                            }

                            let turn = PromptCacheTurn(
                                promptTokens: promptTokenIds,
                                carriesNewMedia: containsNewMedia,
                                carriesPreparedMedia: carriesPreparedMedia,
                                carriesAttentionMask: input.text.mask != nil,
                                carriesModelState: lmState != nil,
                                isToolResultContinuation: isToolResultContinuation,
                                previousGenerationUncommittedTokens:
                                    currentConversation.uncommittedTokens,
                                transcriptTurn: conversationMessageCountBeforePending.flatMap {
                                    currentConversation.messages.prefix($0).last
                                }.flatMap(CommittedTurn.init),
                                structuredToolCallCount: structuredToolCallCount,
                                usesSpeculativeDecoding: speculationIsEligible,
                                canSplitPreparedMedia: model is PreparedInputSplitting)
                            // The checkpoint a restore goes back to: the longest one the
                            // prompt starts with, of those this session keeps (see
                            // `keepsCheckpoints`).
                            let checkpoint =
                                keepsCheckpoints
                                ? currentConversation.checkpoints.longest(serving: promptTokenIds)
                                : nil
                            let cacheState = PromptCacheState(
                                cachedTokens: cachedTokenIds,
                                previousRenderTokens: currentConversation.renderedTokens,
                                writtenTurn: currentConversation.writtenTurn,
                                processedTokenCount: kvCache.processedTokenCount,
                                mainCacheIsAligned: mainCacheIsAligned,
                                speculativeReuseCapability: speculativeReuseCapability,
                                maxTrimCount: (kvCache.cache + (draftKVCache?.cache ?? []))
                                    .map(\.maxTrimCount).min() ?? 0,
                                checkpointLength: checkpoint?.tokens.count)

                            var decision = promptCachePolicy.decide(
                                turn: turn, cache: cacheState)

                            // Rewinding can fail while being applied: a cache may trim
                            // fewer tokens than requested, or refuse a checkpoint.
                            // Verify and downgrade to a rebuild before prefilling.
                            switch decision {
                            case .trimToCommonPrefix(let commonPrefixLength, let trimCount):
                                let mainTrimmed = kvCache.trim(trimCount)
                                let draftTrimmed = draftKVCache.map { $0.trim(trimCount) }
                                let mainTrimIsAligned =
                                    mainTrimmed == trimCount
                                    && kvCache.processedTokenCount == commonPrefixLength
                                let draftTrimIsAligned =
                                    draftKVCache.map { draftCache in
                                        draftTrimmed == trimCount
                                            && draftCache.processedTokenCount == commonPrefixLength
                                    } ?? true
                                if !(mainTrimIsAligned && draftTrimIsAligned) {
                                    decision = .rebuild
                                }
                            case .trimToCommonPrefixMainOnly(let commonPrefixLength, let trimCount):
                                let mainTrimmed = kvCache.trim(trimCount)
                                if mainTrimmed != trimCount
                                    || kvCache.processedTokenCount != commonPrefixLength
                                {
                                    decision = .rebuild
                                }
                            case .restoreCheckpoint(let prefixLength):
                                if let checkpoint, checkpoint.tokens.count == prefixLength,
                                    cachedTokenIds.starts(with: checkpoint.tokens),
                                    let restore = Self.restoringCheckpoint(
                                        checkpoint, onto: kvCache, plan: kvCachePlan)
                                {
                                    kvCache = restore
                                    lmState = checkpoint.state
                                    // The drafter resumes the continuation the checkpoint
                                    // keeps when it stands there, and cold-starts there
                                    // otherwise.
                                    mtpDrafterContinuation = resumableDrafterID.flatMap {
                                        checkpoint.drafterContinuation(resumableBy: $0)
                                    }
                                } else {
                                    decision = .rebuild
                                }
                            default:
                                break
                            }
                            if decision.rewinds, !currentConversation.transcriptBuiltCache {
                                // A fork shares its source's arrays. A copy keeps only
                                // the prefix, so the next write does not copy the rest.
                                kvCache = kvCache.copy()
                                draftKVCache = draftKVCache?.copy()
                            }

                            // Splitting a prepared input is the other decision that
                            // can fail while being applied: only the model can carve
                            // a media-carrying suffix, and it declines any boundary
                            // it cannot prove equivalent to a cold prefill. Verify
                            // and downgrade to a rebuild before prefilling.
                            var mediaSuffixInput: LMInput?
                            if case .appendMediaSuffix(let suffixStart, _) = decision {
                                let splitInput = (model as? PreparedInputSplitting)?
                                    .splitPreparedInput(
                                        preparedInput, droppingFirst: suffixStart)
                                // Only the exact tokens the boundary names may be prefilled;
                                // the ledger below advances on the strength of that boundary.
                                if let splitInput,
                                    splitInput.text.tokens.asArray(Int.self)
                                        == Array(promptTokenIds[suffixStart...])
                                {
                                    mediaSuffixInput = splitInput
                                } else {
                                    decision = .rebuild
                                }
                            }

                            switch decision {
                            case .prefillAll:
                                break

                            case .appendSuffix(let suffixStart, _, let uncommittedTokens),
                                .appendSuffixToMain(let suffixStart, _, let uncommittedTokens):
                                input = LMInput(
                                    tokens: MLXArray(
                                        uncommittedTokens + promptTokenIds[suffixStart...]))
                                cachedPromptTokenCount = suffixStart
                                unfedGeneratedTokens = uncommittedTokens
                                if case .appendSuffixToMain = decision {
                                    // The speculative state does not represent the
                                    // same continuation path. Preserve the authoritative
                                    // target cache and use it alone for this turn.
                                    draftKVCache = nil
                                    mtpDrafterContinuation = nil
                                    requiresMainOnlyContinuation = true
                                }

                            case .appendMediaSuffix(let suffixStart, _):
                                // A declined split was downgraded to `.rebuild`
                                // above, so this is always populated here.
                                if let mediaSuffixInput {
                                    input = mediaSuffixInput
                                }
                                cachedPromptTokenCount = suffixStart

                            case .trimToCommonPrefix(let commonPrefixLength, _):
                                input = LMInput(
                                    tokens: MLXArray(
                                        Array(promptTokenIds.dropFirst(commonPrefixLength))))
                                cachedPromptTokenCount = commonPrefixLength
                                // The drafter continuation stands where the main cache
                                // stood before the rewind, and the drafter cannot rewind
                                // with it: the drafter cold-starts at the common prefix.
                                mtpDrafterContinuation = nil

                            case .restoreCheckpoint(let prefixLength):
                                // The restore above set the drafter continuation.
                                input = LMInput(
                                    tokens: MLXArray(Array(promptTokenIds.dropFirst(prefixLength))))
                                cachedPromptTokenCount = prefixLength

                            case .trimToCommonPrefixMainOnly(let commonPrefixLength, _):
                                input = LMInput(
                                    tokens: MLXArray(
                                        Array(promptTokenIds.dropFirst(commonPrefixLength))))
                                cachedPromptTokenCount = commonPrefixLength
                                draftKVCache = nil
                                mtpDrafterContinuation = nil
                                requiresMainOnlyContinuation = true

                            case .rebuild:
                                // No rule can rewind the recurrent caches of a hybrid
                                // model, but a checkpoint that the prompt starts with
                                // can still serve it.
                                if keepsCheckpoints,
                                    let restore = Self.restoringCheckpoint(
                                        of: currentConversation, serving: promptTokenIds,
                                        onto: kvCache, plan: kvCachePlan)
                                {
                                    kvCache = restore.storage
                                    lmState = restore.checkpoint.state
                                    // The drafter resumes the continuation the checkpoint
                                    // keeps when it stands there, and cold-starts there
                                    // otherwise.
                                    mtpDrafterContinuation = resumableDrafterID.flatMap {
                                        restore.checkpoint.drafterContinuation(resumableBy: $0)
                                    }
                                    cachedPromptTokenCount = restore.checkpoint.tokens.count
                                    input = LMInput(
                                        tokens: MLXArray(
                                            Array(promptTokenIds[cachedPromptTokenCount...])))
                                } else {
                                    kvCache = KVCacheStorage(
                                        try model.newCache(parameters: generateParameters),
                                        plan: kvCachePlan)
                                    lmState = nil
                                    mtpDrafterContinuation = nil
                                }
                                draftKVCache = nil
                            }

                            reusedMainCacheWithoutDraft =
                                !usesMTP && decision.reusesCachedPrefix
                                && speculationIsEligible
                                && !willFallBackBeforeLoadingDraft
                                && draftKVCache == nil

                            // Usually the rendered prompt, but a protocol rule may
                            // keep generated tokens the cold render cannot reproduce.
                            switch decision {
                            case .appendSuffix(_, let representedTokens, _),
                                .appendSuffixToMain(_, let representedTokens, _),
                                .appendMediaSuffix(_, let representedTokens):
                                currentConversation.cachedTokens = representedTokens
                            case .prefillAll, .trimToCommonPrefix, .trimToCommonPrefixMainOnly,
                                .restoreCheckpoint, .rebuild:
                                currentConversation.cachedTokens = promptTokenIds
                            }
                            // The render of THIS prefill, which the next turn
                            // compares its own render against. It is recorded
                            // whatever the decision was, because it names the
                            // rendered region the caches now hold.
                            currentConversation.renderedTokens = promptTokenIds
                            currentConversation.uncommittedTokens.removeAll()
                            currentConversation.transcriptBuiltCache = true
                            // The checkpoints of the previous prefill served this
                            // decision. This prefill takes its own, but keeps the one
                            // at the end of the instructions while the prompt starts
                            // with it, and in a tool loop those of the pass that
                            // answered the last user message.
                            currentConversation.checkpoints.beginPass(
                                servingPrompt: promptTokenIds,
                                answeringTool: templateMessages.last?.role == .tool)
                            var prefillStart = cachedPromptTokenCount
                            // The first feed to a checkpoint feeds the unfed generated tokens
                            // ahead of the prompt, thus no later feed does.
                            var unfedTokensAtPrefillStart = unfedGeneratedTokens
                            // A turn that speculates feeds its MTP drafter what it feeds
                            // to a checkpoint, so the drafter continuation stands at each
                            // checkpoint and the generation resumes it there.
                            let drafterFeed =
                                keepsCheckpoints && speculationIsEligible
                                    && !requiresMainOnlyContinuation
                                ? mtpDrafter.flatMap {
                                    MTPDrafterPrefillFeed.starting(
                                        drafter: $0, target: model, parameters: generateParameters,
                                        cachePosition: kvCache.processedTokenCount,
                                        continuation: mtpDrafterContinuation)
                                } : nil
                            if keepsCheckpoints, currentConversation.checkpoints.leading == nil,
                                let leadingBoundary = await PromptCacheCheckpoint.leadingSystemEnd(
                                    of: promptTokenIds, messages: templateMessages, render: render),
                                leadingBoundary < checkpointBoundary ?? promptTokenIds.count,
                                let prefill = try Self.prefillToCheckpoint(
                                    at: leadingBoundary, of: promptTokenIds,
                                    representing: currentConversation.cachedTokens,
                                    from: prefillStart, after: unfedTokensAtPrefillStart,
                                    into: kvCache, state: lmState,
                                    model: model, parameters: generateParameters,
                                    drafterFeed: drafterFeed)
                            {
                                unfedTokensAtPrefillStart = []
                                currentConversation.checkpoints.setLeading(prefill.checkpoint)
                                lmState = prefill.state
                                // The fed tokens moved the main cache past the continuation
                                // the session carried.
                                mtpDrafterContinuation = prefill.drafterContinuation
                                input = prefill.remainingInput
                                leadingPrefill = prefill
                                prefillStart = leadingBoundary
                            }
                            if let checkpointBoundary,
                                let prefill = try Self.prefillToCheckpoint(
                                    at: checkpointBoundary, of: promptTokenIds,
                                    representing: currentConversation.cachedTokens,
                                    from: prefillStart, after: unfedTokensAtPrefillStart,
                                    into: kvCache, state: lmState,
                                    model: model, parameters: generateParameters,
                                    drafterFeed: drafterFeed)
                            {
                                currentConversation.checkpoints.append(prefill.checkpoint)
                                lmState = prefill.state
                                mtpDrafterContinuation = prefill.drafterContinuation
                                input = prefill.remainingInput
                                checkpointPrefill = prefill
                            }
                            conversation = currentConversation
                        }

                        guard input.text.tokens.size > 0 else {
                            throw ChatSessionError.emptyPreparedInput
                        }

                        // Select the token iterator based on speculative decoding configuration.
                        typealias GenerationRun = (
                            events: AsyncStream<T.Handler.Output>,
                            task: Task<SendableBox<RecordedGenerationResult>, Never>
                        )
                        let generation: GenerationRun
                        func startGeneration(
                            _ iterator: consuming any TokenIteratorProtocol,
                            promptTokenCount: Int? = nil
                        ) -> GenerationRun {
                            var base = TextToolTokenLoopHandler(
                                tokenizer: tokenizer,
                                stopStrings: modelConfiguration.effectiveStopStrings,
                                format: modelConfiguration.toolCallFormat ?? .json,
                                tools: toolValidationSchemas,
                                toolCallPolicy: generateParameters.toolCallPolicy,
                                reasoning: modelConfiguration.reasoningConfig.map {
                                    (config: $0, primedInside: reasoningPrimedInside)
                                })
                            // The prefill counts the unfed generated tokens among the
                            // tokens it fed, thus the cached part leaves their place in the
                            // render out, and the two add up to the whole prompt.
                            base.cachedPromptTokenCount =
                                cachedPromptTokenCount - unfedGeneratedTokens.count
                            base.speculativeDecodingFallbackReason =
                                speculativeDecodingFallbackReason
                            return MLXLMCommon.generateTaskRecordingTokens(
                                promptTokenCount: promptTokenCount ?? input.text.tokens.size,
                                modelConfiguration: modelConfiguration,
                                tokenizer: tokenizer,
                                iterator: iterator,
                                steering: steering,
                                handler: transformer.makeHandler(wrapping: base))
                        }

                        // The tokens fed to take the checkpoints before the generation, and
                        // the time the feed took, are part of the prefill of this pass.
                        let promptTokenCount =
                            input.text.tokens.size + (leadingPrefill?.tokenCount ?? 0)
                            + (checkpointPrefill?.tokenCount ?? 0)
                        let checkpointPrefillTime =
                            (leadingPrefill?.time ?? 0) + (checkpointPrefill?.time ?? 0)
                        // Ends the prompt of a generation path and starts its generation: the
                        // checkpoint feed time joins the prefill time of `iterator`, and the
                        // prompt-end checkpoint is taken. The prefill of the generation ends at
                        // the end of the prompt, thus the caches stand there when the iterator
                        // is made. `drafterContinuation` is read only when the pass keeps
                        // checkpoints.
                        func finishPrompt<Iterator: PromptPrefillTimedIterator>(
                            _ iterator: Iterator,
                            drafterContinuation: (Iterator) -> MTPDrafterContinuation?
                        ) -> GenerationRun {
                            var iterator = iterator
                            iterator.promptPrefillTime += checkpointPrefillTime
                            if keepsCheckpoints, let representedTokens = conversation?.cachedTokens
                            {
                                conversation?.checkpoints.append(
                                    PromptCacheCheckpoint(
                                        caches: kvCache.cache, tokens: representedTokens,
                                        state: iterator.state,
                                        drafterContinuation: drafterContinuation(iterator)))
                            }
                            return startGeneration(iterator, promptTokenCount: promptTokenCount)
                        }

                        func defaultGeneration() throws -> GenerationRun {
                            // A cluster stream whose rank 0 can sample decodes there.
                            if mtpIncompatibility == nil,
                                let iterator = try ClusterDecodeTokenIterator.make(
                                    input: input, model: model, cacheStorage: { kvCache },
                                    parameters: generateParameters, components: components)
                            {
                                lmState = iterator.state
                                return finishPrompt(iterator, drafterContinuation: { _ in nil })
                            }
                            // Seed the carried state and read back the post-prefill state so the
                            // next turn, or the next tool restart, anchors correctly.
                            var iterator = try TokenIterator(
                                input: input, model: model, cacheStorage: kvCache,
                                state: lmState,
                                parameters: generateParameters, components: components)
                            iterator.speculationFallback = mtpIncompatibility
                            lmState = iterator.state
                            return finishPrompt(iterator, drafterContinuation: { _ in nil })
                        }

                        // Carried model state is safe to speculate on: the anchors position from
                        // the cache offset, which a rejected proposal rewinds along with the KV
                        // rows. Media is not — the draft would have to prefill the same images.
                        //
                        // A warm main cache with no draft cache is recoverable only when
                        // `reusedMainCacheWithoutDraft` says both can be rebuilt from the full
                        // input below. Without that ledger — a session restored from a snapshot —
                        // there is nothing to re-prefill the draft from, and handing mismatched
                        // caches to the iterator would throw rather than fall back.
                        let mtpStateIsRecoverable =
                            mtpSpeculativeStateIsReady || kvCache.processedTokenCount == 0
                        let draftCacheIsRecoverable =
                            usesMTP
                            ? mtpStateIsRecoverable
                            : draftKVCache != nil || kvCache.processedTokenCount == 0
                                || reusedMainCacheWithoutDraft
                        if carriesPreparedMedia || !draftCacheIsRecoverable {
                            // Drop the draft cache as `.appendSuffixToMain` does: retaining it
                            // would leave it at an offset the main cache never visits.
                            draftKVCache = nil
                            mtpDrafterContinuation = nil
                            requiresMainOnlyContinuation = true
                        }

                        if let diffusionModel = model as? any BlockDiffusionLanguageModel {
                            guard speculativeDecoding == nil else {
                                throw GenerateError.unsupportedSpeculativeDecoding(
                                    String(describing: type(of: model)))
                            }
                            let iterator = try BlockDiffusionTokenIterator(
                                input: input, model: diffusionModel, cacheStorage: kvCache,
                                parameters: generateParameters, components: components)
                            generation = startGeneration(
                                iterator, promptTokenCount: promptTokenCount)
                        } else if !speculationIsEligible || requiresMainOnlyContinuation {
                            if speculativeDecoding != nil {
                                if !speculationIsEligible {
                                    speculativeDecodingFallbackReason =
                                        mtpFallbackReason ?? .unsupportedSampling
                                } else if carriesPreparedMedia {
                                    speculativeDecodingFallbackReason = .unsupportedMedia
                                } else {
                                    speculativeDecodingFallbackReason = .unavailableContinuation
                                }
                            }
                            generation = try defaultGeneration()
                        } else if let speculativeDecoding,
                            case .mtp(_, let blockSize, let minimumDraftProbability) =
                                speculativeDecoding.strategy,
                            let drafter = mtpDrafter
                        {
                            if let remoteDrafter = drafter as? RemoteMTPDrafter,
                                let cluster = model as? ClusterLanguageModel
                            {
                                // Each token of a stream that asks for log probabilities reports
                                // them from plain decode, as the MTP iterator stands down for it.
                                if generateParameters.logProbabilities != nil {
                                    speculativeDecodingFallbackReason = .unsupportedSampling
                                    generation = try defaultGeneration()
                                } else {
                                    generation = finishPrompt(
                                        try ClusterMTPTokenIterator(
                                            input: input, model: cluster, drafter: remoteDrafter,
                                            cacheStorage: kvCache, parameters: generateParameters,
                                            blockSize: blockSize,
                                            minimumDraftProbability: minimumDraftProbability,
                                            components: components),
                                        drafterContinuation: { _ in nil })
                                }
                            } else {
                                do {
                                    let iterator = try MTPSpeculativeTokenIterator(
                                        input: input,
                                        mainModel: model,
                                        drafter: drafter,
                                        mainCacheStorage: kvCache,
                                        mainState: lmState,
                                        mtpContinuation: mtpDrafterContinuation,
                                        parameters: generateParameters,
                                        blockSize: blockSize,
                                        minimumDraftProbability: minimumDraftProbability,
                                        components: components
                                    )
                                    generation = finishPrompt(
                                        iterator, drafterContinuation: \.promptBoundaryContinuation)
                                } catch MTPInitializationError.unsupportedSpeculativeCache {
                                    mtpDrafterContinuation = nil
                                    speculativeDecodingFallbackReason = .unsupportedCache
                                    generation = try defaultGeneration()
                                }
                            }
                        } else if let speculativeDecoding {
                            let shouldFallBackBeforeLoadingDraft =
                                try draftAdmissionBeforeLoading?.get() == false

                            if shouldFallBackBeforeLoadingDraft {
                                speculativeDecodingFallbackReason = .memoryBudgetExceeded
                                generation = try defaultGeneration()
                            } else {
                                let cachedDraftContainer = await loadedDraftModel.read { $0 }
                                let draftContainer: ModelContainer
                                if let cachedDraftContainer {
                                    draftContainer = cachedDraftContainer
                                } else {
                                    let loadDraftModel = speculativeDecoding.draftModelLoader(
                                        for: model)
                                    draftContainer = try await loadDraftModel()
                                }

                                let draftModel = try await draftContainer.perform { context in
                                    SendableBox(context.model)
                                }.consume()

                                guard !draftModel.capabilities.contains(.blockDiffusion) else {
                                    throw GenerateError.unsupportedSpeculativeDecoding(
                                        String(describing: type(of: draftModel)))
                                }

                                let draftModelIsAdmitted =
                                    try speculativeDecoding.memoryPolicy?.admitsSpeculation(
                                        mainModel: model, draftModel: draftModel) != false

                                if !draftModelIsAdmitted {
                                    speculativeDecodingFallbackReason = .memoryBudgetExceeded
                                    generation = try defaultGeneration()
                                } else {
                                    if requiresLogProbabilitySupport,
                                        generateParameters.logProbabilities != nil
                                    {
                                        throw ObservationError.unsupportedSpeculativeDecoding
                                    }

                                    if cachedDraftContainer == nil {
                                        await loadedDraftModel.update { storedDraftModel in
                                            if storedDraftModel == nil {
                                                storedDraftModel = draftContainer
                                            }
                                        }
                                    }

                                    if reusedMainCacheWithoutDraft {
                                        // The main cache took a suffix-only path, but
                                        // speculation was admitted without a matching
                                        // draft cache. Rebuild both from the full input.
                                        kvCache = KVCacheStorage(
                                            try model.newCache(parameters: generateParameters),
                                            plan: kvCachePlan)
                                        draftKVCache = nil
                                        lmState = nil
                                        input = preparedInput
                                        cachedPromptTokenCount = 0
                                        unfedGeneratedTokens = []
                                    }

                                    // Allocate the draft KV cache once and reuse it across turns,
                                    // exactly like the main model's KV cache.
                                    if draftKVCache == nil {
                                        draftKVCache = KVCacheStorage(
                                            try draftModel.newCache(
                                                parameters: generateParameters),
                                            plan: kvCachePlan)
                                        cache = .kvcache(
                                            .init(
                                                main: kvCache,
                                                draft: draftKVCache,
                                                state: lmState,
                                                mtpDrafterContinuation: mtpDrafterContinuation,
                                                conversation: conversation))
                                    }

                                    let iterator = try SpeculativeTokenIterator(
                                        input: input,
                                        mainModel: model,
                                        draftModel: draftModel,
                                        mainCacheStorage: kvCache,
                                        draftCacheStorage: draftKVCache!,
                                        mainState: lmState,
                                        parameters: generateParameters,
                                        numDraftTokens: speculativeDecoding.numDraftTokens,
                                        components: components
                                    )
                                    // Carry the post-prefill state, as the standard path does,
                                    // so the next turn keeps its anchor.
                                    lmState = iterator.state

                                    generation = startGeneration(iterator)
                                }
                            }
                        } else {
                            // Standard path for stateful, media, or unsynchronized cache input.
                            generation = try defaultGeneration()
                        }

                        var pendingToolCalls: [ToolCall] = []
                        var assistant = AssistantGeneration()

                        func emit(_ value: R) -> Bool {
                            if case .terminated = continuation.yield(value) {
                                assistant.wasTerminatedByConsumer = true
                                generation.task.cancel()
                                return false
                            }
                            return true
                        }

                        if !applyingSteering.isEmpty {
                            let applied = Generation.steering(.applied(applyingSteering.map(\.id)))
                            applyingSteering.removeAll()
                            if let value = transform(.init(generation: applied)) { _ = emit(value) }
                        }

                        for await event in generation.events {
                            if let item = event.generation {
                                assistant.consume(item)

                                if let toolCall = item.toolCall, toolDispatch != nil {
                                    pendingToolCalls.append(toolCall)
                                    continue
                                }
                            }
                            if let value = transform(event), !emit(value) { break }
                        }

                        // The generation task is unstructured, so cancellation of
                        // this task (stream onTermination) does not propagate to
                        // it. Without an explicit cancel, awaiting its value
                        // would wait for the FULL generation while holding the
                        // cache lock — deadlocking the session's next call (e.g.
                        // a caller that cancels mid-stream and immediately asks
                        // again). The generate loop checks Task.isCancelled per
                        // token, so this stops it promptly.
                        if Task.isCancelled {
                            assistant.wasTerminatedByConsumer = true
                            generation.task.cancel()
                        }

                        // wait for the task to complete -- this is important in
                        // the case where we broke the loop early as the generation
                        // work may continue (briefly) and use the KVCache
                        let generationResult = await generation.task.value
                        needsExecutionFence = false
                        try MLXFailureScope.check()
                        let completedGeneration = generationResult.consume()
                        let generatedTokens = completedGeneration.generatedTokens
                        lmState = completedGeneration.state
                        mtpDrafterContinuation =
                            completedGeneration.mtpDrafterContinuation

                        if var currentConversation = conversation {
                            let recordedAssistant = currentConversation.record(
                                assistant,
                                reasoningHistory: reasoningHistory,
                                generatedTokens: generatedTokens,
                                processedTokenCount: kvCache.processedTokenCount)
                            if !recordedAssistant {
                                // The target ledger is invalidated below, so an MTP witness tied
                                // to that boundary must not escape this generation pass.
                                mtpDrafterContinuation = nil
                                if let conversationMessageCountBeforePending {
                                    // A cancelled or empty generation did not commit an
                                    // assistant turn. Roll back this restart's pending input
                                    // so a later request cannot produce invalid role sequences
                                    // such as user/user on strict chat templates.
                                    currentConversation.messages.removeSubrange(
                                        conversationMessageCountBeforePending...)
                                    currentConversation.messages.append(
                                        contentsOf: committedToolResults)
                                }
                            }
                            conversation = currentConversation
                        }

                        // Commit the whole continuation aggregate before any tool dispatch,
                        // restart, or error path can leave this generation pass.
                        cache = .kvcache(
                            .init(
                                main: kvCache,
                                draft: draftKVCache,
                                state: lmState,
                                mtpDrafterContinuation: mtpDrafterContinuation,
                                conversation: conversation))
                        recordedStep = true

                        if let rejection = assistant.rejectedToolCalls.first,
                            failOnRejectedToolCall || toolDispatch != nil
                        {
                            throw RejectedToolCallError(rejection)
                        }

                        // dispatch all tool calls from this generation pass
                        if let toolDispatch, !pendingToolCalls.isEmpty,
                            !Task.isCancelled
                        {
                            if conversation == nil {
                                pendingMessages.append(
                                    .assistant("", toolCalls: pendingToolCalls))
                            }
                            for toolCall in pendingToolCalls {
                                try Task.checkCancellation()
                                let toolResult = try await toolDispatch(toolCall)
                                let result = Chat.Message.tool(
                                    toolResult, id: toolCall.id, name: toolCall.function.name)
                                pendingMessages.append(result)
                                dispatchedResults.append(result)
                            }
                        }

                        try Task.checkCancellation()
                        // Let the assistant answer tool results before adding a user turn.
                        // An interrupted response takes no more instructions.
                        if !pendingMessages.contains(where: { $0.role == .tool }) {
                            applyingSteering = try steering.take(
                                closeIfEmpty: pendingMessages.isEmpty)
                        }
                        if !applyingSteering.isEmpty {
                            // This step cannot carry the instructions into a new user
                            // message. Report them and let the response finish; the
                            // client still has its output and can resubmit.
                            let blocked: SteeringError?
                            if conversation == nil {
                                blocked = .notSteerable
                            } else if !assistant.toolCalls.isEmpty && toolDispatch == nil {
                                blocked = .toolResultsRequired
                            } else if !assistant.shouldRecord {
                                blocked = .emptyResponse
                            } else {
                                blocked = nil
                            }

                            if let blocked {
                                reportSteeringFailure(applyingSteering, blocked)
                                applyingSteering.removeAll()
                            } else {
                                pendingMessages.append(
                                    .user(applyingSteering.map(\.text).joined(separator: "\n\n")))
                            }
                        }
                        finishedStep = true
                    }

                    // Instructions accepted after the last step drained the mailbox,
                    // including a batch this response reported as failed above.
                    reportSteeringFailure(try steering.closeAndTake(), .responseEnded)

                    // Store the carried state back alongside the KV cache so
                    // the next turn resumes with correct position anchoring.
                    cache = .kvcache(
                        .init(
                            main: kvCache,
                            draft: draftKVCache,
                            state: lmState,
                            mtpDrafterContinuation: mtpDrafterContinuation,
                            conversation: conversation))

                    continuation.finish()
                }
            } catch {
                // Close the mailbox before the consumer observes the error, so a
                // client that reacts by steering is told the response has ended.
                steering.finish()
                continuation.finish(throwing: error)
            }
        }

        steering.setTask(task)
        continuation.onTermination = { termination in
            if case .cancelled = termination {
                steering.cancel()
                task.cancel()
            }
        }

        return stream
    }

    /// Produces a streaming response to a prompt.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - image: optional image (for use with VLMs)
    ///   - video: optional video (for use with VLMs)
    ///   - audio: optional audio (for use with VLMs)
    /// - Returns: a stream of string chunks from the model
    public func streamResponse(
        to prompt: String,
        image: UserInput.Image? = nil,
        video: UserInput.Video? = nil,
        audio: UserInput.Audio? = nil
    ) -> AsyncThrowingStream<String, Error> {
        streamResponse(
            to: prompt,
            images: image.map { [$0] } ?? [],
            videos: video.map { [$0] } ?? [],
            audios: audio.map { [$0] } ?? [],
        )
    }

    /// Clear the session history and cache, preserving system instructions.
    public func clear() async {
        await cache.update { cache in
            cache = .empty
        }
    }

    /// Evict inference caches while retaining the conversation and session configuration.
    ///
    /// Waits for current generation to finish. The next response rebuilds context from the
    /// transcript, as a session initialized with that history would. This does not preserve
    /// exact warm-cache continuation or clear the process-wide allocator cache. Retained media
    /// and caches shared with forks may keep memory alive.
    ///
    /// - Throws: ``ChatSessionError/noHistoryAvailable`` for a raw cache without a transcript.
    public nonisolated(nonsending) func evict() async throws {
        try await cache.update { cache in
            if case .kvcache(let stored) = cache, stored.conversation == nil {
                throw ChatSessionError.noHistoryAvailable
            }
            cache = cache.withoutInferenceState
        }
    }

    /// Create a session that starts from a copy of this session's cache.
    ///
    /// Each session continues without affecting the other. Copying is cheap: they share the
    /// cache's arrays until one of them writes. Once either loads the draft model for
    /// speculative decoding, both use it.
    ///
    /// Without `history`, the new session continues this conversation, which branches it.
    /// With `history`, it holds that conversation instead. Its first response keeps only the
    /// part of the cache that its prompt starts with, and prefills the rest of the prompt.
    /// Conversations that share instructions and tools therefore prefill them once:
    ///
    /// ```swift
    /// let session = ChatSession(model, instructions: instructions, tools: tools)
    /// _ = try await session.respond(to: "What time is it?")
    ///
    /// let next = await session.fork(history: [])
    /// _ = try await next.respond(to: "What is the weather like?")
    /// ```
    ///
    /// A transcript with images, videos or audios, in either session, starts from an empty
    /// cache: their placeholder tokens are the same for different media, so they cannot
    /// prove the cached prefix matches.
    ///
    /// The new session copies this session's configuration, which can be changed before it
    /// responds. A response in progress finishes before the cache is copied.
    ///
    /// - Parameter history: the conversation the new session holds, or `nil` to continue
    ///   this one
    /// - Returns: a session that owns a copy of this session's cache
    public nonisolated(nonsending) func fork(history: [Chat.Message]? = nil) async -> ChatSession {
        let forked = await cache.read { cache in
            SendableBox(history.map(cache.replacingTranscript) ?? cache.copy())
        }.consume()
        return ChatSession(forking: self, cache: forked)
    }

    /// Wait for registered response runners and exclusive access to the KVCache.
    ///
    /// Use this after cancelling a stream consumer to await inference and GPU cleanup.
    nonisolated(nonsending) public func synchronize() async {
        await steeringRequests.synchronize()
        await cache.read { _ in }
    }

    /// Return the legacy runtime-only view of the configured KV-cache strategy.
    ///
    /// The report is `nil` until a typed or legacy cache configuration exists,
    /// or when the session currently stores history rather than a realized cache.
    @available(*, deprecated, message: "Use cacheStatus() for unified cache diagnostics.")
    public func kvCacheRuntimeReport() async throws -> KVCacheRuntimeReport? {
        let kvCachePlan = try generateParameters.kvCachePlan()
        return try await cache.read { cache in
            guard case .kvcache(let stored) = cache else { return nil }
            try stored.requirePlan(kvCachePlan)
            _ = try stored.main.plan.validated(stored.main.cache)
            return stored.main.plan.report(for: stored.main)
        }
    }

    /// Visit the current cache value, if realized as a `[KVCache]`.
    ///
    /// This method is meant for test support.
    func withCache<R: Sendable>(_ body: @Sendable ([KVCache]?) async throws -> R) async rethrows
        -> R?
    {
        try await cache.read { cache in
            switch cache {
            case .kvcache(let stored):
                return try await body(stored.main.cache)
            default:
                return try await body(nil)
            }
        }
    }

    /// Return model-wide cache progress for test support.
    func cacheProgress() async -> (main: Int, draft: Int?)? {
        await cache.read { cache in
            guard case .kvcache(let stored) = cache else { return nil }
            return (
                main: stored.main.processedTokenCount,
                draft: stored.draft?.processedTokenCount
            )
        }
    }

    /// One checkpoint the session keeps, as test support reads it.
    struct CheckpointSummary: Sendable {
        /// The tokens the caches represented at the checkpoint.
        let tokenCount: Int

        /// The bytes the checkpoint holds in memory.
        let byteCount: Int

        /// The MTP drafter continuation the checkpoint keeps, or nil.
        let drafterContinuation: MTPDrafterContinuation?
    }

    /// Return the checkpoints of the retained transcript for test support.
    func checkpointSummaries() async -> [CheckpointSummary] {
        await cache.read { cache in
            guard case .kvcache(let stored) = cache, let conversation = stored.conversation
            else { return [] }
            return conversation.checkpoints.all.map {
                CheckpointSummary(
                    tokenCount: $0.tokens.count, byteCount: $0.byteCount,
                    drafterContinuation: $0.drafterContinuation)
            }
        }
    }

    /// Return the MTP drafter continuation the session carries for test support.
    func drafterContinuation() async -> MTPDrafterContinuation? {
        await cache.read { cache in
            guard case .kvcache(let stored) = cache else { return nil }
            return stored.mtpDrafterContinuation
        }
    }

    /// Saves the current KV cache to disk.
    ///
    /// Use ``loadPromptCacheSnapshot(url:)`` and an initializer that accepts a
    /// `promptCache` to restore the saved cache and model state in a future session.
    ///
    /// The file also keeps the MTP drafter continuation the session carries, so a session
    /// restored from it with the same drafter resumes the drafter rather than cold-starting it.
    ///
    /// > Important: This saves raw KV state only. It does not save the structured
    /// > transcript retained by `ChatSession`. A restored raw cache therefore uses
    /// > fragment-based continuation and is not suitable for conversation-aware
    /// > structured tool continuations. Persist the messages separately and restore
    /// > them with a history initializer when the transcript is required.
    ///
    /// - Parameter url: the file URL to write the cache to
    /// - Throws: ``ChatSessionError/noCacheAvailable`` if no generation has occurred yet,
    ///   or any error thrown by the underlying file write
    public func saveCache(to url: URL) async throws {
        try await cache.read { cache in
            switch cache {
            case .kvcache(let stored):
                // A continuation a prompt cache file gave that no turn restored yet still
                // stands where the main caches end.
                let drafterContinuation =
                    try stored.mtpDrafterContinuation.map(SerializedMTPDrafterContinuation.init)
                    ?? stored.savedDrafterContinuation
                try savePromptCache(
                    url: url, cache: stored.main.cache, state: stored.state,
                    drafterContinuation: drafterContinuation)
            default:
                throw ChatSessionError.noCacheAvailable
            }
        }
    }
}

// MARK: - Checkpoints of a hybrid model

extension ChatSession {

    /// The part of a prompt that a pass feeds before generation, to take a
    /// checkpoint at the end of the last message.
    private struct CheckpointPrefill {
        /// The rest of the prompt, which the generation feeds.
        let remainingInput: LMInput

        /// The model state the fed tokens left.
        let state: LMOutput.State?

        /// The checkpoint at the end of the fed tokens, or nil when the caches
        /// did not stand there.
        let checkpoint: PromptCacheCheckpoint?

        /// The live MTP drafter continuation at the end of the fed tokens, or
        /// nil when no drafter took them.
        let drafterContinuation: MTPDrafterContinuation?

        /// The number of tokens fed: the prompt tokens, and the unfed generated
        /// tokens that went ahead of them.
        let tokenCount: Int

        /// The time the feed took, in seconds.
        let time: TimeInterval
    }

    /// The caches at the longest checkpoint of `conversation` that
    /// `promptTokens` starts with.
    ///
    /// - Parameters:
    ///   - conversation: the conversation that holds the checkpoints.
    ///   - promptTokens: the whole rendered prompt of this pass.
    ///   - storage: the live caches. A restore trims their attention caches.
    ///   - plan: the cache plan of the session.
    /// - Returns: the caches at the checkpoint and the checkpoint, or nil when
    ///   no checkpoint serves the prompt or a cache did not land on it. After a
    ///   nil answer the caller must build new caches.
    private static func restoringCheckpoint(
        of conversation: Conversation, serving promptTokens: [Int],
        onto storage: KVCacheStorage, plan: KVCachePlan
    ) -> (storage: KVCacheStorage, checkpoint: PromptCacheCheckpoint)? {
        guard let checkpoint = conversation.checkpoints.longest(serving: promptTokens),
            let restored = restoringCheckpoint(checkpoint, onto: storage, plan: plan)
        else {
            return nil
        }
        return (restored, checkpoint)
    }

    /// The caches at `checkpoint`.
    ///
    /// - Parameters:
    ///   - checkpoint: the checkpoint to go back to.
    ///   - storage: the live caches. A restore trims their attention caches.
    ///   - plan: the cache plan of the session.
    /// - Returns: the caches at the checkpoint, or nil when a cache did not land
    ///   on it. After a nil answer the caller must build new caches.
    private static func restoringCheckpoint(
        _ checkpoint: PromptCacheCheckpoint, onto storage: KVCacheStorage, plan: KVCachePlan
    ) -> KVCacheStorage? {
        guard let caches = checkpoint.restored(onto: storage.cache) else { return nil }
        return KVCacheStorage(caches, plan: plan, processedTokenCount: checkpoint.tokens.count)
    }

    /// Feeds the prompt up to `boundary` into the caches, and takes a
    /// checkpoint there.
    ///
    /// - Parameters:
    ///   - boundary: the index of the prompt where its last message ends.
    ///   - promptTokens: the whole rendered prompt of this pass.
    ///   - representedTokens: the tokens the caches represent once the pass has
    ///     fed the whole prompt. A protocol rule can keep generated tokens here
    ///     that the render does not hold.
    ///   - start: the leading prompt tokens the caches already hold.
    ///   - uncommittedTokens: the tokens the previous generation returned and
    ///     the caches miss, which go ahead of the prompt.
    ///   - storage: the live caches.
    ///   - state: the model state to seed the first forward pass with.
    ///   - model: the model that feeds the caches.
    ///   - parameters: the generation parameters, whose prefill parameters cut
    ///     the tokens into forward passes.
    ///   - drafterFeed: the feed of the MTP drafter of this pass, which stands
    ///     at `start`, or nil when the pass does not speculate.
    /// - Returns: the feed, or nil when `boundary` is not after `start` or not
    ///   before the end of the prompt: the caches hold that position already,
    ///   or only the prefill of the generation reaches it.
    /// - Throws: `CancellationError` when the task is cancelled between two
    ///   forward passes.
    private static func prefillToCheckpoint(
        at boundary: Int, of promptTokens: [Int], representing representedTokens: [Int],
        from start: Int, after uncommittedTokens: [Int], into storage: KVCacheStorage,
        state: LMOutput.State?, model: any LanguageModel, parameters: GenerateParameters,
        drafterFeed: MTPDrafterPrefillFeed?
    ) throws -> CheckpointPrefill? {
        let begin = Date.timeIntervalSinceReferenceDate
        let fedTokenCount = uncommittedTokens.count + boundary - start
        var committed = false
        // A tile-compressed cache plan converts the caches before the checkpoint, so the
        // checkpoint keeps the converted layers that a later restore finds.
        let realize: (() throws -> [KVCache])? =
            storage.plan.requiresRealizedCheckpoint
            ? {
                storage.commitProcessedTokens(fedTokenCount)
                committed = true
                try storage.plan.applyAndValidate(to: storage)
                return storage.cache
            } : nil
        guard
            let feed = try PromptCacheCheckpoint.prefillToCheckpoint(
                at: boundary, of: promptTokens, representing: representedTokens, from: start,
                after: uncommittedTokens, into: storage.cache, state: state, model: model,
                prefill: parameters.prefill, drafterFeed: drafterFeed, realize: realize)
        else {
            return nil
        }
        if !committed {
            storage.commitProcessedTokens(fedTokenCount)
        }
        return CheckpointPrefill(
            remainingInput: LMInput(tokens: MLXArray(Array(promptTokens[boundary...]))),
            state: feed.state,
            checkpoint: feed.checkpoint,
            drafterContinuation: feed.drafterContinuation,
            tokenCount: fedTokenCount,
            time: Date.timeIntervalSinceReferenceDate - begin)
    }

    /// The MTP drafter model that `load` loads, from the drafter that `slot` holds.
    ///
    /// The first call with an empty `slot` calls `load` and stores its drafter in `slot`,
    /// which the session shares with its forks; `slot` stays locked during the load, so the
    /// session and its forks load a deferred drafter once.
    ///
    /// - Parameters:
    ///   - load: the loader of the MTP drafter of the configuration for the session's model.
    ///   - slot: the drafter the session and its forks share.
    /// - Returns: the drafter model.
    /// - Throws: the error of the loader of a deferred drafter.
    private static func mtpDrafterModel(
        loading load: @escaping SpeculativeDecodingConfig.DrafterLoader<MTPDrafterContainer>,
        sharedThrough slot: SerialAccessContainer<MTPDrafterContainer?>
    ) async throws -> any MTPDrafterModel {
        let container = try await slot.update { stored in
            if let stored { return stored }
            let loaded = try await load()
            stored = loaded
            return loaded
        }
        return try await container.perform { context in
            SendableBox(context.model)
        }.consume()
    }

    /// Why a turn with the MTP drafter `drafter` decodes without speculation,
    /// as the session knows before it touches the caches, or nil when nothing
    /// stops it yet.
    ///
    /// A drafter the memory policy did not admit to load comes first, then an
    /// incompatible drafter, then a sampling the drafter cannot draft for, then
    /// the memory policy. The policy weighs the parameters of `model` against the
    /// parameters of `drafter` plus the drafter state the session carries.
    ///
    /// - Parameters:
    ///   - drafter: the MTP drafter of the session, or nil when the memory policy
    ///     did not admit the byte estimate of a deferred drafter, which thus never
    ///     loaded, or when rank 0 of a cluster model holds no drafter.
    ///   - drafterIsCompatible: whether `drafter` can draft for `model`.
    ///   - model: the model the drafter speculates for.
    ///   - parameters: the generation parameters of the turn.
    ///   - memoryPolicy: the memory policy of the session, or nil.
    ///   - continuation: the drafter continuation the session carries, or nil.
    /// - Returns: the fallback reason, or nil.
    /// - Throws: ``SpeculativeDecodingMemoryError`` when the policy does not
    ///   admit the drafter and its action is
    ///   ``SpeculativeDecodingMemoryAction/fail``.
    private static func mtpFallbackReason(
        drafter: (any MTPDrafterModel)?, drafterIsCompatible: Bool, model: any LanguageModel,
        parameters: GenerateParameters, memoryPolicy: SpeculativeDecodingMemoryPolicy?,
        continuation: MTPDrafterContinuation?
    ) throws -> SpeculativeDecodingFallbackReason? {
        guard let drafter else {
            // A cluster model without a drafter on its rank 0 loads none to weigh.
            return model is ClusterLanguageModel ? .incompatibleDrafter : .memoryBudgetExceeded
        }
        guard drafterIsCompatible else { return .incompatibleDrafter }
        guard !drafter.requiresGreedySampling || parameters.temperature == 0 else {
            return .unsupportedSampling
        }
        guard let memoryPolicy else { return nil }
        let drafterIsAdmitted = try memoryPolicy.admitsSpeculation(
            mainModelBytes: SpeculativeDecodingMemoryPolicy.modelWeightBytes(model),
            draftModelBytes: SpeculativeDecodingMemoryPolicy.modelWeightBytes(drafter)
                + (continuation?.byteCount ?? 0))
        return drafterIsAdmitted ? nil : .memoryBudgetExceeded
    }

    /// The drafter continuation a session restored from a prompt cache file gives its first
    /// pass, or nil when the drafter cold-starts at the cached position instead.
    ///
    /// The drafter cold-starts when the pass has no drafter that resumes continuations, when the
    /// drafter cannot draft for the model, and when it refuses the saved values: a continuation
    /// of another drafter, drafter caches of another class or window than `parameters` give, or
    /// values a damaged file holds.
    ///
    /// - Parameters:
    ///   - saved: the continuation the file saved.
    ///   - drafter: the MTP drafter of the pass, or nil.
    ///   - drafterIsCompatible: whether `drafter` can draft for the model of the pass.
    ///   - parameters: the generation parameters of the pass, which decide the drafter caches
    ///     the continuation restores into: a ring of the main window when the main caches rotate.
    /// - Returns: the restored continuation, or nil.
    private static func restoredDrafterContinuation(
        _ saved: SerializedMTPDrafterContinuation, drafter: (any MTPDrafterModel)?,
        drafterIsCompatible: Bool, parameters: GenerateParameters
    ) -> MTPDrafterContinuation? {
        guard drafterIsCompatible, let drafter = drafter as? any ResumableMTPDrafterModel
        else { return nil }
        return try? saved.restored(by: drafter, parameters: parameters)
    }
}

/// A token iterator whose prompt prefill time ``ChatSession`` extends with the checkpoint
/// prefill it ran before the iterator was made.
private protocol PromptPrefillTimedIterator: TokenIteratorProtocol {
    /// Wall-clock time spent priming the cache with the prompt before the first generated token.
    var promptPrefillTime: TimeInterval { get set }
}

extension TokenIterator: PromptPrefillTimedIterator {}
extension MTPSpeculativeTokenIterator: PromptPrefillTimedIterator {}
extension ClusterMTPTokenIterator: PromptPrefillTimedIterator {}
extension ClusterDecodeTokenIterator: PromptPrefillTimedIterator {}

/// Errors thrown by ``ChatSession``.
public enum ChatSessionError: LocalizedError {
    /// ``ChatSession/saveCache(to:)`` was called before any generation occurred.
    case noCacheAvailable
    /// A raw cache has no transcript from which to rebuild after eviction.
    case noHistoryAvailable
    /// The processor produced no tokens for generation.
    case emptyPreparedInput
    /// The cache was realized under a different KV-cache configuration.
    case kvCacheConfigurationChanged(
        previous: KVCacheConfiguration?,
        requested: KVCacheConfiguration?
    )

    public var errorDescription: String? {
        switch self {
        case .noCacheAvailable:
            "No KV cache is available. Call respond() or streamResponse() before saveCache(to:)."
        case .noHistoryAvailable:
            "Cannot evict a cache without its conversation history. Clear the session to start a new conversation."
        case .emptyPreparedInput:
            "The chat template produced no uncached tokens for generation."
        case .kvCacheConfigurationChanged:
            "KV-cache configuration changed after the session cache was realized. Clear the session or respond() to rebuild the cache from its retained transcript."
        }
    }
}
