// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

/// Abstract form of a model that processes language.
public protocol BaseLanguageModel: Module {
    /// Check whether the loaded tokenizer meets this model's requirements.
    /// The default implementation accepts any tokenizer.
    func validate(tokenizer: any Tokenizer) throws

    /// Serialized namespaces whose tensors this model never loads, such as the target model in
    /// a checkpoint that a drafter shares with it. The loader does not read them.
    ///
    /// Namespaces match whole dot-separated prefixes of the names before
    /// ``prepareCheckpoint(_:)``. The default is empty.
    var excludedCheckpointNamespaces: [String] { get }

    /// Normalize tensor names, values, and layer settings before loading the checkpoint.
    /// The default implementation calls ``sanitize(weights:metadata:)``.
    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint

    /// Optionally preprocess the weights and modify / remove values as needed.
    /// Errors propagate to the checkpoint loader.
    func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray]

    /// Optionally preprocess the weights with access to safetensor metadata.
    ///
    /// The default implementation forwards to ``sanitize(weights:)``.
    /// Models can override this to inspect metadata (e.g. check `metadata["format"] == "mlx"`)
    /// and skip or customize sanitization accordingly.
    func sanitize(weights: [String: MLXArray], metadata: [String: String]) throws -> [String:
        MLXArray]
}

/// Weight files a model needs that no naming convention or `model.safetensors.index.json`
/// selects.
///
/// A checkpoint can ship weights in a file that neither the conventional `model*.safetensors`
/// names nor its own index cover: `jinaai/jina-reranker-v3-mlx` keeps its reranking head in
/// `projector.safetensors` and maps only the transformer shards in its index, so the head is
/// never read and the model fails to load. The reference implementation has the same gap and
/// closes it the same way -- the checkpoint's `rerank.py` loads that file by name.
///
/// Conform a model to this protocol to name those files. Being explicit rather than widening
/// the selection is what keeps unrelated weights out: a stray tensor whose name a model's
/// `sanitize(weights:)` rewrites is loaded silently rather than reported.
public protocol AdditionalWeightFilesProviding {
    /// File names, relative to the model directory.
    ///
    /// They are loaded after the selected weight files, so a file that is already selected is
    /// not loaded twice, and names that are not present are ignored.
    var additionalWeightFiles: [String] { get }
}

/// The only weight files a model loads, named by the model, in place of the files that
/// `model.safetensors.index.json` or the naming conventions select.
///
/// A target checkpoint can ship an MTP head in its own file beside the target weights, and list
/// that file in its index: `mlx-community/Qwen3.8-Flash-Next-4bit-mtp` maps the 54 `mtp.*`
/// tensors of `model-mtp-00001-of-00001.safetensors` in the same index as its 22 target shards.
/// A drafter that loads from such a directory must read its own file alone. Reading through the
/// index opens every shard and raises the wired-memory limit for the whole checkpoint, and
/// ``AdditionalWeightFilesProviding`` cannot help, because it adds to that selection.
///
/// A model that conforms loads with ``WeightFileSelection/named(_:)`` of these files, for every
/// caller selection but ``WeightFileSelection/skipped``.
public protocol ExclusiveWeightFilesProviding {
    /// File names, relative to the model directory. Each must exist.
    var exclusiveWeightFiles: [String] { get }
}

/// The only checkpoint keys a model reads, named by prefix, so that a load opens only the
/// weight files that `model.safetensors.index.json` maps those keys to.
///
/// An MTP head can ship in the target's own shards instead of a file of its own:
/// `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` maps its 76 `mtp.*` tensors into 3 of its 7 target
/// shards, and `mlx-community/Qwen3.8-Flash-Next-4bit-mtp` maps its 54 into
/// `model-mtp-00001-of-00001.safetensors` alone. A drafter that conforms opens the files that
/// hold its keys in either layout, never every shard of the target, and reads no other key of them.
///
/// A model that conforms loads with ``WeightFileSelection/indexedKeyPrefixes(_:)`` of these
/// prefixes, for every caller selection but ``WeightFileSelection/skipped``. It takes precedence
/// over ``ExclusiveWeightFilesProviding``.
public protocol IndexedWeightKeyPrefixesProviding {
    /// The prefixes of the checkpoint keys the model reads, such as `mtp.`.
    var indexedWeightKeyPrefixes: [String] { get }
}

/// Optional metadata a model wants written into converted safetensors.
///
/// Model-specific metadata lets future loaders distinguish transformed MLX-native
/// checkpoints from original upstream checkpoints without relying only on tensor shapes.
public protocol ModelConversionMetadataProvider {
    var modelConversionMetadata: [String: String] { get }
}

extension BaseLanguageModel {
    public func validate(tokenizer: any Tokenizer) throws {}

    public var excludedCheckpointNamespaces: [String] { [] }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint
        checkpoint.weights = try sanitize(
            weights: checkpoint.weights, metadata: checkpoint.metadata)
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights
    }

    public func sanitize(weights: [String: MLXArray], metadata: [String: String]) throws -> [String:
        MLXArray]
    {
        try sanitize(weights: weights)
    }
}

/// Removes checkpoint tensors owned by an `lm_head` module when the model uses its token
/// embedding as the output projection instead.
///
/// Quantized linear layers carry parameters in addition to `weight` (for example `scales`
/// and `biases`). Filtering by the module path keeps those parameters from being loaded into
/// the absent head. Matching a complete path component also supports weights that have already
/// been namespaced by a wrapper model without affecting similarly named modules.
package func filterLMHeadWeights(
    from weights: [String: MLXArray], tiedWordEmbeddings: Bool
) -> [String: MLXArray] {
    guard tiedWordEmbeddings else { return weights }

    return weights.filter { !isLanguageModelHead($0.key) }
}

/// Whether a tensor is a part of the output projection.
func isLanguageModelHead(_ name: String) -> Bool {
    name.split(separator: ".").contains("lm_head")
}

/// Time/Height/Width struct to represent information about input images.
public struct THW: Sendable {

    public let t: Int
    public let h: Int
    public let w: Int

    public init(_ t: Int, _ h: Int, _ w: Int) {
        self.t = t
        self.h = h
        self.w = w
    }

    public var values: (Int, Int, Int) {
        (t, h, w)
    }

    public var product: Int { t * h * w }
}

/// Representation of ``LanguageModel`` input.
///
/// This can contain text (tokens), prepared images (`MLXArray`), or other media as
/// needed. ``LMInput`` is produced by ``UserInputProcessor`` in response
/// to ``UserInput``.
///
/// The ``ModelContext`` holds the ``UserInputProcessor`` associated with a
/// ``LanguageModel``.
public struct LMInput {
    public let text: Text
    public let image: ProcessedImage?
    public let video: ProcessedVideo?
    public let audio: ProcessedAudio?
    public let multimodalTokenTypes: MLXArray?

    /// Representation of tokenized input text.
    public struct Text {

        /// input token array
        public let tokens: MLXArray

        /// optional mask array
        public let mask: MLXArray?

        public init(tokens: MLXArray, mask: MLXArray? = nil) {
            self.tokens = tokens
            self.mask = mask
        }

        public subscript(
            indices: MLXArrayIndex..., stream stream: StreamOrDevice = .default
        ) -> Text {
            Text(tokens: tokens[indices, stream: stream], mask: mask?[indices, stream: stream])
        }

        public subscript(
            text indices: MLXArrayIndex..., stream stream: StreamOrDevice = .default
        ) -> Text {
            Text(tokens: tokens[indices, stream: stream], mask: mask)
        }

        /// Per-batch sequence lengths derived from the optional attention mask.
        public var sequenceLengths: [Int]? {
            if let mask {
                return mask.asType(.int32).sum(axis: -1).asArray(Int.self)
            }
            guard tokens.ndim == 2 else { return nil }
            return Array(repeating: tokens.dim(1), count: tokens.dim(0))
        }

        /// The prompt without a batch axis, which each chunk of a prefill and each forward of
        /// an iterator adds for itself.
        ///
        /// - Returns: The one row of the prompt, of shape `[N]`.
        /// - Throws: ``GenerateError/unsupportedPromptShape(_:)`` for more than one row.
        package func promptRow() throws -> Text {
            guard tokens.ndim != 1 else { return self }
            guard tokens.ndim == 2, tokens.dim(0) == 1 else {
                throw GenerateError.unsupportedPromptShape(tokens.shape)
            }
            return self[0]
        }

        /// Number of logical sequence positions consumed by one model call.
        /// Batch dimensions do not duplicate the shared cache timeline.
        @inline(__always)
        package var cacheSequenceLength: Int {
            tokens.ndim == 0 ? 0 : tokens.dim(-1)
        }
    }

    /// Representation of prepared input image(s).
    public struct ProcessedImage {

        /// Concatenated pixels from one or more images
        public let pixels: MLXArray
        /// Optional per-patch position ids for encoder-free vision embedders.
        public let positionIds: MLXArray?
        /// Time, height, and width of the images
        public let frames: [THW]?

        public init(
            pixels: MLXArray, positionIds: MLXArray? = nil, frames: [THW]? = nil
        ) {
            self.pixels = pixels
            self.positionIds = positionIds
            self.frames = frames
        }
    }

    /// Representation of prepared input video(s).
    /// For now, this is virtually identical to ProcessedImage.
    public struct ProcessedVideo {

        public let pixels: MLXArray
        public let positionIds: MLXArray?
        public let frames: [THW]?

        public init(
            pixels: MLXArray, positionIds: MLXArray? = nil, frames: [THW]? = nil
        ) {
            self.pixels = pixels
            self.positionIds = positionIds
            self.frames = frames
        }
    }

    /// Representation of prepared audio features.
    public struct ProcessedAudio {
        public let features: MLXArray
        public let mask: MLXArray?

        public init(features: MLXArray, mask: MLXArray? = nil) {
            self.features = features
            self.mask = mask
        }

        public init(samples: MLXArray) {
            self.init(features: samples)
        }
    }

    public init(tokens: MLXArray, mask: MLXArray? = nil) {
        self.init(text: .init(tokens: tokens, mask: mask))
    }

    public init(
        text: LMInput.Text,
        image: LMInput.ProcessedImage? = nil,
        video: LMInput.ProcessedVideo? = nil,
        audio: LMInput.ProcessedAudio? = nil
    ) {
        self.init(
            text: text,
            image: image,
            video: video,
            audio: audio,
            multimodalTokenTypes: nil)
    }

    public init(
        text: LMInput.Text,
        image: LMInput.ProcessedImage? = nil,
        video: LMInput.ProcessedVideo? = nil,
        audio: LMInput.ProcessedAudio? = nil,
        multimodalTokenTypes: MLXArray?
    ) {
        self.text = text
        self.image = image
        self.video = video
        self.audio = audio
        self.multimodalTokenTypes = multimodalTokenTypes
    }
}

/// Validate the shape shared by block-diffusion streaming and return the logical
/// prompt positions selected by an optional attention mask. A `nil` result means
/// every prompt position is valid and no gather is needed.
package func blockDiffusionPromptIndices(
    mask: MLXArray?, sequenceLength: Int, batchSize: Int, modelName: String
) throws -> MLXArray? {
    guard batchSize == 1 else {
        throw GenerateError.unsupportedBatchSize(modelName: modelName, batchSize: batchSize)
    }
    guard let mask else { return nil }

    let values = mask.asType(.bool).flattened().asArray(Bool.self)
    guard values.count == sequenceLength else {
        throw GenerateError.invalidAttentionMask(
            "expected \(sequenceLength) values for a batch-one prompt, got \(values.count).")
    }
    guard values.contains(true) else {
        throw GenerateError.invalidAttentionMask("the prompt cannot be entirely masked.")
    }
    guard values.contains(false) else { return nil }

    return MLXArray(
        values.enumerated().compactMap { index, isValid in
            isValid ? Int32(index) : nil
        })
}

/// ``LanguageModel`` step output. This is consumed internally
/// by the ``TokenIterator``.
public struct LMOutput {

    /// logits (one hot vector of probabilities for tokens)
    public let logits: MLXArray

    /// optional ``State`` to carry forward into the next step
    public let state: State?

    /// typed key for use in ``State``
    public struct Key<T>: Identifiable, Sendable {
        public let id: String

        public init(_ id: String) {
            self.id = id
        }
    }

    /// Dictionary of typed ``Key`` to carry state between steps.
    /// Values must remain unchanged after a step returns. Later steps must produce new values
    /// so sessions and checkpoints can safely retain earlier state.
    public struct State {
        private var contents: [String: Any]

        public init() {
            self.contents = [:]
        }

        init(serializedArrays: [String: MLXArray]) {
            self.contents = serializedArrays.mapValues { $0 as Any }
        }

        func serializedArrays() throws -> [String: MLXArray] {
            var arrays: [String: MLXArray] = [:]
            for (key, value) in contents {
                guard let array = value as? MLXArray else {
                    throw SerializationError.unsupportedValue(
                        key: key, type: String(describing: type(of: value)))
                }
                arrays[key] = array
            }
            return arrays
        }

        public subscript<T>(_ key: Key<T>) -> T? {
            get {
                contents[key.id] as? T
            }
            set {
                contents[key.id] = newValue
            }
        }

        /// Whether this state currently carries any model-owned values.
        /// Package code uses this to avoid persisting a non-nil shell after
        /// transient iterator exchange keys have been removed.
        package var isEmpty: Bool { contents.isEmpty }

        enum SerializationError: LocalizedError {
            case unsupportedValue(key: String, type: String)

            var errorDescription: String? {
                switch self {
                case .unsupportedValue(let key, let type):
                    "LMOutput.State key '\(key)' contains unsupported value type '\(type)'"
                }
            }
        }
    }

    public init(logits: MLXArray, state: LMOutput.State? = nil) {
        self.logits = logits
        self.state = state
    }
}

extension LMOutput.State {
    /// The sum of `nbytes` over the array values of this state.
    ///
    /// A value that is not an `MLXArray` does not count. The count reads only
    /// shapes and element types, thus it evaluates nothing and it does not
    /// throw.
    public var residentByteCount: Int {
        arrays.totalByteCount
    }

    /// The array values of this state. A value that is not an `MLXArray` is left out.
    package var arrays: [MLXArray] {
        contents.values.compactMap { $0 as? MLXArray }
    }
}

/// The result of the call to ``LanguageModel/prepare(_:cache:state:prefill:)``
public enum PrepareResult {
    /// tokens to process by the ``TokenIterator``
    case tokens(LMInput.Text)

    /// logits representing the next token
    case logits(LMOutput)
}

/// Feature flags that describe generation behavior supported by a language model.
public struct LMModelCapabilities: OptionSet, Sendable {
    public let rawValue: Int

    public init(rawValue: Int) {
        self.rawValue = rawValue
    }

    public static let blockDiffusion = Self(rawValue: 1 << 0)

    /// The forward pass and the caches run in a worker process, as ``ClusterLanguageModel``
    /// runs them.
    public static let remoteForward = Self(rawValue: 1 << 1)
}

/// Interface for all Language Models (e.g. LLM, VLM).
///
/// The language model is typically called by the ``TokenIterator`` and it:
///
/// - consumes the ``LMInput``
/// - calls ``prepare(_:cache:state:prefill:)`` to initialize the KVCache and consume the prompt
/// - calls ``callAsFunction(_:cache:state:)-9kuvf`` for each token, producing an ``LMOutput``
/// - the ``TokenIterator`` accumulates this information into a ``GenerateResult``
public protocol LanguageModel: BaseLanguageModel, ChatConventionsProviding {

    /// Build derived state after checkpoint or adapter topology updates and
    /// before the model is used for inference.
    ///
    /// Implementations may materialize arrays or replace storage-sharing
    /// module views. The library invokes this lifecycle hook while it has
    /// exclusive access to the model; inference calls must remain read-only.
    func prepare() throws

    /// Feature flags that describe generation behavior supported by the model.
    var capabilities: LMModelCapabilities { get }

    /// Prepare the cache state and consume the ``LMInput``.
    ///
    /// `state` is the ``LMOutput/state`` a caller carried over from earlier
    /// evaluation against the same `cache` — present when `cache` is already
    /// warm (a multi-turn chat, a tool-call restart, a restored prompt
    /// cache). Models that keep per-call positional state (e.g. the M-RoPE
    /// `ropeDeltas` of the Qwen VLM families) use it to anchor the new
    /// tokens' positions at the cache offset; models without such state can
    /// ignore it. In the typical cold call it is `nil`.
    ///
    /// This can return:
    /// - ``PrepareResult/tokens(_:)`` if the caller should evaluate the (remaining) tokens normally
    /// - ``PrepareResult/logits(_:)`` to produce the next token from the prompt
    ///
    /// Implementations that chunk the prompt should drive the loop with
    /// ``PrefillParameters/forEachChunk(total:reserving:defaultStepSize:maximumStepSize:_:)``,
    /// which owns cancellation, pooling, buffer cache clearing, and per-chunk
    /// progress. An implementation returning `.logits` owns its whole
    /// ``PrefillParameters/progress`` sequence, including the terminal
    /// `(total, total)`; one returning `.tokens` reports only its own chunks —
    /// the iterator that evaluates the remainder completes the sequence.
    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    )
        throws -> PrepareResult

    /// The prefill step of this model when the caller sets no
    /// ``PrefillParameters/stepSize``.
    ///
    /// ``prepare(_:cache:state:prefill:)`` prefills in steps of this size, and
    /// so does every other feed of prompt tokens that does not go through
    /// `prepare`, such as the feed of a prompt cache up to a checkpoint at a
    /// message boundary. A step the caller sets wins over it.
    ///
    /// The default is ``PrefillParameters/defaultStepSize``.
    var defaultPrefillStepSize: Int { get }

    /// The largest prefill step of this model, or nil when it has none.
    ///
    /// Every feed of prompt tokens caps its step at this size, both
    /// ``defaultPrefillStepSize`` and a ``PrefillParameters/stepSize`` the
    /// caller sets: ``prepare(_:cache:state:prefill:)`` and the feed of a
    /// prompt cache up to a checkpoint at a message boundary alike. A model
    /// with a sliding window caps the step at the window, so no forward reads
    /// more tokens than the window holds.
    ///
    /// The default is nil.
    var maximumPrefillStepSize: Int? { get }

    /// Whether ``prepare(_:cache:state:prefill:)`` prefills every prompt itself, all but
    /// its last token, even a prompt that fits in one step.
    ///
    /// When false, `prepare` hands a prompt no longer than one step whole to the iterator, as
    /// the generic chunked prefill does. A model whose forward passes run elsewhere, such as
    /// a ``ClusterLanguageModel``, splits the prompt the same way, so its logits match a local
    /// run bit for bit.
    ///
    /// The default is false.
    var preparesEveryPrompt: Bool { get }

    /// Primary entry point to produce a step (single token) from the model
    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput

    /// Evaluate all input positions when only the final position's logits are needed.
    ///
    /// Implementations may omit earlier logit rows, but must preserve cache updates and
    /// output state. The default uses the regular forward. Scoring and speculative
    /// verification must use the regular forward when they need multiple positions.
    func nextTokenLogits(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput

    /// Models may implement this simplified interface if they do not produce any ``LMOutput/State``
    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray

    /// Create a new array of ``KVCache`` appropriate for this model.
    ///
    /// Implementations must honor ``GenerateParameters/maxKVSize`` for any
    /// attention layer that can be token-windowed. Hybrid attention / state-space
    /// models apply the limit to attention caches only (see
    /// ``makeAttentionKVCache(parameters:start:)``).
    ///
    /// - Throws: ``KVCacheConfigurationError`` when the request or a model-defined
    ///   cache size is invalid.
    ///
    /// Automatic implementation if self implements ``KVCacheDimensionProvider``.
    func newCache(parameters: GenerateParameters?) throws -> [KVCache]

    /// Authoritative planned status of the cache ``newCache(parameters:)`` produces.
    ///
    /// Use this from ``ModelContainer`` / ``ChatSession`` (or directly on the model)
    /// to inspect topology, requested capacity, and strategy compatibility without
    /// allocating or casting probe caches in application code.
    ///
    /// The default implementation derives the description from ``newCache(parameters:)``.
    /// Models may override with a zero-allocation declarative path, but must stay
    /// consistent with ``newCache(parameters:)``.
    func cacheStatus(parameters: GenerateParameters?) throws -> KVCacheStatus

    /// Estimate what generation with these parameters will need, before it runs.
    ///
    /// The default implementation traces one forward pass without evaluating it and
    /// reads the shapes of the caches from ``newCache(parameters:)``. Compressed
    /// layers are measured on small synthetic keys and values. Models with custom
    /// caches may override it.
    func estimator(parameters: GenerateParameters?) throws -> GenerationEstimator
}

/// Optional interface for text diffusion models that generate a block of tokens
/// at a time instead of predicting one next-token logit.
public protocol BlockDiffusionLanguageModel: LanguageModel {
    var diffusionCanvasLength: Int { get }
    var diffusionMinimumCanvasLength: Int { get }
    var diffusionMaxDenoisingSteps: Int { get }
    var diffusionEntropyBound: Float { get }
    var diffusionTemperatureMin: Float { get }
    var diffusionTemperatureMax: Float { get }
    var diffusionStabilityThreshold: Int { get }
    var diffusionConfidenceThreshold: Float { get }
    var diffusionVocabularySize: Int { get }
    var diffusionDefaultMaxTokens: Int? { get }
    var diffusionPrefersLogitsSelfConditioning: Bool { get }

    func prepareDiffusion(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws
    func acceptDiffusionTokens(_ tokens: MLXArray, cache: [KVCache], windowSize: Int?)
    func diffusionLogits(
        canvasTokens: MLXArray,
        cache: [KVCache],
        selfConditioningLogits: MLXArray?
    ) -> MLXArray
    func diffusionLogits(
        canvasTokens: MLXArray,
        cache: [KVCache],
        selfConditioningEmbeddings: MLXArray?
    ) -> MLXArray
    func diffusionSelfConditioningWeight() -> MLXArray?
    func diffusionSelfConditioningEmbeddings(logits: MLXArray, weight: MLXArray?) -> MLXArray
}

extension BlockDiffusionLanguageModel {
    public var diffusionMinimumCanvasLength: Int { 64 }
    public var diffusionTemperatureMin: Float { 0.4 }
    public var diffusionTemperatureMax: Float { 0.8 }
    public var diffusionStabilityThreshold: Int { 1 }
    public var diffusionConfidenceThreshold: Float { 0.005 }
    public var diffusionDefaultMaxTokens: Int? { nil }
    public var diffusionPrefersLogitsSelfConditioning: Bool { false }

    public func diffusionLogits(
        canvasTokens: MLXArray,
        cache: [KVCache],
        selfConditioningEmbeddings: MLXArray?
    ) -> MLXArray {
        diffusionLogits(
            canvasTokens: canvasTokens,
            cache: cache,
            selfConditioningLogits: selfConditioningEmbeddings)
    }

    public func diffusionSelfConditioningWeight() -> MLXArray? {
        nil
    }

    public func diffusionSelfConditioningEmbeddings(logits: MLXArray, weight: MLXArray?) -> MLXArray
    {
        logits
    }
}

extension LanguageModel {
    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        callAsFunction(input, cache: cache, state: state)
    }

    /// The logits after a whole prompt, `[B, V]`, which runs through ``prepare(_:cache:state:prefill:)``
    /// as the prompt of a generation does. A long prompt thus never needs more memory than one
    /// prefill step and its cache.
    ///
    /// - Parameters:
    ///   - prompt: The prompt.
    ///   - cache: The caches of the layers, which end after the prompt.
    ///   - prefill: The step size and the chunking of the prompt.
    /// - Returns: The logits of the last position.
    public func nextTokenLogits(
        afterPrefilling prompt: LMInput, cache: [KVCache], prefill: PrefillParameters = .init()
    ) throws -> MLXArray {
        let output =
            switch try prepare(prompt, cache: cache, state: nil, prefill: prefill) {
            case .logits(let output): output
            case .tokens(let rest):
                withPreparedCache(cache, lengths: rest.sequenceLengths) {
                    nextTokenLogits(
                        rest[text: .newAxis], cache: cache.isEmpty ? nil : cache, state: nil)
                }
            }
        return output.logits[0..., -1, 0...]
    }

    /// Most language models have no derived inference state to prepare.
    public func prepare() throws {}

    /// Most language models prefill in the generic step,
    /// ``PrefillParameters/defaultStepSize``.
    public var defaultPrefillStepSize: Int { PrefillParameters.defaultStepSize }

    /// Most language models cap no prefill step.
    public var maximumPrefillStepSize: Int? { nil }

    /// Most language models hand a prompt that fits in one step whole to the iterator.
    public var preparesEveryPrompt: Bool { false }

    public var capabilities: LMModelCapabilities {
        var capabilities: LMModelCapabilities = []
        if self is any BlockDiffusionLanguageModel {
            capabilities.insert(.blockDiffusion)
        }
        return capabilities
    }

    @available(
        *, deprecated, renamed: "prepare(_:cache:state:prefill:)",
        message:
            "prefill now defaults to balanced chunking; use prefill.chunking = .remainder for the legacy chunk boundaries"
    )
    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?
    ) throws -> PrepareResult {
        try prepare(input, cache: cache, state: state, prefill: .init(stepSize: windowSize))
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        let logits = callAsFunction(input.tokens, cache: cache)
        return .init(logits: logits)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        fatalError("callAsFunction(inputs:cache:) not implemented for \(Self.self)")
    }

    /// Default: classify the caches that ``newCache(parameters:)`` constructs.
    ///
    /// Empty caches allocate negligible state (no tensors until the first update),
    /// so this is always consistent with the runtime path. Prefer a declarative
    /// override only when construction itself is expensive.
    public func cacheStatus(parameters: GenerateParameters?) throws -> KVCacheStatus {
        let plan = try parameters?.kvCachePlan() ?? .disabled
        return KVCacheStatus(
            cache: try newCache(parameters: parameters),
            plan: plan,
            phase: .planned)
    }

    public func estimator(parameters: GenerateParameters?) throws -> GenerationEstimator {
        let configuration = try parameters?.resolvedKVCacheConfiguration()
        // Probe full-precision caches: a cache that starts compressed hides the
        // key/value shapes the compression measurement needs.
        var probeParameters = parameters
        if let configuration {
            probeParameters?.kvCache = KVCacheConfiguration(
                capacity: configuration.capacity, compatibility: configuration.compatibility,
                rewind: configuration.rewind)
            probeParameters?.maxKVSize = nil
            probeParameters?.kvBits = nil
            probeParameters?.kvScheme = nil
            probeParameters?.kvGroupSize = 64
            probeParameters?.quantizedKVStart = 0
        }
        let cache = try newCache(parameters: probeParameters)
        // Two tokens take the prefill path, so compiled decode traces stay untouched.
        let probe = MLXArray([Int32](repeating: 0, count: 2)).reshaped(1, 2)
        _ = callAsFunction(LMInput.Text(tokens: probe), cache: cache, state: nil)
        if let configuration {
            try validateKVCacheCompatibility(cache, configuration: configuration)
        }
        let estimate = try GenerationEstimator.Cache(probed: cache, configuration: configuration) {
            try newCache(parameters: parameters)
        }
        return GenerationEstimator(cache: estimate)
    }
}

/// Optional protocol that can be implemented by ``LanguageModel`` and will
/// provide an automatic implementation of ``LanguageModel/newCache(parameters:)``
public protocol KVCacheDimensionProvider {
    var kvHeads: [Int] { get }

    /// How every attention cache ``LanguageModel/newCache(parameters:)`` builds starts.
    ///
    /// ``KVCacheStart/compressed(headDim:)`` is a promise about every layer these caches
    /// serve: each attends through a compressed-cache-aware route such as
    /// ``attentionWithCacheUpdate(queries:keys:values:cache:scale:mask:)``
    /// from its first forward call, including prefill. Compressed caches reject plain
    /// `KVCache.update` with a fatal error. Dynamic conversion already installs these
    /// caches after the first prefill, so a model that cannot consume them must return
    /// ``KVCacheStart/deferred`` and must not enable compression at all.
    var kvCacheStart: KVCacheStart { get }
}

extension KVCacheDimensionProvider {
    @available(*, deprecated, message: "Declare kvCacheStart explicitly")
    public var kvCacheStart: KVCacheStart { .deferred }
}

extension LanguageModel where Self: KVCacheDimensionProvider {
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        // Create one cache per layer (kvHeads.count = number of layers)
        // The number of heads per layer (kvHeads[i]) is not used for cache creation
        let numLayers = kvHeads.count
        return try (0 ..< numLayers).map { _ in
            try makeAttentionKVCache(parameters: parameters, start: kvCacheStart)
        }
    }

    // Note: do not specialize ``cacheStatus(parameters:)`` here. Hybrid models
    // commonly conform to ``KVCacheDimensionProvider`` while overriding ``newCache``;
    // a kvHeads-based default would mis-report those layouts. The base
    // ``LanguageModel`` implementation classifies the caches ``newCache`` builds.
}

/// Optional capability for language models whose forward pass is a final-hidden-state
/// stack followed by a vocabulary projection.
///
/// Callers can select positions before projecting, for example to score only the last
/// token of each row. The model keeps ownership of normalization, masking, and the cache;
/// pass ragged batches through ``withPreparedCache(_:lengths:_:)`` as for any forward pass.
package protocol HiddenStateLanguageModel: LanguageModel {
    /// Returns final, normalized hidden states `[batch, sequence, hidden]`.
    func hiddenStates(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray

    /// Projects hidden states `[..., hidden]` to vocabulary logits `[..., vocabulary]`.
    ///
    /// Include any logit scaling or soft-capping, so that projecting all positions gives the
    /// same logits as ``LanguageModel/callAsFunction(_:cache:)``.
    func projectLogits(_ hiddenStates: MLXArray) -> MLXArray
}
