// Copyright © 2026 Apple Inc.

import Foundation

/// The constants of the remote model protocol, which ``ClusterLanguageModel`` speaks to a worker.
///
/// A distributed model runs in worker processes, one for each Mac. The app process keeps
/// sampling, logit processors, grammar, stop strings, tool and reasoning parsing, and the
/// prompt-cache policy. Only the forward pass and the cache state live in the worker, and the
/// sampling of a stream that can sample on rank 0 (see "Decode steps sampled on rank 0"). The app
/// drives each step with one ``RemoteModelRequest``, and the worker answers with one
/// ``RemoteModelReply``.
///
/// ## The ops
///
/// | Op | Reply | What the worker does |
/// |---|---|---|
/// | ``RemoteModelOp/describe`` | ``RemoteModelReply/capabilities(_:)`` | Names its protocol version, model families, sharding, and the `model_type` and quantization of the loaded model. |
/// | ``RemoteModelOp/begin`` | ``RemoteModelReply/done`` | Starts the request that ``RemoteModelRequest/requestID`` names. |
/// | ``RemoteModelOp/end`` | ``RemoteModelReply/done`` | Ends that request. Its announce raises the stop flag. |
/// | ``RemoteModelOp/newCache(_:quantization:)`` | ``RemoteModelReply/cache(_:)`` | Makes an empty cache under the handle the app chose, quantized as the op names. |
/// | ``RemoteModelOp/forward(tokens:cache:logits:)`` | ``RemoteModelReply/forwarded(_:logits:)`` | Runs the tokens through the model into the cache. |
/// | ``RemoteModelOp/trim(_:count:)`` | ``RemoteModelReply/trimmed(_:status:)`` | Drops the newest positions of the cache. |
/// | ``RemoteModelOp/copy(_:into:)`` | ``RemoteModelReply/cache(_:)`` | Copies a cache under a second handle the app chose. |
/// | ``RemoteModelOp/reset(_:)`` | ``RemoteModelReply/cache(_:)`` | Empties a cache and keeps its handle. |
/// | ``RemoteModelOp/release(_:)`` | ``RemoteModelReply/done`` | Frees a cache and forgets its handle. |
/// | ``RemoteModelOp/speculate(_:)`` | ``RemoteModelReply/drafted(_:drafts:logits:)`` | Rewinds the drafts the last round rejected, drafts on rank 0, and verifies the round's token and drafts. |
/// | ``RemoteModelOp/quantize(_:)`` | ``RemoteModelReply/cache(_:)`` | Quantizes the layers of a cache that reached the compression start of its quantization. |
/// | ``RemoteModelOp/decode(_:)`` | ``RemoteModelReply/decoded(_:tokens:)`` | Runs decode steps whose tokens rank 0 samples, and answers with the token ids. |
///
/// Any op can get ``RemoteModelReply/failed(_:)`` instead.
///
/// ## The rules of the stream
///
/// - Every request carries ``RemoteModelRequest/sequence``, which starts at 1 and grows by one
///   for each request the app sends. A rank that sees a gap must fail, not skip.
/// - The app allocates every cache handle. A worker only maps a handle to its caches.
/// - A forward carries at most ``maximumChunkTokenCount`` tokens.
/// - No op carries a path, a command or any other text the worker would run. Every field is a
///   typed value.
/// - A cache handle names the caches of every layer of the model, so one op moves the whole
///   cache. The worker keeps the model state (``LMOutput/State``) of each cache beside it.
///
/// ## The cache status
///
/// Each op that changes a cache answers with a ``RemoteCacheStatus``. The app mirrors it, so a
/// read of ``KVCache/offset`` or ``KVCache/maxTrimCount`` costs no round trip. A worker builds
/// it with ``RemoteCacheStatus/init(describing:)``.
///
/// ## A quantized KV cache
///
/// A new cache can carry a ``RemoteKVCacheQuantization``, and every rank then makes its caches
/// under that affine configuration, for the heads it holds. The app keeps the policy of when a
/// cache converts: it sends ``RemoteModelOp/quantize(_:)`` where a local generation applies its
/// ``KVCachePlan``, after the forward of the last prompt token and after each decode step or
/// round, so each rank converts after the same forwards a local model does. The status names a
/// cache that still waits to convert (``RemoteCacheStatus/awaitsQuantization``), and the app
/// sends no quantize for any other, thus a cache costs one more op for each step until it
/// converts, and none after.
///
/// ## Speculative rounds
///
/// Rank 0 can hold the MTP drafter of the model (``RemoteModelCapabilities/drafter``). Each
/// rank keeps the drafter state beside each cache, fed by every forward, on rank 0 alone. One
/// ``RemoteModelOp/speculate(_:)`` is one round, in one round trip:
///
/// 1. Every rank rewinds the drafts the target rejected in the round before
///    (``RemoteDraftRound/rejectedCount``).
/// 2. Rank 0 drafts up to ``RemoteDraftRound/draftLimit`` tokens after
///    ``RemoteDraftRound/token``, and hands them to every rank with one more all-sum (see
///    ``RemoteDraftExchange``).
/// 3. Every rank verifies the token and the drafts with one forward, and keeps them in its
///    cache.
///
/// The app accepts drafts from the logits of every verified position, and names the rejects in
/// the next round, or trims them with ``RemoteModelOp/trim(_:count:)`` when the generation
/// ends. A round of no drafts is one decode step.
///
/// ## Decode steps sampled on rank 0
///
/// The app samples each token itself from the logits a forward returns, unless its stream can
/// sample on rank 0: a sampler that ``RemoteSampling`` describes, and no logit processor but the
/// suppressed tokens. Such a stream sends ``RemoteModelOp/decode(_:)`` to a worker of
/// ``RemoteModelProtocol/decodeVersion`` or later. One op runs up to
/// ``RemoteModelProtocol/maximumDecodeStepCount`` steps: every rank feeds the tokens of the op,
/// rank 0 samples the next token from the logits of the last position, hands it to every rank
/// through the ``RemoteDraftExchange`` of the executor, and every rank feeds it, until rank 0
/// has sampled one token for each step. The reply carries the token ids and no logits, and the
/// cache holds every sampled token but the last, which the next op feeds.
///
/// ## Between turns
///
/// ``ClusterLanguageModel`` sends ``RemoteModelOp/end`` only when the next
/// ``LanguageModel/prepare(_:cache:state:prefill:)`` begins a new request, so the request of a
/// turn stays open while the app waits for the next turn. Rank 0 of the worker announces a park
/// (``RemoteOpAnnouncement/park(requestID:)``) after about 250 ms with no op, and the park is
/// what lets the other ranks leave the all-sum loop and wait without polling between turns. A
/// worker that announces no park keeps the other ranks in the loop until the next turn.
public enum RemoteModelProtocol {

    /// The version of the op set. A worker that names a version outside
    /// ``oldestSupportedVersion`` ... ``version`` is refused.
    ///
    /// Version 2 adds the `model_type` and the quantization of the loaded model to
    /// ``RemoteModelCapabilities``. Version 3 adds
    /// ``RemoteModelCapabilities/preparesEveryPrompt``. Version 4 adds the drafter of rank 0
    /// (``RemoteModelCapabilities/drafter``) and ``RemoteModelOp/speculate(_:)``. Version 5
    /// adds the quantization of ``RemoteModelOp/newCache(_:quantization:)``,
    /// ``RemoteModelOp/quantize(_:)`` and ``RemoteCacheStatus/awaitsQuantization``. Version 6
    /// adds ``RemoteModelOp/decode(_:)``, whose rank 0 samples and answers with token ids.
    /// Version 7 adds ``RemoteCacheStatus/decodeRewindLimit``: a worker keeps checkpoints of
    /// the decode steps of an op on a recurrent layer, so a decode op on a hybrid cache runs
    /// several steps and rewinds those the app does not take.
    public static let version: Int32 = 7

    /// The oldest version an app of this version still drives. An app sends a worker of an
    /// older version than ``decodeVersion`` no ``RemoteModelOp/decode(_:)``, and reads the
    /// logits of each step as before.
    public static let oldestSupportedVersion: Int32 = 5

    /// The first version whose worker runs ``RemoteModelOp/decode(_:)``.
    public static let decodeVersion: Int32 = 6

    /// The first version whose worker rewinds the decode steps of an op on a recurrent layer,
    /// and reports how far in ``RemoteCacheStatus/decodeRewindLimit``. An app runs one step per
    /// op on a hybrid cache of an older worker.
    public static let decodeRewindVersion: Int32 = 7

    /// The most tokens one forward carries. A prefill longer than this goes in several forwards.
    public static let maximumChunkTokenCount = 1024

    /// The most steps one ``RemoteModelOp/decode(_:)`` runs.
    public static let maximumDecodeStepCount = 64
}

/// The handle of the caches of every layer of one sequence, which the app allocates.
public struct RemoteCacheID: Hashable, Codable, Sendable, CustomStringConvertible {

    /// The value of the handle.
    public let rawValue: UInt64

    /// Makes a handle of `rawValue`.
    ///
    /// - Parameter rawValue: The value of the handle.
    public init(rawValue: UInt64) {
        self.rawValue = rawValue
    }

    /// The handle in words, for a log or an error.
    public var description: String { "cache \(rawValue)" }
}

/// The identifier of one generation request, which the app allocates.
///
/// An op outside a ``RemoteModelOp/begin`` and ``RemoteModelOp/end`` pair carries the
/// identifier of the last request, or ``none`` before the first.
public struct RemoteRequestID: Hashable, Codable, Sendable {

    /// The value of the identifier.
    public let rawValue: UInt64

    /// Makes an identifier of `rawValue`.
    ///
    /// - Parameter rawValue: The value of the identifier.
    public init(rawValue: UInt64) {
        self.rawValue = rawValue
    }

    /// The identifier of the ops before the first request.
    public static let none = RemoteRequestID(rawValue: 0)
}

/// Which logits a forward returns.
public enum RemoteLogitsScope: Int32, Codable, Sendable, CaseIterable {

    /// No logits, for a prefill chunk whose logits nobody reads.
    case none = 0

    /// The logits of the last position, shape `[1, 1, vocabulary]`. The default of a decode step.
    case lastPosition = 1

    /// The logits of every position, shape `[1, tokens, vocabulary]`.
    case allPositions = 2
}

/// One operation of a remote model.
public enum RemoteModelOp: Codable, Sendable, Hashable {

    /// Asks for the ``RemoteModelCapabilities`` of the worker.
    case describe

    /// Starts a generation request.
    case begin

    /// Ends the current generation request.
    case end

    /// Makes an empty cache under `cache`, a handle the worker does not hold yet, whose layers
    /// quantize as `quantization` names, or stay in full precision when it is nil.
    case newCache(RemoteCacheID, quantization: RemoteKVCacheQuantization? = nil)

    /// Runs `tokens` through the model into `cache`, and returns the logits of `logits`.
    case forward(tokens: [Int32], cache: RemoteCacheID, logits: RemoteLogitsScope)

    /// Drops the newest `count` positions of the cache.
    case trim(RemoteCacheID, count: Int)

    /// Copies the first cache under the second handle, which the worker does not hold yet.
    case copy(RemoteCacheID, into: RemoteCacheID)

    /// Empties the cache, and keeps its handle.
    case reset(RemoteCacheID)

    /// Frees the cache, and forgets its handle.
    case release(RemoteCacheID)

    /// Runs one speculative round on the cache: see ``RemoteDraftRound``.
    case speculate(RemoteDraftRound)

    /// Runs decode steps on the cache whose tokens rank 0 samples: see ``RemoteDecodeStep``.
    case decode(RemoteDecodeStep)

    /// Quantizes each layer of the cache whose quantization's compression start it passed, as
    /// a local ``KVCachePlan`` converts its caches.
    case quantize(RemoteCacheID)
}

/// One speculative round of ``RemoteModelOp/speculate(_:)``.
public struct RemoteDraftRound: Codable, Sendable, Hashable {

    /// The cache of the round.
    public let cache: RemoteCacheID

    /// The token the round starts from: the token the app sampled last, which no forward fed.
    public let token: Int32

    /// The drafts of the round before that the target rejected, which every rank rewinds
    /// before this round drafts.
    public let rejectedCount: Int

    /// The most drafts rank 0 proposes. Zero makes the round one decode step.
    public let draftLimit: Int

    /// The drafter top-1 probability below which a chaining drafter stops the round's chain.
    public let minimumDraftProbability: Float

    /// The sampler of the target token of each verified position, which rank 0 draws with one
    /// draw over every position and answers with ``RemoteModelReply/verified(_:drafts:targetTokens:)``,
    /// or nil for a round that answers with the logits. A worker of an older version than
    /// ``RemoteModelProtocol/decodeVersion`` takes no sampler.
    public let sampling: RemoteSampling?

    /// Makes a round.
    ///
    /// - Parameters:
    ///   - cache: The cache of the round.
    ///   - token: The token the round starts from.
    ///   - rejectedCount: The drafts of the round before that the target rejected.
    ///   - draftLimit: The most drafts rank 0 proposes.
    ///   - minimumDraftProbability: The confidence floor of a chaining drafter.
    ///   - sampling: The sampler of the target tokens on rank 0, or nil for logits.
    public init(
        cache: RemoteCacheID, token: Int32, rejectedCount: Int, draftLimit: Int,
        minimumDraftProbability: Float, sampling: RemoteSampling? = nil
    ) {
        self.cache = cache
        self.token = token
        self.rejectedCount = rejectedCount
        self.draftLimit = draftLimit
        self.minimumDraftProbability = minimumDraftProbability
        self.sampling = sampling
    }

    /// The tokens the verify of a round of `drafts` drafts feeds: the token and the drafts.
    ///
    /// - Parameter drafts: The drafts of the round.
    /// - Returns: The verified tokens.
    func verifiedTokens(drafts: [Int32]) -> [Int32] {
        [token] + drafts
    }

    /// Whether the verify of the most drafts fits in one forward of
    /// ``RemoteModelProtocol/maximumChunkTokenCount`` tokens.
    var verifyFitsAChunk: Bool {
        (0 ..< RemoteModelProtocol.maximumChunkTokenCount).contains(draftLimit)
    }

    /// Checks that the round is one the op set carries and a rank runs: its verify fits a
    /// chunk, and its rejected count fits an announce word and is not negative.
    ///
    /// - Throws: ``RemoteModelProtocolError/invalidCount(_:)`` with the offending count,
    ///   clamped to a word, for a draft limit whose verify does not fit a chunk, or a rejected
    ///   count outside `0 ... Int32.max`.
    func validate() throws {
        guard verifyFitsAChunk else {
            throw RemoteModelProtocolError.invalidCount(Int32(clamping: draftLimit))
        }
        guard (0 ... Int(Int32.max)).contains(rejectedCount) else {
            throw RemoteModelProtocolError.invalidCount(Int32(clamping: rejectedCount))
        }
        if let sampling, sampling.announcedWordCount > Self.maximumSamplingWordCount {
            throw RemoteModelProtocolError.invalidCount(
                Int32(clamping: sampling.suppressedTokens.count))
        }
    }

    /// The most words the announce of a round spends on its sampler: the payload a chunk
    /// leaves after the words of the round.
    static var maximumSamplingWordCount: Int {
        RemoteModelProtocol.maximumChunkTokenCount - RemoteOpAnnouncement.roundWordCount
    }
}

/// The MTP drafter rank 0 of a worker holds, as ``RemoteModelCapabilities/drafter`` names it.
public struct RemoteDrafterCapabilities: Codable, Sendable, Hashable {

    /// The identity of the drafter: ``ResumableMTPDrafterModel/drafterID``.
    public let drafterID: String

    /// The largest verification block the drafter produces: ``MTPDrafterModel/maximumBlockSize``.
    public let maximumBlockSize: Int?

    /// The block the drafter decodes fastest with: ``MTPDrafterModel/preferredBlockSize``.
    public let preferredBlockSize: Int?

    /// The confidence floor the drafter decodes fastest with:
    /// ``MTPDrafterModel/preferredMinimumDraftProbability``.
    public let preferredMinimumDraftProbability: Float?

    /// Makes the capabilities of a drafter.
    ///
    /// - Parameters:
    ///   - drafterID: The identity of the drafter.
    ///   - maximumBlockSize: The largest verification block, or nil for none.
    ///   - preferredBlockSize: The fastest block, or nil for none.
    ///   - preferredMinimumDraftProbability: The fastest confidence floor, or nil for none.
    public init(
        drafterID: String, maximumBlockSize: Int?, preferredBlockSize: Int?,
        preferredMinimumDraftProbability: Float?
    ) {
        self.drafterID = drafterID
        self.maximumBlockSize = maximumBlockSize
        self.preferredBlockSize = preferredBlockSize
        self.preferredMinimumDraftProbability = preferredMinimumDraftProbability
    }

    /// The capabilities of `drafter`.
    ///
    /// - Parameter drafter: The drafter rank 0 holds.
    init(_ drafter: any ResumableMTPDrafterModel) {
        self.init(
            drafterID: drafter.drafterID.rawValue, maximumBlockSize: drafter.maximumBlockSize,
            preferredBlockSize: drafter.preferredBlockSize,
            preferredMinimumDraftProbability: drafter.preferredMinimumDraftProbability)
    }
}

/// One op with the identifiers that order it.
public struct RemoteModelRequest: Codable, Sendable, Hashable {

    /// The generation request the op belongs to.
    public let requestID: RemoteRequestID

    /// The position of the op in the stream: 1 for the first op, one more for each next op.
    public let sequence: UInt64

    /// The op.
    public let op: RemoteModelOp

    /// Makes a request.
    ///
    /// - Parameters:
    ///   - requestID: The generation request the op belongs to.
    ///   - sequence: The position of the op in the stream.
    ///   - op: The op.
    public init(requestID: RemoteRequestID, sequence: UInt64, op: RemoteModelOp) {
        self.requestID = requestID
        self.sequence = sequence
        self.op = op
    }
}

/// What a worker can run before it loads a model, which a planner reads to place a model.
public struct RemoteWorkerCapabilities: Codable, Sendable, Hashable {

    /// The ``RemoteModelProtocol/version`` the worker speaks.
    public let protocolVersion: Int32

    /// The `model_type` values of the model families the worker can load and shard.
    public let modelFamilies: [String]

    /// Whether the worker can shard a model over several ranks.
    public let supportsSharding: Bool

    /// Makes the capabilities of a worker.
    ///
    /// - Parameters:
    ///   - protocolVersion: The protocol version the worker speaks.
    ///   - modelFamilies: The `model_type` values the worker can load and shard.
    ///   - supportsSharding: Whether the worker can shard a model.
    public init(protocolVersion: Int32, modelFamilies: [String], supportsSharding: Bool) {
        self.protocolVersion = protocolVersion
        self.modelFamilies = modelFamilies
        self.supportsSharding = supportsSharding
    }
}

/// What a worker can run.
public struct RemoteModelCapabilities: Codable, Sendable, Hashable {

    /// The ``RemoteModelProtocol/version`` the worker speaks.
    public let protocolVersion: Int32

    /// The `model_type` values of the model families the worker can load.
    public let modelFamilies: [String]

    /// Whether the worker shards the model over several ranks.
    public let supportsSharding: Bool

    /// The number of ranks the model runs on.
    public let rankCount: Int

    /// The rows of the vocabulary projection: the last dimension of the logits.
    public let vocabularySize: Int

    /// The prefill step of the model when the caller sets none.
    public let defaultPrefillStepSize: Int

    /// The largest prefill step of the model, or nil when it has none.
    public let maximumPrefillStepSize: Int?

    /// Whether the model prefills every prompt but its last token, even one that fits in one
    /// step: ``LanguageModel/preparesEveryPrompt``.
    public let preparesEveryPrompt: Bool

    /// The `model_type` of the loaded model, or nil when the worker was given none.
    public let modelType: String?

    /// The default quantization of the loaded model, or nil for a model with no quantization.
    public let quantization: BaseConfiguration.Quantization?

    /// The MTP drafter rank 0 holds, or nil when it holds none and the model does not speculate.
    public let drafter: RemoteDrafterCapabilities?

    /// Whether the worker runs ``RemoteModelOp/decode(_:)``: it speaks
    /// ``RemoteModelProtocol/decodeVersion`` or later.
    public var runsDecode: Bool {
        protocolVersion >= RemoteModelProtocol.decodeVersion
    }

    /// Whether the worker rewinds the decode steps of an op on a recurrent layer, as far as
    /// ``RemoteCacheStatus/decodeRewindLimit`` reports: it speaks
    /// ``RemoteModelProtocol/decodeRewindVersion`` or later.
    package var rewindsDecodeSteps: Bool {
        protocolVersion >= RemoteModelProtocol.decodeRewindVersion
    }

    /// Makes the capabilities of a worker.
    ///
    /// - Parameters:
    ///   - protocolVersion: The protocol version the worker speaks.
    ///   - modelFamilies: The `model_type` values the worker can load.
    ///   - supportsSharding: Whether the worker shards the model.
    ///   - rankCount: The number of ranks the model runs on.
    ///   - vocabularySize: The last dimension of the logits.
    ///   - defaultPrefillStepSize: The prefill step of the model when the caller sets none.
    ///   - maximumPrefillStepSize: The largest prefill step of the model, or nil.
    ///   - preparesEveryPrompt: Whether the model prefills every prompt but its last token.
    ///   - modelType: The `model_type` of the loaded model, or nil.
    ///   - quantization: The default quantization of the loaded model, or nil.
    ///   - drafter: The MTP drafter rank 0 holds, or nil.
    public init(
        protocolVersion: Int32, modelFamilies: [String], supportsSharding: Bool, rankCount: Int,
        vocabularySize: Int, defaultPrefillStepSize: Int, maximumPrefillStepSize: Int?,
        preparesEveryPrompt: Bool,
        modelType: String?, quantization: BaseConfiguration.Quantization?,
        drafter: RemoteDrafterCapabilities? = nil
    ) {
        self.protocolVersion = protocolVersion
        self.modelFamilies = modelFamilies
        self.supportsSharding = supportsSharding
        self.rankCount = rankCount
        self.vocabularySize = vocabularySize
        self.defaultPrefillStepSize = defaultPrefillStepSize
        self.maximumPrefillStepSize = maximumPrefillStepSize
        self.preparesEveryPrompt = preparesEveryPrompt
        self.modelType = modelType
        self.quantization = quantization
        self.drafter = drafter
    }
}

/// The answer of a worker to one ``RemoteModelRequest``.
public enum RemoteModelReply: Codable, Sendable, Hashable {

    /// The answer to ``RemoteModelOp/describe``.
    case capabilities(RemoteModelCapabilities)

    /// The answer to an op that changes no cache.
    case done

    /// The status of the cache that the op made, copied or reset.
    case cache(RemoteCacheStatus)

    /// The positions a trim dropped, and the status after it.
    case trimmed(Int, status: RemoteCacheStatus)

    /// The status of the cache after a forward, and the logits the forward asked for.
    case forwarded(RemoteCacheStatus, logits: RemoteLogits?)

    /// The status of the cache after a speculative round, the drafts of rank 0, and the logits
    /// of each verified position: shape `[1, drafts + 1, vocabulary]`.
    case drafted(RemoteCacheStatus, drafts: [Int32], logits: RemoteLogits)

    /// The status of the cache after a ``RemoteModelOp/decode(_:)``, and the token rank 0
    /// sampled at each step. The cache holds each of them but the last.
    ///
    /// When the op asks for them (``RemoteDecodeStep/topLogProbabilityCount``), the reply also
    /// holds the most likely tokens of each step in descending order, from the logits rank 0
    /// sampled that step's token from.
    case decoded(
        RemoteCacheStatus, tokens: [Int32],
        topLogProbabilities: [[GenerateTokenLogProbability]]? = nil)

    /// The status of the cache after a speculative round that carried a sampler, the drafts of
    /// rank 0, and the target token rank 0 drew for each verified position: `drafts + 1`
    /// tokens.
    case verified(RemoteCacheStatus, drafts: [Int32], targetTokens: [Int32])

    /// The worker could not run the op. The text says why.
    case failed(String)
}

/// The errors of the remote model protocol itself: a value that does not fit the op set.
public enum RemoteModelProtocolError: Error, Hashable, LocalizedError {

    /// A forward of more tokens than ``RemoteModelProtocol/maximumChunkTokenCount``.
    case chunkTooLong(tokenCount: Int)

    /// Announce words of another length than ``RemoteOpAnnouncement/wordCount``.
    case announceLength(Int)

    /// An announce whose opcode names no op.
    case unknownOpcode(Int32)

    /// An announce whose logits field names no ``RemoteLogitsScope``.
    case unknownLogitsScope(Int32)

    /// An announce whose count does not fit its op.
    case invalidCount(Int32)

    /// An announce whose compatibility field names no ``RemoteKVCacheCompatibility``.
    case unknownCompatibility(Int32)

    /// Logits whose bytes do not fill their shape.
    case logitsByteCount(expected: Int, found: Int)

    /// A park announce, which carries no request.
    case parkHasNoRequest

    /// A description of the error.
    public var errorDescription: String? {
        switch self {
        case .chunkTooLong(let tokenCount):
            "A remote forward carries at most \(RemoteModelProtocol.maximumChunkTokenCount) "
                + "tokens, but this one carries \(tokenCount)."
        case .announceLength(let count):
            "A remote op announce holds \(RemoteOpAnnouncement.wordCount) words, not \(count)."
        case .unknownOpcode(let opcode):
            "No remote op has the opcode \(opcode)."
        case .unknownLogitsScope(let scope):
            "No remote logits scope has the value \(scope)."
        case .invalidCount(let count):
            "A remote op announce cannot carry the count \(count)."
        case .unknownCompatibility(let compatibility):
            "No remote KV-cache compatibility has the value \(compatibility)."
        case .logitsByteCount(let expected, let found):
            "Remote logits need \(expected) bytes for their shape, but carry \(found)."
        case .parkHasNoRequest:
            "A remote park announce carries no op."
        }
    }
}
