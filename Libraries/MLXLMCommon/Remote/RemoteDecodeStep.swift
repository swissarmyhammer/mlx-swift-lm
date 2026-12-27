// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// The decode steps of one ``RemoteModelOp/decode(_:)``, whose tokens rank 0 samples.
///
/// Every rank feeds ``tokens``. Rank 0 then samples a token from the logits of the last position
/// with the sampler of ``sampling``, and while steps remain, hands it to every rank through the
/// ``RemoteDraftExchange``, and every rank feeds it. Rank 0 samples one token for each of
/// ``stepCount`` steps; the cache holds each of them but the last.
///
/// The announce of the op carries the sampler before the tokens, so the tokens and the words of
/// the sampler together fill at most one chunk: see ``maximumTokenCount(sampling:)``.
public struct RemoteDecodeStep: Codable, Sendable, Hashable {

    /// The cache of the steps.
    public let cache: RemoteCacheID

    /// The tokens the first step feeds: the last token the stream sampled, or the tail of a
    /// prompt. At least one, and at most ``maximumTokenCount(sampling:)``.
    public let tokens: [Int32]

    /// The tokens rank 0 samples, from 1 to ``RemoteModelProtocol/maximumDecodeStepCount``.
    public let stepCount: Int

    /// The sampler rank 0 samples with. Every other rank reads it from the announce, and samples
    /// nothing.
    public let sampling: RemoteSampling

    /// The most likely tokens of each step that the reply reports beside the token rank 0
    /// sampled, or nil for none: see
    /// ``RemoteModelReply/decoded(_:tokens:topLogProbabilities:)``. Asking changes no sampled
    /// token. Only rank 0 reads it, so the announce of the op does not carry it, and a worker
    /// that does not know it reports nothing.
    public var topLogProbabilityCount: Int?

    /// Makes the steps of a decode.
    ///
    /// - Parameters:
    ///   - cache: The cache of the steps.
    ///   - tokens: The tokens the first step feeds.
    ///   - stepCount: The tokens rank 0 samples.
    ///   - sampling: The sampler rank 0 samples with.
    ///   - topLogProbabilityCount: The most likely tokens the reply reports for each step, or
    ///     nil for none.
    public init(
        cache: RemoteCacheID, tokens: [Int32], stepCount: Int, sampling: RemoteSampling,
        topLogProbabilityCount: Int? = nil
    ) {
        self.cache = cache
        self.tokens = tokens
        self.stepCount = stepCount
        self.sampling = sampling
        self.topLogProbabilityCount = topLogProbabilityCount
    }

    /// The most tokens the first step of a decode of `sampling` feeds: the words of one chunk
    /// that the sampler leaves, or zero when the sampler fills them.
    ///
    /// - Parameter sampling: The sampler of the decode.
    /// - Returns: The token count.
    public static func maximumTokenCount(sampling: RemoteSampling) -> Int {
        Swift.max(0, RemoteModelProtocol.maximumChunkTokenCount - sampling.announcedWordCount)
    }

    /// Checks that the op set carries the steps and a rank runs them: the first tokens and the
    /// sampler fill no more than one chunk, and the step count is in range.
    ///
    /// - Throws: ``RemoteModelExecutorError/emptyForward`` for no tokens,
    ///   ``RemoteModelProtocolError/chunkTooLong(tokenCount:)`` with the tokens and the words of
    ///   the sampler for more than one chunk, and ``RemoteModelProtocolError/invalidCount(_:)``
    ///   for a step count out of range.
    func validate() throws {
        guard !tokens.isEmpty else { throw RemoteModelExecutorError.emptyForward }
        guard tokens.count <= Self.maximumTokenCount(sampling: sampling) else {
            throw RemoteModelProtocolError.chunkTooLong(
                tokenCount: tokens.count + sampling.announcedWordCount)
        }
        guard (1 ... RemoteModelProtocol.maximumDecodeStepCount).contains(stepCount) else {
            throw RemoteModelProtocolError.invalidCount(Int32(clamping: stepCount))
        }
    }
}

/// The sampler of a stream, which rank 0 rebuilds to sample as the app samples: the
/// ``GenerateParameters/makeSampler()`` of the same values, after the suppressed tokens.
///
/// A seeded stream draws the same random keys on rank 0 as in the app: ``drawIndex`` names how
/// many draws the stream took before the first draw of the op, in the app or on rank 0, so rank
/// 0 skips as many keys when it rebuilds the sampler.
public struct RemoteSampling: Codable, Sendable, Hashable {

    /// The temperature: ``GenerateParameters/temperature``. Zero samples the argmax.
    public let temperature: Float

    /// The nucleus: ``GenerateParameters/topP``.
    public let topP: Float

    /// The top-k: ``GenerateParameters/topK``.
    public let topK: Int

    /// The min-p: ``GenerateParameters/minP``.
    public let minP: Float

    /// The seed of the random keys: ``GenerateParameters/seed``, or nil for keys from system
    /// entropy, which no app draw can match.
    public let seed: UInt64?

    /// The tokens never sampled, as a ``SuppressTokensProcessor`` masks them.
    public let suppressedTokens: [Int32]

    /// The draws the stream took before the first draw of the op.
    public let drawIndex: UInt64

    /// Makes the sampling of a stream.
    ///
    /// - Parameters:
    ///   - temperature: The temperature.
    ///   - topP: The nucleus.
    ///   - topK: The top-k.
    ///   - minP: The min-p.
    ///   - seed: The seed of the random keys, or nil.
    ///   - suppressedTokens: The tokens never sampled.
    ///   - drawIndex: The draws the stream took before the first draw of the op.
    public init(
        temperature: Float, topP: Float, topK: Int, minP: Float, seed: UInt64?,
        suppressedTokens: [Int32], drawIndex: UInt64
    ) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.seed = seed
        self.suppressedTokens = suppressedTokens
        self.drawIndex = drawIndex
    }

    /// The sampling of `parameters` with `suppressedTokens`, at draw `drawIndex`.
    ///
    /// - Parameters:
    ///   - parameters: The parameters whose sampler the stream samples with.
    ///   - suppressedTokens: The tokens never sampled.
    ///   - drawIndex: The draws the stream took before the first draw of the op.
    public init(parameters: GenerateParameters, suppressedTokens: Set<Int>, drawIndex: UInt64) {
        self.init(
            temperature: parameters.temperature, topP: parameters.topP, topK: parameters.topK,
            minP: parameters.minP, seed: parameters.seed,
            suppressedTokens: suppressedTokens.sorted().map(Int32.init), drawIndex: drawIndex)
    }

    /// The words the announce of an op spends on the sampling: its fields, then the suppressed
    /// tokens.
    var announcedWordCount: Int {
        RemoteOpAnnouncement.samplingHeaderWordCount + suppressedTokens.count
    }

    /// The same sampling at draw `drawIndex`.
    ///
    /// - Parameter drawIndex: The draws the stream took before the first draw of the op.
    /// - Returns: The sampling.
    func at(drawIndex: UInt64) -> RemoteSampling {
        RemoteSampling(
            temperature: temperature, topP: topP, topK: topK, minP: minP, seed: seed,
            suppressedTokens: suppressedTokens, drawIndex: drawIndex)
    }

    /// The parameters whose ``GenerateParameters/makeSampler()`` samples as the app does.
    var parameters: GenerateParameters {
        var parameters = GenerateParameters()
        parameters.temperature = temperature
        parameters.topP = topP
        parameters.topK = topK
        parameters.minP = minP
        parameters.seed = seed
        return parameters
    }
}

/// The sampler rank 0 keeps beside a cache, so the draws of one stream follow each other across
/// its ops.
struct RemoteSamplingStream {

    /// The sampling the stream was made for, at its first draw.
    private let sampling: RemoteSampling

    /// The mask of the suppressed tokens, or nil for none.
    private let suppressor: SuppressTokensProcessor?

    /// The sampler.
    private let sampler: any LogitSampler

    /// The draws the stream took, those before it was made included.
    private(set) var drawCount: UInt64

    /// Makes the stream of `sampling`, which skips the keys of the draws before
    /// ``RemoteSampling/drawIndex``.
    ///
    /// - Parameter sampling: The sampling of the stream.
    init(_ sampling: RemoteSampling) {
        self.sampling = sampling.at(drawIndex: 0)
        self.suppressor = SuppressTokensProcessor(
            tokenIds: Set(sampling.suppressedTokens.map(Int.init)))
        self.sampler = sampling.parameters.makeSampler()
        self.drawCount = sampling.drawIndex
        Self.skipKeys(of: sampler, count: sampling.drawIndex)
    }

    /// Whether the next draw of the stream is the first draw of an op of `sampling`.
    ///
    /// - Parameter sampling: The sampling of the op.
    /// - Returns: The answer.
    func continues(_ sampling: RemoteSampling) -> Bool {
        sampling.at(drawIndex: 0) == self.sampling && sampling.drawIndex == drawCount
    }

    /// Draws a token from the logits of one position, as the app draws it.
    ///
    /// - Parameter logits: The logits, shape `[1, vocabulary]`.
    /// - Returns: The token, shape `[1]`.
    mutating func draw(from logits: MLXArray) -> MLXArray {
        drawCount += 1
        return sampler.sample(logits: unsuppressed(logits))
    }

    /// The log probabilities the draw of `token` from `logits` read: those of the logits after
    /// the suppressed tokens, before the temperature and the filters of the sampler.
    ///
    /// - Parameters:
    ///   - token: The token ``draw(from:)`` returned.
    ///   - logits: The logits it drew from.
    ///   - topCount: The most likely tokens to keep.
    /// - Returns: The log probabilities, still on the GPU.
    func logProbabilities(
        of token: MLXArray, from logits: MLXArray, topCount: Int
    ) -> DeferredTokenLogProbabilities {
        LogProbabilityDistribution(logits: unsuppressed(logits))
            .recording(token: token, topK: topCount)
    }

    /// `logits` with the suppressed tokens masked.
    private func unsuppressed(_ logits: MLXArray) -> MLXArray {
        suppressor?.process(logits: logits) ?? logits
    }

    /// Takes the keys of `count` draws from the random state of `sampler`, as that many draws
    /// would. A sampler of no random state, such as the argmax, takes nothing.
    private static func skipKeys(of sampler: any LogitSampler, count: UInt64) {
        guard let randomState = randomState(of: sampler) else { return }
        for _ in 0 ..< count {
            _ = randomState.next()
        }
    }

    /// The random state `sampler` draws its keys from, or nil for a sampler that draws none.
    private static func randomState(of sampler: any LogitSampler) -> MLXRandom.RandomState? {
        if let sampler = sampler as? TopPSampler {
            return sampler.randomState
        }
        return (sampler as? CategoricalSampler)?.randomState
    }
}
