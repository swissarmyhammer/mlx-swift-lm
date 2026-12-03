// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// The fixed-size `Int32` form of a ``RemoteModelRequest``, which rank 0 announces to every
/// rank with one all-sum before each op.
///
/// Every announce holds ``wordCount`` words, whatever its op, so each rank sums a buffer of one
/// shape. Rank 0 writes the words of the op and every other rank writes zeros, thus the sum is
/// the announce of rank 0.
///
/// The words, in order:
///
/// | Word | Holds |
/// |---|---|
/// | 0 | The opcode: 1 describe, 2 begin, 3 end, 4 newCache, 5 forward, 6 trim, 7 copy, 8 reset, 9 release, 10 park, 11 speculate, 12 quantize, 13 decode. |
/// | 1 | The flags: bit 0 is the stop flag, which only ``RemoteModelOp/end`` raises; bits 1 and 2 hold the ``RemoteLogitsScope`` of a forward. |
/// | 2 | The count: the tokens of a forward or of the first step of a decode, the positions of a trim, the draft limit of a round, the bits of the quantization of a new cache (0 for none), else 0. |
/// | 3, 4 | ``RemoteModelRequest/sequence``, low half then high half. |
/// | 5, 6 | ``RemoteModelRequest/requestID``, low half then high half. |
/// | 7, 8 | The cache handle of the op, low half then high half, else 0. |
/// | 9, 10 | The target handle of a copy, low half then high half; the step count of a decode in word 9; else 0. |
/// | 11 ... | The tokens of a forward, then zeros, ``RemoteModelProtocol/maximumChunkTokenCount`` words. A round puts its token, its rejected drafts and the bits of its confidence floor in the first three, then 1 when it carries a sampler, and the sampler. A new cache puts the group size, the compression start and the compatibility of its quantization in the first three. A decode puts its sampler first, then its tokens. |
///
/// A sampler (``RemoteSampling``) takes ``samplingHeaderWordCount`` words: the bits of its
/// temperature, of its nucleus, its top-k, the bits of its min-p, 1 when it has a seed, the seed
/// low half then high half, the draw index low half then high half, and the count of its
/// suppressed tokens; then the suppressed tokens.
///
/// No opcode is 0, thus a buffer of zeros never decodes to an op.
///
/// ## Park
///
/// A park (opcode 10) is no op and has no sequence number. Rank 0 announces it when a request
/// waits for its next op, so the other ranks can leave the all-sum loop and wait without
/// polling. A park changes no state: the next op keeps the request id and takes the next
/// sequence number. Build it with ``park(requestID:)`` and test for it with ``isPark(_:)``.
public enum RemoteOpAnnouncement {

    /// The position of each header word.
    private enum Word: Int, CaseIterable {
        case opcode, flags, count
        case sequenceLow, sequenceHigh
        case requestLow, requestHigh
        case cacheLow, cacheHigh
        case targetLow, targetHigh
    }

    /// The opcode of each op.
    private enum Opcode: Int32 {
        case describe = 1
        case begin, end, newCache, forward, trim, copy, reset, release, park, speculate, quantize
        case decode
    }

    /// A word of an op payload, which stands at its raw value after the header.
    fileprivate protocol PayloadWord: RawRepresentable where RawValue == Int {}

    /// The payload words of a ``RemoteDraftRound``, after the header. The sampler of a round
    /// that carries one follows them.
    private enum RoundWord: Int, PayloadWord, CaseIterable {
        case token, rejectedCount, minimumDraftProbability, carriesSampling
    }

    /// The words of a ``RemoteSampling``, from the first word of the sampler. The suppressed
    /// tokens follow them.
    private enum SamplingWord: Int, CaseIterable {
        case temperature, topP, topK, minP, hasSeed, seedLow, seedHigh, drawLow, drawHigh
        case suppressedCount
    }

    /// The words of a sampler before its suppressed tokens.
    static let samplingHeaderWordCount = SamplingWord.allCases.count

    /// The payload words of a round before its sampler.
    static let roundWordCount = RoundWord.allCases.count

    /// The header word that holds the step count of a decode.
    private static let decodeStepCountWord = Word.targetLow

    /// The payload words of a ``RemoteKVCacheQuantization``, after the header. Its bits stand
    /// in the count word.
    private enum QuantizationWord: Int, PayloadWord {
        case groupSize, compressionStart, compatibility
    }

    /// The stop flag in the flags word.
    private static let stopFlag: Int32 = 1

    /// The shift of the logits scope in the flags word.
    private static let logitsScopeShift: Int32 = 1

    /// The bits of the logits scope in the flags word, before the shift.
    private static let logitsScopeMask: Int32 = 0b11

    /// The bits of one half of a 64-bit value.
    private static let halfWidth: UInt64 = 32

    /// The words before the token payload.
    public static let headerWordCount = Word.allCases.count

    /// The words of every announce.
    public static let wordCount = headerWordCount + RemoteModelProtocol.maximumChunkTokenCount

    /// The announce words of `request`.
    ///
    /// - Parameter request: The request to announce.
    /// - Returns: ``wordCount`` words.
    /// - Throws: ``RemoteModelProtocolError/chunkTooLong(tokenCount:)`` for a forward of more
    ///   than ``RemoteModelProtocol/maximumChunkTokenCount`` tokens, and
    ///   ``RemoteModelProtocolError/invalidCount(_:)`` for a trim count outside `Int32`, a round
    ///   that fails ``RemoteDraftRound/validate()``, or a quantization value outside
    ///   `0 ... Int32.max`.
    public static func encode(_ request: RemoteModelRequest) throws -> [Int32] {
        var words = [Int32](repeating: 0, count: wordCount)
        func set(_ word: Word, _ value: Int32) { words[word.rawValue] = value }
        func set(_ low: Word, _ high: Word, _ value: UInt64) {
            write(value, into: &words, low: low, high: high)
        }
        set(.sequenceLow, .sequenceHigh, request.sequence)
        set(.requestLow, .requestHigh, request.requestID.rawValue)
        let opcode: Opcode
        switch request.op {
        case .describe: opcode = .describe
        case .begin: opcode = .begin
        case .end:
            opcode = .end
            set(.flags, stopFlag)
        case .newCache(let cache, let quantization):
            opcode = .newCache
            set(.cacheLow, .cacheHigh, cache.rawValue)
            if let quantization {
                try write(quantization, into: &words)
            }
        case .forward(let tokens, let cache, let logits):
            guard tokens.count <= RemoteModelProtocol.maximumChunkTokenCount else {
                throw RemoteModelProtocolError.chunkTooLong(tokenCount: tokens.count)
            }
            opcode = .forward
            set(.flags, logits.rawValue << logitsScopeShift)
            set(.count, Int32(tokens.count))
            set(.cacheLow, .cacheHigh, cache.rawValue)
            words.replaceSubrange(headerWordCount ..< headerWordCount + tokens.count, with: tokens)
        case .trim(let cache, let count):
            guard let count32 = Int32(exactly: count), count32 >= 0 else {
                throw RemoteModelProtocolError.invalidCount(Int32(clamping: count))
            }
            opcode = .trim
            set(.count, count32)
            set(.cacheLow, .cacheHigh, cache.rawValue)
        case .copy(let cache, let target):
            opcode = .copy
            set(.cacheLow, .cacheHigh, cache.rawValue)
            set(.targetLow, .targetHigh, target.rawValue)
        case .reset(let cache):
            opcode = .reset
            set(.cacheLow, .cacheHigh, cache.rawValue)
        case .release(let cache):
            opcode = .release
            set(.cacheLow, .cacheHigh, cache.rawValue)
        case .speculate(let round):
            opcode = .speculate
            try write(round, into: &words)
        case .quantize(let cache):
            opcode = .quantize
            set(.cacheLow, .cacheHigh, cache.rawValue)
        case .decode(let step):
            opcode = .decode
            try write(step, into: &words)
        }
        set(.opcode, opcode.rawValue)
        return words
    }

    /// Writes the count, the cache and the payload words of `round` into `words`.
    ///
    /// - Throws: ``RemoteModelProtocolError/invalidCount(_:)`` for a round that fails
    ///   ``RemoteDraftRound/validate()``, or a top-k outside `Int32`.
    private static func write(_ round: RemoteDraftRound, into words: inout [Int32]) throws {
        try round.validate()
        words[Word.count.rawValue] = Int32(round.draftLimit)
        write(round.cache.rawValue, into: &words, low: .cacheLow, high: .cacheHigh)
        words[RoundWord.token.index] = round.token
        words[RoundWord.rejectedCount.index] = Int32(round.rejectedCount)
        words[RoundWord.minimumDraftProbability.index] = Int32(
            bitPattern: round.minimumDraftProbability.bitPattern)
        guard let sampling = round.sampling else { return }
        words[RoundWord.carriesSampling.index] = 1
        _ = try write(sampling, into: &words, at: roundWordCount)
    }

    /// The round of the count, the cache and the payload words of `words`.
    ///
    /// - Throws: ``RemoteModelProtocolError/invalidCount(_:)`` for a round that fails
    ///   ``RemoteDraftRound/validate()``, or for a sampler whose suppressed tokens do not fit.
    private static func round(of words: [Int32]) throws -> RemoteDraftRound {
        let sampling =
            try words[RoundWord.carriesSampling.index] == 0
            ? nil : Self.sampling(of: words, at: roundWordCount)
        let round = RemoteDraftRound(
            cache: RemoteCacheID(rawValue: read(words, low: .cacheLow, high: .cacheHigh)),
            token: words[RoundWord.token.index],
            rejectedCount: Int(words[RoundWord.rejectedCount.index]),
            draftLimit: Int(words[Word.count.rawValue]),
            minimumDraftProbability: Float(
                bitPattern: UInt32(bitPattern: words[RoundWord.minimumDraftProbability.index])),
            sampling: sampling)
        try round.validate()
        return round
    }

    /// Writes the count, the cache, the step count and the payload words of `step` into
    /// `words`: its sampler, then its tokens.
    ///
    /// - Throws: The error of ``RemoteDecodeStep/validate()``, or
    ///   ``RemoteModelProtocolError/invalidCount(_:)`` for a top-k outside `Int32`.
    private static func write(_ step: RemoteDecodeStep, into words: inout [Int32]) throws {
        try step.validate()
        words[Word.count.rawValue] = Int32(step.tokens.count)
        write(step.cache.rawValue, into: &words, low: .cacheLow, high: .cacheHigh)
        words[decodeStepCountWord.rawValue] = Int32(step.stepCount)
        let tokenStart = headerWordCount + (try write(step.sampling, into: &words, at: 0))
        words.replaceSubrange(tokenStart ..< tokenStart + step.tokens.count, with: step.tokens)
    }

    /// The decode of the count, the cache, the step count and the payload words of `words`.
    ///
    /// - Throws: ``RemoteModelProtocolError/invalidCount(_:)`` for a count whose tokens do not
    ///   fit after the sampler, or the error of ``RemoteDecodeStep/validate()``.
    private static func decodeStep(of words: [Int32]) throws -> RemoteDecodeStep {
        let sampling = try Self.sampling(of: words, at: 0)
        let count = words[Word.count.rawValue]
        let tokenStart = headerWordCount + sampling.announcedWordCount
        guard count >= 0, tokenStart + Int(count) <= words.count else {
            throw RemoteModelProtocolError.invalidCount(count)
        }
        let step = RemoteDecodeStep(
            cache: RemoteCacheID(rawValue: read(words, low: .cacheLow, high: .cacheHigh)),
            tokens: Array(words[tokenStart ..< tokenStart + Int(count)]),
            stepCount: Int(words[decodeStepCountWord.rawValue]), sampling: sampling)
        try step.validate()
        return step
    }

    /// Writes `sampling` into `words` from the payload word `offset`: its fields, then its
    /// suppressed tokens.
    ///
    /// - Returns: The payload word after the sampler.
    /// - Throws: ``RemoteModelProtocolError/invalidCount(_:)`` for a top-k outside `Int32`, or
    ///   for suppressed tokens that do not fit the payload.
    private static func write(
        _ sampling: RemoteSampling, into words: inout [Int32], at offset: Int
    ) throws -> Int {
        let start = headerWordCount + offset
        let end = start + sampling.announcedWordCount
        guard let topK = Int32(exactly: sampling.topK) else {
            throw RemoteModelProtocolError.invalidCount(Int32(clamping: sampling.topK))
        }
        guard end <= words.count else {
            throw RemoteModelProtocolError.invalidCount(Int32(clamping: end))
        }
        let seed = halves(of: sampling.seed ?? 0)
        let draw = halves(of: sampling.drawIndex)
        let fields: [SamplingWord: Int32] = [
            .temperature: Int32(bitPattern: sampling.temperature.bitPattern),
            .topP: Int32(bitPattern: sampling.topP.bitPattern), .topK: topK,
            .minP: Int32(bitPattern: sampling.minP.bitPattern),
            .hasSeed: sampling.seed == nil ? 0 : 1, .seedLow: seed.low, .seedHigh: seed.high,
            .drawLow: draw.low, .drawHigh: draw.high,
            .suppressedCount: Int32(sampling.suppressedTokens.count),
        ]
        for (word, value) in fields {
            words[start + word.rawValue] = value
        }
        words.replaceSubrange(
            (start + samplingHeaderWordCount) ..< end, with: sampling.suppressedTokens)
        return offset + sampling.announcedWordCount
    }

    /// The sampler of `words` from the payload word `offset`.
    ///
    /// - Throws: ``RemoteModelProtocolError/invalidCount(_:)`` for a suppressed count that is
    ///   negative or does not fit the payload.
    private static func sampling(of words: [Int32], at offset: Int) throws -> RemoteSampling {
        let start = headerWordCount + offset
        let word = { (word: SamplingWord) in words[start + word.rawValue] }
        let float = { (field: SamplingWord) in Float(bitPattern: UInt32(bitPattern: word(field))) }
        let suppressedCount = word(.suppressedCount)
        let suppressedStart = start + samplingHeaderWordCount
        guard suppressedCount >= 0, suppressedStart + Int(suppressedCount) <= words.count else {
            throw RemoteModelProtocolError.invalidCount(suppressedCount)
        }
        return RemoteSampling(
            temperature: float(.temperature), topP: float(.topP), topK: Int(word(.topK)),
            minP: float(.minP),
            seed: word(.hasSeed) == 0 ? nil : value(low: word(.seedLow), high: word(.seedHigh)),
            suppressedTokens: Array(
                words[suppressedStart ..< suppressedStart + Int(suppressedCount)]),
            drawIndex: value(low: word(.drawLow), high: word(.drawHigh)))
    }

    /// Writes the bits and the payload words of `quantization` into `words`.
    ///
    /// - Throws: ``RemoteModelProtocolError/invalidCount(_:)`` with the offending value, clamped
    ///   to a word, for bits that are not positive or a value outside `0 ... Int32.max`.
    private static func write(
        _ quantization: RemoteKVCacheQuantization, into words: inout [Int32]
    ) throws {
        guard quantization.bits > 0 else {
            throw RemoteModelProtocolError.invalidCount(Int32(clamping: quantization.bits))
        }
        func word(_ value: Int) throws -> Int32 {
            guard let word = Int32(exactly: value), word >= 0 else {
                throw RemoteModelProtocolError.invalidCount(Int32(clamping: value))
            }
            return word
        }
        words[Word.count.rawValue] = try word(quantization.bits)
        words[QuantizationWord.groupSize.index] = try word(quantization.groupSize)
        words[QuantizationWord.compressionStart.index] = try word(quantization.compressionStart)
        words[QuantizationWord.compatibility.index] = quantization.compatibility.rawValue
    }

    /// The quantization of the count and the payload words of `words`, or nil for a count of
    /// zero bits.
    ///
    /// - Throws: ``RemoteModelProtocolError/invalidCount(_:)`` for a negative value, and
    ///   ``RemoteModelProtocolError/unknownCompatibility(_:)`` for a compatibility that names no
    ///   policy.
    private static func quantization(of words: [Int32]) throws -> RemoteKVCacheQuantization? {
        let bits = words[Word.count.rawValue]
        guard bits != 0 else { return nil }
        let values = [
            bits, words[QuantizationWord.groupSize.index],
            words[QuantizationWord.compressionStart.index],
        ]
        if let negative = values.first(where: { $0 < 0 }) {
            throw RemoteModelProtocolError.invalidCount(negative)
        }
        let compatibilityValue = words[QuantizationWord.compatibility.index]
        guard let compatibility = RemoteKVCacheCompatibility(rawValue: compatibilityValue) else {
            throw RemoteModelProtocolError.unknownCompatibility(compatibilityValue)
        }
        return RemoteKVCacheQuantization(
            bits: Int(bits), groupSize: Int(words[QuantizationWord.groupSize.index]),
            compressionStart: Int(words[QuantizationWord.compressionStart.index]),
            compatibility: compatibility)
    }

    /// The request of announce `words`.
    ///
    /// - Parameter words: The words of one announce.
    /// - Returns: The request.
    /// - Throws: ``RemoteModelProtocolError`` when the words have the wrong length or name no op.
    public static func decode(_ words: [Int32]) throws -> RemoteModelRequest {
        guard words.count == wordCount else {
            throw RemoteModelProtocolError.announceLength(words.count)
        }
        let word = { (word: Word) in words[word.rawValue] }
        let joined = { (low: Word, high: Word) in read(words, low: low, high: high) }
        guard let opcode = Opcode(rawValue: word(.opcode)) else {
            throw RemoteModelProtocolError.unknownOpcode(word(.opcode))
        }
        let cache = RemoteCacheID(rawValue: joined(.cacheLow, .cacheHigh))
        let count = word(.count)
        let op: RemoteModelOp
        switch opcode {
        case .describe: op = .describe
        case .begin: op = .begin
        case .end: op = .end
        case .newCache: op = .newCache(cache, quantization: try quantization(of: words))
        case .forward:
            guard (0 ... Int32(RemoteModelProtocol.maximumChunkTokenCount)).contains(count) else {
                throw RemoteModelProtocolError.invalidCount(count)
            }
            let scopeValue = (word(.flags) >> logitsScopeShift) & logitsScopeMask
            guard let scope = RemoteLogitsScope(rawValue: scopeValue) else {
                throw RemoteModelProtocolError.unknownLogitsScope(scopeValue)
            }
            let tokens = Array(words[headerWordCount ..< headerWordCount + Int(count)])
            op = .forward(tokens: tokens, cache: cache, logits: scope)
        case .trim:
            guard count >= 0 else { throw RemoteModelProtocolError.invalidCount(count) }
            op = .trim(cache, count: Int(count))
        case .copy:
            op = .copy(cache, into: RemoteCacheID(rawValue: joined(.targetLow, .targetHigh)))
        case .reset: op = .reset(cache)
        case .release: op = .release(cache)
        case .speculate: op = .speculate(try round(of: words))
        case .quantize: op = .quantize(cache)
        case .decode: op = .decode(try decodeStep(of: words))
        case .park: throw RemoteModelProtocolError.parkHasNoRequest
        }
        return RemoteModelRequest(
            requestID: RemoteRequestID(rawValue: joined(.requestLow, .requestHigh)),
            sequence: joined(.sequenceLow, .sequenceHigh), op: op)
    }

    /// The announce of a park in request `requestID`.
    ///
    /// - Parameter requestID: The open request.
    /// - Returns: ``wordCount`` words.
    public static func park(requestID: RemoteRequestID) -> [Int32] {
        var words = [Int32](repeating: 0, count: wordCount)
        words[Word.opcode.rawValue] = Opcode.park.rawValue
        write(requestID.rawValue, into: &words, low: .requestLow, high: .requestHigh)
        return words
    }

    /// Writes the halves of `value` into the words `low` and `high`.
    private static func write(_ value: UInt64, into words: inout [Int32], low: Word, high: Word) {
        let split = halves(of: value)
        words[low.rawValue] = split.low
        words[high.rawValue] = split.high
    }

    /// The low and the high half of `value`, each as the bits of a word.
    private static func halves(of value: UInt64) -> (low: Int32, high: Int32) {
        (
            Int32(bitPattern: UInt32(truncatingIfNeeded: value)),
            Int32(bitPattern: UInt32(truncatingIfNeeded: value >> halfWidth))
        )
    }

    /// The 64-bit value whose low and high halves are the bits of `low` and `high`.
    private static func value(low: Int32, high: Int32) -> UInt64 {
        UInt64(UInt32(bitPattern: low)) | UInt64(UInt32(bitPattern: high)) << halfWidth
    }

    /// The request a park names, or nil when `words` are no park.
    ///
    /// - Parameter words: The words of one announce.
    /// - Returns: The request id of a park, else nil.
    public static func parkedRequestID(_ words: [Int32]) -> RemoteRequestID? {
        guard isPark(words), words.count == wordCount else { return nil }
        return RemoteRequestID(rawValue: read(words, low: .requestLow, high: .requestHigh))
    }

    /// The 64-bit value whose halves the words `low` and `high` hold.
    private static func read(_ words: [Int32], low: Word, high: Word) -> UInt64 {
        value(low: words[low.rawValue], high: words[high.rawValue])
    }

    /// Whether announce `words` are a park, which tells each rank other than rank 0 to leave
    /// the loop until the next op.
    ///
    /// - Parameter words: The words of one announce.
    /// - Returns: `true` for a park.
    public static func isPark(_ words: [Int32]) -> Bool {
        words.indices.contains(Word.opcode.rawValue)
            && words[Word.opcode.rawValue] == Opcode.park.rawValue
    }

    /// Sums announce words across `group`, as every rank does before each op.
    ///
    /// Rank 0 passes the words of its op, and every other rank passes nil, which stands for
    /// zeros. Every rank gets the words of rank 0. The sum runs on the CPU stream, where the
    /// ring and JACCL backends communicate. Every rank must call this the same number of times,
    /// in the same order.
    ///
    /// - Parameters:
    ///   - words: The words of the op on rank 0, or nil on every other rank.
    ///   - group: The group of the ranks.
    /// - Returns: The words of rank 0.
    /// - Throws: ``RemoteModelProtocolError/announceLength(_:)`` for words of another length
    ///   than ``wordCount``, or the error of the communication.
    public static func exchange(_ words: [Int32]?, group: MLXDistributed.Group) throws -> [Int32] {
        let local = words ?? RemoteDraftExchange.zeroWordValues(wordCount)
        guard local.count == wordCount else {
            throw RemoteModelProtocolError.announceLength(local.count)
        }
        return try sum(local, group: group)
    }

    /// Sums `words` across `group` with one all-sum, and gives the sum to every rank.
    ///
    /// - Parameters:
    ///   - words: The words of this rank. Every rank passes as many.
    ///   - group: The group of the ranks.
    /// - Returns: The sum of the words of every rank.
    /// - Throws: The error of the communication.
    static func sum(_ words: [Int32], group: MLXDistributed.Group) throws -> [Int32] {
        try withError {
            let summed = MLXDistributed.allSum(MLXArray(words), group: group)
            try checkedEval(summed)
            return summed.asArray(Int32.self)
        }
    }

    /// Whether announce `words` raise the stop flag, which tells each rank to leave the loop of
    /// the current request.
    ///
    /// - Parameter words: The words of one announce.
    /// - Returns: `true` when the stop flag is set.
    public static func stopsLoop(_ words: [Int32]) -> Bool {
        words.indices.contains(Word.flags.rawValue)
            && words[Word.flags.rawValue] & stopFlag != 0
    }
}

extension RemoteOpAnnouncement.PayloadWord {

    /// The index of this word in the announce words.
    fileprivate var index: Int { RemoteOpAnnouncement.headerWordCount + rawValue }
}
