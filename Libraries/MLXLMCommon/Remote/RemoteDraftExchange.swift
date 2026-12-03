// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// Hands the drafts of rank 0 to every rank, inside a ``RemoteModelOp/speculate(_:)`` round, and
/// the token rank 0 sampled to every rank, inside a ``RemoteModelOp/decode(_:)``.
///
/// Rank 0 drafts after the announce of the round, thus the other ranks learn the drafts from one
/// more all-sum: rank 0 passes the words of its drafts and every other rank passes nil, which
/// stands for zeros. Every rank gets the words of rank 0. Each rank of a round calls the exchange
/// once, with the same word count, or none calls it. Each rank of a decode of `n` steps calls it
/// `n - 1` times, once before it feeds each sampled token, with the words of a round of one
/// draft.
///
/// A round reads its drafts on the host (``Exchange``). A decode passes the token of a step as
/// an array its graph computes (``ArrayExchange``), so that the sum joins the graph of the next
/// step, as a sharded layer sums its partial results inside the forward pass, and no rank waits
/// on the host between two steps.
///
/// The words are the number of drafts, then the drafts, then zeros: ``wordCount(draftLimit:)``
/// words.
public struct RemoteDraftExchange {

    /// Sums the words of rank 0, or nil on another rank, across the ranks: given the words and
    /// their count, it gives the words of rank 0.
    public typealias Exchange = (_ words: [Int32]?, _ wordCount: Int) throws -> [Int32]

    /// Sums the words of rank 0, or nil on another rank, across the ranks, as arrays: given the
    /// `int32` words, shape `[wordCount]`, and their count, it gives the words of rank 0, an
    /// array the caller evaluates.
    public typealias ArrayExchange = (_ words: MLXArray?, _ wordCount: Int) throws -> MLXArray

    /// The exchange on the host.
    private let exchange: Exchange

    /// The exchange of arrays.
    private let arrayExchange: ArrayExchange

    /// Makes an exchange of `exchange`, which also exchanges arrays: it reads them on the host,
    /// thus a decode that runs it waits on the host at each step.
    ///
    /// - Parameter exchange: Gives the words of rank 0 to each rank.
    public init(_ exchange: @escaping Exchange) {
        self.init(exchange) { words, wordCount in
            MLXArray(try exchange(words?.asArray(Int32.self), wordCount))
        }
    }

    /// Makes an exchange of `exchange` on the host and of `arrays` for arrays.
    ///
    /// - Parameters:
    ///   - exchange: Gives the words of rank 0 to each rank.
    ///   - arrays: Gives the words of rank 0 to each rank as an array, the same words
    ///     `exchange` gives.
    public init(_ exchange: @escaping Exchange, arrays: @escaping ArrayExchange) {
        self.exchange = exchange
        self.arrayExchange = arrays
    }

    /// The exchange of a worker that runs the whole model on one rank: the words stay as they
    /// are.
    public static var alone: RemoteDraftExchange {
        RemoteDraftExchange(
            { words, wordCount in words ?? zeroWordValues(wordCount) },
            arrays: { words, wordCount in words ?? zeroWords(wordCount) })
    }

    /// The exchange over `group`: one all-sum, as ``RemoteOpAnnouncement/exchange(_:group:)``
    /// sums an announce. The exchange of arrays adds the all-sum to the graph of its words.
    ///
    /// - Parameter group: The group of the ranks.
    /// - Returns: The exchange.
    public static func group(_ group: MLXDistributed.Group) -> RemoteDraftExchange {
        RemoteDraftExchange(
            { words, wordCount in
                try RemoteOpAnnouncement.sum(words ?? zeroWordValues(wordCount), group: group)
            },
            arrays: { words, wordCount in
                MLXDistributed.allSum(words ?? zeroWords(wordCount), group: group)
            })
    }

    /// The words of a rank other than 0, which an array exchange sums: `wordCount` zeros.
    ///
    /// - Parameter wordCount: The word count.
    /// - Returns: The `int32` zeros, shape `[wordCount]`.
    package static func zeroWords(_ wordCount: Int) -> MLXArray {
        MLXArray.zeros([wordCount], type: Int32.self)
    }

    /// The words of a rank other than 0, which a host exchange or an announce sums: `wordCount`
    /// zeros.
    ///
    /// - Parameter wordCount: The word count.
    /// - Returns: The zeros.
    package static func zeroWordValues(_ wordCount: Int) -> [Int32] {
        [Int32](repeating: 0, count: wordCount)
    }

    /// The error of exchanged words that do not hold the drafts or the token of their op.
    ///
    /// - Parameter words: The words.
    /// - Returns: ``RemoteModelExecutorError/draftWords(count:)`` with the count word, or -1 for
    ///   no words.
    private static func draftWordsError(_ words: [Int32]) -> RemoteModelExecutorError {
        .draftWords(count: words.first.map(Int.init) ?? -1)
    }

    /// The words of the drafts of a round of at most `draftLimit` drafts.
    ///
    /// - Parameter draftLimit: The most drafts of the round.
    /// - Returns: The word count.
    static func wordCount(draftLimit: Int) -> Int {
        draftLimit + 1
    }

    /// The drafts of rank 0 on every rank: rank 0 passes its drafts, any other rank nil.
    ///
    /// - Parameters:
    ///   - drafts: The drafts of rank 0, or nil on another rank.
    ///   - draftLimit: The most drafts of the round.
    /// - Returns: The drafts of rank 0.
    /// - Throws: The error of the exchange, or ``RemoteModelExecutorError/draftWords(count:)``
    ///   for words that do not hold at most `draftLimit` drafts.
    func drafts(_ drafts: [Int32]?, draftLimit: Int) throws -> [Int32] {
        let wordCount = Self.wordCount(draftLimit: draftLimit)
        let local = drafts.map { drafts in
            [Int32(drafts.count)] + drafts
                + [Int32](repeating: 0, count: wordCount - 1 - drafts.count)
        }
        let words = try exchange(local, wordCount)
        guard words.count == wordCount, let count = words.first.map(Int.init),
            (0 ... draftLimit).contains(count)
        else {
            throw Self.draftWordsError(words)
        }
        return Array(words[1 ..< 1 + count])
    }

    /// The words of a round of one draft: the token count, then the token.
    private static let sampledTokenWordCount = wordCount(draftLimit: 1)

    /// The place of the token in the words of a decode step.
    private static let sampledTokenWord = 1

    /// The words that hand the token rank 0 sampled at a step of a ``RemoteModelOp/decode(_:)``
    /// to every rank, as an array the graph of the next step reads: rank 0 passes its token,
    /// any other rank nil. The words are those of a round of one draft. Nothing waits on the
    /// host here unless the exchange reads the words on the host.
    ///
    /// - Parameter token: The token of rank 0, shape `[1]`, or nil on another rank.
    /// - Returns: The summed words, shape `[2]`: ``sampledToken(in:)`` reads the token, and
    ///   ``checkSampledToken(words:)`` checks them once they are evaluated.
    /// - Throws: The error of the exchange.
    func sampledTokenWords(_ token: MLXArray?) throws -> MLXArray {
        let local = token.map { token in
            concatenated([MLXArray([Int32(1)]), token.reshaped(1).asType(.int32)])
        }
        return try arrayExchange(local, Self.sampledTokenWordCount)
    }

    /// The token of the summed words of a decode step, as the input of the next step.
    ///
    /// - Parameter words: The words of ``sampledTokenWords(_:)``.
    /// - Returns: The token, shape `[1, 1]`.
    static func sampledToken(in words: MLXArray) -> MLXArray {
        words[sampledTokenWord ..< sampledTokenWord + 1].reshaped(1, 1)
    }

    /// Checks evaluated words of a decode step: they hold one token.
    ///
    /// - Parameter words: The evaluated words of ``sampledTokenWords(_:)``.
    /// - Throws: ``RemoteModelExecutorError/draftWords(count:)`` for words that do not hold one
    ///   token.
    static func checkSampledToken(words: MLXArray) throws {
        let values = words.asArray(Int32.self)
        guard values.count == sampledTokenWordCount, values.first == 1 else {
            throw Self.draftWordsError(values)
        }
    }
}
