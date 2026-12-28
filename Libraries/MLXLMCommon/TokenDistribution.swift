// Copyright © 2026 Apple Inc.

import MLX
import MLXNN

/// The normalized distribution a sampler draws the next token of each row from.
///
/// A top-k filter leaves a few candidates of a large vocabulary, and the distribution then holds
/// those candidates alone. A draw, a lookup and a residual cost what the candidates cost, not
/// what the vocabulary costs.
public struct TokenDistribution {

    /// The tokens of the vocabulary.
    private let vocabularySize: Int

    /// The candidates of each row, shape `[..., candidates]`, or `nil` when they are the
    /// vocabulary in its own order.
    private var tokens: MLXArray?

    /// The log-probability of each candidate, `-inf` for one a filter rejected.
    private var values: MLXArray

    /// The distribution that gives every token of the vocabulary its log-probability.
    ///
    /// - Parameter logProbabilities: Normalized log-probabilities, shape `[..., vocabulary]`.
    init(logProbabilities: MLXArray) {
        vocabularySize = logProbabilities.dim(-1)
        values = logProbabilities
    }

    /// The log-probability of every token of the vocabulary, shape `[..., vocabulary]`.
    public var logProbabilities: MLXArray {
        guard let tokens else { return values }
        return putAlong(
            MLXArray.full(
                Array(values.shape.dropLast()) + [vocabularySize],
                values: MLXArray(-Float.infinity), dtype: values.dtype),
            tokens, values: values, axis: -1)
    }

    /// The log-probability of each of `queried`, `-inf` for a token that is no candidate.
    ///
    /// A few tokens are compared with a few candidates. Many of both, as top-p without top-k
    /// leaves, would make more pairs than the vocabulary has tokens, and are looked up in the row
    /// of the vocabulary.
    ///
    /// - Parameter queried: Tokens of each row, shape `[..., n]`.
    /// - Returns: The log-probabilities, of the shape of `queried`.
    func logProbabilities(of queried: MLXArray) -> MLXArray {
        guard let tokens, queried.dim(-1) * tokens.dim(-1) <= vocabularySize else {
            return takeAlong(logProbabilities, queried, axis: -1)
        }
        let isQueried =
            queried.expandedDimensions(axis: -1) .== tokens.expandedDimensions(axis: -2)
        return MLX.where(isQueried, values.expandedDimensions(axis: -2), -Float.infinity)
            .max(axis: -1)
    }

    /// Draws one token of each row. The caller sets the random state.
    func draw() -> MLXArray {
        let choice = categorical(values)
        guard let tokens else { return choice }
        return takeAlong(tokens, choice.expandedDimensions(axis: -1), axis: -1)
            .squeezed(axis: -1)
    }
}

// MARK: - Filters

extension TokenDistribution {

    /// Keeps the `count` most likely candidates of each row, in no order.
    mutating func keepMostLikely(_ count: Int) {
        guard count < values.dim(-1) else { return }
        keep(indicesOfLargest(count, in: values))
    }

    /// Keeps the most likely candidates of each row up to the one whose probability brings their
    /// sum to `mass`.
    mutating func keepNucleus(of mass: MLXArray) {
        keep(argSort(-values, axis: -1))
        let probabilities = exp(values)
        let moreLikely = cumsum(probabilities, axis: -1) - probabilities
        reject(where: moreLikely .>= mass)
    }

    /// Rejects the candidates less likely than `ratio` times the most likely one of their row.
    mutating func rejectUnlikely(below ratio: MLXArray) {
        reject(where: values .< values.max(axis: -1, keepDims: true) + log(ratio))
    }

    /// Scales the log-probabilities by `temperature` and normalizes what the filters left.
    mutating func normalize(temperature: MLXArray) {
        values = logSoftmax(scaledByTemperature(values, temperature: temperature))
    }

    /// Keeps the candidates at `positions`, in that order.
    private mutating func keep(_ positions: MLXArray) {
        tokens = tokens.map { takeAlong($0, positions, axis: -1) } ?? positions
        values = takeAlong(values, positions, axis: -1)
    }

    /// Rejects the candidates where `rejected` is true.
    private mutating func reject(where rejected: MLXArray) {
        values = MLX.where(rejected, -Float.infinity, values)
    }
}

// MARK: - Speculative sampling

extension TokenDistribution {

    /// The rows `rows` names of a distribution of shape `[rows, vocabulary]`.
    subscript(rows: MLXArray) -> TokenDistribution {
        mapRows { $0[rows] }
    }

    /// The rows of a distribution of shape `[rows, vocabulary]` before `end`.
    subscript(rows: PartialRangeUpTo<Int>) -> TokenDistribution {
        mapRows { $0[rows] }
    }

    /// The distribution of the rows `transform` makes of the rows of the candidates and of their
    /// log-probabilities.
    private func mapRows(_ transform: (MLXArray) -> MLXArray) -> TokenDistribution {
        var mapped = self
        mapped.tokens = tokens.map(transform)
        mapped.values = transform(values)
        return mapped
    }

    /// This distribution of shape `[rows, vocabulary]` and one row more, which gives every token
    /// the probability zero.
    func appendingImpossibleRow() -> TokenDistribution {
        var appended = self
        appended.tokens = tokens.map {
            concatenated([$0, MLXArray.zeros([1, $0.dim(-1)], dtype: $0.dtype)])
        }
        appended.values = concatenated([
            values,
            MLXArray.full(
                [1, values.dim(-1)], values: MLXArray(-Float.infinity), dtype: values.dtype),
        ])
        return appended
    }

    /// The normalized residual `max(p - q, 0)` of each row, `p` being this distribution: what
    /// remains to sample from after a draft of `q` was rejected. When finite-precision
    /// arithmetic collapses the residual mass of a row, `p` is the stable limiting fallback.
    ///
    /// - Parameter q: The distribution the draft was sampled from.
    /// - Returns: The residual, over the candidates of `p`.
    func residual(subtracting q: TokenDistribution) -> TokenDistribution {
        let subtracted = tokens.map(q.logProbabilities(of:)) ?? q.logProbabilities
        let excess = maximum(exp(values) - exp(subtracted), MLXArray(Float(0)))
        let mass = excess.sum(axis: -1, keepDims: true)
        var residual = self
        residual.values = MLX.where(
            mass .> Self.residualMassFloor,
            log(excess / maximum(mass, MLXArray(Self.residualMassFloor))), values)
        return residual
    }

    /// The residual mass below which `max(p - q, 0)` counts as collapsed.
    private static let residualMassFloor: Float = 1e-7
}

// MARK: - Selection

/// The positions of the `count` largest values of each row, in no order.
///
/// MLX partitions a row by sorting all of it. Over a large vocabulary this sorts two short rows
/// instead: the maxima of blocks of ``selectionBlock`` values, and the values of the best
/// `count` blocks. Each of the `count` largest values is at most the maximum of its block, and
/// they lie in at most `count` blocks, thus the best blocks hold them all.
///
/// - Parameters:
///   - count: The values to select, fewer than a row holds.
///   - values: The rows, shape `[..., n]`.
/// - Returns: The positions, shape `[..., count]`.
func indicesOfLargest(_ count: Int, in values: MLXArray) -> MLXArray {
    let length = values.dim(-1)
    let blocks = (length + selectionBlock - 1) / selectionBlock
    guard count < blocks, count * selectionBlock < length else {
        return argPartition(-values, kth: count - 1, axis: -1)[.ellipsis, ..<count]
    }
    var widths = Array(repeating: IntOrPair(0), count: values.ndim)
    widths[values.ndim - 1] = IntOrPair((0, blocks * selectionBlock - length))
    let blocked = padded(
        values, widths: widths, value: MLXArray(-Float.infinity).asType(values.dtype)
    )
    .reshaped(Array(values.shape.dropLast()) + [blocks, selectionBlock])
    let bestBlocks = indicesOfLargest(count, in: blocked.max(axis: -1))
    let candidates = takeAlong(blocked, bestBlocks.expandedDimensions(axis: -1), axis: -2)
        .flattened(start: -2)
    let best = indicesOfLargest(count, in: candidates)
    return takeAlong(bestBlocks, best.floorDivide(selectionBlock), axis: -1) * selectionBlock
        + best % selectionBlock
}

/// The values of one block of ``indicesOfLargest(_:in:)``.
private let selectionBlock = 128
