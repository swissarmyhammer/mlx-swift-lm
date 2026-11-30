// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The heads of a `qwen4_exp` full attention layer that each process of a group keeps.
///
/// The query projection holds the queries and the output gate of each head side by side, so a
/// split of its rows keeps both halves of each head together. The QSA indexer reads the whole
/// residual stream with its one key head and stays whole on every process, so every process
/// picks the same keys.
struct Qwen4ExpAttentionShares: Equatable {

    /// The query heads of each process.
    let attentionHeads: Int

    /// The key and value heads of each process.
    let kvHeads: Int
}

extension Qwen4ExpAttentionShares {

    /// - Parameters:
    ///   - configuration: The sizes of the unsharded attention.
    ///   - groupSize: The number of processes.
    /// - Throws: ``TensorParallelShardingError/indivisible(quantity:count:groupSize:)`` when a
    ///   head count does not split.
    init(configuration: Qwen4ExpAttentionConfiguration, groupSize: Int) throws {
        self.init(
            attentionHeads: try TensorParallel.share(
                of: configuration.attentionHeads, named: "attentionHeads", across: groupSize),
            kvHeads: try TensorParallel.share(
                of: configuration.kvHeads, named: "kvHeads", across: groupSize))
    }
}

extension Qwen4ExpAttention {

    /// The projections whose rows split by head: the query projection (queries and gate), and
    /// the key and value projections. The output projection splits its inputs; the norms and
    /// the indexer stay whole.
    static let headSplits: [String: TensorParallel.Split] = Dictionary(
        uniqueKeysWithValues: ["q_proj", "k_proj", "v_proj"].map {
            ($0, TensorParallel.Split(axis: 0, segments: .count(1)))
        })
}

/// The rows of one head table of a `qwen4_exp` n-gram embedding that a tensor-parallel process
/// holds, in the rows of the concatenation of every head table.
struct Qwen4ExpNGramRowWindow: Equatable, Sendable {

    /// The first row; for a window of no rows, the edge of the head table nearest the rows of
    /// the process.
    let start: Int

    /// The rows.
    let count: Int
}

/// The rows of the n-gram tables of a `qwen4_exp` PLE layer that each process of a group keeps.
///
/// The checkpoint stores the concatenation of the head tables as `split_ngram_parts` equal row
/// shards, the last padded. Process `r` of `W` keeps shards `[r·n/W, (r+1)·n/W)`, so a head
/// table can straddle the edge of two processes; each process keeps the rows of each head that
/// its shards hold.
struct Qwen4ExpNGramShardPlan {

    /// The rows of each shard: the rows of every head over the shards, rounded up.
    let shardRows: Int

    /// The rows of the shards of one process.
    private let rowsPerProcess: Int

    /// The first row of each head table in the concatenation.
    private let headOffsets: [Int]

    /// The rows of each head table.
    private let headSizes: [Int]

    /// - Parameters:
    ///   - hasher: The hash of the PLE layer, whose head tables the shards hold.
    ///   - shardCount: `split_ngram_parts`: the shards of the checkpoint.
    ///   - groupSize: The number of processes.
    /// - Throws: ``TensorParallelShardingError/indivisible(quantity:count:groupSize:)`` when
    ///   the shards do not split.
    init(hasher: Qwen4ExpNGramHasher, shardCount: Int, groupSize: Int) throws {
        let shardsPerProcess = try TensorParallel.share(
            of: shardCount, named: "split_ngram_parts", across: groupSize)
        let rows = hasher.headVocabularySizes.reduce(0, +)
        shardRows = (rows + shardCount - 1) / shardCount
        rowsPerProcess = shardsPerProcess * shardRows
        headOffsets = hasher.headOffsets
        headSizes = hasher.headVocabularySizes
    }

    /// The rows of each head table that process `rank` keeps.
    ///
    /// - Parameter rank: The process.
    /// - Returns: One window per head, in head order.
    func windows(rank: Int) -> [Qwen4ExpNGramRowWindow] {
        let first = rank * rowsPerProcess
        let end = first + rowsPerProcess
        return zip(headOffsets, headSizes).map { offset, size in
            let start = min(max(offset, first), offset + size)
            let stop = max(min(offset + size, end), start)
            return Qwen4ExpNGramRowWindow(start: start, count: stop - start)
        }
    }
}
