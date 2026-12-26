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
/// The checkpoint stores the concatenation of the head tables, padded to a multiple of
/// `make_ngram_vocab_size_divisible_by` rows, as `split_ngram_parts` equal row shards. Process `r` of `W` keeps shards `[r·n/W, (r+1)·n/W)`, so a head
/// table can straddle the edge of two processes; each process keeps the rows of each head that
/// its shards hold.
struct Qwen4ExpNGramShardPlan {

    /// The rows of each shard: the padded rows of every head over the shards, rounded up.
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
    ///   - paddingMultiple: `make_ngram_vocab_size_divisible_by`.
    ///   - groupSize: The number of processes.
    /// - Throws: ``TensorParallelShardingError/indivisible(quantity:count:groupSize:)`` when
    ///   the shards do not split.
    init(
        hasher: Qwen4ExpNGramHasher, shardCount: Int, paddingMultiple: Int = 1, groupSize: Int
    ) throws {
        let shardsPerProcess = try TensorParallel.share(
            of: shardCount, named: "split_ngram_parts", across: groupSize)
        shardRows = Self.shardRows(
            of: hasher, shardCount: shardCount, paddingMultiple: paddingMultiple)
        rowsPerProcess = shardsPerProcess * shardRows
        headOffsets = hasher.headOffsets
        headSizes = hasher.headVocabularySizes
    }

    /// The rows of each of `shardCount` equal shards of the head tables of `hasher`: the rows
    /// of every head, rounded up to `paddingMultiple`, over the shards, rounded up, the last
    /// shard padded.
    ///
    /// - Parameters:
    ///   - hasher: The hash of the PLE layer.
    ///   - shardCount: `split_ngram_parts`.
    ///   - paddingMultiple: `make_ngram_vocab_size_divisible_by`.
    static func shardRows(
        of hasher: Qwen4ExpNGramHasher, shardCount: Int, paddingMultiple: Int = 1
    ) -> Int {
        let multiple = max(paddingMultiple, 1)
        let rows = hasher.headVocabularySizes.reduce(0, +)
        let padded = (rows + multiple - 1) / multiple * multiple
        return (padded + shardCount - 1) / shardCount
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

/// Where a tensor of a `qwen4_exp` model goes in a tensor-parallel split.
enum Qwen4ExpTensorPlacement: Equatable, Sendable {
    /// Every process keeps the whole tensor.
    case whole
    /// Each process keeps a share of the heads, of the inner width or of the inputs.
    case split
    /// Each process keeps the rows of the n-gram tables that its checkpoint shards hold.
    case ngramShards
}

/// The share of a `qwen4_exp` model that each process of a group keeps.
///
/// Each process keeps whole heads of every QSA attention layer (``Qwen4ExpAttentionShares``)
/// and of every gated delta net, a slice of the inner width of every expert and of the shared
/// expert, and the rows of the n-gram tables of each PLE layer that its `split_ngram_parts`
/// shards hold. The norms, the router and the shared expert gate, the hyper connections, the
/// QSA indexer, the rest of the PLE, the embedding and the LM head stay whole.
struct Qwen4ExpTensorParallelPlan {

    /// The number of processes.
    let groupSize: Int

    /// The heads of each QSA attention layer of each process.
    let attention: Qwen4ExpAttentionShares

    /// The gated delta key heads of each process.
    let linearKeyHeads: Int

    /// The gated delta value heads of each process.
    let linearValueHeads: Int

    /// The q, k and v parts of the gated delta input projection and of its conv, each of which
    /// splits by head on its own.
    let gatedDeltaInputSegments: Segments

    /// `split_ngram_parts`, or `nil` for a model without a PLE layer.
    private let ngramShardCount: Int?

    /// `make_ngram_vocab_size_divisible_by`.
    private let ngramPaddingMultiple: Int

    /// The tables of a PLE layer that split by shard, relative to the decoder layer.
    static let ngramTablesPath = "ple.ple_embedding.ngram_embedding"

    /// The feature a PLE without `split_ngram_parts` lacks.
    private static let missingShardCount = "a PLE n-gram embedding without split_ngram_parts"

    /// - Parameters:
    ///   - configuration: The configuration of the unsharded model.
    ///   - groupSize: The number of processes.
    /// - Throws: ``TensorParallelShardingError/indivisible(quantity:count:groupSize:)`` when a
    ///   count does not split, or ``TensorParallelShardingError/unsupported(feature:)`` for a PLE
    ///   whose config does not state `split_ngram_parts`.
    init(configuration: Qwen4ExpTextConfiguration, groupSize: Int) throws {
        self.groupSize = groupSize
        attention = try Qwen4ExpAttentionShares(
            configuration: configuration.attentionConfiguration, groupSize: groupSize)
        linearKeyHeads = try TensorParallel.share(
            of: configuration.linearKeyHeads, named: "linearNumKeyHeads", across: groupSize)
        linearValueHeads = try TensorParallel.share(
            of: configuration.linearValueHeads, named: "linearNumValueHeads", across: groupSize)
        let widths: KeyValuePairs<String, Int> = [
            "moeIntermediateSize": configuration.moeIntermediateSize,
            "sharedExpertIntermediateSize": configuration.sharedExpertIntermediateSize,
        ]
        for (quantity, width) in widths {
            _ = try TensorParallel.share(of: width, named: quantity, across: groupSize)
        }
        let keyDim = configuration.linearKeyHeads * configuration.linearKeyHeadDim
        gatedDeltaInputSegments = .indices([keyDim, Qwen4ExpGatedDeltaNet.queryKeyParts * keyDim])
        ngramShardCount = try Self.ngramShardCount(of: configuration, groupSize: groupSize)
        ngramPaddingMultiple = configuration.ngramVocabularyPaddingMultiple
    }

    /// `split_ngram_parts` of `configuration` after a check that it splits, or `nil` without a
    /// PLE layer.
    private static func ngramShardCount(
        of configuration: Qwen4ExpTextConfiguration, groupSize: Int
    ) throws -> Int? {
        guard !configuration.pleLayerIds.isEmpty else { return nil }
        guard let count = configuration.ngramShardCount else {
            throw TensorParallelShardingError.unsupported(feature: missingShardCount)
        }
        _ = try TensorParallel.share(of: count, named: "split_ngram_parts", across: groupSize)
        return count
    }

    /// The rows of the n-gram tables of the PLE layer of `hasher` that each process keeps.
    ///
    /// - Throws: ``TensorParallelShardingError/unsupported(feature:)`` for a model without a PLE
    ///   layer.
    func ngramPlan(hasher: Qwen4ExpNGramHasher) throws -> Qwen4ExpNGramShardPlan {
        guard let ngramShardCount else {
            throw TensorParallelShardingError.unsupported(feature: Self.missingShardCount)
        }
        return try Qwen4ExpNGramShardPlan(
            hasher: hasher, shardCount: ngramShardCount, paddingMultiple: ngramPaddingMultiple,
            groupSize: groupSize)
    }

    /// The splits of the parameters of a gated delta net that split in place, by key: the rows
    /// of its input projections and its per-head parameters. Its conv and its output projection
    /// split into new modules.
    var gatedDeltaSplits: [String: TensorParallel.Split] {
        let byHead = TensorParallel.Split(axis: 0, segments: .count(1))
        return [
            "in_proj_qkv": TensorParallel.Split(axis: 0, segments: gatedDeltaInputSegments),
            "in_proj_z": byHead, "in_proj_b": byHead, "in_proj_a": byHead, "dt_bias": byHead,
            "A_log": byHead,
        ]
    }

    /// The splits of the parameters of an MoE block that split in place: the inner width of
    /// every expert, and the rows of the gate and up projections of the shared expert. The down
    /// projection of the shared expert splits into an input shard; the router and the shared
    /// expert gate stay whole.
    static let expertBlockSplits: [String: TensorParallel.Split] = Qwen35TensorParallelPlan
        .expertSplits.merging(
            ["shared_expert.gate_proj", "shared_expert.up_proj"].map {
                ($0, TensorParallel.Split(axis: 0, segments: .count(1)))
            }
        ) { $1 }

    /// The splits of the parameters of a decoder layer of `kind` that split in place, by path
    /// relative to the layer.
    func layerSplits(_ kind: Qwen4ExpLayerKind) -> [String: TensorParallel.Split] {
        let mixer: (prefix: String, splits: [String: TensorParallel.Split]) =
            switch kind {
            case .fullAttention: ("self_attn", Qwen4ExpAttention.headSplits)
            case .linearAttention: ("linear_attn", gatedDeltaSplits)
            }
        let prefixed = { (prefix: String, splits: [String: TensorParallel.Split]) in
            splits.map { ("\(prefix).\($0.key)", $0.value) }
        }
        return Dictionary(
            uniqueKeysWithValues: prefixed(mixer.prefix, mixer.splits)
                + prefixed("mlp", Self.expertBlockSplits))
    }

    /// The modules of a decoder layer of `kind` that split into new modules, by path relative to
    /// the layer: the output projection of the token mixer and the conv of a gated delta net,
    /// whose inputs or channels split, and the down projection of the shared expert.
    static func replacedModules(_ kind: Qwen4ExpLayerKind) -> [String] {
        let mixer =
            switch kind {
            case .fullAttention: ["self_attn.o_proj"]
            case .linearAttention: ["linear_attn.out_proj", "linear_attn.conv1d"]
            }
        return mixer + ["mlp.shared_expert.down_proj"]
    }

    /// Where the tensor at `path` of a decoder layer of `kind` goes.
    ///
    /// - Parameters:
    ///   - path: The path of the tensor relative to the decoder layer, such as
    ///     `self_attn.q_proj.weight`.
    ///   - kind: The token mixer of the layer.
    func placement(ofLayerTensor path: String, kind: Qwen4ExpLayerKind) -> Qwen4ExpTensorPlacement {
        if path.hasPrefix("\(Self.ngramTablesPath).") {
            return .ngramShards
        }
        let splitsInPlace = TensorParallel.split(of: path, in: layerSplits(kind)) != nil
        let splitsIntoModule = Self.replacedModules(kind).contains { path.hasPrefix("\($0).") }
        return splitsInPlace || splitsIntoModule ? .split : .whole
    }
}

extension Qwen4ExpGatedDeltaNet {

    /// Takes the head counts of one process of a tensor-parallel group, whose projections, conv
    /// and per-head parameters keep the channels of its heads.
    ///
    /// - Parameter plan: The plan of the model.
    func adoptShardedHeads(from plan: Qwen4ExpTensorParallelPlan) {
        keyHeads = plan.linearKeyHeads
        valueHeads = plan.linearValueHeads
    }
}

/// The modules that replace parts of one `qwen4_exp` decoder layer, made before anything
/// changes.
struct Qwen4ExpLayerShards {

    /// The children of the attention or of the gated delta net to replace, by key: the output
    /// projection, and the conv of a gated delta net.
    let mixer: [String: Module]

    /// The input shard of the down projection of the shared expert, whose output the MoE block
    /// sums with the routed experts.
    let sharedExpertDown: Linear

    /// The rows of each n-gram head table that this process keeps, or `nil` for a layer
    /// without a PLE, or whose PLE reads its tables from the mapped checkpoint: every process
    /// then reads the rows it needs from its own files, with no all-sum.
    let ngramWindows: [Qwen4ExpNGramRowWindow]?
}

extension Qwen4ExpDecoderLayer {

    /// The path of the experts of the MoE block.
    private static let expertsPath = "mlp.switch_mlp"

    /// The path of the shared expert of the MoE block.
    private static let sharedExpertPath = "mlp.shared_expert"

    /// The replacements of this layer for one process of `group`.
    ///
    /// It also checks every projection that ``shard(_:with:group:)`` splits in place, so a layer
    /// that cannot split throws before any layer changes.
    ///
    /// - Parameters:
    ///   - plan: The plan of the model.
    ///   - group: The group to split across.
    func makeShards(
        _ plan: Qwen4ExpTensorParallelPlan, group: MLXDistributed.Group
    ) throws -> Qwen4ExpLayerShards {
        let projections = try splitProjections(plan)
        try projections.requireStockRowProjections()
        try projections.requireWholeShares(across: plan.groupSize)
        try TensorParallel.requireStockExperts(mlp.switchMLP, at: Self.expertsPath)
        try TensorParallel.requireWholeExpertShares(
            of: mlp.switchMLP, at: Self.expertsPath, across: plan.groupSize)
        let sharedExpertDown = try TensorParallel.makeInputShard(
            mlp.sharedExpert.downProj, at: "\(Self.sharedExpertPath).down_proj", group: group)
        let rank = try group.rank
        let ngramWindows = try ple.flatMap { ple in
            ple.pleEmbedding.mappedTables == nil
                ? try plan.ngramPlan(hasher: ple.pleEmbedding.hasher).windows(rank: rank) : nil
        }
        return Qwen4ExpLayerShards(
            mixer: try makeMixerShards(plan, group: group), sharedExpertDown: sharedExpertDown,
            ngramWindows: ngramWindows)
    }

    /// The output projection of the token mixer, whose inputs split, and the conv of a gated
    /// delta net, whose channels split, by key in the mixer.
    private func makeMixerShards(
        _ plan: Qwen4ExpTensorParallelPlan, group: MLXDistributed.Group
    ) throws -> [String: Module] {
        if let selfAttn {
            return [
                "o_proj": try TensorParallel.makeShardedToAll(
                    selfAttn.oProj, at: "self_attn.o_proj", group: group)
            ]
        }
        let gatedDelta = try gatedDeltaNet()
        return [
            "out_proj": try TensorParallel.makeShardedToAll(
                gatedDelta.outProj, at: "linear_attn.out_proj", group: group),
            "conv1d": try TensorParallel.makeShardedDepthwiseConv(
                gatedDelta.conv1d, segments: plan.gatedDeltaInputSegments, group: group),
        ]
    }

    /// The gated delta net of a linear layer.
    ///
    /// - Throws: ``TensorParallelShardingError/unsupported(feature:)`` for a layer with neither
    ///   token mixer.
    private func gatedDeltaNet() throws -> Qwen4ExpGatedDeltaNet {
        guard let linearAttn else {
            throw TensorParallelShardingError.unsupported(
                feature: "a qwen4_exp decoder layer without a token mixer")
        }
        return linearAttn
    }

    /// The projections of this layer that split, by the axis they split on.
    private func splitProjections(_ plan: Qwen4ExpTensorParallelPlan) throws
        -> TensorParallel.SplitProjections
    {
        let shared = mlp.sharedExpert
        let rows: [(path: String, projection: Linear, segments: Segments)] = [
            ("\(Self.sharedExpertPath).gate_proj", shared.gateProj, .count(1)),
            ("\(Self.sharedExpertPath).up_proj", shared.upProj, .count(1)),
        ]
        let down = (path: "\(Self.sharedExpertPath).down_proj", projection: shared.downProj)
        if let selfAttn {
            return TensorParallel.SplitProjections(
                rows: rows + [
                    ("self_attn.q_proj", selfAttn.qProj, .count(1)),
                    ("self_attn.k_proj", selfAttn.kProj, .count(1)),
                    ("self_attn.v_proj", selfAttn.vProj, .count(1)),
                ],
                inputs: [down, ("self_attn.o_proj", selfAttn.oProj)])
        }
        let gatedDelta = try gatedDeltaNet()
        return TensorParallel.SplitProjections(
            rows: rows + [
                ("linear_attn.in_proj_qkv", gatedDelta.inProjQKV, plan.gatedDeltaInputSegments),
                ("linear_attn.in_proj_z", gatedDelta.inProjZ, .count(1)),
                ("linear_attn.in_proj_b", gatedDelta.inProjB, .count(1)),
                ("linear_attn.in_proj_a", gatedDelta.inProjA, .count(1)),
            ],
            inputs: [down, ("linear_attn.out_proj", gatedDelta.outProj)])
    }

    /// Keeps the share of this process of every projection, conv, per-head parameter and n-gram
    /// table, and makes the blocks that hold partial outputs sum them across `group`.
    ///
    /// - Parameters:
    ///   - plan: The plan of the model.
    ///   - shards: The replacements of ``makeShards(_:group:)``.
    ///   - group: The group to split across.
    func shard(
        _ plan: Qwen4ExpTensorParallelPlan, with shards: Qwen4ExpLayerShards,
        group: MLXDistributed.Group
    ) throws {
        try TensorParallel.shardAxes(of: self, plan.layerSplits(kind), group: group)
        let mixerChildren = ModuleChildren(values: shards.mixer.mapValues { .value($0) })
        if let selfAttn {
            selfAttn.adoptShardedHeads(plan.attention)
            selfAttn.update(modules: mixerChildren)
        } else {
            let gatedDelta = try gatedDeltaNet()
            gatedDelta.adoptShardedHeads(from: plan)
            gatedDelta.update(modules: mixerChildren)
        }
        mlp.sharedExpert.update(
            modules: ModuleChildren(values: ["down_proj": .value(shards.sharedExpertDown)]))
        mlp.adoptShardedExperts(group: group)
        if let ple, let windows = shards.ngramWindows {
            ple.pleEmbedding.keepRows(windows, summingAcross: group)
        }
    }
}

extension Qwen4ExpModel: TensorParallelShardable {
    /// Splits the attention and gated delta layers by head, the MoE blocks by inner width and
    /// the n-gram tables of each PLE layer by checkpoint shard across `group`; see
    /// ``Qwen4ExpTensorParallelPlan``. The rest stays whole.
    ///
    /// - Parameters:
    ///   - group: The group to split across.
    ///   - hooks: The calls around the split of each decoder layer.
    public func shardLayers(group: MLXDistributed.Group, hooks: TensorParallelLayerHooks) throws {
        let plan = try Qwen4ExpTensorParallelPlan(
            configuration: configuration.textConfiguration, groupSize: try group.size)
        guard plan.groupSize > 1 else { return }
        try TensorParallel.shardLayers(
            model.layers, hooks: hooks, makeShards: { try $0.makeShards(plan, group: group) },
            shard: { try $0.shard(plan, with: $1, group: group) })
        kvHeads = kvHeads.map { _ in plan.attention.kvHeads }
    }
}
