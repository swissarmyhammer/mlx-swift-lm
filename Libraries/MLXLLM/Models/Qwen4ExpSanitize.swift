// Copyright © 2026 Apple Inc.

// Port of `sanitize` of the `qwen4_exp` checkpoint of mlx-lm bf0446b
// (`mlx_lm/models/qwen4_exp/checkpoint.py`).

import Foundation
import MLX
import MLXLMCommon

extension Qwen4ExpCheckpoint {
    /// The serialized namespaces a text model never reads: the MTP head and the vision tower.
    static let excludedNamespaces = [
        "mtp", "model.mtp", "language_model.mtp",
        "vision_tower", "model.visual", "visual",
    ]

    /// The names of the text model: the MTP head and the vision tower dropped, and the HF
    /// (`model.language_model.`) and mlx-vlm (`language_model.`) wrappers removed.
    static let nameMapping = CheckpointNameMapping(
        excludedNamespaces.map { .excludePrefix($0) } + [
            .replacePrefix("model.language_model", with: "model"),
            .replacePrefix("language_model", with: ""),
        ])

    /// The norms a checkpoint can store as `w` for a `1 + w` scale (`_FOLD_ONE`); the gated
    /// delta norm `linear_attn.norm` is not one.
    static let foldedNormSuffixes = [
        "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
        "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
    ]

    /// The parts of a linear or embedding layer, quantized or not.
    private static let tableParts = ["weight", "scales", "biases"]

    /// The names of the n-gram shards as mlx-vlm saves them, `shards.K`.
    private static let shardSeparator = ".ngram_embedding.shards."

    /// The other spelling of ``shardSeparator``, `shard_K`.
    private static let underscoreShardSeparator = ".ngram_embedding.shard_"

    /// The HF expert tensor of the gate rows, then the up rows, `(E, 2 * out, in)`.
    private static let expertGateUp = "experts.gate_up_proj"

    /// The HF expert tensor of the down projections, `(E, out, in)`.
    private static let expertDown = "experts.down_proj"

    /// The halves of ``expertGateUp``: the gate rows and the up rows.
    private static let gateUpHalves = 2

    /// Whether a checkpoint stores the `1 + w` norms as `w`: HF (`model.language_model.`) and
    /// mlx-vlm (`language_model.` with `shards.K` n-gram names) do; other checkpoints already
    /// hold `1 + w`. The reference decides from the names as stored.
    ///
    /// - Parameter names: the names of the checkpoint tensors, before any rename.
    static func storesUnitOffsetNorms(_ names: some Sequence<String>) -> Bool {
        names.contains {
            $0.hasPrefix("model.language_model.")
                || ($0.hasPrefix("language_model.") && $0.contains(shardSeparator))
        }
    }

    /// The name of a tensor or a layer in the text model, or `nil` when the text model drops
    /// it: ``nameMapping``, then `shard_K` renamed to `shards.K`.
    ///
    /// - Parameter name: the name as stored.
    static func textModelName(_ name: String) -> String? {
        nameMapping.mapName(name).map {
            $0.replacingOccurrences(of: underscoreShardSeparator, with: shardSeparator)
        }
    }

    /// Prepares a checkpoint for `model`: the names of the tensors and of the per-layer
    /// quantization through ``textModelName(_:)``, then the rules of ``sanitize(_:for:)``. Each
    /// per-head n-gram table takes the quantization of its shards.
    ///
    /// - Parameters:
    ///   - checkpoint: the checkpoint as stored.
    ///   - model: the model it loads into.
    /// - Returns: the prepared checkpoint.
    /// - Throws: ``Qwen4ExpCheckpointError`` for an n-gram tensor that does not fit the config,
    ///   or `ModelCheckpoint.MappingError` when two names collide.
    static func prepare(_ checkpoint: ModelCheckpoint, for model: Qwen4ExpModel) throws
        -> ModelCheckpoint
    {
        let folds = storesUnitOffsetNorms(checkpoint.weights.keys)
        var prepared = try checkpoint.mapNames(textModelName)
        let hashers = model.ngramHashers
        prepared.weights = try sanitizeTextWeights(
            prepared.weights, foldsNorms: folds, hashers: hashers,
            ngramShardCount: model.configuration.textConfiguration.ngramShardCount,
            tiedWordEmbeddings: model.configuration.textConfiguration.tieWordEmbeddings)
        prepared.perLayerQuantization = prepared.perLayerQuantization.map {
            perHeadQuantization($0, hashers: hashers)
        }
        return prepared
    }

    /// The reference `sanitize` of the tensors of a checkpoint as stored.
    ///
    /// - Parameters:
    ///   - weights: the checkpoint tensors.
    ///   - model: the model they load into.
    /// - Returns: the tensors of the model.
    /// - Throws: ``Qwen4ExpCheckpointError`` for an n-gram tensor that does not fit the config.
    static func sanitize(_ weights: [String: MLXArray], for model: Qwen4ExpModel) throws
        -> [String: MLXArray]
    {
        let renamed = Dictionary(
            weights.compactMap { key, value in textModelName(key).map { ($0, value) } },
            uniquingKeysWith: { first, _ in first })
        return try sanitizeTextWeights(
            renamed, foldsNorms: storesUnitOffsetNorms(weights.keys),
            hashers: model.ngramHashers,
            ngramShardCount: model.configuration.textConfiguration.ngramShardCount,
            tiedWordEmbeddings: model.configuration.textConfiguration.tieWordEmbeddings)
    }

    /// The rules of the reference `sanitize` after the rename: the hash constants checked and
    /// dropped, the expert `gate_up_proj` split, the torch conv layout, the `1 + w` fold, the
    /// block inject merged and the n-gram shards split per head, after a check of their count
    /// and rows against `ngramShardCount` (`split_ngram_parts`) when the config states it.
    private static func sanitizeTextWeights(
        _ weights: [String: MLXArray], foldsNorms: Bool, hashers: [Int: Qwen4ExpNGramHasher],
        ngramShardCount: Int?, tiedWordEmbeddings: Bool
    ) throws -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (key, value) in weights {
            if let constant = Qwen4ExpNGramConstant(weightKey: key) {
                try checkNGramConstant(
                    constant, value: value, hasher: try hasher(of: key, in: hashers))
                continue
            }
            if splitExperts(key: key, value: value, into: &out) { continue }
            out[key] = modelLayout(key: key, value: value, foldsNorms: foldsNorms)
        }
        mergeBlockInject(&out)
        try splitNGramShards(&out, hashers: hashers, shardCount: ngramShardCount)
        return filterLMHeadWeights(from: out, tiedWordEmbeddings: tiedWordEmbeddings)
    }

    /// `value` in the layout and scale of the model: a torch conv `(C, 1, K)` moved to the mlx
    /// layout `(C, K, 1)`, and a `w` norm folded to `1 + w` when `foldsNorms`.
    private static func modelLayout(key: String, value: MLXArray, foldsNorms: Bool) -> MLXArray {
        if key.hasSuffix("conv1d.weight"), value.ndim == 3, value.dim(1) == 1 {
            return value.transposed(0, 2, 1)
        }
        if foldsNorms, foldedNormSuffixes.contains(where: key.hasSuffix) {
            return value + MLXArray(1, dtype: value.dtype)
        }
        return value
    }

    /// Writes the HF experts, stacked as `(E, out, in)`, as `switch_mlp` weights.
    ///
    /// - Returns: whether `key` was an expert tensor.
    private static func splitExperts(
        key: String, value: MLXArray, into out: inout [String: MLXArray]
    ) -> Bool {
        if key.hasSuffix("mlp.\(expertGateUp)") {
            let base = key.dropLast(expertGateUp.count)
            let middle = value.dim(-2) / gateUpHalves
            out["\(base)switch_mlp.gate_proj.weight"] = value[.ellipsis, ..<middle, 0...]
            out["\(base)switch_mlp.up_proj.weight"] = value[.ellipsis, middle..., 0...]
            return true
        }
        if key.hasSuffix("mlp.\(expertDown)") {
            out["\(key.dropLast(expertDown.count))switch_mlp.down_proj.weight"] = value
            return true
        }
        return false
    }

    /// Splits each n-gram table, stored as equal row shards, into one table per head, with its
    /// scales and biases when quantized.
    ///
    /// A tensor-parallel split keeps the rows of whole shards on each process, as
    /// ``Qwen4ExpNGramShardPlan`` computes them from `shardCount`, so the shards must be those
    /// the config states: `shardCount` of them, of ``Qwen4ExpNGramShardPlan/shardRows(of:shardCount:)``
    /// rows each.
    ///
    /// - Throws: ``Qwen4ExpCheckpointError/ngramShardLayoutMismatch(key:stated:checkpoint:)``
    ///   when the shards differ from the stated layout.
    private static func splitNGramShards(
        _ weights: inout [String: MLXArray], hashers: [Int: Qwen4ExpNGramHasher],
        shardCount: Int?
    ) throws {
        let firstShard = "\(shardSeparator)0.weight"
        for key in Array(weights.keys) where key.hasSuffix(firstShard) {
            let tables = "\(key.dropLast(firstShard.count)).ngram_embedding."
            let shardPrefix = "\(tables)shards."
            let count = weights.keys.filter {
                $0.hasPrefix(shardPrefix) && $0.hasSuffix(".weight")
            }.count
            let hasher = try hasher(of: key, in: hashers)
            try checkShardLayout(
                key: key, shards: count, rows: weights[key]?.dim(0) ?? 0, hasher: hasher,
                statedCount: shardCount)
            let sizes = hasher.headVocabularySizes
            for part in tableParts where weights["\(shardPrefix)0.\(part)"] != nil {
                let shards = try (0 ..< count).map { shard in
                    let shardKey = "\(shardPrefix)\(shard).\(part)"
                    guard let table = weights.removeValue(forKey: shardKey) else {
                        throw Qwen4ExpCheckpointError.ngramShardMissing(key: shardKey)
                    }
                    return table
                }
                for (head, table) in splitRows(shards, sizes: sizes).enumerated() {
                    weights["\(tables)\(head).\(part)"] = table
                }
            }
        }
    }

    /// Throws unless `shards` shards of `rows` rows are the layout `statedCount` states for the
    /// tables of `hasher`; a config that states no count accepts any layout.
    private static func checkShardLayout(
        key: String, shards: Int, rows: Int, hasher: Qwen4ExpNGramHasher, statedCount: Int?
    ) throws {
        guard let statedCount else { return }
        let stated = Qwen4ExpNGramShardLayout(
            shards: statedCount,
            rows: Qwen4ExpNGramShardPlan.shardRows(of: hasher, shardCount: statedCount))
        let checkpoint = Qwen4ExpNGramShardLayout(shards: shards, rows: rows)
        guard checkpoint == stated else {
            throw Qwen4ExpCheckpointError.ngramShardLayoutMismatch(
                key: key, stated: stated, checkpoint: checkpoint)
        }
    }

    /// The per-layer quantization with the setting of each n-gram table moved from its shards
    /// to its per-head tables.
    private static func perHeadQuantization(
        _ plan: BaseConfiguration.PerLayerQuantization, hashers: [Int: Qwen4ExpNGramHasher]
    ) -> BaseConfiguration.PerLayerQuantization {
        var plan = plan
        let firstShard = "\(shardSeparator)0"
        for key in Array(plan.perLayerQuantization.keys) where key.contains(shardSeparator) {
            guard let option = plan.perLayerQuantization.removeValue(forKey: key),
                key.hasSuffix(firstShard), let hasher = try? hasher(of: key, in: hashers)
            else { continue }
            let tables = "\(key.dropLast(firstShard.count)).ngram_embedding."
            for head in hasher.headVocabularySizes.indices {
                plan.perLayerQuantization["\(tables)\(head)"] = option
            }
        }
        return plan
    }

    /// The hash of the PLE layer that `key` belongs to.
    ///
    /// - Throws: ``Qwen4ExpCheckpointError/noPLELayer(key:)`` when the layer has no PLE.
    private static func hasher(of key: String, in hashers: [Int: Qwen4ExpNGramHasher]) throws
        -> Qwen4ExpNGramHasher
    {
        let layer = key.components(separatedBy: ".layers.").dropFirst().first?
            .split(separator: ".").first.flatMap { Int($0) }
        guard let layer, let hasher = hashers[layer] else {
            throw Qwen4ExpCheckpointError.noPLELayer(key: key)
        }
        return hasher
    }
}
