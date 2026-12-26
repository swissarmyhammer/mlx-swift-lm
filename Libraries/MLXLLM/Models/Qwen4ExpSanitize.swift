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
        "vision_tower", "model.vision_tower", "model.visual", "visual",
    ]

    /// The namespace of the text model in an HF checkpoint.
    private static let hfWrapperPrefix = "model.language_model"

    /// The namespace of the text model in an mlx-vlm checkpoint.
    private static let vlmWrapperPrefix = "language_model"

    /// The names of the text model: the MTP head and the vision tower dropped, and the HF
    /// (``hfWrapperPrefix``) and mlx-vlm (``vlmWrapperPrefix``) wrappers removed.
    static let nameMapping = CheckpointNameMapping(
        excludedNamespaces.map { .excludePrefix($0) } + [
            .replacePrefix(hfWrapperPrefix, with: "model"),
            .replacePrefix(vlmWrapperPrefix, with: ""),
        ])

    /// The norms a checkpoint can store as `w` for a `1 + w` scale (`_FOLD_ONE`); the gated
    /// delta norm `linear_attn.norm` is not one.
    static let foldedNormSuffixes = [
        "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
        "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
    ]

    /// The parts of a linear or embedding layer, quantized or not.
    private static let tableParts = ["weight", "scales", "biases"]

    /// What stands between a PLE embedding and the name of one of its n-gram tables.
    private static let tablesSeparator = ".ngram_embedding."

    /// The names of the n-gram shards as mlx-vlm saves them, `shards.K`.
    private static let shardSeparator = "\(tablesSeparator)shards."

    /// The other spelling of ``shardSeparator``, `shard_K`.
    private static let underscoreShardSeparator = ".ngram_embedding.shard_"

    /// The channel axis of a conv1d weight, in the torch layout `(C, 1, K)` and in the mlx
    /// layout `(C, K, 1)`.
    private static let convChannelAxis = 0

    /// The axis of a torch conv1d weight `(C, 1, K)` that holds its one input channel per
    /// group, and of the mlx layout `(C, K, 1)` that holds the kernel.
    private static let convMiddleAxis = 1

    /// The kernel axis of a torch conv1d weight `(C, 1, K)`.
    private static let torchConvKernelAxis = 2

    /// The axes of a torch conv1d weight `(C, 1, K)` in the order of the mlx layout `(C, K, 1)`.
    private static let torchToMLXConvAxes = [convChannelAxis, torchConvKernelAxis, convMiddleAxis]

    /// The rank of a conv1d weight.
    private static let convWeightRank = torchToMLXConvAxes.count

    /// Whether a checkpoint stores the `1 + w` norms as `w`: HF (``hfWrapperPrefix``) and
    /// mlx-vlm (``vlmWrapperPrefix`` with `shards.K` n-gram names) do; other checkpoints already
    /// hold `1 + w`. The reference decides from the names as stored.
    ///
    /// - Parameter names: the names of the checkpoint tensors, before any rename.
    static func storesUnitOffsetNorms(_ names: some Sequence<String>) -> Bool {
        names.contains {
            $0.hasPrefix("\(hfWrapperPrefix).")
                || ($0.hasPrefix("\(vlmWrapperPrefix).") && $0.contains(shardSeparator))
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
    /// - Throws: ``Qwen4ExpCheckpointError`` for an n-gram tensor or an n-gram quantization
    ///   setting that does not fit the config, or `ModelCheckpoint.MappingError` when two names
    ///   collide.
    static func prepare(_ checkpoint: ModelCheckpoint, for model: Qwen4ExpModel) throws
        -> ModelCheckpoint
    {
        let folds = storesUnitOffsetNorms(
            Array(checkpoint.weights.keys) + checkpoint.mappedTensors.keys)
        var prepared = try checkpoint.mapNames(textModelName)
        let hashers = model.ngramHashers
        prepared.weights = try sanitizeTextWeights(
            prepared.weights, quantization: &prepared.perLayerQuantization, foldsNorms: folds,
            hashers: hashers,
            ngramShardCount: model.configuration.textConfiguration.ngramShardCount,
            ngramPaddingMultiple:
                model.configuration.textConfiguration.ngramVocabularyPaddingMultiple,
            tiedWordEmbeddings: model.configuration.textConfiguration.tieWordEmbeddings)
        prepared.perLayerQuantization = try prepared.perLayerQuantization.map {
            try perHeadQuantization($0, hashers: hashers)
        }
        return prepared
    }

    /// The reference `sanitize` of the tensors of a checkpoint as stored: ``prepare(_:for:)``
    /// of a checkpoint of these tensors alone.
    ///
    /// - Parameters:
    ///   - weights: the checkpoint tensors.
    ///   - model: the model they load into.
    /// - Returns: the tensors of the model.
    /// - Throws: ``Qwen4ExpCheckpointError`` for an n-gram tensor that does not fit the config,
    ///   or `ModelCheckpoint.MappingError` when two names collide.
    static func sanitize(_ weights: [String: MLXArray], for model: Qwen4ExpModel) throws
        -> [String: MLXArray]
    {
        try prepare(ModelCheckpoint(weights: weights), for: model).weights
    }

    /// The rules of the reference `sanitize` after the rename: the hash constants checked and
    /// dropped, the expert `gate_up_proj` split, the torch conv layout, the `1 + w` fold, the
    /// block inject merged and the n-gram shards split per head, after a check of their count
    /// and rows against `ngramShardCount` (`split_ngram_parts`) when the config states it.
    private static func sanitizeTextWeights(
        _ weights: [String: MLXArray],
        quantization: inout BaseConfiguration.PerLayerQuantization?, foldsNorms: Bool,
        hashers: [Int: Qwen4ExpNGramHasher],
        ngramShardCount: Int?, ngramPaddingMultiple: Int, tiedWordEmbeddings: Bool
    ) throws -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (key, value) in weights {
            if let constant = Qwen4ExpNGramConstant(weightKey: key) {
                try checkNGramConstant(
                    constant, value: value, hasher: try hasher(of: key, in: hashers))
                continue
            }
            if key.hasSuffix(ngramWeightScaleSuffix) {
                try checkNGramWeightScale(key: key, value: value)
                continue
            }
            out[key] = modelLayout(key: key, value: value, foldsNorms: foldsNorms)
        }
        splitStackedExperts(&out)
        try mergeBlockInject(&out, quantization: &quantization)
        try splitNGramShards(
            &out, hashers: hashers, shardCount: ngramShardCount,
            paddingMultiple: ngramPaddingMultiple)
        return filterLMHeadWeights(from: out, tiedWordEmbeddings: tiedWordEmbeddings)
    }

    /// `value` in the layout and scale of the model: a torch conv `(C, 1, K)` moved to the mlx
    /// layout `(C, K, 1)`, and a `w` norm folded to `1 + w` when `foldsNorms`.
    private static func modelLayout(key: String, value: MLXArray, foldsNorms: Bool) -> MLXArray {
        if key.hasSuffix("conv1d.weight"), value.ndim == convWeightRank,
            value.dim(convMiddleAxis) == 1
        {
            return value.transposed(axes: torchToMLXConvAxes)
        }
        if foldsNorms, foldedNormSuffixes.contains(where: key.hasSuffix) {
            return value + MLXArray.ones([], dtype: value.dtype)
        }
        return value
    }

    /// Splits each n-gram table, stored as equal row shards, into one table per head, with its
    /// scales and biases when quantized.
    ///
    /// A tensor-parallel split keeps the rows of whole shards on each process, as
    /// ``Qwen4ExpNGramShardPlan`` computes them from `shardCount`, so the shards must be those
    /// the config states: `shardCount` of them, of
    /// ``Qwen4ExpNGramShardPlan/shardRows(of:shardCount:paddingMultiple:)`` rows each.
    ///
    /// - Throws: ``Qwen4ExpCheckpointError/ngramShardLayoutMismatch(key:stated:checkpoint:)``
    ///   when the shards differ from the stated layout.
    private static func splitNGramShards(
        _ weights: inout [String: MLXArray], hashers: [Int: Qwen4ExpNGramHasher],
        shardCount: Int?, paddingMultiple: Int
    ) throws {
        let tables = try storedNGramTables(
            .rowShards, in: weights, rows: { $0.dim(0) }, hashers: hashers,
            shardCount: shardCount, paddingMultiple: paddingMultiple)
        for table in tables {
            for (part, shards) in table.parts {
                for shard in shards.indices {
                    weights["\(table.prefix)shards.\(shard).\(part)"] = nil
                }
                let heads = splitRows(shards, sizes: table.hasher.headVocabularySizes)
                for (head, rows) in heads.enumerated() {
                    weights["\(table.prefix)\(head).\(part)"] = rows
                }
            }
        }
    }

    /// How a checkpoint stores the n-gram tables of a PLE layer.
    enum NGramStorage: CaseIterable {
        /// One table over all heads in equal row shards, `ngram_embedding.shards.K`.
        case rowShards
        /// One table per head, `ngram_embedding.H`, as mlx-lm saves the model
        /// (`mlx-community/Qwen4-35B-A3B-4bit`).
        case heads

        /// What stands before the number of a stored table.
        fileprivate var numberPrefix: String { self == .rowShards ? "shards." : "" }
    }

    /// The n-gram tables of one PLE layer as the checkpoint stores them.
    struct StoredNGramTables<Tensor> {
        /// How they are stored.
        let storage: NGramStorage
        /// The prefix of the per-head tables, `<layer>.ngram_embedding.`.
        let prefix: String
        /// The decoder layer.
        let layer: Int
        /// The hash of the layer.
        let hasher: Qwen4ExpNGramHasher
        /// The rows of the first shard. For ``NGramStorage/rowShards``, every shard but the last
        /// has as many.
        let shardRows: Int
        /// The shards or the per-head tables of each part, `weight` first, in order.
        let parts: [(name: String, shards: [Tensor])]
    }

    /// The n-gram tables that `tensors` stores as `storage`, each checked to hold every row the
    /// hash of its layer can give.
    ///
    /// - Parameters:
    ///   - storage: how the tables are stored.
    ///   - tensors: the tensors by name, or the places of the tensors in the files.
    ///   - rows: the number of rows of a tensor.
    ///   - hashers: the hash of each PLE layer.
    ///   - shardCount: the row shards that `split_ngram_parts` states, or `nil`.
    ///   - paddingMultiple: the multiple the checkpoint pads the rows of all shards to.
    /// - Throws: ``Qwen4ExpCheckpointError`` for tables that do not fit the config.
    static func storedNGramTables<Tensor>(
        _ storage: NGramStorage, in tensors: [String: Tensor], rows: (Tensor) -> Int,
        hashers: [Int: Qwen4ExpNGramHasher], shardCount: Int?, paddingMultiple: Int
    ) throws -> [StoredNGramTables<Tensor>] {
        let firstShard = "\(tablesSeparator)\(storage.numberPrefix)0.weight"
        return try tensors.compactMap { key, weight in
            guard key.hasSuffix(firstShard) else { return nil }
            let prefix = tablesPrefix(ofFirstShard: key, suffix: firstShard)
            let shardPrefix = "\(prefix)\(storage.numberPrefix)"
            let count = tensors.keys.count {
                $0.hasPrefix(shardPrefix) && $0.hasSuffix(".weight")
            }
            let (layer, hasher) = try pleLayer(of: key, in: hashers)
            let sizes = hasher.headVocabularySizes
            let shardRows = rows(weight)
            if storage == .rowShards {
                try checkShardLayout(
                    key: key, shards: count, rows: shardRows, hasher: hasher,
                    statedCount: shardCount, paddingMultiple: paddingMultiple)
            }
            let parts = try tableParts.filter { tensors["\(shardPrefix)0.\($0)"] != nil }.map {
                part in
                let shards = try (0 ..< (storage == .heads ? sizes.count : count)).map { shard in
                    let shardKey = "\(shardPrefix)\(shard).\(part)"
                    guard let tensor = tensors[shardKey] else {
                        throw Qwen4ExpCheckpointError.ngramShardMissing(key: shardKey)
                    }
                    return tensor
                }
                return (name: part, shards: shards)
            }
            let stored = parts[0].shards.map(rows)
            let holdsEveryRow =
                storage == .heads
                ? zip(stored, sizes).allSatisfy { $0 >= $1 }
                : stored.dropLast().allSatisfy { $0 == shardRows }
                    && stored.reduce(0, +) >= sizes.reduce(0, +)
            guard holdsEveryRow else { throw Qwen4ExpCheckpointError.ngramRowsMissing(key: key) }
            return StoredNGramTables(
                storage: storage, prefix: prefix, layer: layer, hasher: hasher,
                shardRows: shardRows, parts: parts)
        }
    }

    /// Whether a tensor, as the checkpoint names it, is a part of an n-gram table that the text
    /// model reads, in any ``NGramStorage``.
    static func isNGramTable(_ name: String) -> Bool {
        // A name beside the tables, such as `weight_scale`, has no number and no part.
        textModelName(name)?.components(separatedBy: tablesSeparator).dropFirst().first?
            .contains(".") ?? false
    }

    /// The FP8 dequantization scale that the n-gram shards of a layer share, which an oQ
    /// checkpoint (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) keeps beside the shards.
    static let ngramWeightScaleSuffix = ".ngram_embedding.weight_scale"

    /// Whether a tensor is a constant the loader checks and drops: one of the n-gram hash, or a
    /// shared n-gram weight scale.
    static func isCheckedConstant(_ name: String) -> Bool {
        Qwen4ExpNGramConstant(weightKey: name) != nil || name.hasSuffix(ngramWeightScaleSuffix)
    }

    /// Drops a shared n-gram weight scale of 1, which the requantized shards need not apply.
    ///
    /// - Throws: ``Qwen4ExpCheckpointError/ngramWeightScaleNotOne(key:value:)`` for any other
    ///   value.
    private static func checkNGramWeightScale(key: String, value: MLXArray) throws {
        let scale = value.asType(.float32).reshaped(-1)
        let values = scale.asArray(Float.self)
        guard values.allSatisfy({ $0 == 1 }) else {
            throw Qwen4ExpCheckpointError.ngramWeightScaleNotOne(
                key: key, value: values.first { $0 != 1 } ?? .nan)
        }
    }

    /// Throws unless `shards` shards of `rows` rows are the layout `statedCount` and
    /// `paddingMultiple` state for the tables of `hasher`; a config that states no count accepts
    /// any layout.
    private static func checkShardLayout(
        key: String, shards: Int, rows: Int, hasher: Qwen4ExpNGramHasher, statedCount: Int?,
        paddingMultiple: Int
    ) throws {
        guard let statedCount else { return }
        let stated = Qwen4ExpNGramShardLayout(
            shards: statedCount,
            rows: Qwen4ExpNGramShardPlan.shardRows(
                of: hasher, shardCount: statedCount, paddingMultiple: paddingMultiple))
        let checkpoint = Qwen4ExpNGramShardLayout(shards: shards, rows: rows)
        guard checkpoint == stated else {
            throw Qwen4ExpCheckpointError.ngramShardLayoutMismatch(
                key: key, stated: stated, checkpoint: checkpoint)
        }
    }

    /// The per-layer quantization with the setting of each n-gram table moved from its shards
    /// to its per-head tables.
    ///
    /// - Throws: ``Qwen4ExpCheckpointError/noPLELayer(key:)`` for the setting of any shard of a
    ///   layer that has no PLE, which no table would take.
    private static func perHeadQuantization(
        _ plan: BaseConfiguration.PerLayerQuantization, hashers: [Int: Qwen4ExpNGramHasher]
    ) throws -> BaseConfiguration.PerLayerQuantization {
        var plan = plan
        let firstShard = "\(shardSeparator)0"
        for key in plan.perLayerQuantization.keys.sorted() where key.contains(shardSeparator) {
            // Every shard's setting names its layer, which must have a PLE; the setting of the
            // first shard then goes to each per-head table, and the others are dropped.
            let hasher = try hasher(of: key, in: hashers)
            guard let option = plan.perLayerQuantization.removeValue(forKey: key),
                key.hasSuffix(firstShard)
            else { continue }
            let tables = tablesPrefix(ofFirstShard: key, suffix: firstShard)
            for head in hasher.headVocabularySizes.indices {
                plan.perLayerQuantization["\(tables)\(head)"] = option
            }
        }
        return plan
    }

    /// The prefix of the per-head n-gram tables, `<layer>.ngram_embedding.`, of the name of a
    /// first shard or of the table of the first head.
    ///
    /// - Parameters:
    ///   - key: the name of the first shard, a tensor or a quantized layer.
    ///   - suffix: the end of `key` from ``tablesSeparator`` on, such as `.ngram_embedding.shards.0`.
    private static func tablesPrefix(ofFirstShard key: String, suffix: String) -> String {
        "\(key.dropLast(suffix.count))\(tablesSeparator)"
    }

    /// The hash of the PLE layer that `key` belongs to.
    ///
    /// - Throws: ``Qwen4ExpCheckpointError/noPLELayer(key:)`` when the layer has no PLE.
    private static func hasher(of key: String, in hashers: [Int: Qwen4ExpNGramHasher]) throws
        -> Qwen4ExpNGramHasher
    {
        try pleLayer(of: key, in: hashers).hasher
    }

    /// The PLE layer that `key` belongs to: its decoder layer index and its hash.
    ///
    /// - Throws: ``Qwen4ExpCheckpointError/noPLELayer(key:)`` when the layer has no PLE.
    private static func pleLayer(of key: String, in hashers: [Int: Qwen4ExpNGramHasher]) throws
        -> (index: Int, hasher: Qwen4ExpNGramHasher)
    {
        let layer = key.components(separatedBy: ".layers.").dropFirst().first?
            .split(separator: ".").first.flatMap { Int($0) }
        guard let layer, let hasher = hashers[layer] else {
            throw Qwen4ExpCheckpointError.noPLELayer(key: key)
        }
        return (layer, hasher)
    }
}
