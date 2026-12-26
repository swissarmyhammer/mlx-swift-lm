// Copyright © 2026 Apple Inc.

// Port of the `qwen4_exp` sanitize helpers of mlx-lm bf0446b
// (`mlx_lm/models/qwen4_exp/checkpoint.py`: `_split_rows`, `_merge_linears` for the block
// inject, `_check_ngram_constant`).

import Foundation
import MLX
import MLXLMCommon

/// A hash constant that a `qwen4_exp` checkpoint stores beside each n-gram embedding.
///
/// The model rebuilds the constants from the config and does not load them; the sanitize step
/// checks the stored ones with ``Qwen4ExpCheckpoint/checkNGramConstant(_:value:hasher:)`` and
/// then drops them.
public enum Qwen4ExpNGramConstant: String, CaseIterable, Sendable {
    /// `layer_multipliers`: ``Qwen4ExpNGramHasher/multipliers``.
    case layerMultipliers = "layer_multipliers"

    /// `ngram_heads_vocab_sizes`: ``Qwen4ExpNGramHasher/headVocabularySizes``.
    case headVocabularySizes = "ngram_heads_vocab_sizes"

    /// `ngram_heads_offsets`: ``Qwen4ExpNGramHasher/headOffsets``.
    case headOffsets = "ngram_heads_offsets"

    /// The constant a checkpoint key names, or `nil` when the key is not a hash constant.
    ///
    /// - Parameter weightKey: a checkpoint key, such as
    ///   `model.layers.1.ple.ple_embedding.layer_multipliers`.
    public init?(weightKey: String) {
        guard
            let constant = Self.allCases.first(where: {
                weightKey.hasSuffix("ple_embedding.\($0.rawValue)")
            })
        else { return nil }
        self = constant
    }
}

/// How a `qwen4_exp` checkpoint stores one n-gram table: equal row shards
/// (`ngram_embedding.shards.K`).
public struct Qwen4ExpNGramShardLayout: Equatable, Sendable {
    /// The shards.
    public let shards: Int

    /// The rows of each shard.
    public let rows: Int
}

/// The reasons a `qwen4_exp` checkpoint does not fit the model.
public enum Qwen4ExpCheckpointError: Error, Equatable, LocalizedError {
    /// A stored n-gram hash constant is not the value the config rebuilds.
    case ngramConstantMismatch(
        constant: Qwen4ExpNGramConstant, rebuilt: [Int64], checkpoint: [Int64])

    /// An n-gram tensor names a decoder layer that has no PLE in the config.
    case noPLELayer(key: String)

    /// The n-gram shards of a table are not the shards that `split_ngram_parts` states, so a
    /// tensor-parallel split by shard would misplace their rows.
    case ngramShardLayoutMismatch(
        key: String, stated: Qwen4ExpNGramShardLayout, checkpoint: Qwen4ExpNGramShardLayout)

    /// The n-gram shards of a table skip a number: the shards before and after it would build
    /// tables shorter than the checkpoint's.
    case ngramShardMissing(key: String)

    /// The stored n-gram tables of a layer do not hold every row the hash of the config can give,
    /// or a row shard before the last is shorter or longer than the first.
    case ngramRowsMissing(key: String)

    /// The n-gram tables of a layer are stored quantized, but the config states no quantization
    /// for them, so their packed rows cannot be read.
    case ngramQuantizationMissing(layer: String)

    /// A linear layer that a merge concatenates lacks a part (weight, scales or biases) that
    /// the other layers of the merge have, so the merge would leave tensors unmerged.
    case linearPartMissing(key: String)

    /// The FP8 dequantization scale that the n-gram shards of a layer share
    /// (`ngram_embedding.weight_scale`) is not 1. An MLX checkpoint stores the shards already
    /// dequantized and requantized; a scale other than 1 leaves open whether they hold it.
    case ngramWeightScaleNotOne(key: String, value: Float)

    /// A description that names the constant and both values, or the tensor.
    public var errorDescription: String? {
        switch self {
        case .ngramShardLayoutMismatch(let key, let stated, let checkpoint):
            "\(key): the checkpoint stores \(checkpoint.shards) n-gram shards of "
                + "\(checkpoint.rows) rows, but split_ngram_parts and "
                + "make_ngram_vocab_size_divisible_by state \(stated.shards) shards of "
                + "\(stated.rows) rows"
        case .ngramConstantMismatch(let constant, let rebuilt, let checkpoint):
            "\(constant.rawValue): the n-gram hash constants rebuilt from the config do not "
                + "match the checkpoint (\(rebuilt) vs \(checkpoint)); check `seed` and the "
                + "hash parameters"
        case .ngramShardMissing(let key):
            "\(key): an n-gram shard is missing, so the shard numbers have a gap"
        case .ngramRowsMissing(let key):
            "\(key): the n-gram tables of this layer do not hold the rows that "
                + "ngram_vocab_size_base states"
        case .ngramQuantizationMissing(let layer):
            "\(layer): the n-gram table is quantized, but the config states no quantization for "
                + "it"
        case .linearPartMissing(let key):
            "\(key): missing, but the other layers of its merge have this part"
        case .ngramWeightScaleNotOne(let key, let value):
            "\(key): the n-gram shards share a weight scale of \(value), not 1; the loader "
                + "cannot tell whether the stored shards already apply it"
        case .noPLELayer(let key):
            "\(key): an n-gram tensor of a layer that `ple_layer_ids` does not name"
        }
    }
}

/// The sanitize helpers of a `qwen4_exp` checkpoint, for the model's `sanitize`.
public enum Qwen4ExpCheckpoint {
    /// The parts of a linear layer, quantized or not, that a merge concatenates.
    private static let linearParts = ["weight", "scales", "biases"]

    /// The output-row axis of a linear weight, its scales and its biases.
    private static let outputRowAxis = -2

    /// Splits a table stored as equal row shards into tables of `sizes` rows (`_split_rows`).
    ///
    /// The checkpoint stores each n-gram embedding as equal row shards
    /// (`ngram_embedding.shards.K`); the model keeps one table per head. Call this once each
    /// for the `weight`, `scales` and `biases` of a quantized table. Rows past the last head,
    /// the padding of the last shard, are dropped.
    ///
    /// - Parameters:
    ///   - shards: the shards in order; each has the same number of rows.
    ///   - sizes: the number of rows of each table, as
    ///     ``Qwen4ExpNGramHasher/headVocabularySizes``; a size may be zero.
    /// - Returns: one table per entry of `sizes`; a table of zero rows is empty.
    public static func splitRows(_ shards: [MLXArray], sizes: [Int]) -> [MLXArray] {
        precondition(!shards.isEmpty, "a table has at least one shard")
        let rows = shards[0].dim(0)
        precondition(
            sizes.reduce(0, +) <= rows * shards.count, "the shards hold fewer rows than the sizes")
        return zip(Qwen4ExpNGramMath.offsets(of: sizes), sizes).map { start, size in
            // A table of no rows, such as a head of which a tensor-parallel process holds
            // none, reads no shard.
            guard size > 0 else { return shards[0][0 ..< 0] }
            let end = start + size
            let pieces = (start / rows ... (end - 1) / rows).map { shard in
                let base = shard * rows
                return shards[shard][max(start - base, 0) ..< min(end - base, rows)]
            }
            return concatenated(pieces)
        }
    }

    /// Merges each `block_inject_weight` into the `input_mix_weight_down` of its hyper
    /// connection, after the mix rows, with its scales and biases when quantized.
    ///
    /// A checkpoint can quantize the two at different bits
    /// (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`), whose packed rows do not concatenate. With
    /// `quantization`, the narrower of the two is dequantized and quantized again at the
    /// settings of the wider one, and the merged mix down takes those settings. The groups run
    /// along the rows, so the wider part keeps its rows exactly and the narrower moves to a
    /// finer grid.
    ///
    /// - Parameters:
    ///   - weights: the checkpoint weights; the block-inject keys are removed.
    ///   - quantization: the per-layer quantization of the checkpoint, named as `weights`; the
    ///     settings of each merged mix down are updated in place.
    /// - Throws: ``Qwen4ExpCheckpointError/linearPartMissing(key:)`` when a block inject has no
    ///   mix down, or when one of the two has a part (weight, scales or biases) the other lacks.
    public static func mergeBlockInject(
        _ weights: inout [String: MLXArray],
        quantization: inout BaseConfiguration.PerLayerQuantization?
    ) throws {
        let blockInject = "block_inject_weight"
        // Each block inject is found by any of its parts, so one without its weight is still
        // merged or reported.
        let prefixes = Set(
            weights.keys.flatMap { key in
                linearParts.compactMap { part -> String? in
                    let suffix = "\(blockInject).\(part)"
                    return key.hasSuffix(suffix) ? String(key.dropLast(suffix.count)) : nil
                }
            })
        for prefix in prefixes.sorted() {
            let down = "\(prefix)input_mix_weight_down"
            let inject = "\(prefix)\(blockInject)"
            if let plan = quantization {
                quantization = try matchQuantization(
                    &weights, of: [down, inject], target: down, plan: plan)
            }
            try mergeLinears(&weights, parts: [down, inject], target: down)
        }
    }

    /// ``mergeBlockInject(_:quantization:)`` without per-layer settings, for checkpoints that
    /// quantize the two parts alike.
    public static func mergeBlockInject(_ weights: inout [String: MLXArray]) throws {
        var none: BaseConfiguration.PerLayerQuantization? = nil
        try mergeBlockInject(&weights, quantization: &none)
    }

    /// Quantizes each quantized layer of `layers` at the settings of the one with the most bits,
    /// and gives `target` those settings.
    ///
    /// - Returns: `plan`, with the settings of `target` updated when they changed.
    private static func matchQuantization(
        _ weights: inout [String: MLXArray], of layers: [String], target: String,
        plan: BaseConfiguration.PerLayerQuantization
    ) throws -> BaseConfiguration.PerLayerQuantization {
        let quantized = layers.filter { weights["\($0).scales"] != nil }
        let settings = quantized.compactMap { plan.quantization(layer: $0) }
        guard quantized.count == layers.count, settings.count == layers.count,
            Set(settings).count > 1,
            let widest = settings.max(by: { $0.bits < $1.bits })
        else { return plan }
        for (layer, setting) in zip(layers, settings) where setting != widest {
            guard let weight = weights["\(layer).weight"], let scales = weights["\(layer).scales"]
            else { throw Qwen4ExpCheckpointError.linearPartMissing(key: "\(layer).weight") }
            let rows = MLX.dequantized(
                weight, scales: scales, biases: weights["\(layer).biases"],
                groupSize: setting.groupSize, bits: setting.bits, mode: setting.mode)
            let (wq, newScales, newBiases) = MLX.quantized(
                rows, groupSize: widest.groupSize, bits: widest.bits, mode: widest.mode)
            weights["\(layer).weight"] = wq
            weights["\(layer).scales"] = newScales
            weights["\(layer).biases"] = newBiases
        }
        var plan = plan
        plan.perLayerQuantization[target] = .quantize(widest)
        return plan
    }

    /// Concatenates the linear layers `parts` into `target` along the output axis, with their
    /// scales and biases when quantized (`_merge_linears`).
    ///
    /// A part (weight, scales or biases) that no layer has is skipped, as an unquantized layer
    /// has no scales; a part that only some layers have is an error, which `_merge_linears`
    /// would leave unmerged.
    private static func mergeLinears(
        _ weights: inout [String: MLXArray], parts: [String], target: String
    ) throws {
        for name in linearParts {
            let keys = parts.map { "\($0).\(name)" }
            let missing = keys.filter { weights[$0] == nil }
            if missing.count == keys.count { continue }
            if let key = missing.first {
                throw Qwen4ExpCheckpointError.linearPartMissing(key: key)
            }
            let arrays = keys.compactMap { weights.removeValue(forKey: $0) }
            weights["\(target).\(name)"] = concatenated(arrays, axis: outputRowAxis)
        }
    }

    /// Checks a stored n-gram hash constant against the value the config rebuilds
    /// (`_check_ngram_constant`).
    ///
    /// - Parameters:
    ///   - constant: the constant the checkpoint key names.
    ///   - value: the stored value.
    ///   - hasher: the hash of the PLE layer the key belongs to.
    /// - Throws: ``Qwen4ExpCheckpointError/ngramConstantMismatch(constant:rebuilt:checkpoint:)``
    ///   when the values differ, which a wrong `seed` causes.
    public static func checkNGramConstant(
        _ constant: Qwen4ExpNGramConstant, value: MLXArray, hasher: Qwen4ExpNGramHasher
    ) throws {
        let rebuilt = hasher.rebuiltValues(of: constant)
        let stored = value.asType(.int64).asArray(Int64.self)
        guard value.shape == [rebuilt.count], stored == rebuilt else {
            throw Qwen4ExpCheckpointError.ngramConstantMismatch(
                constant: constant, rebuilt: rebuilt, checkpoint: stored)
        }
    }
}

extension Qwen4ExpNGramHasher {
    /// The value of `constant` that this hash rebuilt from the config.
    ///
    /// - Parameter constant: the hash constant.
    /// - Returns: its values as int64, the dtype of the checkpoint.
    public func rebuiltValues(of constant: Qwen4ExpNGramConstant) -> [Int64] {
        switch constant {
        case .layerMultipliers: multipliers
        case .headVocabularySizes: headVocabularySizes.map { Int64($0) }
        case .headOffsets: headOffsets.map { Int64($0) }
        }
    }
}

extension Qwen4ExpCheckpoint {
    /// The fused gate and up projections of the experts hold the gate, then the up rows.
    private static let gateUpParts = 2

    /// Splits each stacked `experts.gate_up_proj` into the gate and up projections of the switch
    /// MLP, and moves each stacked `experts.down_proj` beside them, with their scales and biases.
    ///
    /// A bare stacked tensor (`experts.gate_up_proj`, the HF layout) becomes the `weight` of the
    /// switch MLP projection. A quantized one (`mlx-community/Qwen4-35B-A3B-affine8-mtp`)
    /// keeps its packed weight under the bare name, beside its `scales` and `biases`, whose rows
    /// split the same way.
    ///
    /// Each half becomes an array of its own: a slice skips the rows of the other half, and a
    /// Metal kernel copies such an input, here all experts of a layer, in every call.
    static func splitStackedExperts(_ weights: inout [String: MLXArray]) {
        for key in Array(weights.keys) {
            guard let tensor = StackedExpertTensor(key: key),
                let value = weights.removeValue(forKey: key)
            else { continue }
            switch tensor.projection {
            case .gateUp:
                let halves = value.split(parts: gateUpParts, axis: outputRowAxis)
                for (name, half) in zip(["gate_proj", "up_proj"], halves) {
                    weights[tensor.switchName(name)] = contiguous(half)
                }
            case .down:
                weights[tensor.switchName("down_proj")] = value
            }
        }
    }

    /// A stacked expert tensor of a checkpoint: `<layer>.mlp.experts.<projection>[.<part>]`.
    private struct StackedExpertTensor {
        /// The stacked projections of the experts.
        enum Projection: String {
            /// The gate rows, then the up rows.
            case gateUp = "gate_up_proj"
            /// The down projection.
            case down = "down_proj"
        }

        /// The key up to the experts, `<layer>.mlp.`.
        let mlpPrefix: Substring
        /// The stacked projection.
        let projection: Projection
        /// The part of a linear layer, `weight` for a bare tensor.
        let part: Substring

        /// The infix of a stacked expert tensor.
        private static let infix = ".mlp.experts."

        /// The default part of a bare stacked tensor.
        private static let bareTensorPart: Substring = "weight"

        /// Parses `key`, or `nil` when it is no stacked expert tensor.
        init?(key: String) {
            guard let range = key.range(of: Self.infix) else { return nil }
            let tail = key[range.upperBound...].split(separator: ".", maxSplits: 1)
            guard let first = tail.first, let projection = Projection(rawValue: String(first))
            else { return nil }
            let part = tail.count > 1 ? tail[1] : Self.bareTensorPart
            guard Qwen4ExpCheckpoint.linearParts.contains(String(part)) else { return nil }
            mlpPrefix = key[..<range.lowerBound] + ".mlp."
            self.projection = projection
            self.part = part
        }

        /// The name of this part of the switch MLP projection `projection`.
        func switchName(_ projection: String) -> String {
            "\(mlpPrefix)switch_mlp.\(projection).\(part)"
        }
    }
}
