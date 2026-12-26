// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The names of a coded Inkling 2 checkpoint, as Fermion Research's Neutrino-2 stores it, and the
/// modules that compute on its tensors as they are.
///
/// Attention matrices are ``Inkling2LevelMatrix``, expert matrices ``Inkling2TrellisMatrices``, and
/// the token embeddings and the head come in tiers. The other weights are plain, under `side.`.
struct Inkling2CodedLayout {
    /// A tensor the layout needs is missing or has a size that no format has.
    enum LayoutError: Error, Equatable, LocalizedError {
        case missing(String)
        case unknownFormat(String)

        var errorDescription: String? {
            switch self {
            case .missing(let name): "The coded checkpoint has no tensor '\(name)'."
            case .unknownFormat(let name): "The coded matrix '\(name)' is in no known format."
            }
        }
    }

    /// The `model_type` of the checkpoints.
    static let modelType = "neutrino2"

    /// Whether `weights` have this layout.
    static func isLayout(of weights: [String: MLXArray]) -> Bool {
        weights["head.inv_perm"] != nil && weights[layerPrefix(0) + "moe.meta"] != nil
    }

    /// The modules on coded tensors, by their path in the model.
    let modules: [(String, Module)]
    /// Every weight by its path in the model, those of the modules included.
    let weights: [String: MLXArray]

    /// - Parameters:
    ///   - source: the tensors as the file names them.
    ///   - text: the configuration of the text stack.
    ///   - dtype: the type of the plain weights that do not have to be float32.
    init(
        _ source: [String: MLXArray], text: Inkling2TextConfiguration, dtype: DType = .bfloat16
    ) throws {
        let tensors = Tensors(source: source)
        let routerBias = try tensors["router_bias"]
        var modules = try [
            (Self.model + "embed_tokens", tensors.embedding(dtype: dtype) as Module),
            ("lm_head", tensors.head(columns: text.hiddenSize)),
        ]
        var weights = [String: MLXArray]()
        for layer in 0 ..< text.hiddenLayers {
            let path = Self.model + "layers.\(layer)."
            let coded = Self.layerPrefix(layer)
            let sliding = text.isSliding(layer)
            modules += try tensors.attention(
                coded, width: text.hiddenSize,
                heads: sliding
                    ? text.slidingAttentionHeads * text.slidingHeadDim
                    : text.attentionHeads * text.headDim
            ).map { (path + "self_attn." + $0, $1) }
            modules.append((path + "mlp.experts", try tensors.experts(coded, text: text)))
            weights[path + "mlp.gate.e_score_correction_bias"] = routerBias[layer]
        }
        for (name, tensor) in source where name.hasPrefix(Self.plainPrefix) {
            let path = Self.path(ofPlain: name)
            // The taps of a channel lie along the last axis there, along the middle one here.
            let tensor = path.contains(".conv1d.") ? tensor.swappedAxes(-1, -2) : tensor
            let type = Self.fullPrecision.contains(where: path.hasSuffix) ? .float32 : dtype
            // The product copies a tensor that has the type already, so that no plain weight
            // holds the pages of the file.
            weights[path] = tensor.dtype == type ? tensor * 1 : tensor.asType(type)
        }
        for (path, module) in modules {
            for (name, tensor) in module.parameters().flattened() {
                weights["\(path).\(name)"] = tensor
            }
        }
        self.modules = modules
        self.weights = weights
    }

    // MARK: Names

    private static let model = "language_model."
    private static let plainPrefix = "side."

    private static func layerPrefix(_ layer: Int) -> String {
        (layer < 10 ? "L0" : "L") + "\(layer)."
    }

    /// The names of plain weights that differ from ours, first match first.
    private static let renamed = [
        ("embed_tokens.embed_norm.", "embed_norm."),
        ("self_attn.q_proj.norm.", "self_attn.q_l2_clip."),
        ("relative_position_bias.norm.", "rel_l2_clip."),
        ("relative_position_bias.", "rel_logits_proj."),
        ("k_proj.sconv.", "k_sconv."),
        ("v_proj.sconv.", "v_sconv."),
    ]

    /// The weights the model computes with in float32.
    private static let fullPrecision = [
        ".query", "mlp.gate.weight", "forget_gate_proj.weight", "message_gate_proj.weight",
    ]

    /// Whether the plain tensor `name` of the file is wider in the model.
    static func widens(_ name: String) -> Bool {
        // The queries have full precision in the file too.
        name.hasPrefix(plainPrefix) && !name.hasSuffix(".query")
            && fullPrecision.contains(where: name.hasSuffix)
    }

    private static func path(ofPlain name: String) -> String {
        renamed.reduce(model + name.dropFirst(plainPrefix.count)) {
            $0.replacingOccurrences(of: $1.0, with: $1.1)
        }
    }
}

// MARK: - Modules

extension Inkling2CodedLayout {
    /// The tensors of the file, and the modules made of them.
    fileprivate struct Tensors {
        let source: [String: MLXArray]

        subscript(_ name: String) -> MLXArray {
            get throws {
                guard let tensor = source[name] else { throw LayoutError.missing(name) }
                return tensor
            }
        }

        private func words(_ name: String) throws -> MLXArray {
            try self[name].view(dtype: .uint32)
        }

        private func rotation(_ prefix: String, _ name: String = "") throws
            -> Inkling2CodedRotation
        {
            try Inkling2CodedRotation(
                signs: self["\(prefix)sg\(name)"], mix: self["\(prefix)Q\(name)"])
        }

        private func levels(_ name: String, columns: Int) throws -> Inkling2LevelMatrix {
            guard
                let matrix = try Inkling2LevelMatrix(
                    columns: columns, payload: words(name + "pay"), scales: self[name + "sc"])
            else { throw LayoutError.unknownFormat(name) }
            return matrix
        }

        /// The coded projections of a layer by their names.
        func attention(_ layer: String, width: Int, heads: Int) throws -> [(String, Module)] {
            let input = try rotation(layer, ".attn_in")
            let output = try rotation(layer, ".o_in")
            return try [
                ("q_proj", "q"), ("gate_proj", "og"), ("r_proj", "rel"), ("k_proj", "k"),
                ("v_proj", "v"), ("o_proj", "o"),
            ].map { path, name in
                let isOutput = name == "o"
                let prefix = "\(layer)attn.\(name)."
                let correction = try source["\(prefix)eora_A"].map {
                    try Inkling2LowRankTerm(factor: $0, inputs: self["\(prefix)eora_B"])
                }
                return (
                    path,
                    try Inkling2CodedLinear(
                        matrix: levels(prefix, columns: isOutput ? heads : width),
                        rotation: isOutput ? output : input, correction: correction)
                )
            }
        }

        func experts(_ layer: String, text: Inkling2TextConfiguration) throws
            -> Inkling2TrellisExperts
        {
            // The rates of both matrices of each expert, then their byte offsets.
            let meta = try self["\(layer)moe.meta"]
            let codewords = try inkling2TrellisCodewords(self["exp_lut_i8"])
            func matrices(_ name: String, _ column: Int) throws -> Inkling2TrellisMatrices {
                try Inkling2TrellisMatrices(
                    payload: words("\(layer)moe.\(name)_pay"),
                    layout: contiguous(meta[0..., .stride(from: column, by: 2)]),
                    scales: self["\(layer)moe.\(name)_al"], codewords: codewords)
            }
            return try Inkling2TrellisExperts(
                text, gateUp: matrices("gu", 0), down: matrices("dn", 1),
                input: rotation(layer, ".gu"), inner: rotation(layer, ".dn"))
        }

        func head(columns: Int) throws -> Inkling2CodedHead {
            let scales = try self["head.t3_al"]
            return try Inkling2CodedHead(
                rotation: rotation("head."),
                fourBit: levels("head.t1_", columns: columns),
                threeBit: levels("head.t2_", columns: columns),
                trellis: Inkling2TrellisMatrices(
                    payload: words("head.t3_pay"),
                    layout: MLXArray([UInt32(Inkling2TrellisFormat.rates.upperBound), 0], [1, 2]),
                    scales: scales.expandedDimensions(axis: 0),
                    codewords: inkling2TrellisCodewords(self["vocab_lut_i8"])),
                plain: self["head.t0_w"], rowOfToken: self["head.inv_perm"])
        }

        func embedding(dtype: DType) throws -> Inkling2CodedEmbedding {
            try Inkling2CodedEmbedding(
                rotation: rotation("embed."),
                tokens: (self["embed.tier_of_tok"], self["embed.row_of_tok"]),
                fourBit: (self["embed.q4_q"], self["embed.q4_sc"]),
                threeBit: (self["embed.q3_q"], self["embed.q3_sc"]),
                trellis: (self["embed.tail_p"], self["embed.tail_al"]),
                codewords: inkling2TrellisCodewords(self["vocab_lut_i8"]),
                plain: self["embed.t0_w"], dtype: dtype)
        }
    }
}
