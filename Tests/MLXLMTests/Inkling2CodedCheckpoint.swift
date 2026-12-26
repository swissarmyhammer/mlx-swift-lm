// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon

@testable import MLXVLM

/// A made-up checkpoint in the coded layout of Neutrino-2, for a small Inkling 2 model.
///
/// Every byte string is a valid matrix, so its payloads are random bytes. The width of the model
/// is the smallest that every format takes.
enum Inkling2CodedCheckpoint {
    static let width = 2304
    /// The rows of the tiers of the head and of the embeddings: 4 bits, 3 bits, trellis, plain.
    static let tierRows = [32, 64, 32, 4]
    static var vocabulary: Int { tierRows.reduce(0, +) }

    private static let layers = 4
    /// Two batches of unpacked experts, and a count the router kernel reads. Every token
    /// takes all of them, so that rounding flips no routing.
    private static let experts = Inkling2CodedPath.unpackedExperts * 2
    private static let hidden = 576
    private static let blocks = 9
    private static let heads = (count: 2, keys: 1, width: 128, relative: 16)
    /// The layers with 5-bit keys and values and with low-rank terms: the loop core.
    private static let core = 1 ..< 3
    private static let rank = 8

    /// The configuration the checkpoint describes. Layer 2 attends to every position.
    static let configuration = """
        {
          "model_type": "inkling2_loop",
          "text_config": {
            "hidden_size": \(width), "num_hidden_layers": \(layers),
            "vocab_size": \(vocabulary + 4), "unpadded_vocab_size": \(vocabulary),
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128,
            "sliding_window_size": 8, "local_layer_ids": [0, 1, 3],
            "d_rel": 16, "rel_extent": 16, "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-06, "qk_l2_clip_threshold": 22.6, "rel_l2_clip_threshold": 8.0,
            "sconv_kernel_size": 4, "n_layers_per_attn_res_block": 2, "n_routed_experts": \(experts),
            "num_experts_per_tok": \(experts), "intermediate_size": \(hidden), "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0, "route_scale": 2.0, "final_logit_softcapping": 30.0,
            "loop_config": {
              "core_start": 1, "core_end": 3, "num_passes": 2, "gate_rank": 8, "is_varloop": false
            }
          }
        }
        """

    /// The tensors by the names of the layout.
    static func tensors(seed: UInt64) -> [String: MLXArray] {
        var generator = SeededGenerator(seed: seed)
        var tensors: [String: MLXArray] = [:]
        func bytes(_ name: String, _ shape: [Int]) {
            let data = (0 ..< shape.reduce(1, *)).map { _ in
                UInt8.random(in: .min ... .max, using: &generator)
            }
            tensors[name] = MLXArray(data, shape)
        }
        func values(_ name: String, _ shape: [Int], _ range: ClosedRange<Float>, _ dtype: DType) {
            let data = (0 ..< shape.reduce(1, *)).map { _ in
                Float.random(in: range, using: &generator)
            }
            tensors[name] = MLXArray(data, shape).asType(dtype)
        }
        /// Random signs and a reflection, which is orthogonal and its own transpose, with its
        /// first two rows swapped, which leaves it only orthogonal.
        func basis(_ prefix: String, _ suffix: String, width: Int, blocks: Int) {
            values("\(prefix)sg\(suffix)", [width], -1 ... 1, .float32)
            tensors["\(prefix)sg\(suffix)"] = sign(tensors["\(prefix)sg\(suffix)"]!)
            values("v", [blocks, 1], 0.1 ... 1, .float32)
            let v = tensors.removeValue(forKey: "v")!
            let mix = MLXArray.identity(blocks) - 2 * matmul(v, v.T) / (v * v).sum()
            tensors["\(prefix)Q\(suffix)"] =
                blocks > 1 ? mix[MLXArray([1, 0] + Array(2 ..< Int32(blocks)))] : mix
        }
        let scale: ClosedRange<Float> = 0.01 ... 0.03
        func levels(_ prefix: String, rows: Int, columns: Int, bits: Int) {
            bytes("\(prefix)pay", [rows * columns * bits / 8])
            values("\(prefix)sc", [rows * columns / (bits == 5 ? 64 : 128)], scale, .float16)
        }
        func codebook(_ name: String) {
            tensors[name] = MLXArray(
                (0 ..< 4096).map { _ in Int8.random(in: -90 ... 90, using: &generator) }, [1024, 4])
        }
        codebook("exp_lut_i8")
        codebook("vocab_lut_i8")
        values("router_bias", [layers, experts], -0.1 ... 0.1, .float32)

        for layer in 0 ..< layers {
            let prefix = "L0\(layer)."
            let headDims = heads.count * heads.width
            basis(prefix, ".attn_in", width: width, blocks: blocks)
            basis(prefix, ".o_in", width: headDims, blocks: 1)
            basis(prefix, ".gu", width: width, blocks: blocks)
            basis(prefix, ".dn", width: hidden, blocks: blocks)
            let kvBits = core.contains(layer) ? 5 : 4
            let kvDims = heads.keys * heads.width
            for (name, rows, columns, bits) in [
                ("q", headDims, width, 4), ("og", headDims, width, 4),
                ("rel", heads.count * heads.relative, width, 4), ("k", kvDims, width, kvBits),
                ("v", kvDims, width, kvBits), ("o", width, headDims, 4),
            ] {
                levels("\(prefix)attn.\(name).", rows: rows, columns: columns, bits: bits)
                if core.contains(layer), ["q", "o"].contains(name) {
                    values("\(prefix)attn.\(name).eora_A", [rows, rank], -0.1 ... 0.1, .float16)
                    values("\(prefix)attn.\(name).eora_B", [rank, columns], -0.1 ... 0.1, .float16)
                }
            }
            // The rates of both matrices of each expert, then their byte offsets.
            var meta = [[UInt32]](repeating: [0, 0, 0, 0], count: experts)
            for (column, name, rows, columns) in [
                (0, "gu", 2 * hidden, width), (1, "dn", width, hidden),
            ] {
                var size = 0
                for expert in 0 ..< experts {
                    let rate = 4 + (expert + column) % 5
                    meta[expert][column] = UInt32(rate)
                    meta[expert][column + 2] = UInt32(size)
                    size += rows * columns / 32 * rate
                }
                bytes("\(prefix)moe.\(name)_pay", [size])
                values("\(prefix)moe.\(name)_al", [experts, rows], scale, .float16)
            }
            tensors["\(prefix)moe.meta"] = MLXArray(meta.flatMap { $0 }, [experts, 4])
            plain(layer: layer, values)
        }

        basis("head.", "", width: width, blocks: blocks)
        levels("head.t1_", rows: tierRows[0], columns: width, bits: 4)
        levels("head.t2_", rows: tierRows[1], columns: width, bits: 3)
        bytes("head.t3_pay", [tierRows[2] * width / 4])
        values("head.t3_al", [tierRows[2]], scale, .float16)
        values("head.t0_w", [tierRows[3], width], -0.05 ... 0.05, .float16)
        tensors["head.inv_perm"] = MLXArray(
            (0 ..< UInt32(vocabulary)).shuffled(using: &generator))

        basis("embed.", "", width: width, blocks: blocks)
        let places = tierRows.enumerated().flatMap { tier, rows in
            (0 ..< rows).map { (UInt8(tier), UInt32($0)) }
        }.shuffled(using: &generator)
        tensors["embed.tier_of_tok"] = MLXArray(places.map(\.0))
        tensors["embed.row_of_tok"] = MLXArray(places.map(\.1))
        bytes("embed.q4_q", [tierRows[0], width / 2])
        values("embed.q4_sc", [tierRows[0], width / 128], scale, .float16)
        bytes("embed.q3_q", [tierRows[1], width * 3 / 8])
        values("embed.q3_sc", [tierRows[1], width / 128], scale, .float16)
        bytes("embed.tail_p", [tierRows[2], width / 576, 126])
        values("embed.tail_al", [tierRows[2]], scale, .float16)
        values("embed.t0_w", [tierRows[3], width], -0.05 ... 0.05, .float32)
        values("side.embed_tokens.embed_norm.weight", [width], 0.5 ... 1.5, .float32)
        values("side.norm.weight", [width], 0.5 ... 1.5, .float32)
        values("side.final_input.query", [width], -0.05 ... 0.05, .float32)
        values("side.message_input.query", [core.count, 4, width], -0.05 ... 0.05, .float32)
        return tensors
    }

    /// The plain weights of a layer.
    private static func plain(
        layer: Int, _ values: (String, [Int], ClosedRange<Float>, DType) -> Void
    ) {
        let small: ClosedRange<Float> = -0.05 ... 0.05
        let norm: ClosedRange<Float> = 0.5 ... 1.5
        func value(
            _ name: String, _ shape: [Int], _ range: ClosedRange<Float>, _ dtype: DType = .float32
        ) {
            values("side.layers.\(layer).\(name)", shape, range, dtype)
        }
        let sliding = layer != 2
        let kvDims = heads.keys * heads.width
        if layer > 0 { value("attention_input.query", sliding ? [width] : [3, width], small) }
        value("mlp_input.query", [width], small)
        value("mlp.gate.weight", [experts, width], small, .float16)
        value("post_attention_layernorm.weight", [width], norm)
        value("post_attention_convolution.conv1d.weight", [width, 1, 4], small)
        value("post_mlp_convolution.conv1d.weight", [width, 1, 4], small)
        for norms in sliding
            ? ["input_layernorm"] : ["q_input_layernorm", "k_input_layernorm", "v_input_layernorm"]
        {
            value("\(norms).weight", [width], norm)
        }
        value("self_attn.sink_proj.weight", [heads.count, width], small)
        value("self_attn.q_proj.norm.scale", [heads.count, heads.width], norm)
        value("self_attn.relative_position_bias.norm.scale", [heads.count, heads.relative], norm)
        value(
            "self_attn.relative_position_bias.proj", [heads.relative, sliding ? 8 : 16], small)
        for name in ["k_proj", "v_proj"] {
            if sliding {
                value("self_attn.\(name).sconv.conv1d.weight", [kvDims, 1, 4], small)
            } else {
                value("self_attn.\(name).sconv.static_weight", [4, kvDims], small)
                value("self_attn.\(name).sconv.weight_proj.weight", [heads.keys * 4, width], small)
            }
        }
        if core.contains(layer) {
            for gate in ["q", "k", "v", "mlp"].map({ "\($0)_message_gate" }) {
                value("\(gate).down_proj.weight", [8, 2 * width], small, .float16)
                value("\(gate).forget_gate_proj.weight", [width, 8], small, .float16)
                value("\(gate).message_gate_proj.weight", [width, 8], small, .float16)
            }
        }
    }
}
