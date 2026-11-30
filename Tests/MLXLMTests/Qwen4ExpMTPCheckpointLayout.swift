// Generated from the safetensors header and config.json of
// mlx-community/Qwen3.8-Flash-Next-4bit-mtp (snapshot 825df623) by scratchpad
// goldens-mtp/mtp_layout.py; no tensor data was read. Do not edit by hand.

/// The MTP file of the real 4-bit-mtp checkpoint, as its header describes it.
enum Qwen4ExpMTPCheckpointLayout {
    /// The file the drafter reads.
    static let fileName = "model-mtp-00001-of-00001.safetensors"

    /// The `config.json`, reduced to the model type, the text configuration the
    /// drafter reads, and the quantization of the default and of the `mtp.` layers.
    static let configJSON =
        #"{"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text", "hidden_size": 2560, "num_hidden_layers": 48, "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256, "rms_norm_eps": 1e-06, "vocab_size": 248320, "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640, "shared_expert_intermediate_size": 640, "hc_count": 4, "hc_lowrank": 320, "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4, "mtp_num_hidden_layers": 1, "tie_word_embeddings": false, "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"}}, "quantization": {"group_size": 32, "bits": 4, "mode": "affine", "mtp.hyper_connection_mixer.input_mix_weight_down": {"group_size": 32, "bits": 4, "mode": "affine"}, "mtp.hyper_connection_mixer.input_mix_weight_up": {"group_size": 32, "bits": 4, "mode": "affine"}, "mtp.layers.0.attn_hyper_connection.block_inject_weight": {"group_size": 32, "bits": 4, "mode": "affine"}, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down": {"group_size": 32, "bits": 4, "mode": "affine"}, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up": {"group_size": 32, "bits": 4, "mode": "affine"}, "mtp.layers.0.mlp.switch_mlp.down_proj": {"group_size": 32, "bits": 4, "mode": "affine"}, "mtp.layers.0.mlp.switch_mlp.gate_proj": {"group_size": 32, "bits": 4, "mode": "affine"}, "mtp.layers.0.mlp.switch_mlp.up_proj": {"group_size": 32, "bits": 4, "mode": "affine"}, "mtp.layers.0.mlp_hyper_connection.block_inject_weight": {"group_size": 32, "bits": 4, "mode": "affine"}, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down": {"group_size": 32, "bits": 4, "mode": "affine"}, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up": {"group_size": 32, "bits": 4, "mode": "affine"}}}"#

    /// The 54 tensors of the file: name, safetensors dtype and shape.
    static let tensors: [(name: String, dtype: String, shape: [Int])] = [
        ("mtp.fc_embedding.weight", "BF16", [2560, 2560]),
        ("mtp.fc_hidden.weight", "BF16", [2560, 2560]),
        ("mtp.hyper_connection_mixer.hc_norm.weight", "BF16", [10240]),
        ("mtp.hyper_connection_mixer.input_mix_weight_down.biases", "BF16", [320, 320]),
        ("mtp.hyper_connection_mixer.input_mix_weight_down.scales", "BF16", [320, 320]),
        ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", "U32", [320, 1280]),
        ("mtp.hyper_connection_mixer.input_mix_weight_up.biases", "BF16", [10240, 10]),
        ("mtp.hyper_connection_mixer.input_mix_weight_up.scales", "BF16", [10240, 10]),
        ("mtp.hyper_connection_mixer.input_mix_weight_up.weight", "U32", [10240, 40]),
        ("mtp.layers.0.attn_hyper_connection.block_inject_weight.biases", "BF16", [4, 320]),
        ("mtp.layers.0.attn_hyper_connection.block_inject_weight.scales", "BF16", [4, 320]),
        ("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", "U32", [4, 1280]),
        ("mtp.layers.0.attn_hyper_connection.hc_norm.weight", "BF16", [10240]),
        ("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.biases", "BF16", [320, 320]),
        ("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.scales", "BF16", [320, 320]),
        ("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "U32", [320, 1280]),
        ("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.biases", "BF16", [10240, 10]),
        ("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.scales", "BF16", [10240, 10]),
        ("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "U32", [10240, 40]),
        ("mtp.layers.0.mlp.gate.weight", "BF16", [512, 2560]),
        ("mtp.layers.0.mlp.shared_expert.down_proj.weight", "BF16", [2560, 640]),
        ("mtp.layers.0.mlp.shared_expert.gate_proj.weight", "BF16", [640, 2560]),
        ("mtp.layers.0.mlp.shared_expert.up_proj.weight", "BF16", [640, 2560]),
        ("mtp.layers.0.mlp.shared_expert_gate.weight", "BF16", [1, 2560]),
        ("mtp.layers.0.mlp.switch_mlp.down_proj.biases", "BF16", [512, 2560, 20]),
        ("mtp.layers.0.mlp.switch_mlp.down_proj.scales", "BF16", [512, 2560, 20]),
        ("mtp.layers.0.mlp.switch_mlp.down_proj.weight", "U32", [512, 2560, 80]),
        ("mtp.layers.0.mlp.switch_mlp.gate_proj.biases", "BF16", [512, 640, 80]),
        ("mtp.layers.0.mlp.switch_mlp.gate_proj.scales", "BF16", [512, 640, 80]),
        ("mtp.layers.0.mlp.switch_mlp.gate_proj.weight", "U32", [512, 640, 320]),
        ("mtp.layers.0.mlp.switch_mlp.up_proj.biases", "BF16", [512, 640, 80]),
        ("mtp.layers.0.mlp.switch_mlp.up_proj.scales", "BF16", [512, 640, 80]),
        ("mtp.layers.0.mlp.switch_mlp.up_proj.weight", "U32", [512, 640, 320]),
        ("mtp.layers.0.mlp_hyper_connection.block_inject_weight.biases", "BF16", [4, 320]),
        ("mtp.layers.0.mlp_hyper_connection.block_inject_weight.scales", "BF16", [4, 320]),
        ("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", "U32", [4, 1280]),
        ("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", "BF16", [10240]),
        ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.biases", "BF16", [320, 320]),
        ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.scales", "BF16", [320, 320]),
        ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", "U32", [320, 1280]),
        ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.biases", "BF16", [10240, 10]),
        ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.scales", "BF16", [10240, 10]),
        ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", "U32", [10240, 40]),
        ("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", "BF16", [640, 2560]),
        ("mtp.layers.0.self_attn.indexer.k_layernorm.weight", "BF16", [128]),
        ("mtp.layers.0.self_attn.indexer.q_layernorm.weight", "BF16", [128]),
        ("mtp.layers.0.self_attn.k_norm.weight", "BF16", [256]),
        ("mtp.layers.0.self_attn.k_proj.weight", "BF16", [512, 2560]),
        ("mtp.layers.0.self_attn.o_proj.weight", "BF16", [2560, 6144]),
        ("mtp.layers.0.self_attn.q_norm.weight", "BF16", [256]),
        ("mtp.layers.0.self_attn.q_proj.weight", "BF16", [12288, 2560]),
        ("mtp.layers.0.self_attn.v_proj.weight", "BF16", [512, 2560]),
        ("mtp.pre_fc_norm_embedding.weight", "BF16", [2560]),
        ("mtp.pre_fc_norm_hidden.weight", "BF16", [10240]),
    ]
}
