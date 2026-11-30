"""Tiny qwen4_exp checkpoint in the real (mlx-vlm) naming, and reference goldens.

Builds a tiny `qwen4_exp` model of the mlx-lm reference (bf0446b), quantizes it
the way mlx-community/Qwen3.8-Flash-Next-4bit-mtp is quantized (4-bit gs32,
8-bit gs64 on `mlp.gate` and `mlp.shared_expert_gate`), and writes it in the
layout of that checkpoint:

- every key under `language_model.`;
- `input_mix_weight_down` of each decoder hyper connection split into the mix
  rows and the `block_inject_weight` rows;
- each n-gram table stored as equal row shards `ngram_embedding.shards.K`,
  padded at the end, beside the three hash constants;
- the `1 + w` norms stored as `w` (mlx-vlm layout, so sanitize folds them);
- the conv1d of layer 0 in the torch layout `(C, 1, K)`, the others in the
  mlx layout `(C, K, 1)`, as the real checkpoint stores them;
- extra `mtp.*` and `vision_tower.*` tensors that a text model drops.

The goldens come from the model the reference `sanitize` loads back from that
checkpoint, so they are what a correct port computes from the same files.

Run:
  MLX_ENABLE_TF32=0 PYTHONPATH=<mlx-lm clone> \
    uv run --python 3.12 --with mlx --with numpy python qwen4exp_model_goldens.py <out dir>

Writes `<out dir>/Qwen4ExpTiny/{config.json,model.safetensors}` and
`<out dir>/Qwen4ExpTinyGoldens.safetensors`.
"""

import copy
import json
import os
import sys
import types

_package = types.ModuleType("mlx_lm")
_package.__path__ = [
    os.path.join(p, "mlx_lm") for p in os.environ["PYTHONPATH"].split(os.pathsep)
]
sys.modules["mlx_lm"] = _package

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from mlx_lm.models.qwen4_exp import checkpoint, layers
from mlx_lm.models.qwen4_exp.config import ModelArgs
from mlx_lm.models.qwen4_exp.model import Model

OUT = sys.argv[1]
CKPT = os.path.join(OUT, "Qwen4ExpTiny")
os.makedirs(CKPT, exist_ok=True)

TEXT = dict(
    model_type="qwen4_exp_text",
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    vocab_size=64,
    rms_norm_eps=1e-6,
    rope_parameters=dict(
        rope_theta=10000.0, partial_rotary_factor=0.25, rope_type="default",
        mrope_section=[11, 11, 10], mrope_interleaved=True,
    ),
    eos_token_id=7,
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=32,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    hc_count=4,
    hc_lowrank=32,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=32,
    indexer_budget=8,
    indexer_compress_ratio=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=50,
    ple_embed_dim=128,
    ple_conv_kernel_size=4,
    # 1-based: layers 0 and 2, both linear.
    ple_layer_ids=[1, 3],
    full_attention_interval=2,
    output_gate_type="sigmoid",
    hidden_act="silu",
    tie_word_embeddings=False,
)
SHARDS = 3
QUANT = dict(group_size=32, bits=4, mode="affine")
GATE_QUANT = dict(group_size=64, bits=8, mode="affine")

mx.random.seed(20261130)
args = ModelArgs(model_type="qwen4_exp", text_config=copy.deepcopy(TEXT))
model = Model(args)

# Values a checkpoint would have: norms near 1, real conv kernels, gates.
for path, m in model.named_modules():
    if isinstance(m, layers.RMSNorm):
        m.weight = 1.0 + 0.25 * mx.random.normal(m.weight.shape)
    if isinstance(m, layers.RMSNormGated):
        m.weight = 1.0 + 0.25 * mx.random.normal(m.weight.shape)
    if isinstance(m, nn.Conv1d):
        m.weight = 0.5 * mx.random.normal(m.weight.shape)
    if isinstance(m, layers.GatedDeltaNet):
        m.A_log = mx.random.uniform(-1.0, 1.0, m.A_log.shape)
        m.dt_bias = mx.random.normal(m.dt_bias.shape)
mx.eval(model.parameters())


def predicate(path, module):
    if not hasattr(module, "to_quantized"):
        return False
    if path.endswith("mlp.gate") or path.endswith("mlp.shared_expert_gate"):
        return dict(group_size=GATE_QUANT["group_size"], bits=GATE_QUANT["bits"])
    return True


nn.quantize(model, group_size=QUANT["group_size"], bits=QUANT["bits"], class_predicate=predicate)
mx.eval(model.parameters())

# ---------------------------------------------------------------- checkpoint
params = dict(tree_flatten(model.parameters()))
raw = {}
hc = TEXT["hc_count"]
lowrank = TEXT["hc_lowrank"]
for k, v in params.items():
    # The 1 + w norms go back to w.
    if k.endswith(checkpoint._FOLD_ONE):
        v = v - 1.0
    # Layer 0's deltanet conv in the torch layout.
    if k == "model.layers.0.linear_attn.conv1d.weight":
        v = v.transpose(0, 2, 1)
    raw[k] = v

# Split the block inject rows off each decoder hyper connection.
for k in [k for k in raw if ".layers." in k and "_hyper_connection.input_mix_weight_down." in k]:
    v = raw.pop(k)
    prefix, name = k.rsplit(".input_mix_weight_down.", 1)
    raw[f"{prefix}.input_mix_weight_down.{name}"] = v[:lowrank]
    raw[f"{prefix}.block_inject_weight.{name}"] = v[lowrank:]

# Per-head n-gram tables to equal row shards, padded at the end.
for layer in range(TEXT["num_hidden_layers"]):
    p = f"model.layers.{layer}.ple.ple_embedding."
    if f"{p}ngram_embedding.0.weight" not in raw:
        continue
    table = model.model.layers[layer].ple.ple_embedding
    heads = len(table.head_vocab_sizes)
    for name in ("weight", "scales", "biases"):
        full = mx.concatenate([raw.pop(f"{p}ngram_embedding.{h}.{name}") for h in range(heads)])
        rows = -(-full.shape[0] // SHARDS)
        pad = rows * SHARDS - full.shape[0]
        full = mx.concatenate([full, mx.zeros((pad, full.shape[1]), dtype=full.dtype)])
        for s in range(SHARDS):
            raw[f"{p}ngram_embedding.shards.{s}.{name}"] = full[s * rows : (s + 1) * rows]
    raw[f"{p}layer_multipliers"] = table._mults
    raw[f"{p}ngram_heads_vocab_sizes"] = table._sizes
    raw[f"{p}ngram_heads_offsets"] = table._offsets

ckpt = {f"language_model.{k}": v for k, v in raw.items()}
# Tensors a text model drops.
ckpt["mtp.fc_hidden.weight"] = mx.random.normal((8, 8))
ckpt["mtp.layers.0.mlp.gate.weight"] = mx.random.normal((4, 8))
ckpt["vision_tower.patch_embed.proj.weight"] = mx.random.normal((8, 3))
ckpt["vision_tower.blocks.0.norm1.weight"] = mx.random.normal((8,))
mx.eval(ckpt)
mx.save_safetensors(os.path.join(CKPT, "model.safetensors"), ckpt, metadata={"format": "mlx"})

quantization = dict(QUANT)
for layer in range(TEXT["num_hidden_layers"]):
    for gate in ("mlp.gate", "mlp.shared_expert_gate"):
        quantization[f"language_model.model.layers.{layer}.{gate}"] = dict(GATE_QUANT)
    if f"model.layers.{layer}.ple.ple_embedding.layer_multipliers" in raw:
        for s in range(SHARDS):
            key = f"language_model.model.layers.{layer}.ple.ple_embedding.ngram_embedding.shards.{s}"
            quantization[key] = dict(QUANT)
quantization["mtp.layers.0.mlp.switch_mlp.gate_proj"] = dict(QUANT)
config = dict(
    architectures=["Qwen4ExpForConditionalGeneration"],
    model_type="qwen4_exp",
    eos_token_id=[7, 6],
    language_model_only=False,
    quantization=quantization,
    quantization_config=quantization,
    tie_word_embeddings=False,
    text_config=TEXT,
    vision_config=dict(depth=1, hidden_size=8),
)
with open(os.path.join(CKPT, "config.json"), "w") as f:
    json.dump(config, f, indent=1)

# ----------------------------------------------- load back through sanitize
loaded_args = ModelArgs(model_type="qwen4_exp", text_config=copy.deepcopy(TEXT))
loaded = Model(loaded_args)
weights = mx.load(os.path.join(CKPT, "model.safetensors"))
sanitized = loaded.sanitize(weights)


def loaded_predicate(path, module):
    if not hasattr(module, "to_quantized") or f"{path}.scales" not in sanitized:
        return False
    if path.endswith("mlp.gate") or path.endswith("mlp.shared_expert_gate"):
        return dict(group_size=GATE_QUANT["group_size"], bits=GATE_QUANT["bits"])
    return True


nn.quantize(loaded, group_size=QUANT["group_size"], bits=QUANT["bits"], class_predicate=loaded_predicate)
loaded.load_weights(list(sanitized.items()), strict=True)
mx.eval(loaded.parameters())

# The round trip must give the quantized model back.
for k, v in tree_flatten(model.parameters()):
    w = dict(tree_flatten(loaded.parameters()))[k]
    assert mx.allclose(v, w, atol=1e-6).item(), k

# ------------------------------------------------------------------- goldens
T = 20
ids = mx.random.randint(0, TEXT["vocab_size"], (1, T)).astype(mx.int32)
ids[0, 4] = TEXT["eos_token_id"]
ids[0, 11] = TEXT["eos_token_id"]


def hyper_streams(m, inputs, cache):
    """The pre-mixer streams, as `Qwen4ExpModel.__call__` builds them."""
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask

    inner = m.model
    h = inner.embed_tokens(inputs)
    attn_cache = cache[inner.first_attention]
    mask = create_attention_mask(h, cache=attn_cache[0])
    conv_mask = create_ssm_mask(h, cache=cache[inner.first_linear])
    h = mx.tile(h, (1, 1, inner.hc))
    for layer, c in zip(inner.layers, cache, strict=True):
        h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=inputs)
    return h


cache = loaded.make_cache()
streams = hyper_streams(loaded, ids, cache)
one_shot = loaded.lm_head(loaded.model.hyper_connection_mixer(streams))
check = loaded(ids, cache=loaded.make_cache())
assert mx.allclose(one_shot, check, atol=1e-5).item()

cache = loaded.make_cache()
chunks = []
for lo, hi in [(0, 7), (7, 13), (13, T)]:
    chunks.append(loaded(ids[:, lo:hi], cache=cache))
chunked = mx.concatenate(chunks, axis=1)
token = mx.argmax(chunked[:, -1], axis=-1)
decoded, tokens = [], []
for _ in range(3):
    tokens.append(token)
    out = loaded(token[:, None].astype(mx.int32), cache=cache)
    decoded.append(out)
    token = mx.argmax(out[:, -1], axis=-1)
decoded = mx.concatenate(decoded, axis=1)
decode_tokens = mx.stack(tokens, axis=1).astype(mx.int32)

print("one-shot vs chunked max diff", mx.abs(one_shot - chunked).max().item())
goldens = dict(
    ids=ids,
    logits=one_shot,
    hyperStreams=streams,
    chunkedLogits=chunked,
    decodeTokens=decode_tokens,
    decodeLogits=decoded,
)
mx.save_safetensors(os.path.join(OUT, "Qwen4ExpTinyGoldens.safetensors"), goldens)
print("wrote", CKPT, "and goldens; keys:", len(ckpt))
