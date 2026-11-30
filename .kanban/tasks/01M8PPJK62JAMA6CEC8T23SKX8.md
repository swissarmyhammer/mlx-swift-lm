---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8prc1yp50rr6swpt3xskd14
  text: 'From ^h31nqgp (merged on qwen4-exp): full-attention layers use CacheList(KVCacheSimple attention, KVCacheSimple indexer keys). The fork''s staged speculative rounds (KVCacheRound / RotatingStagedKVCache) do not accept CacheList entries, so MTP verify on these layers falls back to unstaged, trim-based decoding. Decide here: accept the fallback (measure it), or teach staged rounds about a two-child CacheList. The user''s goal is speed with cache reuse; MTP must not be slower than plain. Also note that the mlx-vlm drafter uses a QSAKVCache for its one layer; in the fork that is Qwen4ExpAttention.makeCache().'
  timestamp: 2026-11-30T17:34:48.278257+00:00
- actor: claude-code
  id: 01m8ptsmqadsyzr64vygygpzd7
  text: |-
    Research (2026-11-30, branch qwen4-exp-mtp from qwen4-exp c301b144):
    - Real 4-bit-mtp: model.safetensors.index.json maps all 3821 keys INCLUDING the 54 mtp.* keys to model-mtp-00001-of-00001.safetensors, and that file name starts with "model", so both the index path and the conventional model*.safetensors fallback of safetensorWeightURLs pick all 23 files (105 GiB, and ModelWeightResidency raises to cover all of it). The Inkling 2 pattern (additionalWeightFiles + excludedCheckpointNamespaces) still resolves through the index, so it does not meet the hard requirement. Plan: a new MLXLMCommon protocol whose model names the ONLY files it loads; loadWeights uses those names for every selection but .skipped and throws if one is missing.
    - mtp file layout: experts already split and quantized as mtp.layers.0.mlp.switch_mlp.{gate,up,down}_proj (4-bit gs32), the three hyper connections' input_mix_weight_down/up and block_inject_weight 4-bit gs32, everything else bf16 (attention q/k/v/o, indexer, fc_embedding/fc_hidden, shared expert, mlp.gate). config.json per-layer quantization keys are "mtp.layers.0...." so the drafter keeps an `mtp` module namespace (as Qwen35MTPDraftModel). Norms are stored centered (mlx-vlm Qwen4ExpRMSNorm uses 1 + w, no conversion), so the drafter sanitize always folds 1 + w on pre_fc_norm_*, hc_norm, q_norm, k_norm, q_layernorm, k_layernorm, and merges block_inject_weight into input_mix_weight_down.
    - mlx-vlm drafter: forward returns (mixer(streams), streams); logits = target lm_head(drafter mixer(streams)); the chained hidden is the drafter's own pre-mixer streams [B,T,4d]. The fork's ShiftedMTPDrafter takes an lmHead Linear, so it needs a head closure (lm_head after the drafter's mixer).
    - mlx-vlm accept_verified_tokens keeps the drafter's own entries for accepted drafts; the fork's commit re-appends from the target verify hidden (equal to a cold prefill). Goldens therefore cover fuse, prefill seed, and the chain; commit equivalence is a Swift-side property test.
    - mlx-vlm imports with bare namespace packages plus `uv run --python 3.12 --with mlx --with numpy --with pillow --with transformers`.
    - Download: a registry entry with downloadPatterns [model-mtp-00001-of-00001.safetensors, config.json] keeps a by-id drafter load from fetching 105 GiB.
    - Target requirement (for ^nrkamm2): protocol Qwen4ExpMTPTarget (embedding, lm_head, stream shape) plus emitting the pre-mixer streams to mtpLastHiddenStatesKey under mtpEmitFlagKey. Sent to main for relay.
  timestamp: 2026-11-30T18:17:10.634520+00:00
depends_on:
- 01M8PPHCDB20S7EBCYWVH5RFQ1
- 01M8PPHQ511PZDWPZ9BH31NQGP
position_column: doing
position_ordinal: '8280'
title: 'qwen4_exp: MTP drafter from the target''s own model-mtp file'
---
Part of ^bwxh369 (umbrella; read its comments). Branch: qwen4-exp.

Reference: mlx-vlm at /System/Volumes/Data/Users/wballard/.cache/uv/archive-v0/5gvEHnhvvg8s1VF1/mlx_vlm/speculative/drafters/qwen4_exp_mtp/ (qwen4_exp_mtp.py, config.py, split.py) and ../mtp_base.py (AutoregressiveMTPDraftModel). The drafter: pre_fc_norm_embedding (d) and pre_fc_norm_hidden (one RMSNorm across all hc·d), fc_embedding, fc_hidden applied per stream, fused = proj_embed[..., None, :] + proj_hidden, one Qwen4Exp decoder layer with QSA attention and no PLE, then hyper_connection_mixer, then the target's lm_head. Input hidden is the target's pre-mixer hyper streams [B, T, 4·2560]. sanitize strips mtp. / model.mtp. / language_model.mtp. and splits experts.gate_up_proj.

Fork integration: follow how Qwen35MTP.swift (Libraries/MLXLLM/Models and MLXVLM) plugs into ResumableMTPDrafterModel / MTPSpeculativeTokenIterator / ShiftedMTPDrafter / QwenMTP.makeCache, and how Inkling 2's drafter names its own mtp.safetensors. Add an MTPDrafterRegistration for qwen4_exp.

HARD requirement from Router: the drafter loader reads model.safetensors.index.json first. When the full model is cached, that index is valid and would load the main weights as the drafter. The qwen4_exp registration must name its own file explicitly (model-mtp-00001-of-00001.safetensors, 54 mtp.* tensors) and never resolve through the index. Test: load the drafter from a directory that holds the full index plus the mtp file, and get exactly the mtp tensors.

Depends on the PLE/GatedResidual and QSA cards for the layer pieces. The target model (assembly card ^ the 'assemble the model' card) is needed for the end-to-end test. Build the drafter module and its unit tests (tiny config, goldens from the mlx-vlm reference via `uv run --with mlx --with numpy`, PYTHONPATH set to the uv archive's parent if usable) as soon as the layer cards land. Do the end-to-end MTP generation after assembly.

Acceptance: greedy MTP output equals plain greedy output on the tiny model; the acceptance rate is reported; MTP with ChatSession prompt-cache reuse across two turns works (user requirement). Real-checkpoint MTP on the 4-bit-mtp needs the 2-Mac cluster (sharding card). On one Mac, check the drafter loads from the 4-bit-mtp directory: index present, mtp file only, 1.61 GiB.

Tell foundationmodelsacpagent-a1 and foundationmodelscluster-a7 (SendMessage) the MTPDrafterRegistration name and the sha when pushed. Build and test per CLAUDE.md; swift-format; commit on qwen4-exp. #qwen4-exp #mtp