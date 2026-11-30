---
assignees:
- claude-code
depends_on:
- 01M8PPHCDB20S7EBCYWVH5RFQ1
- 01M8PPHQ511PZDWPZ9BH31NQGP
position_column: todo
position_ordinal: '8380'
title: 'qwen4_exp: assemble the model, load the checkpoint, generate on one Mac with prompt-cache reuse'
---
Part of ^bwxh369 (umbrella). Branch: qwen4-exp. Builds on ^vh5rfq1 (PLE, GatedResidual) and ^h31nqgp (QSA attention).

Reference: mlx-lm bf0446b at /private/tmp/claude-501/-Users-wballard-github-swissarmyhammer-mlx-swift-lm/cec423ac-677b-4ab7-8064-e88048281eea/scratchpad/ref/mlx-lm/mlx_lm/models/qwen4_exp/ (model.py, config.py, checkpoint.py sanitize, layers.py GatedDeltaNet/SparseMoeBlock/DecoderLayer).

Scope:
- Configuration: model_type qwen4_exp with text_config (qwen4_exp_text). Mixed quantization: 4-bit gs32 default, 8-bit gs64 on mlp.gate and shared_expert_gate. Read the per-key quantization overrides.
- GatedDeltaNet: in_proj_qkv / in_proj_z / in_proj_b / in_proj_a (separate, unlike Qwen3.5's fused in_proj_qkvz), conv1d, RMSNormGated with output_gate_type sigmoid. Reuse the fork's GatedDelta kernels and the Qwen3.5 GDN code where the math matches. The cache is ArraysCache; a PLE layer's cache has 4 slots (conv, recurrent, PLE conv, n-gram history). Fork rule (CLAUDE.md): ArraysCache.advance moves offset; never add a manual offset +=.
- SparseMoeBlock: float32 router logits, argpartition top-10 of 512, softmax over the top-k, SwitchGLU, shared expert with a sigmoid gate. Reuse the fork's SwitchGLU / fused router top-k.
- DecoderLayer and model: tile the embedding into hc_count=4 streams, PLE on ple_layer_ids (1-based; the real config has [2], so layer index 1), attn/mlp GatedResidual + inject, final hyper_connection_mixer (no final norm), lm_head. The model must be able to return the pre-mixer hyper streams [B, T, 4·2560] for the MTP drafter card.
- sanitize: prefixes (language_model., model.language_model.), drop vision and mtp.*, the n-gram shards to per-head tables (helpers from ^vh5rfq1), the block_inject merge, the conv1d transpose, the 1 + w fold rules (fold only for HF / mlx-vlm flat layouts, exactly as the reference decides), expert gate_up split.
- Register qwen4_exp in the LLM model type registry, and in the VLM loading path if that is how Router loads it (Router loads Qwen3.8 through loadModelContainer, the VLM path; for qwen4_exp text-only, make sure loadModelContainer resolves it, with no vision tower loaded).
- newCache: CacheList(KVCacheSimple, KVCacheSimple) for full attention, ArraysCache(2 or 4) for linear. Add qwen4_exp to HybridRecurrentCacheOffsetTests (CLAUDE.md after-merge step 2).
- Prompt-cache reuse (user requirement: speed only counts if multi-turn caching works): a ChatSession second turn must reuse the cache. The prompt cache keeps a cache only when each cache offset equals the length of its token ledger, so check the PLE n-gram history and conv slots survive checkpoint, restore and trim.

TDD: a tiny random-weight config (a few layers, mixing linear and full, one PLE layer, small experts) with a golden logits test against the Python reference (`uv run --with mlx --with numpy`, PYTHONPATH set to the clone). Also: sanitize on a synthetic checkpoint in the real naming (language_model.*, shards.K, block_inject_weight); chunked prefill plus decode equals one-shot; a two-turn ChatSession reuses the cache and matches a cold run.

Real checkpoint (IntegrationTesting, pinned through #hubDownloader(), no env gate): mlx-community/Qwen3.8-Flash-Next-OptiQ-2bit (about 75 GiB; the 4-bit-mtp at 105 GiB does not fit one Mac). Check what is in ~/.cache/huggingface/hub first. Memory: the Mac has 96 GiB and a ~77.8 GiB Metal working set, so keep the context short. Real-model GPU runs are shared with other sessions: before one, message foundationmodelsacpagent-a1 (SendMessage) and do not overlap another big run. Acceptance: coherent greedy text on a short prompt, and the first tokens match the Python reference on the same prompt if it can run here (otherwise record why).

Build and test per CLAUDE.md, all five bundles before calling it done. swift-format. Commit on qwen4-exp. #qwen4-exp