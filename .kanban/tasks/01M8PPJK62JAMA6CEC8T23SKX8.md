---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8prc1yp50rr6swpt3xskd14
  text: 'From ^h31nqgp (merged on qwen4-exp): full-attention layers use CacheList(KVCacheSimple attention, KVCacheSimple indexer keys). The fork''s staged speculative rounds (KVCacheRound / RotatingStagedKVCache) do not accept CacheList entries, so MTP verify on these layers falls back to unstaged, trim-based decoding. Decide here: accept the fallback (measure it), or teach staged rounds about a two-child CacheList. The user''s goal is speed with cache reuse; MTP must not be slower than plain. Also note that the mlx-vlm drafter uses a QSAKVCache for its one layer; in the fork that is Qwen4ExpAttention.makeCache().'
  timestamp: 2026-11-30T17:34:48.278257+00:00
depends_on:
- 01M8PPHCDB20S7EBCYWVH5RFQ1
- 01M8PPHQ511PZDWPZ9BH31NQGP
position_column: todo
position_ordinal: '8480'
title: 'qwen4_exp: MTP drafter from the target''s own model-mtp file'
---
Part of ^bwxh369 (umbrella; read its comments). Branch: qwen4-exp.

Reference: mlx-vlm at /System/Volumes/Data/Users/wballard/.cache/uv/archive-v0/5gvEHnhvvg8s1VF1/mlx_vlm/speculative/drafters/qwen4_exp_mtp/ (qwen4_exp_mtp.py, config.py, split.py) and ../mtp_base.py (AutoregressiveMTPDraftModel). The drafter: pre_fc_norm_embedding (d) and pre_fc_norm_hidden (one RMSNorm across all hc·d), fc_embedding, fc_hidden applied per stream, fused = proj_embed[..., None, :] + proj_hidden, one Qwen4Exp decoder layer with QSA attention and no PLE, then hyper_connection_mixer, then the target's lm_head. Input hidden is the target's pre-mixer hyper streams [B, T, 4·2560]. sanitize strips mtp. / model.mtp. / language_model.mtp. and splits experts.gate_up_proj.

Fork integration: follow how Qwen35MTP.swift (Libraries/MLXLLM/Models and MLXVLM) plugs into ResumableMTPDrafterModel / MTPSpeculativeTokenIterator / ShiftedMTPDrafter / QwenMTP.makeCache, and how Inkling 2's drafter names its own mtp.safetensors. Add an MTPDrafterRegistration for qwen4_exp.

HARD requirement from Router: the drafter loader reads model.safetensors.index.json first. When the full model is cached, that index is valid and would load the main weights as the drafter. The qwen4_exp registration must name its own file explicitly (model-mtp-00001-of-00001.safetensors, 54 mtp.* tensors) and never resolve through the index. Test: load the drafter from a directory that holds the full index plus the mtp file, and get exactly the mtp tensors.

Depends on the PLE/GatedResidual and QSA cards for the layer pieces. The target model (assembly card ^ the 'assemble the model' card) is needed for the end-to-end test. Build the drafter module and its unit tests (tiny config, goldens from the mlx-vlm reference via `uv run --with mlx --with numpy`, PYTHONPATH set to the uv archive's parent if usable) as soon as the layer cards land. Do the end-to-end MTP generation after assembly.

Acceptance: greedy MTP output equals plain greedy output on the tiny model; the acceptance rate is reported; MTP with ChatSession prompt-cache reuse across two turns works (user requirement). Real-checkpoint MTP on the 4-bit-mtp needs the 2-Mac cluster (sharding card). On one Mac, check the drafter loads from the 4-bit-mtp directory: index present, mtp file only, 1.61 GiB.

Tell foundationmodelsacpagent-a1 and foundationmodelscluster-a7 (SendMessage) the MTPDrafterRegistration name and the sha when pushed. Build and test per CLAUDE.md; swift-format; commit on qwen4-exp. #qwen4-exp #mtp