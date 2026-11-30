---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8pswpwfdq3acz3tps2nnfnb
  text: 'The user wants real-model testing ONLY through this 2-Mac split ("just test on multi mac"), as early as possible. This card therefore runs in parallel with ^nrkamm2 (assembly). Start with layer-level sharding and its tiny 2-rank tests on the merged layer modules: QSA attention head split, PLE rank-local lookup + all-sum, GDN head split, MoE/shared expert intermediate split. Wire TensorParallelShardable on the full model when ^nrkamm2 lands on qwen4-exp (coordinate by rebasing). The first real run is mlx-community/Qwen3.8-Flash-Next-4bit-mtp on m5u1 + m5u2. Message foundationmodelsacpagent-a1 before it, and coordinate with foundationmodelscluster-a7 (planner at FoundationModelsCluster 8627be9).'
  timestamp: 2026-11-30T18:01:22.575347+00:00
depends_on:
- 01M8PPHCDB20S7EBCYWVH5RFQ1
- 01M8PPHQ511PZDWPZ9BH31NQGP
position_column: todo
position_ordinal: '8580'
title: 'qwen4_exp: tensor-parallel sharding for the 2-Mac cluster'
---
Part of ^bwxh369 (umbrella; its comments hold the placement agreed with foundationmodelscluster-a7, whose planner at FoundationModelsCluster 8627be9 sizes to it: 52.1 GiB per rank plus 1.61 GiB of MTP on rank 0).

Placement:
- Split: q/k/v/o_proj (24 heads, 2 KV heads; q_proj carries the gate, so split gate and query per head together); switch_mlp and shared_expert gate/up/down (640 → 320 per rank, whole quantization groups); linear_attn in_proj_qkv / in_proj_z / in_proj_b / in_proj_a, out_proj, conv1d, A_log, dt_bias (16 key heads, 48 value heads; conv1d splits along the same q/k/v channel layout as in_proj_qkv).
- Whole on every rank: all norms, mlp.gate, shared_expert_gate, every *_hyper_connection.* and hyper_connection_mixer, self_attn.indexer.* (1 KV head), embed_tokens, lm_head, and the rest of layers.1.ple.* (key_proj, value_proj, conv1d, norms; about 24 MB).
- PLE ngram_embedding shards.K (29.8 GiB): split by K. Rank r holds K in [r·128/W, (r+1)·128/W). The reference concatenates per-head tables, and the checkpoint stores them as 128 equal row shards, so a head's table can straddle the rank boundary. Each rank looks up only the rows it holds and writes zeros for the others, then one all-sum on layer 1. The output is the same as the unsharded concatenation.
- mtp.*: rank 0 only (the drafter card). vision_tower: never loaded.
If the code shows any of this cannot work as written, message foundationmodelscluster-a7 before changing it.

Follow Libraries/MLXLLM/Models/Qwen35TensorParallel.swift (TensorParallelShardable) and the existing ShardCheck tiny-checkpoint tests. Add qwen4_exp to RemoteModelExecutor.shardableModelFamilies.

TDD: a tiny-checkpoint ShardCheck: 2-rank sharded logits equal the unsharded logits, including a PLE table whose head straddles the shard split, and a prefill plus a decode with a cache. Also a placement test listing which tensors are split and which are whole, matching the list above.

Real 2-Mac run of the 4-bit-mtp (m5u1 + m5u2): coordinate with foundationmodelscluster-a7 and foundationmodelsacpagent-a1; FoundationModelsCluster must adopt the sha. Send both of them the sha when pushed. Build and test per CLAUDE.md; swift-format; commit on qwen4-exp. #qwen4-exp #cluster