---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8pswpwfdq3acz3tps2nnfnb
  text: 'The user wants real-model testing ONLY through this 2-Mac split ("just test on multi mac"), as early as possible. This card therefore runs in parallel with ^nrkamm2 (assembly). Start with layer-level sharding and its tiny 2-rank tests on the merged layer modules: QSA attention head split, PLE rank-local lookup + all-sum, GDN head split, MoE/shared expert intermediate split. Wire TensorParallelShardable on the full model when ^nrkamm2 lands on qwen4-exp (coordinate by rebasing). The first real run is mlx-community/Qwen3.8-Flash-Next-4bit-mtp on m5u1 + m5u2. Message foundationmodelsacpagent-a1 before it, and coordinate with foundationmodelscluster-a7 (planner at FoundationModelsCluster 8627be9).'
  timestamp: 2026-11-30T18:01:22.575347+00:00
- actor: claude-code
  id: 01m8ptn1p242h26v4qn570kc17
  text: |-
    Picked up (worktree branch worktree-agent-a10c0775f5c76c224, reset to qwen4-exp c301b144). Research:
    - 2-rank tests in one process: Tests/MLXLMTestSupport/TensorParallelShares (keep(rank:of:in:splits) + sum(over:)), as Qwen35MoETensorParallelTests does; no cluster. The real 2-process check is scripts/shard-check.sh --tiny <family> (ShardCheck tiny-checkpoint, recipe per family in Tests/MLXLMTestSupport/TinyShardCheckpoint.swift, ring on localhost).
    - Sharded load (loadShardedModelContext): lazy load + sanitize of the whole checkpoint, then per layer willShard eval(full layer) -> shard -> didShard eval(shares). So layer 1's full PLE (29.8 GiB) evaluates once per rank before its window slice is kept; with the weight broadcast hook (rank 1 without files) the full PLE is all-summed over the link. Steady state matches the agreed placement; the transient is reported.
    - Qwen4ExpAttention.attentionHeads/kvHeads are `let`; sharding needs them settable (adoptShardedHeads, as Qwen35Attention).
    - Shard layout of the n-gram tables: split_ngram_parts (128) shards of ceil(sum(sizes)/parts) rows (320,001,446/128 -> 2,500,012).
    - ^nrkamm2 (branch qwen4-exp-model) has no commits yet; GDN/MoE Swift types do not exist on the base. Reference GDN has the same q/k/v/z/b/a layout as Qwen35GatedDeltaNet.
  timestamp: 2026-11-30T18:14:40.066432+00:00
- actor: claude-code
  id: 01m8pv1mmpcrqarnbrhgccrn9g
  text: 'Step 1 (part): f91edbc6 on worktree-agent-a10c0775f5c76c224 — Qwen4ExpTensorParallel.swift (Qwen4ExpAttentionShares, Qwen4ExpAttention.headSplits, Qwen4ExpNGramRowWindow, Qwen4ExpNGramShardPlan), Qwen4ExpAttention.adoptShardedHeads (heads now private(set) var), Qwen4ExpNGramEmbedding.keepRows + windowed lookup (zeros outside the window), splitRows accepts zero-size tables (it trapped on a zero size at a shard edge: `Range requires lowerBound <= upperBound`). Tests (Qwen4ExpTensorParallelTests, 12 cases) green: attention head shares sum to the whole attention through a sparse prefill (12 tokens > budget 8) + 3 decode steps; real layout windows (shardRows 2,500,012, rank 0 heads 0-8, rank 1 heads 8-15, head 8 split at 160,000,768 from 160,000,374); kept rows == splitRows(rank''s shards, clipped sizes); 4-bit gs32 lookups of 2 ranks sum exactly to the whole through prefill + decode. Design note: in the sharded load the per-head tables come from sanitize (all shards, lazy) and keepRows slices the window after the layer''s willShard eval, so it also works with the weight-broadcast hook. GDN / MoE wait for ^nrkamm2 (no commits on qwen4-exp-model yet).'
  timestamp: 2026-11-30T18:21:32.694021+00:00
- actor: claude-code
  id: 01m8pvnv5w7kxjaqfpx7nfj4kq
  text: 'Coordinator note received: ^nrkamm2 is asked to reuse Qwen35SparseMoeBlock for the qwen4_exp MoE (same keys), so the MoE / shared-expert split will reuse the Qwen3.5 TP code (Qwen35TensorParallelPlan.expertSplits, makeInputShard of shared_expert.down_proj, adoptShardedExperts) — no separate MoE shard path is written. Order: attention (done), PLE (done), GDN next. The GDN Swift type does not exist on qwen4-exp yet; if ^nrkamm2 reuses Qwen35GatedDeltaNet the Qwen3.5 GDN split (in_proj_qkv segments [keyDim, 2·keyDim], z/b/a, conv1d, A_log, dt_bias, out_proj) applies as is; otherwise a GDN split is written for the new type once it lands. Drafter: MTPDrafterRegistration.qwen4Exp, rank 0 only (MLXLMCommon/Qwen4ExpMTPTarget.swift).'
  timestamp: 2026-11-30T18:32:34.748393+00:00
- actor: claude-code
  id: 01m8pvp8xx2fw6wjgbng058cm0
  text: 'Peeked (read-only) at ^nrkamm2''s uncommitted worktree: it writes its own Qwen4ExpGatedDeltaNet (sigmoid RMSNormGated, op path, keyHeads/valueHeads as vars for TP; in_proj_qkv/z/b/a, conv1d, dt_bias, A_log, out_proj), not Qwen35GatedDeltaNet. So the GDN split is new code for that type (Qwen3.5 layout: in_proj_qkv and conv1d segments [keyDim, 2·keyDim], z/b/a/dt_bias/A_log by value head, out_proj sharded-to-all). Written once the type is committed on qwen4-exp, to avoid coding against moving work.'
  timestamp: 2026-11-30T18:32:48.829159+00:00
- actor: claude-code
  id: 01m8pvq20dcg66exrcf96v3rsy
  text: 'Full run on f91edbc6 (build with xctest per CLAUDE.md), all five bundles exit 0: MLXLMTests XCTest 1288/0 failures + Swift Testing 2919 passed (3 pre-existing known issues, same as ^vh5rfq1''s run); MLXGuidedGenerationTests 96; MLXFoundationModelsTests 776; CXGrammarTests 7; MLXHuggingFaceMacrosTests 11. Waiting for ^nrkamm2 on qwen4-exp for step 2.'
  timestamp: 2026-11-30T18:33:14.509031+00:00
- actor: claude-code
  id: 01m8py10fqcbfhxsv275971rbp
  text: 'Step 2 landed as ce03015b (rebased onto qwen4-exp 41c0cc22, clean): Qwen4ExpTensorParallelPlan + Qwen4ExpDecoderLayer makeShards/shard + Qwen4ExpModel: TensorParallelShardable; qwen4_exp in shardableModelFamilies; MoE group all-sum on the model''s own Qwen4ExpSparseMoeBlock (float32 router, the one MoE per coordinator); GDN edits limited to the head split (adoptShardedHeads sets keyHeads/valueHeads; projections, conv1d, A_log, dt_bias, out_proj) — no snapshot/cache path touched; PLE edits limited to lookup + keepRows(summingAcross:) all-sum. Config reads split_ngram_parts (real config: text_config.split_ngram_parts = 128); sanitize throws Qwen4ExpCheckpointError.ngramShardLayoutMismatch if the checkpoint shards differ from the stated layout (128 x ceil(sum/128)). Tiny shard checkpoint recipe (TinyShardCheckpoint "qwen4_exp": 4 layers, 2 PLE layers each with a straddling head, 4-bit gs32 + 8-bit gs64 routers). In-process tests green: plan (7), GDN and MoE share sums (2), placement (2: every layer tensor split/whole/ngram exactly as agreed; every non-layer tensor whole), sanitize (17), TinyShardCheckpointTests, RemoteModelExecutorTests (52). Running scripts/shard-check.sh --tiny qwen4_exp (2 ring processes on localhost: teacher-forced + announce) now.'
  timestamp: 2026-11-30T19:13:37.783542+00:00
- actor: claude-code
  id: 01m8pyssn89de5amr4bfmfy875
  text: |-
    ### implement — changed
    - evidence: branch worktree-agent-a10c0775f5c76c224 at ce03015b (on qwen4-exp 41c0cc22); step 1 f91edbc6 already merged (d467e770). Files: Libraries/MLXLLM/Models/{Qwen4ExpTensorParallel (new), Qwen4ExpAttention, Qwen4ExpPLE, Qwen4Exp (MoE all-sum only), Qwen4ExpCheckpoint, Qwen4ExpSanitize, Qwen4ExpConfiguration}.swift, Libraries/MLXLMCommon/Remote/RemoteModelExecutor.swift, distributed-inference.md, Tests/MLXLMTestSupport/{TinyShardCheckpoint, TensorParallelShares}.swift, Tests/MLXLMTests/{Qwen4ExpTensorParallelTests, Qwen4ExpModelTensorParallelTests (new), Qwen4ExpSanitizeTests, Qwen4ExpCheckpointTests}.swift.
    - scripts/shard-check.sh --tiny qwen4_exp (2 ring processes, localhost): PASS teacher-forced (prefill + 8 decode, max abs logit diff 4e-4, argmax agrees 9/9) and PASS announce (tokens equal). Covers the PLE all-sum with a straddling head on both PLE layers.
    - five bundles (swift build --build-tests + xcrun xctest): MLXLMTests 1293 XCTest + 2981 Swift Testing, 0 failures (3 pre-existing known issues); MLXGuidedGenerationTests 96; MLXFoundationModelsTests 776; CXGrammarTests 7; MLXHuggingFaceMacrosTests 11. No new warnings.
    - placement deviation: none. Notes: (1) the PLE shard rows come from text_config.split_ngram_parts (128) as ceil(320,001,446/128)=2,500,012, and sanitize now rejects a checkpoint whose shards differ; (2) load transient: the sharded loader evaluates each layer whole before splitting, so layer 1's full n-gram tables (29.8 GiB) materialize once per rank before the window slice (with the weight-broadcast hook they cross the link); steady state is the agreed ~52 GiB/rank.
    - next: real 2-Mac run (not started), coordinated by the user; then /review.
  timestamp: 2026-11-30T19:27:09.992183+00:00
depends_on:
- 01M8PPHCDB20S7EBCYWVH5RFQ1
- 01M8PPHQ511PZDWPZ9BH31NQGP
position_column: doing
position_ordinal: '8180'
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