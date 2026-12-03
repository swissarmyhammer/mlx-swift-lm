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
- actor: claude-code
  id: 01m8w7spnmqg0670nf91cf4n24
  text: |-
    ### review — findings
    - requirements check on origin/stable efdeb61c: Qwen4ExpTensorParallel.swift (Qwen4ExpAttentionShares, Qwen4ExpNGramRowWindow, Qwen4ExpNGramShardPlan, Qwen4ExpTensorParallelPlan with placement(ofLayerTensor:kind:)); PLE rank-local lookup + all-sum Qwen4ExpPLE.swift:365-426 (heldLookup zero outside the window, keepRows(summingAcross:), all-sum hung off the hidden chain :352-354); MoE all-sum Qwen4Exp.swift (Qwen4ExpSparseMoeBlock.adoptShardedExperts); shardable family in RemoteModelExecutor.shardableModelFamilies (test workerShardsQwen4Exp); 2-rank tests Qwen4ExpTensorParallelTests (straddling head 8, sums equal whole through prefill+decode), Qwen4ExpModelTensorParallelTests (GDN/MoE shares, placement); scripts/shard-check.sh --tiny qwen4_exp PASS per the implement comment. Real 2-Mac run done (memory qwen38-flash-next-status: greedy 26.4 tok/s fast synch off, 21.8 ms/token with fast synch, ~53 GiB per rank; cluster bench on stable).
    - evidence: review file on Qwen4ExpTensorParallel.swift (clean), Qwen4ExpTensorParallelTests.swift, Qwen4ExpModelTensorParallelTests.swift — 8 findings: Qwen4ExpTensorParallelTests.swift:133,134,247,339; Qwen4ExpModelTensorParallelTests.swift:219,223,313,321.
    - next: fix on branch qwen4-exp-card-gate, re-review
  timestamp: 2026-12-02T20:40:36.276777+00:00
- actor: claude-code
  id: 01m8wnyvxmz788vj28hd53w1jg
  text: |-
    ### implement — changed
    - evidence: branch qwen4-exp-card-gate, commit 611b1b34 (range efdeb61c..611b1b34), pushed. Fixes every finding recorded 14:18-14:20: real config shared from Qwen4ExpPLETests (no duplicate literals), named realShardRows, makeNGramShardPlan and sumOfRanks file helpers, copy/replaceWithInputShard/Qwen4ExpShardFixture.model() helpers, and the placement test now also expects no layer tensor the agreement leaves unnamed (it passes). Five bundles green (see ^vh5rfq1 comment).
    - next: coordinator re-reviews in the main checkout (files: Qwen4ExpTensorParallelTests.swift, Qwen4ExpModelTensorParallelTests.swift; unchanged and clean: Qwen4ExpTensorParallel.swift).
  timestamp: 2026-12-03T00:48:05.556368+00:00
- actor: claude-code
  id: 01m8wt1ayccvb2brfygh3t594z
  text: |-
    ### review — stuck
    - evidence: review sha efdeb61c..611b1b34, restricted to Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift and Qwen4ExpModelTensorParallelTests.swift — 0 findings in 11 runs, but every run reported "1/14 review tasks failed — results are INCOMPLETE". The failed task (.sah/mcp.84076.log: "fleet task response did not parse into findings validator=duplication") is the duplication validator on a 19-file batch that includes Qwen4ExpModelTensorParallelTests.swift. The batch_size and validators modifiers did not change the task split (14 tasks, 1 failed, every time). The card is not moved to done because its review is incomplete.
    - next: a person fixes the duplication validator parse failure in the review engine, then re-run the review; clean → done
  timestamp: 2026-12-03T01:59:20.780934+00:00
- actor: claude-code
  id: 01m8wtvrk82d8y073745t51y9f
  text: |-
    ### review — findings
    - evidence: review file `**/Qwen4Exp*TensorParallel*.swift` (Libraries/MLXLLM/Models/Qwen4ExpTensorParallel.swift, Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift, Tests/MLXLMTests/Qwen4ExpModelTensorParallelTests.swift); 7 validator tasks attempted, 0 failed, 0 skipped; 3 findings confirmed, 1 refuted — Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift:32, Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift:98, Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift:283. The earlier duplication-validator failure from the efdeb61c..611b1b34 sha review did not recur at this scope.
    - next: implement the three reuse/reuse findings in the 2026-12-02 20:06 section; card stays in review.
  timestamp: 2026-12-03T02:13:46.728293+00:00
- actor: claude-code
  id: 01m8x4zsj4n9wzs023m7kwevbp
  text: |-
    ### review — clean
    - evidence: review sha 611b1b34..276ed7d5 (2 findings, 3 refuted, 14 attempted, 0 failed); 0 findings in this card's files; all prior items checked
    - next: done
  timestamp: 2026-12-03T05:10:44.548008+00:00
depends_on:
- 01M8PPHCDB20S7EBCYWVH5RFQ1
- 01M8PPHQ511PZDWPZ9BH31NQGP
position_column: done
position_ordinal: ffffffb980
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

## Review Findings (2026-12-02 14:18)

> Scope: `review file Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift:133` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift:134` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift:247` `reuse/reuse` — `Qwen4ExpNGramEmbeddingTensorParallelTests.makePlan(_:)` repeats the construction of `Qwen4ExpNGramShardPlan(hasher:shardCount:groupSize:)` already written in `Qwen4ExpRealNGramShardTests.makePlan()`. Both build the same plan from a hasher, a shard count and `groupSize`, differing only in where the hasher comes from. Two parallel copies will drift apart when the plan's initializer changes. Add one file-level helper, for example `makePlan(hasher: Qwen4ExpNGramHasher, shardCount: Int) throws -> Qwen4ExpNGramShardPlan`, and have both suites call it, passing `hasher` or `embedding.hasher` as appropriate.
- [x] `Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift:339` `reuse/reuse` — The lookup-sum loop (`expected.indices.map { step in rankOutputs.dropFirst().reduce(rankOutputs[0][step]) { $0 + $1[step] } }`) is copied verbatim from the attention test. Two copies in one file means the rank-sum logic has no single canonical implementation, so a fix to one (for example, to the reduction seed or the step indexing) will not reach the other. Extract a private static helper, for example `sumOfRanks(_ rankOutputs: [[MLXArray]]) -> [MLXArray]`, in a shared spot in this file (or in MLXLMTestSupport if other tests need it), and call it from both `headSharesSumToTheWholeAttention` (line 122) and `lookupsSumToTheWholeEmbedding` (line 339).

## Review Findings (2026-12-02 14:20)

> Scope: `review file Tests/MLXLMTests/Qwen4ExpModelTensorParallelTests.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/Qwen4ExpModelTensorParallelTests.swift:219` `reuse/reuse` — Both `share(of:rank:...)` overloads repeat the same construct-from-configuration and load-whole-weights steps: build a fresh module from the text configuration, then `update(parameters: whole.parameters(), verify: .all)`. The gated delta overload does this at lines 169-171 and the MoE overload at lines 219-220. A near-identical copy is a second place to fix if the loading rule changes. Add a generic helper, for example `copyWeights<M: Module>(_ make: (Qwen4ExpTextConfiguration) -> M, from whole: Module) throws -> M`, that builds the module and loads the whole weights, and use it in both places.
- [x] `Tests/MLXLMTests/Qwen4ExpModelTensorParallelTests.swift:223` `reuse/reuse` — The MoE share builds a per-rank shard the same way as the gated delta share. Both call `TensorParallel.makeInputShard` on a whole projection and then `update(modules: ModuleChildren(values: [...: .value(shard)]))` on the owning module. Each copy has to be kept in sync with the other, and a fix to one would not reach the other. Extract a private helper such as `replaceWithInputShard(of module: Module, key: String, whole: Linear, path: String, rank: Int)` that makes the shard and installs it, and call it from both `share` functions.
- [x] `Tests/MLXLMTests/Qwen4ExpModelTensorParallelTests.swift:313` `test-integrity/no-test-cheating` — The layer-placement check passes whenever the plan and the agreement both return nil for a tensor. The agreement returns nil for any tensor it does not name, so an unnamed layer tensor that the plan also leaves unplaced matches and is not reported. The test name says every tensor of each decoder layer is placed as agreed, but it does not require that every layer tensor be named by the agreement. This weakens the assertion so it can pass for tensors it never checks. Fail on any layer tensor that `agreedPlacement` does not name, e.g. return `path` when `Self.agreedPlacement(ofLayerTensor: relative) == nil`, or collect unnamed paths into a separate `#expect(unnamed == [])` like `modelTensorsAreWhole` does.
- [x] `Tests/MLXLMTests/Qwen4ExpModelTensorParallelTests.swift:321` `reuse/reuse` — The model-loading preamble is copied verbatim into two tests. Each test calls `TinyShardCheckpoint.makeModel(of:)`, casts the result to `Qwen4ExpModel` with `#require`, and then uses the same family constant. The shared fixture enum already holds this kind of setup but not the load step. Add `static func model() async throws -> Qwen4ExpModel` to `Qwen4ExpShardFixture` that performs the load and cast, and call it from both placement tests.

## Review Findings (2026-12-02 20:06)

> Scope: `review file **/Qwen4Exp*TensorParallel*.swift` — reviewed the whole of each named file. 3 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift:32` `reuse/reuse` — `sumOfRanks` reimplements the per-step sum over processes that already exists as `sums` in Qwen4ExpModelTensorParallelTests.swift. Both are private, so the same summing logic is maintained in two places and can drift apart. Move one implementation into shared test support (for example, beside `TensorParallelShares` in MLXLMTestSupport) and call it from both files. Remove the other copy.
  - a63292eb: `TensorParallelShares.sumOfSteps` in Tests/MLXLMTestSupport/TensorParallelShares.swift; both private copies removed.
- [x] `Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift:98` `reuse/reuse` — The attention share rebuilds the input-shard replacement and the fresh-module weight copy that the private helpers `copy(_:_:)` and `replaceWithInputShard(of:key:whole:path:rank:)` already do in Qwen4ExpModelTensorParallelTests.swift. Those helpers are private to that file, so this file re-spells the same steps. Move `copy` and `replaceWithInputShard` out of the private scope into shared test support, then call them from `share(of:rank:_:)` here. The `o_proj` replacement becomes one call to `replaceWithInputShard`.
  - a63292eb: `TensorParallelShares.copy(of:_:)` in MLXLMTestSupport; `TensorParallelShares.replaceWithInputShard` in Tests/MLXLMTests/TensorParallelSharesInputShard.swift (an extension shared by both files; it stays in the test target because the rank-and-size `TensorParallel.makeInputShard` it calls is internal to MLXLMCommon, which only a `@testable` import reaches).
- [x] `Tests/MLXLMTests/Qwen4ExpTensorParallelTests.swift:283` `reuse/reuse` — `share(of:rank:)` repeats the construct-and-quantize setup of `makeEmbedding()` instead of calling it. The same setup now lives in two places, so a change to the quantization of the test embedding has to be made twice. Factor the unseeded construction and quantization into one helper (for example, `makeQuantizedEmbedding()`) that both `makeEmbedding()` and `share(of:rank:)` call. Then `share` only adds the parameter copy and `keepRows`.