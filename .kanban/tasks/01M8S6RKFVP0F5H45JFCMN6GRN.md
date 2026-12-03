---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8sgh6qwptkhrs96rg1rgp4x
  text: |-
    ### implement — changed
    - Commit b6c8aa2c on qwen4-exp-verify-matvec (pushed), on 07a5cf9a.
    - Qwen4ExpModel.defaultPrefillStepSize = Qwen35PrefillPolicy.defaultStepSize (2048); maximumPrefillStepSize = Qwen35PrefillPolicy.maximumStepSize(24, 2, 256) = nil. LLMModel.prepare picks both up through the protocol requirement (4096-token prompt: 2 forwards; checkpoint feed of 2048: one forward), so no prepare override.
    - mlx#4832: the past-budget prefill at real widths (one full-attention layer, 24/2/256, bf16, 6144 tokens) in steps of 2048 runs the array-mask SDPA on the GPU without the dsplit crash and matches steps of 512: same offsets, logits worst gap <= AttentionKernelTolerance.bfloat16, same greedy token. It passed before any change, so no NAX cap was needed.
    - Indexer score buffer (coordinator-added requirement): blockScores holds [B, S, L/4, 4] float32 = 4·S·L bytes. Measured at 32k keys: a 2048-row call grew the peak by 741 MB against 248 MB for 512 rows. Chunking the rows alone did NOT help (951 MB): MLX evaluates all chunks in one graph and keeps them alive. Each chunk's mask is now evaluated before the next (Qwen4ExpIndexer.sparseMask(queries:keys:positions:chunkRows:)), but only when a call's scores pass scoreBufferBudgetBytes = 256 MiB (2048 rows at 32k keys): an unconditional per-chunk eval cost 1.207x at 8192 tokens/step 2048 (contended), with no peak gain there. Calls below the budget (decode, verify, prompts up to 32k keys) are one chunk, unchanged.
    - Tests: new Tests/MLXLMTests/Qwen4ExpPrefillStepTests.swift (XCTest, for the process-wide peak): step and cap; 4096-token prompt in 2 forwards; checkpoint feed; past-budget 2048-vs-512 parity; chunked mask == one-chunk mask bit for bit (mutation of the chunk's query column: 2304 mismatches); at 64k keys a 2048-row call needs < 2x the peak growth of a 512-row call (RED before: 741 MB vs 248 MB at 32k).
    - Five bundles: only ^nn1zfh2 baseline failures; Qwen4ExpPromptCacheTests green. scripts/shard-check.sh --tiny qwen4_exp: PASS teacher-forced, announce, eval-order.
    - Timing, Release, CONTENDED, 12 interleaved process reps (A = 07a5cf9a, B = b6c8aa2c), median B/A: all four (prompt, step) runs 0.997-0.999, peaks 1.000. Default-step gain inside B: 8192 tokens 309.1 ms at step 512 -> 209.1 ms at step 2048 (0.677, ~1.48x tok/s); 1536 tokens 64.1 -> 58.2 ms. Peak at step 2048 (profile model, 4 layers): 8.48 GB at 8192 tokens vs 8.18 GB at step 512; 8.41 GB vs 8.15 GB at 1536 tokens.
    - next: clean rerun in a quiet window; cluster3f prefill and per-rank memory at 1.4k/16k/64k through the Cluster session.
  timestamp: 2026-12-01T19:15:31.708583+00:00
depends_on:
- 01M8S6P86QPCZJQ5R1ENWX4GVD
position_column: done
position_ordinal: ffffff9f80
title: 'qwen4_exp: prefill in 2048-token steps (Qwen35PrefillPolicy), checked past the indexer budget'
---
## What
`Qwen4ExpModel` keeps the generic prefill step `PrefillParameters.defaultStepSize` (512) from the `LanguageModel` extension. Qwen3.5 prefills in 2048-token steps (`Qwen35PrefillPolicy.defaultStepSize`, commit 276947b4, ^mn44v3n, about +10% prefill). qwen4_exp's attention shape is 24 query heads, 2 KV heads, head dim 256. Each KV head has 12 query heads, which `PrefillAttentionKernel.headGroupsFit` accepts (12 % 3 == 0). So `Qwen35PrefillPolicy.maximumStepSize(queryHeads: 24, kvHeads: 2, headDimension: 256)` returns nil, and the causal path below the budget is safe at 2048.

Past the indexer budget (2048 keys), `Qwen4ExpAttention.attend` passes the indexer's boolean array mask. That leaves `PrefillAttentionKernel` and takes `MLXFast.scaledDotProductAttention` with 2048 queries at head dim 256. That is the shape where MLX can pick the NAX `dsplit` kernel that `Qwen35PrefillPolicy.largestStepBelowHeadDimensionSplit` documents (ml-explore/mlx#4832). It is unverified for an array mask on the current MLX pin. The indexer's `blockScores` einsum `bhsd,bnd->bsnh` also materializes `[B, S, L/4, 4]` float32: about 0.8 GB per layer at S = 2048 and 100k keys, 4x the 512-step peak.

Changes in `Libraries/MLXLLM/Models/Qwen4Exp.swift` (`Qwen4ExpModel`):
1. `public var defaultPrefillStepSize: Int { Qwen35PrefillPolicy.defaultStepSize }`.
2. `public var maximumPrefillStepSize: Int?`: `Qwen35PrefillPolicy.maximumStepSize(queryHeads:kvHeads:headDimension:)` from `configuration.textConfiguration`. If the sparse-mask test below fails on the M5 (NAX), return `Qwen35PrefillPolicy.largestStepBelowHeadDimensionSplit` once the cache passes `indexerBudget`. Model that on `Qwen35PrefillPolicy`, and document the reason in the policy, not in the model.
3. Check that `LLMModel.prepare(_:cache:state:prefill:)` (Libraries/MLXLLM/LLMModel.swift) picks the override up through the protocol requirement. If it does not, add a `prepare` that calls `prepareInChunks`, as `Qwen35TextModel.prepare` does.

Coordinate with ^2a14y8e (incremental QSA indexer, item 3 "keep prefill on the reference path or chunk it"). If it lands first, re-run the past-budget test on its prefill path.

## Acceptance Criteria
- [ ] `Qwen4ExpModel.defaultPrefillStepSize == 2048`. A 4096-token prompt prefills in 2 forwards of at most 2048 tokens (forward counter, as `Qwen35PrefillStepTests`).
- [ ] A prefill of 6144 tokens at real attention widths (24/2/256, past the 2048 budget) in 2048-token steps finishes on the GPU and matches the 512-step prefill: same cache offsets; next-token logits within `AttentionKernelTolerance.bfloat16`; same greedy next token.
- [ ] Multi-turn prompt caching: `Qwen4ExpPromptCacheTests` (warm turn 2 matches a cold run; restored checkpoint continues as a cold prefill) passes. Checkpoint feeds take the new step and still end at message boundaries.
- [ ] Prefill profile of ^nwx4gvd: tok/s improves at 8192 tokens. Peak memory at step 2048 is recorded in a comment on this card.

## Tests
- [ ] New `Tests/MLXLMTests/Qwen4ExpPrefillStepTests.swift`, written first:
  - the step and the cap of the qwen4_exp shape;
  - the forward count of a 4096-token prompt;
  - the past-budget 2048-vs-512 parity at real attention widths (a one-attention-layer model, head dim 256, bfloat16), which exercises the array-mask SDPA.
- [ ] `swift build --build-tests && xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest`, then the other four bundles. `scripts/shard-check.sh --tiny qwen4_exp` stays green.

## Timing
- Random weights: `prefill` of ^nwx4gvd, 512 vs 2048, Release, only when no other session is timing on this Mac.
- Real model: the Cluster session times cluster3f prefill tok/s and peak memory at 1.4k, 16k and 64k context. Watch the 2-Mac per-rank memory headroom.

## Workflow
- Use `/tdd`: write failing tests first, then implement to make them pass.
#qwen4-exp-perf #qwen4-exp #perf #prompt-cache