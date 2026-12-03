---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8sp1fzq2b88b3rfjppe6r3h
  text: |-
    Checked in code on qwen4-exp-perf-integration (ec0ab75a): the card's design is already implemented by ^2a14y8e. `Qwen4ExpAttention.attend` sends any call of ≤ `Qwen4ExpGatheredAttention.queryLimit` (16) tokens past the budget to `Qwen4ExpGatheredAttention`; `Qwen4ExpBlockSelection.gatheredTokens()` gives each verify row its own top blocks plus its whole own block, with a per-slot `kept` mask (causal within the verify); each row is attended as its own batch row (one-row gathered attention, T rows batched). Indexer blocks are cached and trimmed by `Qwen4ExpIndexerKeyCache.trim`. Existing coverage: `Qwen4ExpSparseDecodeTests.verifyAndRewindMatchTheReferencePath` (2501 keys) and the tiny-model MTP generation tests, whose prompt is past the tiny budget.

    Added (not yet run, waiting for build go), in Qwen4ExpSparseDecodeTests beside its fixtures: verify rounds + rewinds past the budget match the reference masked path at 3001 and 9001 keys; a 4-token verify past the budget is bit-equal to a direct `Qwen4ExpGatheredAttention.attention` call, so it takes the gathered path. Not covered by me: the VERIFY PROFILE timing and the cluster A/B.
  timestamp: 2026-12-01T20:51:48.343702+00:00
- actor: claude-code
  id: 01m8sw08503dth32q9dxnv85nn
  text: |-
    ### implement — changed
    - evidence: commit 25521313 on qwen4-exp-rope-trace (Tests/MLXLMTests/Qwen4ExpSparseDecodeTests.swift). Passed: "Verify rounds past the budget match the reference path" (3001, 9001 keys, rewinds included) and "A verify past the budget attends over the gathered keys" (3001, 9001; bit-equal to a direct Qwen4ExpGatheredAttention call). Full runs: MLXLMTests 3094 Swift Testing + 1308 XCTest, 0 failures; MLXFoundationModelsTests 779; MLXGuidedGenerationTests 96; CXGrammarTests 7; MLXHuggingFaceMacrosTests 11; shard-check --tiny qwen4_exp PASS x3. Tiny-model Qwen4ExpMTPGenerationTests and Qwen4ExpPromptCacheTests already run past the tiny budget and pass.
    - Closed per coordinator: the feature was already delivered by ^2a14y8e. Not measured here: QWEN4EXP VERIFY PROFILE past the budget, and the cluster A/B at 16k and 64k context.
    - next: none
  timestamp: 2026-12-01T22:35:59.008104+00:00
depends_on:
- 01M8S0GAY7E6XC5Q2A02A14Y8E
- 01M8S6P86QPCZJQ5R1ENWX4GVD
position_column: done
position_ordinal: ffffffa980
title: 'qwen4_exp: gathered sparse attention for verify rows past the indexer budget (after ^2a14y8e)'
---
## What
Past the 2048-key indexer budget, an MTP verify (2-6 tokens) runs `Qwen4ExpIndexer.sparseMask(...)` (Libraries/MLXLLM/Models/Qwen4ExpAttention.swift):
- it re-pools every cached key;
- it builds a `[B, 1, T, L]` boolean mask;
- it runs MLX SDPA over all L keys with that array mask.
The array mask also keeps the verify off `VerifyAttentionKernel`. ^2a14y8e (in flight) fixes this for the one-token decode step only: cached pooled blocks, top-k block gather, unmasked attention over about 2048 gathered keys. This card extends that to the T rows of a verify, so MTP keeps its speedup at long context. The cluster measured 20.6 tok/s at 1.4k context and 9.7 at 67k (^jjn2gw5).

Build on ^2a14y8e's API (read it when it lands; do not guess names now):
- each verify row t picks its own top-k blocks plus its own partial block;
- gather the union of the picked blocks across the T rows, as one key set;
- attend with a small `[T, gathered]` mask (each row's picks, causal within the verify);
- or, if `VerifyAttentionKernel` / `DecodeAttentionKernel` cannot read that mask, run T one-row gathered attentions.
Pick by measurement. The indexer cache must rewind with `rewindSpeculativePromptCache` like the attention cache (`Qwen4ExpIndexerKeyCache.trim`).

Files: `Libraries/MLXLLM/Models/Qwen4ExpAttention.swift` (`Qwen4ExpIndexer`, `Qwen4ExpAttention.attend`), plus whatever ^2a14y8e adds.

## Acceptance Criteria
- [ ] On random weights at L = 3k and 9k keys, a T-token verify's output and logits match T one-token decode steps on the ^2a14y8e path within `AttentionKernelTolerance.bfloat16` (never loosened), with the same top-1 token per row.
- [ ] `Qwen4ExpVerifyRewindTests` (every rejected-draft count rewinds to the kept tokens' cache, indexer included) and `Qwen4ExpMTPGenerationTests` (greedy MTP equals plain greedy) pass with prompts past the budget.
- [ ] Multi-turn prompt caching: `Qwen4ExpPromptCacheTests` with a first turn past the budget passes (warm turn 2 matches a cold run).
- [ ] `QWEN4EXP VERIFY PROFILE` (^nwx4gvd) at a cache past the budget improves, and the time no longer grows linearly with L.

## Tests
- [ ] New cases in `Tests/MLXLMTests/Qwen4ExpAttentionTests.swift` (verify-vs-stepped parity past the budget) and `Tests/MLXLMTests/Qwen4ExpVerifyRewindTests.swift` (rewind past the budget), written first.
- [ ] `swift build --build-tests && xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest`, then the other four bundles. `scripts/shard-check.sh --tiny qwen4_exp` stays green.

## Timing
- Random weights: `verifyForward` of ^nwx4gvd at a past-budget cache, Release, only when no other session is timing on this Mac.
- Real model: the Cluster session runs cluster3f MTP tok/s and acceptance at 16k and 64k context, A/B. Answer ^jjn2gw5's context-scaling question with the numbers.

## Workflow
- Use `/tdd`: write failing tests first, then implement to make them pass.
#qwen4-exp-perf #qwen4-exp #perf #mtp