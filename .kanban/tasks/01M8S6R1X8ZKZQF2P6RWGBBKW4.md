---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8sdxtd7fftt2bnw1ffzvy3r
  text: |-
    ### implement — changed
    - Commit 07a5cf9a on qwen4-exp-verify-matvec (pushed), on top of 9a296503 (^zqnj3q3 was dropped, so nothing of it is underneath).
    - Qwen4ExpModel: callAsFunction and the new nextTokenLogits share private forward(_:cache:state:lastTokenOnly:); internal lastTokenProjectionInput(_:) applies quantizedVocabularyProjectionInput with lmHead ?? embedTokens. DEVIATION from the card's preference (coordinator-approved): the trim follows hyperConnectionMixer, not the streams. MLX chooses qmv/qmm/qmm_int_nax and the K split by row count (quantized.cpp), and the helper holds only the LM head's partitions equal, so trimming the streams could change the mixer's bits at real widths. The mixer is about 1% of the head's work per row.
    - Tests (Qwen4ExpModelTests): last row bit-identical for tails 1/33/97/600 on the tiny checkpoint and on a seeded bf16 4-bit g32 build (8 cases); a 600-row mix trims below 600 rows (RED before: no member lastTokenProjectionInput); with mtpEmitFlagKey nextTokenLogits returns all 600 rows and the streams.
    - Five bundles: only ^nn1zfh2 baseline failures; Qwen4ExpPromptCacheTests, Qwen4ExpMTPGenerationTests, Qwen4ExpVerifyRewindTests green.
    - Prefill profile, Release, CONTENDED, 12 interleaved process reps per side (A = 9a296503, B = 07a5cf9a), median of per-rep B/A: prompt 1536 step 512 0.995 (65.0 -> 64.9 ms); 1536 step 2048 0.692 (85.3 -> 58.8 ms), peak 0.942 (8.31 -> 7.83 GiB); 8192 step 512 1.003 (309.9 -> 310.0); 8192 step 2048 1.002 (212.2 -> 212.9). The two 8192 runs and 1536 at step 512 leave one token to the iterator, so they cannot gain.
    - next: clean rerun in a quiet window; real-model turn-2 TTFT through the Cluster session.
  timestamp: 2026-12-01T18:29:59.335650+00:00
depends_on:
- 01M8S6PV33NZWK7FY9XZQNJ3Q3
position_column: done
position_ordinal: ffffff9e80
title: 'qwen4_exp: nextTokenLogits projects only the last row through the LM head'
---
## What
`Qwen4ExpModel` does not override `nextTokenLogits(_:cache:state:)`, so the `LanguageModel` default calls `callAsFunction`. That runs `hyperConnectionMixer` and the 248320-wide LM head over EVERY row of the prompt tail, and the caller keeps one row. MLX does not push the slice below the matmul. The tail is the whole prompt when it fits in one prefill step (`prepareInChunks` returns `.tokens(y)` whole). That is the usual multi-turn agent follow-up: a reused prompt cache plus up to 512 new tokens (2048 after ^cmn6grn). The same default serves `PromptCacheCheckpoint`'s feed (`model.nextTokenLogits`) and `ClusterLanguageModel`.

Qwen3.5 does this in `Qwen35TextModel.nextTokenLogits` → `forward(..., lastTokenOnly: true)`, then `quantizedVocabularyProjectionInput(_:projection:)` (Libraries/MLXLMCommon/QuantizedVocabularyProjection.swift). That helper keeps the last 64-row-aligned tile of rows, so the kept row has the bits of the full projection.

Changes, all in `Libraries/MLXLLM/Models/Qwen4Exp.swift`:
1. Add `public func nextTokenLogits(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput` to `Qwen4ExpModel`. It shares one private `forward(_:cache:state:lastTokenOnly:)` with `callAsFunction(_:cache:state:)`.
2. With `lastTokenOnly` and no drafter state (`state[mtpEmitFlagKey]` false), trim the rows with `quantizedVocabularyProjectionInput(_, projection: lmHead ?? model.embedTokens)` before the LM head. Prefer trimming the STREAMS before `hyperConnectionMixer.mixed`, so the mixer also runs on only the kept rows. The mix is row-wise, so the kept rows keep their bits. With drafter state, every row still projects, because the MTP feed needs every row's streams.
3. The compiled one-token decode path is unchanged (one row).

## Acceptance Criteria
- [ ] For prompt tails of 1, 33, 97 and 600 tokens, the last row of `nextTokenLogits(...)` is bit-identical to the last row of `callAsFunction(...)` on the tiny fixture and on a 4-bit quantized build.
- [ ] For a 600-token tail, the LM head reads fewer rows than the tail: the trim engages.
- [ ] With `mtpEmitFlagKey` set, `nextTokenLogits` still returns every row and the streams (MTP prefill feed unchanged).
- [ ] Multi-turn prompt caching: `Qwen4ExpPromptCacheTests` (second ChatSession turn with and without MTP matches a cold run; restored checkpoint continues as a cold prefill) passes.
- [ ] Prefill profile of ^nwx4gvd: the 1536-token prompt (step 2048, one forward) improves; the 8192-token prompt does not regress.

## Tests
- [ ] Add to `Tests/MLXLMTests/Qwen4ExpModelTests.swift`, written first:
  - "nextTokenLogits keeps the bits of the full projection's last row" (the token counts above; bfloat16 and 4-bit quantized);
  - "nextTokenLogits trims the rows it projects": assert the projected row count, read through an internal helper that returns the trimmed streams. It fails today because nothing trims;
  - "with drafter state every row projects".
- [ ] `swift build --build-tests && xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest`, then the other four bundles.

## Timing
- Random weights: `prefill` of ^nwx4gvd (1536 tokens), Release, before and after, only when no other session is timing on this Mac.
- Real model: the Cluster session times turn-2 TTFT of a multi-turn agent conversation on cluster3f (prompt-cache hit plus ~1-2k new tokens), A/B.

## Workflow
- Use `/tdd`: write failing tests first, then implement to make them pass.
#qwen4-exp-perf #qwen4-exp #perf #prompt-cache