---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8sbktp2xd43td0mcha4mvjk
  text: |-
    Implemented (uncommitted, worktree agent-a9c858ebab0230dc4, branch qwen4-exp-verify-matvec on 9a296503): scope in Qwen4ExpModel.callAsFunction, LM head + hyper-connection down/up + shared_expert_gate through MultiRowQuantizedMatvec.projection. New Tests/MLXLMTests/Qwen4ExpMultiRowProjectionTests.swift: RED before (hc down 1 mismatch at 6 rows; logits 747/979/1158 mismatches at 4/5/6 tokens), GREEN after, bit-exact. Prefill-tail test proven to catch a scope leak (mutation: 2312 mismatches). Discovery: at the fixture's original widths (hidden 512, vocab 64) MLX on this M5 runs qmv_wide/qmv per row, whose bits already match single-row decode, so the tests passed before the change; the fixture uses hidden 1024, vocab 512, hc_lowrank 508 so that MLX takes qmv_nax (>= 4 rows, N >= 512, K >= 1024).

    BLOCKER, acceptance criterion "lower VERIFY PROFILE median for T = 3...6" FAILS. Release, contended GPU, 12 interleaved process reps per side (A = 9a296503, B = this change), median of per-rep B/A: T=2 0.990, T=3 1.024, T=4 1.149, T=5 1.202, T=6 1.266 (medians ms A/B: 4.45/4.40, 4.80/5.14, 6.12/7.03, 6.47/7.82, 6.72/8.51). Likely cause: the rebased MLX runs 4-bit affine qmv_nax from 4 rows on NAX GPUs (quantized.cpp, min_rows = 4 for affine 4-bit with nax), which is faster than the multi-row kernel; the kernel's doc compares it against qmv_wide only. The card's premise ("falls back to qmv_wide") predates the rebase. A human must decide: keep the bit-exact verify at a cost, restrict the scope (e.g. leave the LM head on MLX, or cap the kernel at 3 rows on NAX), or drop the card.
  timestamp: 2026-12-01T17:49:34.786024+00:00
- actor: claude-code
  id: 01m8sbn72kh9rg4p5q77favfq3
  text: |-
    ### implement — WON'T DO (measured no-go, coordinator decision)
    Measured on this M5, Release, contended GPU, 12 interleaved process reps per side of the ^nwx4gvd verifyForward profile (A = 9a296503 without the scope, B = scope + LM head + hyper-connection down/up + shared_expert_gate through MultiRowQuantizedMatvec.projection). Median of per-rep B/A, and medians in ms A -> B:
    | T | B/A | A ms | B ms |
    |---|---|---|---|
    | 2 | 0.990 | 4.453 | 4.404 |
    | 3 | 1.024 | 4.803 | 5.137 |
    | 4 | 1.149 | 6.120 | 7.031 |
    | 5 | 1.202 | 6.468 | 7.819 |
    | 6 | 1.266 | 6.722 | 8.508 |
    Cause: the rebased MLX (mlx-swift stable d2e005bf) runs 4-bit affine `qmv_nax` from 4 rows on NAX GPUs (`.build/checkouts/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/quantized.cpp`: min_rows = 4 for affine 4-bit with nax; N >= 512, K >= 1024), which beats MultiRowQuantizedMatvec; the kernel's doc compares it with qmv_wide only. Bit-exactness was reached (verify logits matched single-row decode at T = 3...6; without the change 747/979/1158 logits differed at T = 4/5/6), but MTP is judged against plain decode with the bf16 near-tie rule, so it does not pay for 15-27%. The change and its tests were dropped, not committed. Follow-up for Qwen3.8 filed as a separate qwen4-exp-perf card.
  timestamp: 2026-12-01T17:50:20.243909+00:00
depends_on:
- 01M8S6P86QPCZJQ5R1ENWX4GVD
position_column: done
position_ordinal: ffffff9a80
title: 'qwen4_exp: run the verify inside MultiRowQuantizedMatvec''s speculative scope, and send the LM head through it'
---
## What
qwen4_exp calls `MultiRowQuantizedMatvec.projection(_:by:)` (fused GDN/attention input projections via `FusedQuantizedProjectionGroup`, GDN `out_proj`, attention `o_proj`, shared-expert MLP). But it never enters `MultiRowQuantizedMatvec.run(asSpeculativeVerify:_:)`, so `projection` always falls back to `layer(x)`. A 3-to-6-token MTP verify therefore runs MLX's quantized matmul for every projection, not the multi-row kernel. The verify rows also lose the bits of a single-row decode step. Qwen3.5 does this in `Qwen35TextModel.forward(_:cache:state:lastTokenOnly:useCompiledDecode:)` (Libraries/MLXLLM/Models/Qwen35.swift).

Changes:
1. `Libraries/MLXLLM/Models/Qwen4Exp.swift`, `Qwen4ExpModel.callAsFunction(_:cache:state:)`: compute `isVerify = emitsDrafterState && state[mtpVerifyKeepsSnapshotsKey]`. Wrap `model.forward(...)` and `logits(of:)` in `MultiRowQuantizedMatvec.run(asSpeculativeVerify: isVerify) { ... }`.
2. Same file, `Qwen4ExpModel.logits(ofMerged:)`: `lmHead(merged)` becomes `MultiRowQuantizedMatvec.projection(merged, by: lmHead)`, as `Qwen35TextModel.projectVocabulary`. The 248320 x 2560 head is the largest matmul of a verify.
3. `Libraries/MLXLLM/Models/Qwen4ExpHyperConnection.swift`: `inputMixWeightDown` / `inputMixWeightUp` go through `MultiRowQuantizedMatvec.projection`. `Libraries/MLXLLM/Models/Qwen4Exp.swift` `Qwen4ExpSparseMoeBlock`: `sharedExpertGate` goes through it too. `canRun` keeps any shape that does not fit on `layer(x)`. Leave the float32 router `gate` alone (`inputTypes` refuses float32).

Outside a verify nothing changes: prefill, plain decode and the drafter keep MLX's matvec. On the cluster, the `ShardedToAll` projections of `Qwen4ExpTensorParallel` are not a stock `QuantizedLinear`, so they fall back to `layer(x)`. State that in the doc comment; do not change it here.

Related: ^4vc7xjy (compiled verify) mentions this wrap as "also consider". It now lives here. A compiled verify trace reads the scope when it traces, so either order works.

## Acceptance Criteria
- [ ] For T in `MultiRowProjectionFixture.kernelVerifyTokenCounts`, each logits row of a verify is bit-identical to the single-row projection of its hidden row through the LM head (pattern: `Qwen35MultiRowProjectionTests.testVerifyRowsGetTheLogitsOfSingleRowDecode`).
- [ ] A prefill tail of the same row count outside a verify keeps MLX's bits (pattern: `testPrefillTailOutsideAVerifyKeepsTheMatvecOfMLX`).
- [ ] `Qwen4ExpMTPGenerationTests` "Greedy MTP decodes the tokens of plain greedy decoding" passes. `Qwen4ExpVerifyRewindTests` passes.
- [ ] Multi-turn prompt caching: `Qwen4ExpPromptCacheTests` (second ChatSession turn, with and without MTP, matches a cold run) passes.
- [ ] The harness of ^nwx4gvd shows a lower `QWEN4EXP VERIFY PROFILE` median for T = 3...6. T = 2 stays on `qmv_wide` (`fewestRows` = 3), so it is unchanged.

## Tests
- [ ] New `Tests/MLXLMTests/Qwen4ExpMultiRowProjectionTests.swift`: a qwen4_exp config whose projections fit the kernel after a 4-bit g64 quantization (hidden 512, output widths multiples of 8, as `MultiRowProjectionFixture.textConfigurationJSON`).
  - Verify rows match single-row decode, bit for bit: the logits, plus each projection that `MultiRowQuantizedMatvec.canRun` accepts at the fixture shape. Expected: hyper-connection down, attention o_proj, GDN out_proj; assert `canRun` first so the test states which ones take the kernel.
  - A prefill tail outside a verify keeps MLX's bits.
  - Write these first; they fail before change 1.
- [ ] `swift build --build-tests && xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest` (run all five bundles before calling it green, per CLAUDE.md). `scripts/shard-check.sh --tiny qwen4_exp` stays green.

## Timing
- Random weights: `verifyForward` of ^nwx4gvd in Release, before and after, when the Mac is free of other timing sessions.
- Real model: the Cluster session runs cluster3f MTP greedy (tok/s and acceptance) and plain greedy, A/B. Plain decode must not move.

## Workflow
- Use `/tdd`: write failing tests first, then implement to make them pass.
#qwen4-exp-perf #qwen4-exp #perf #mtp #wont-do