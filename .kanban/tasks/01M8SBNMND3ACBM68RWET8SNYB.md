---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8snzx9bmnvqqgq5pqkm8jhk
  text: 'Picked up together with ^x79eqyj on local branch qwen38-verify-routing (from qwen4-exp-perf-integration ec0ab75a). Research: only Qwen35 (LLM + VLM) enters `run(asSpeculativeVerify:)` in production. MLX (same as local ~/github/swissarmyhammer/mlx quantized.cpp use_qmv_mma) runs affine 4-bit qmv_nax from 4 rows on NAX (gen>=17, 18 for ''p'', macOS 26.2) when N>=512, K>=1024, K%128==0, N%32==0, bf16/fp16; aligned offsets. Qwen3.8-27B-4bit is affine 4-bit g64, hidden 5120, inter 17408, 48 GDN + 16 attention layers, vocab 248320: every large projection qualifies (GDN fused in 16480, b/a 48 do not). Fixture widths: MultiRowProjectionFixture down_proj (K 1024, N 512) qualifies but the per-projection checks use 3 rows and the LM head is N=64, so those bit-exact tests keep the kernel. Inkling2 calls canRun/quantizedMatmulRows directly; plan keeps canRun as kernel capability and puts the routing in projection(_:by:) only. Non-NAX MLX also has qmv_mma from 3-4 rows (gen 13/14/15+) — not measured here, out of scope. Plan: GPUArchitecture helper in MLXLMCommon (moves inkling2HasNeuralAccelerators logic), pure routing predicate with a measured threshold constant, Release A/B probe in IntegrationTesting.'
  timestamp: 2026-12-01T20:50:56.427591+00:00
- actor: claude-code
  id: 01m8spc3rx03w4jhyzsmy5tswx
  text: 'Code written, NOT built or run (main session holds build/GPU until "build go"/"GPU go"). New Libraries/MLXLMCommon/GPUArchitecture.swift (generation, variant, hasNeuralAccelerators as MLX is_nax_available; Inkling2''s inkling2HasNeuralAccelerators now reads it). MultiRowQuantizedMatvec: `fewestRowsMLXRunsFaster = [4: 4]` (provisional, from ^zqnj3q3 qwen4_exp numbers), `matvecOfMLXIsFaster(rows:outputs:width:bits:mode:gpu:)` (NAX + affine + table + qmv_nax shape rules), used only by `projection(_:by:)`; canRun/quantizedMatmulRows unchanged so Inkling2 and the bit-exact kernel tests keep the kernel. Tests: Tests/MLXLMTests/GPUArchitectureTests.swift, Tests/MLXLMTests/MultiRowQuantizedMatvecRouteTests.swift (pure predicate + wiring at N 512 / K 1024 rows 3..8). Probe: IntegrationTesting/IntegrationTestingTests/Qwen38VerifyRouteProfileTests.swift (Release, 16 interleaved ABAB/BABA samples, median; projections of 3 GDN + 1 attention layer + LM head at real widths, 4-bit and 8-bit g64, T=2..8, total and per kind; prints route pick and agree/DISAGREE). Threshold to be set from the probe after GPU go. Default Qwen MTP block is 4 (SpeculativeDecodingConfig.defaultMTPBlockSize) → T=4 verify is exactly the qmv_nax row count. New task ^8zmwmpc for non-NAX qmv_mma.'
  timestamp: 2026-12-01T20:57:36.285657+00:00
- actor: claude-code
  id: 01m8sw2rnnzaex1rk30tkwnf4y
  text: |-
    ### implement — changed (correctness done, timing pending)
    - evidence: commit b482ddee on local qwen38-verify-routing (not pushed). RED: with the route guards removed, MultiRowQuantizedMatvecRouteWiringTests failed rows 4-8 (790-1712 mismatches) and VerifyAttentionRouteWiringTests failed tokens 6-8 (both masks); restored → GREEN. All five bundles green: MLXLMTests 1308 XCTest + 3118 Swift Testing (3 pre-existing known issues), MLXGuidedGenerationTests 96, MLXFoundationModelsTests 779, CXGrammarTests 7, MLXHuggingFaceMacrosTests 11; 0 failures, 0 skips, no warnings in Libraries/Tests. IntegrationTesting Release build-for-testing succeeded.
    - next: on TIMING GO run Qwen38VerifyRouteProfileTests (Release), set fewestRowsMLXRunsFaster / splitSDPAFewestKeys from it.
  timestamp: 2026-12-01T22:37:21.461036+00:00
- actor: claude-code
  id: 01m8t1mnj51yn8fetsqrenyz10
  text: |-
    ### implement — changed
    - evidence: d61aec3a pushed (origin/qwen38-verify-routing). Probe Qwen38VerifyRouteProfileTests Release x2 on M5, projections of 4 layers + LM head, kernel/MLX "all": 4-bit T2 1.01-1.06 (same path), T3 0.59-0.61, T4 1.25, T5 1.48-1.50, T6 1.80-1.83, T7 2.05, T8 2.11-2.14; 8-bit T3 0.69-0.76, T4 0.56-0.57, T5 0.52-0.55, T6 1.22-1.23, T7 1.66-1.67, T8 1.73-1.74. Set fewestRowsMLXRunsFaster = [4: 4, 8: 6] (+ test for 8-bit at 6 rows). All five bundles green (1308+3119, 96, 779, 7, 11; 0 failures).
    - next: real-model MTP tok/s A/B (block 4 → T=4 verify now on qmv_nax); review.
  timestamp: 2026-12-02T00:14:30.981639+00:00
position_column: done
position_ordinal: ffffffaf80
title: 'Qwen3.8 verify: time MultiRowQuantizedMatvec against MLX qmv_nax on the rebased MLX'
---
## What
Qwen3.8 verify still enters `MultiRowQuantizedMatvec.run(asSpeculativeVerify:)` (`Libraries/MLXLLM/Models/Qwen35.swift`, `Qwen35TextModel.forward(_:cache:state:lastTokenOnly:useCompiledDecode:)`; `projectVocabulary` sends the LM head through `MultiRowQuantizedMatvec.projection`; the VLM path in `Libraries/MLXVLM/Models/Qwen35.swift` too). The kernel (`Libraries/MLXLMCommon/MultiRowQuantizedMatvec.swift`) was tuned against MLX's `qmv_wide`: its doc says 1.18x a plain step for 3 rows and 2.1x for 6, against 1.6x / 3.4x for qmv_wide.

The rebased MLX (mlx-swift `stable` d2e005bf) now runs 4-bit affine `qmv_nax` from 4 rows on NAX GPUs (M5): `.build/checkouts/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/quantized.cpp`, `min_rows = 4` for affine 4-bit with nax, when N >= 512, K >= 1024, K % 128 == 0.

## Evidence (qwen4_exp, ^zqnj3q3, dropped)
Sending qwen4_exp's verify through the kernel (scope + LM head + hyper-connection down/up + shared_expert_gate) on the M5, Release, contended GPU, 12 interleaved process reps per side of `IntegrationTesting/IntegrationTestingTests/Qwen4ExpDecodeProfileTests.swift` `verifyForward` (4 layers at real widths, 4-bit g32): median B/A (kernel / MLX) T=2 0.990, T=3 1.024, T=4 1.149, T=5 1.202, T=6 1.266 (ms A -> B: 4.45 -> 4.40, 4.80 -> 5.14, 6.12 -> 7.03, 6.47 -> 7.82, 6.72 -> 8.51).

## Do
- Time a Qwen3.8 verify (T = 2...6) with the kernel and with MLX for the rows MLX sends to qmv_nax (T >= 4 at 4-bit), on the M5, Release, A/B interleaved.
- If qmv_nax wins at T >= 4 there too, route those rows to MLX (e.g. `canRun` or `fewestRows`/`mostRows` by GPU, 4-bit affine NAX), keeping 3 rows on the kernel if it still wins there. Plain decode and prefill unchanged.
- Parity: MTP is judged against plain decode with the bf16 near-tie rule; tests that assert verify rows bit-identical to single-row decode (`Qwen35MultiRowProjectionTests`, `Qwen35VLMMultiRowProjectionTests`) must be reconciled with the routing, without loosening tolerances.
- Note: at small widths (hidden 512, vocab 64, as `MultiRowProjectionFixture`) MLX on this M5 runs qmv/qmv_wide whose rows already match single-row decode; a test that must tell the kernel from MLX needs N >= 512, K >= 1024 and >= 4 rows.

## Timing
Real-model numbers: Qwen3.8 MTP greedy tok/s and acceptance, A/B; plain decode must not move. #qwen4-exp-perf #perf #mtp #qwen38