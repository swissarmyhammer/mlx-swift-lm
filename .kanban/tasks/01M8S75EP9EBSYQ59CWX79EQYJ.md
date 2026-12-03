---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8sp010c5xczr8vexzz30ccw
  text: 'Picked up with ^et8snyb (branch qwen38-verify-routing). MLX use_split (scaled_dot_product_attention.cpp): head dim in {64,72,80,96,128,192,256}, q tokens <=8, rows = tokens*gqa > maxVectorRows (8 on gen<15, else 32), rows<=128, (NAX split or kvHeads>1), keys>=128, no array mask, no sinks. QuantizedKVAttentionKernel uses VerifyAttentionKernel.fewestQueries/mostQueries and blockResults(kernel,...) but not VerifyAttentionKernel.canRun or its route, so a route change in VerifyAttentionKernel.scaledDotProductAttention leaves the 8-bit KV verify untouched. Plan: keep canRun as kernel capability (VerifyAttentionAccuracyTests and VerifyAttentionKernelTests still call the kernel at 2-8 rows), add a pure predicate (MLX runs split && keys >= measured threshold) used only by the route. Qwen35VLMVerifyAttentionTests iterates 2...8 tokens expecting the kernel bit for bit through the layer: must split into kernel-routed and split-routed counts.'
  timestamp: 2026-12-01T20:51:00.236080+00:00
- actor: claude-code
  id: 01m8spc7zc7sz26sde90e22717
  text: 'Code written, NOT built or run (waiting for "build go"/"GPU go"). VerifyAttentionKernel: `splitSDPAFewestKeys` (provisional = DecodeAttentionKernel.fewestKeys) and `splitSDPAIsFaster(tokens:queryHeads:kvHeads:keys:dtype:gpu:)` mirroring MLX use_split (tokens<=8, rows > 32 (8 before gen 15), rows<=128, kvHeads>1 or NAX non-f32); used only in `scaledDotProductAttention`, canRun unchanged so VerifyAttentionAccuracyTests / VerifyAttentionKernelTests still exercise the kernel at 2-8 rows. QuantizedKVAttentionKernel unaffected (own canRun). Tests: Tests/MLXLMTests/VerifyAttentionRouteTests.swift (pure predicate + route wiring 2..8 tokens, causal/unmasked); Qwen35VLMVerifyAttentionTests'' layer test now expects the routed path (kernel or SDPA) bit for bit. Probe in Qwen38VerifyRouteProfileTests.verifyAttentionThroughTheKernelAgainstMLX: 16 layers, keys 1k..100k, T=2..8. Verify lengths: default Qwen MTP block is 4 (T=4), GDN kernel holds up to 6, so 6-8 token verifies occur only with block sizes >= 6 — low value by default, as the card anticipated.'
  timestamp: 2026-12-01T20:57:40.588734+00:00
- actor: claude-code
  id: 01m8sw2tcc3xj45f6sndnx6nmf
  text: |-
    ### implement — changed (correctness done, timing pending)
    - evidence: commit b482ddee (shared with ^et8snyb). RED/GREEN on VerifyAttentionRouteWiringTests (tokens 6-8 failed without the route guard, pass with it); Qwen35VLMVerifyAttentionTests 3/3 green; all five bundles green, 0 failures/skips.
    - next: on TIMING GO run verifyAttentionThroughTheKernelAgainstMLX and set splitSDPAFewestKeys.
  timestamp: 2026-12-01T22:37:23.212451+00:00
- actor: claude-code
  id: 01m8t1mqy5xsrhjc5zrkcqt6zz
  text: |-
    ### implement — changed
    - evidence: d61aec3a pushed. Probe x2, 16 attention layers, kernel/MLX at T=6/7/8: 1k 0.72-1.10 / 1.11-1.14 / 1.11-1.12 (noisy at T6), 2k 1.41-1.44, 4k 1.66-1.71, 8k 1.74-1.92, 16k 1.64-1.72, 32k 1.52-1.75, 100k 1.60-1.84. T=2-5 favour the kernel everywhere (0.41-0.91). Set splitSDPAFewestKeys = 2048 (conservative). All five bundles green.
    - next: review.
  timestamp: 2026-12-02T00:14:33.413473+00:00
position_column: done
position_ordinal: ffffffb080
title: Route Qwen3.8 verifies of 6-8 tokens to the new MLX split SDPA (faster than VerifyAttentionKernel)
---
Found in ^nn1zfh2 (MLX rebase, mlx-swift d2e005b / MLX 582a060). Upstream 065ec4683 "[Metal] Add sdpa_split kernels for mid rows for speculative decoding (#4723)" sends a verify with q.shape(2) <= 8 and qL*gqa > 32 (M3+) to steel_attention_split(_nax). For Qwen3.8 (gqa 6) that is 6, 7 and 8 query tokens.

Unit timing on this M5 Ultra (bf16, 8 layers of Qwen3.8 KV, causal, median ms per pass over the layers; GPU otherwise idle):
| keys | rows | VerifyAttentionKernel | MLX SDPA (new) | MLX SDPA (old pin) |
| 8192 | 6 | 1.13 | 0.70 | 2.99 |
| 8192 | 8 | 1.23 | 0.69 | 3.13 |
| 32768 | 6 | 2.82 | 1.74 | 11.36 |
| 32768 | 8 | 3.24 | 1.76 | 12.23 |
Rows 2-5 still favour our kernel (32k rows 4: 2.03 vs 4.01).
Accuracy vs float32 reference (relative RMS, bf16, 2048 keys): split SDPA 1.69e-3, our kernel after ^nn1zfh2 1.67e-3 — equal.

Work: in VerifyAttentionKernel.canRun (or the route), hand verifies whose token rows of one KV head exceed MLX's vector limit (32 rows on gen >= 15, 8 before M3) to MLXFast.scaledDotProductAttention, keep the kernel for 2-5 tokens. Check that the quantized-KV verify route (QuantizedKVAttentionKernel) is not affected (MLX has no split kernel over a quantized cache). Measure the MTP verify step on a real run before/after; check which verify lengths MTP actually uses (if it never verifies 6+ tokens, this is low value). Keep VerifyAttentionAccuracyTests meaningful (it compares the kernel at rows 2-8). #mlx-rebase