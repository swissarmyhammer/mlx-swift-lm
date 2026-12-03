---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8wgt6gxme60aqkk2sqt54g5
  text: 'Measured (M5 Ultra, Release SwiftPM test bundle, 12 layers, 12/1 heads, 30k/60k/90k keys, interleaved 7 rounds): the uncompiled part of the full-attention step (indexer select + gather + attention + KV write) took 0.64-1.73 ms/layer and grew with context; the select was ~90% of it and nearly all host time: `MLXArray(Int32(0) ..< Int32(blockCount))` in Qwen4ExpIndexer.chunkSelection costs ~50 ns/element on the host (0.47 ms at 7.5k blocks, 1.14 ms at 22.5k). Fix: MLXArray.arange (bit-identical). Also SmallestIndicesKernel replaces argPartition''s multi-block merge sort for the top-512 pick (0.05-0.08 ms -> 0.02 ms, bit-identical indices and order). Split-K / block-count sweeps of the decode and verify attention kernels over 2051 gathered slots (bf16 and KV8, 1/2/4 rows) moved them under 0.004 ms/layer either way (0.03-0.05 ms per call) — no route change. Branch qwen4-exp-splitk-decode.'
  timestamp: 2026-12-02T23:18:09.693861+00:00
- actor: claude-code
  id: 01m8x4nd2qx3gk6zqrj6ban46q
  text: 'Integrated onto ^jjn2gw5: branch qwen4-exp-splitk-decode-v2, range 98507b36..cca39161 (supersedes qwen4-exp-splitk-decode / bfb6f22b). Keeps Qwen4ExpBlockTopKKernel (A/B: faster than SmallestIndicesKernel at all 18 shapes by 3-25%, 2 runs); SmallestIndicesKernel dropped. Ports the MLXArray.arange replacements (argPartition fallback, left-padded pooledBlocks, own-block mask) and the step profile. Combined vs efdeb61c: 0.61-1.66 -> 0.14-0.49 ms/layer at 30k-90k, bf16 and KV8, t1/t2/t4. All five bundles green. Follow-up ^w3rhteg for the same host-range pattern in MiniMaxM3/GlmOcr.'
  timestamp: 2026-12-03T05:05:04.087966+00:00
- actor: claude-code
  id: 01m8x4sd54yq7xv6ceeznw8z1g
  text: |-
    ### review — findings
    - evidence: review sha 98507b36..cca39161 — 3 findings (3 confirmed, 5 refuted, 0 failed) — IntegrationTesting/IntegrationTestingTests/Qwen4ExpSparseStepProfileTests.swift:166, :177, :182
    - next: fix the three items in the 2026-12-02 23:05 Review Findings section (for-in loops instead of .forEach; no print to standard out), then re-review
  timestamp: 2026-12-03T05:07:15.236212+00:00
- actor: claude-code
  id: 01m8x9y91sayp46j75ec0bx1d6
  text: |-
    ### review — clean
    - evidence: review sha cca39161..6b2174ab — 0 findings (7 validator tasks attempted, 0 failed, 0 skipped); all prior findings checked
    - next: none — moved to done
  timestamp: 2026-12-03T06:37:17.753629+00:00
position_column: done
position_ordinal: ffffffbb80
title: 'qwen4_exp: split-K / more threadgroups for the 12:1 and 24:2 unmasked decode attention kernel'
---
Follow-up from ^1fryext (branch qwen4-exp-bf16-attention 2734406c). With 4 head groups, the unmasked decode kernel at 12/1 and 24/2 GQA did not beat MLX SDPA at 1500 or 2051 keys: 0.67x–1.14x across runs, no consistent win. So the route keeps MLX SDPA whenever the kernel would need more than 2 head groups. Likely cause: 1–2 KV heads give too few threadgroups to fill the M5 GPU. Try splitting the key axis (split-K with a reduce pass) or other ways to add threadgroups. Then A/B in Release against MLX SDPA at 1500, 2051, 8k and 32k keys. Bar: lower ms/token at 1500 keys on QWEN4EXP DECODE PROFILE, with output within the existing tolerances against SDPA. #perf #qwen4-exp #qwen4-exp-perf #metal

## Review Findings (2026-12-02 23:05)

> Scope: `review sha 98507b36..cca39161` — reviewed the diffs only — lines this change added or modified. 3 file(s) reviewed, 0 not reviewed.

- [x] `IntegrationTesting/IntegrationTestingTests/Qwen4ExpSparseStepProfileTests.swift:166` `code-hygiene/idioms-swift` — ReplaceForEachWithForLoop: replace use of '.forEach { ... }' with for-in loop.
- [x] `IntegrationTesting/IntegrationTestingTests/Qwen4ExpSparseStepProfileTests.swift:177` `code-hygiene/idioms-swift` — ReplaceForEachWithForLoop: replace use of '.forEach { ... }' with for-in loop.
- [x] `IntegrationTesting/IntegrationTestingTests/Qwen4ExpSparseStepProfileTests.swift:182` `code-hygiene/disallowed-constructs-swift` — no_direct_standard_out_logs: Do not commit print(…), debugPrint(…), dump(…) or _printChanges(), which write to standard out in release. Log to a dedicated logging system, or silence one debug-only line with // swiftlint:disable:next no_direct_standard_out_logs and the reason after it.

Fixed in 6b2174ab (branch qwen4-exp-splitk-decode-v2): both trims are for-in loops; the measurement line goes to the unified log (Logger, subsystem com.apple.FoundationModels-MLX, category Qwen4ExpSparseStepProfile). No forEach or print remains in the file.
