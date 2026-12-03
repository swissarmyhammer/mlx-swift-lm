---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8wcnjtx4em7fpcpakhqgxdw
  text: |-
    ### implement — changed
    - branch: qwen4-exp-long-context-decode, range efdeb61c..16dcbfa1 (2486a15b perf, 98045d05 + 16dcbfa1 profile hygiene)
    - finding: the QSA indexer selection was the context-dependent term. MLX argPartition runs as a full multi-block merge sort; per rank (12 full layers, 12q/1kv heads, KV8) indexer = 2.5 ms @8k → 18.2 ms @92k per step.
    - fix: Qwen4ExpBlockTopKKernel (radix select + bitonic sort, bit-identical to the stable argPartition order) + pooled blocks cached in float32 (exact; no per-step cast).
    - per-step attention of 12 layers, T=1: 3.74/8.52/13.19/19.83 ms → 2.27/3.45/3.76/2.55 ms at 8k/31k/61k/92k; T=4: 4.48/9.61/14.85/21.51 → 3.24/4.99/5.28/5.34 ms (interleaved A/B, same lock hold).
    - reviews: the worktree reviews are void per the coordinator (the engine reads the main checkout). The coordinator re-runs them on the range. The card stays in review.
  timestamp: 2026-12-02T22:05:44.157773+00:00
- actor: claude-code
  id: 01m8wrbna8b4gbw0h4v5gg02de
  text: |-
    ### test — green
    - evidence: debug build of 98507b36, xcrun xctest. MLXLMTests 1308 XCTest + 3202 Swift Testing, 0 failures (3 known issues from older withKnownIssue tests, none skipped). MLXGuidedGenerationTests 96, MLXFoundationModelsTests 779, CXGrammarTests 7, MLXHuggingFaceMacrosTests 11 XCTest: all pass.
    - 98507b36 fixed a Metal build failure in the first run (Qwen4ExpCacheParametersTests left-padded decode: MLX binds a small scores input as a constant buffer, and the kernel took a device pointer). The kernel now reads the scores by index, and a 3-block test was added.
    - pushed: origin/qwen4-exp-long-context-decode, range efdeb61c..98507b36. Card stays in review for the coordinator's main-checkout review.
  timestamp: 2026-12-03T01:30:01.928165+00:00
- actor: claude-code
  id: 01m8wt6rvmckyfw3yd7ya59ve6
  text: |-
    ### review — clean
    - evidence: review sha efdeb61c..98507b36 — 4 files reviewed, 0 findings (7 attempted, 3 refuted, 0 failed, 0 skipped); prior finding (2026-12-02 15:38) checked
    - next: none — moved to done
  timestamp: 2026-12-03T02:02:18.868400+00:00
- actor: claude-code
  id: 01m8xdmk2vf1997xs6eg6tgv3q
  text: |-
    ### 2-Mac real-model result (foundationmodelscluster-a7), qwen4_exp MTP+KV8, fast synch, greedy, 256 tokens, efdeb61c → integration 424211cc, 4 alternating runs each
    - 15k: 73.7 → 80.5 tok/s (+9%), end to end 10.98 → 10.58 s
    - 30k: 65.7 → 78.2 (+19%), 20.30 → 19.19 s
    - 60k: 53.5 → 74.0 (+38%), 43.16 → 39.55 s
    - 90k: 45.4 → 70.7 (+56%), 72.67 → 65.07 s
    - Tokens and accepted drafts identical at every context; prefill also 1–8% faster.
  timestamp: 2026-12-03T07:41:54.651128+00:00
position_column: done
position_ordinal: ffffffb480
title: 'qwen4_exp on the cluster agent path: 12.7 tok/s average; check whether MTP engages and why decode slows with context'
---
From foundationmodelsacpagent-a1, cluster3f (Qwen3.8-Flash-Next, 2 Macs, fast synch on, stable 5a532f47 + mlx-swift d2e005b, MTP drafter loaded): agent decode over 32 calls averages 12.7 tok/s. That is 20.6 tok/s at 1.4k context, about 13–14 at 15–25k, and 9.7 at 67k. For comparison: 98–104 tok/s in the cluster's short-prompt MTP test, about 46 tok/s plain greedy, and 74 tok/s for Qwen 27B q8 on the same Macs. MTP acceptance for this model is missing from the Router telemetry.
Questions:
1. Does MTP engage on the agent path (Router → cluster → worker, guided/tool-call decode)? If not, why?
2. Why is it slower than plain greedy even at 1.4k? Candidates: guided decode per-token cost, QSA attention or the indexer scaling with context (no sparse path?), or a missing fast path (^trrkyav).
3. Context scaling from 20.6 down to 9.7 tok/s: is the QSA indexer and top-k path dense over the full context?
Measure against cluster3f once ^trrkyav lands. Real-model runs only on the 2 Macs, coordinated with a1. #qwen4-exp #cluster #mtp

## Review Findings (2026-12-02 15:38)

> Scope: `review sha efdeb61c..98045d05` — reviewed the diffs only — lines this change added or modified. 4 file(s) reviewed, 0 not reviewed.

> ⚠️ The five code-hygiene Swift tool rules (disallowed-constructs-swift, function-length-swift, idioms-swift, magic-numbers-swift, missing-docs-swift) each declined the three new files ("found no file at …"): the engine reads files from the main checkout, not from this worktree. Covered by hand: swiftlint (force_unwrapping, implicitly_unwrapped_optional, force_try, force_cast, unused_optional_binding, unowned_variable_capture, legacy_constructor, no_magic_numbers [0,1,-1,100], function/closure_body_length 250, no_direct_standard_out_logs) and swift format lint (the 7 idioms rules + AllPublicDeclarationsHaveDocumentation) over the changed files. They reported print and two forEach walks in the new profile, which 98045d05 fixes, and nothing else on the changed lines.

- [x] `IntegrationTesting/IntegrationTestingTests/Qwen4ExpIndexerContextProfileTests.swift:167` `swift/naming-clarity` — The local `attend` holds a Double of milliseconds, but its name is a verb, so at the use site it reads as an action rather than a measurement. The rule asks for names by role, and the value is the attention time. Rename to a noun that names the role, such as `attentionMilliseconds`, and update the use at line 200.