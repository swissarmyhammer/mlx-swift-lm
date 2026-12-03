---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8s7k1h4m07hzj0r7fdcav2r
  text: 'Implemented on branch qwen4-exp-verify-matvec (from qwen4-exp-next 8af96cf9). Discovery: the card''s "offset after verify plus rewind equals the offset before" cannot hold. `ArraysCache.selectSpeculativeSlot(rollingBack:)` accepts 1 ..< keptTokenCount, so a rewind of T - 1 keeps the bonus token (GatedDeltaDecodeKernel.mostRewoundTokens = mostTokens - decodeTokens; "A round always keeps the bonus token"). The verify test therefore expects every layer offset to be before + 1 after each verify and rewind (a round that rejects every draft), and that the rewind returns T - 1. The cache grows by one token per verify (20 verifies per measurement x 5 measurements x 5 lengths = 500 tokens over a 64+16-token start); before and after runs share that schedule. `greedyDecodeStep` is unchanged in behavior: its prompt and warm-up now live in `warmedUpCache(_:)` and its clock in `milliseconds(_:)`, which the new tests share. Release build for-testing compiles; `rewindSpeculativePromptCache` (package) is reachable through `@testable import`.'
  timestamp: 2026-12-01T16:39:14.724982+00:00
- actor: claude-code
  id: 01m8sbm27a15cjtbsy05frsnny
  text: 'Committed 9a296503 (not pushed). Bundles on that tree: failures only from the ^nn1zfh2 MLX-rebase baseline (LFM3 conv state, Qwen35FusedProjection 8-bit, VerifyAttentionAccuracy rows 6-8, safetensors save); MLXGuidedGenerationTests, CXGrammarTests, MLXHuggingFaceMacrosTests green. Verify baseline, Release, CONTENDED GPU, median over 12 process reps (each rep: median of 5 measurements of 16 verifies): T=2 4.453 ms, T=3 4.803, T=4 6.120, T=5 6.468, T=6 6.722. greedyDecodeStep and prefill baselines not yet taken; the prefill baseline is the A side of the ^wgbbkw4 timing. A clean rerun is due in a quiet window.'
  timestamp: 2026-12-01T17:49:42.506796+00:00
- actor: claude-code
  id: 01m8sdxx9799rscej5542fayy2
  text: |-
    Pushed 9a296503. Prefill baseline (A side of the ^wgbbkw4 A/B), Release, CONTENDED, median over 12 process reps: prompt 1536 step 512 65.0 ms (7.60 GiB peak), 1536 step 2048 85.3 ms (8.31 GiB), 8192 step 512 309.9 ms (7.61 GiB), 8192 step 2048 212.2 ms (7.90 GiB). The first measurement of each process includes kernel compilation; the median of 3 drops it. greedyDecodeStep baseline not taken (no card needed it). The suite ran green: no #expect failed in 48 verify and prefill processes.
    ### implement — changed
    - evidence: 1 file, IntegrationTesting/IntegrationTestingTests/Qwen4ExpDecodeProfileTests.swift, commit 9a296503
  timestamp: 2026-12-01T18:30:02.279537+00:00
position_column: done
position_ordinal: ffffff9b80
title: 'qwen4_exp perf harness: verify-forward and prefill profiles at real widths'
---
## What
The qwen4_exp perf cards need a before/after number for a verify forward and for a prefill, and the only random-weight profile, `IntegrationTesting/IntegrationTestingTests/Qwen4ExpDecodeProfileTests.swift`, times plain greedy decode only. Extend that suite (same `makeModel()`: 4 layers at real widths, 4-bit g32, router/shared gate 8-bit g64) with two more `@Test`s. Test code only; no library change.

- `verifyForward`: after the 64-token prompt and the warm-up steps, for each T in 2...6 (`GatedDeltaDecodeKernel.mostTokens`), time `model(LMInput.Text(tokens: [1, T]), cache:, state:)` with `state[mtpEmitFlagKey] = true` and `state[mtpVerifyKeepsSnapshotsKey] = true`, evaluate the logits and the `mtpLastHiddenStatesKey` streams, then `rewindSpeculativePromptCache(cache, numTokens: T - 1)` so the cache length stays fixed. Print `QWEN4EXP VERIFY PROFILE: T=<n> <ms> ms median` per T.
- `prefill`: prompts of 1536 tokens (below the 2048 indexer budget; the size of a typical agent follow-up turn) and 8192 tokens (past it), each through `model.prepare(_:cache:state:prefill:)` with `PrefillParameters(stepSize:)` of 512 and of 2048, then `model.nextTokenLogits` on the returned remainder, as `TokenIterator` does. Print tok/s and `Memory.peakMemory` (reset before each run) per (prompt, step): `QWEN4EXP PREFILL PROFILE: ...`.

Keep the file-header comment's Release `xcodebuild test ... -only-testing:IntegrationTestingTests/Qwen4ExpDecodeProfileTests` command accurate, and keep the existing `greedyDecodeStep` unchanged.

## Acceptance Criteria
- [ ] `greedyDecodeStep` output format and numbers are unchanged.
- [ ] `verifyForward` prints one median line for each T = 2...6. The cache offset after each timed verify plus rewind equals the offset before it (`#expect`).
- [ ] `prefill` prints tok/s and peak bytes for the 4 (prompt, step) combinations. Each run leaves every layer cache at the prompt length (`#expect`).

## Tests
- [ ] The two new `@Test`s in `IntegrationTesting/IntegrationTestingTests/Qwen4ExpDecodeProfileTests.swift` carry `#expect`s on the cache offsets.
- [ ] `xcodebuild build-for-testing -skipPackagePluginValidation -project IntegrationTesting/IntegrationTesting.xcodeproj -scheme IntegrationTesting -destination 'platform=macOS'` compiles.
- [ ] Run the suite in Release (command in the file header) ONLY when no other session is taking timings on this Mac. Record the baseline numbers in a comment on this card. The other qwen4-exp-perf cards compare against them.

## Timing
This card is the timing tool. Real-model numbers come only from the 2-Mac cluster (cluster3f), run through the Cluster session.

## Workflow
- Use `/tdd`: write the `#expect`s on cache offsets first, then the timing loops.
#qwen4-exp-perf #qwen4-exp #perf