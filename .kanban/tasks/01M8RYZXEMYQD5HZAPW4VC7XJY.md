---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8s6vtfej5f0xj9hd2mqckx8
  text: |-
    qwen4-exp-perf plan (2026-12-01):
    - This card is the compiled verify (S=2..6) lever of that plan. It was not duplicated.
    - The `MultiRowQuantizedMatvec.run(asSpeculativeVerify:)` wrap it mentions as "also consider" now has its own card, ^zqnj3q3, together with the LM head through the multi-row matvec.
    - Add to acceptance: the guided/Router path verify (`GuidedTarget` sets the same `mtpVerifyKeepsSnapshotsKey`) and the cluster `RemoteModelExecutor` verify reach the compiled schedule too.
    - Add to acceptance: `Qwen4ExpPromptCacheTests` (multi-turn, with MTP) stays green.
    - Time it with ^nwx4gvd's `verifyForward` profile.
  timestamp: 2026-12-01T16:26:33.838325+00:00
- actor: claude-code
  id: 01m8s7gd07dtdhd0dyven3kbez
  text: |-
    Research + implementation (branch qwen4-exp-compiled-verify off qwen4-exp-next 8af96cf9):
    - All three verify callers (MTPSpeculativeTokenIterator, GuidedTarget.verify, RemoteModelExecutor.verifyState) reach `Qwen4ExpModel.callAsFunction(_:cache:state:)` with mtpEmitFlagKey + mtpVerifyKeepsSnapshotsKey, which calls `Qwen4ExpModelInner.forward(keepsSnapshots: true)`. Routing inside `forward` therefore covers all three; no caller change needed.
    - Design: `Qwen4ExpDecodeSchedule` takes `verify: CompiledVerifyShape?` in `caches`/`run`. A verify requires MambaCache linear caches and skips the per-layer `mask == .none` check; the mask is the general path's (first attention cache's `createAttentionMask`), passed to `Qwen4ExpAttention.attend`. Per linear layer a verify segment returns slots + `Snapshots.traceArrays` + one window per PLE slot (convWindow, ngramWindow in slot order). The runner saves windows (`saveSpeculativeWindow`, stateRows = window rows - verify tokens, per the window contract) before `saveSpeculativeSnapshots`, then advances by the verify tokens. Verify traces live in `compiledVerifySegments: KeyedCompiledDecodeSegmentCaches<Qwen4ExpModelInner, CompiledVerifyShape>` with the same trace-state provider as decode.
    - Parity: tiny fixture, S=2..6, every rollback 0..S-1: streams, mix, every cache state and offset, slot counts — max |diff| = 0.0 (bit-exact). Test tolerance stays at the decode suite's 1e-5.
    - Not done here (own card ^zqnj3q3): `MultiRowQuantizedMatvec.run(asSpeculativeVerify:)`. Note for that card: the TaskLocal is read at TRACE time, so the verify traces bake whatever scope the first verify of each shape ran under; wrap every verify call consistently (as Qwen35TextModel does) or the traces disagree with the general path.
    - ^nwx4gvd (verifyForward profile) is in progress elsewhere; timing here uses a local, uncommitted copy of that loop.
  timestamp: 2026-12-01T16:37:48.167324+00:00
- actor: claude-code
  id: 01m8sbb2b5qmccmngshhnwy1g2
  text: |-
    ### implement — changed
    - evidence: commit cc4b959d on qwen4-exp-compiled-verify (not pushed). 3 files: Libraries/MLXLLM/Models/Qwen4ExpCompiledDecode.swift, Libraries/MLXLLM/Models/Qwen4Exp.swift, Tests/MLXLMTests/Qwen4ExpCompiledVerifyTests.swift (new).
    - parity: S=2..6 × every rollback, compiled vs general: streams, mix, all cache states/offsets/slot counts max |diff| 0.0 (bit-exact). The verify traces read updated weights (checked by breaking the state provider: the test goes RED). An MTP-state call reaches the compiled verify. S=7 and no-snapshot forwards take the general path.
    - tests: MLXLMTests 3008 Swift Testing + 1301 XCTest; the only failures are the known ^nn1zfh2 baseline (LFM3 conv state, Qwen35FusedProjection 8-bit VLM, VerifyAttentionAccuracy rows 6–8), and the same failures reproduce on the unmodified 8af96cf9. MLXFoundationModelsTests 776: 1 known (safetensors error text). MLXGuidedGenerationTests 96, CXGrammarTests 7, MLXHuggingFaceMacrosTests 11: green. Qwen4ExpPromptCacheTests (multi-turn + MTP), Qwen4ExpVerifyRewindTests and Qwen4ExpMTP*: green. shard-check --tiny qwen4_exp: teacher-forced/announce/eval-order PASS.
    - timing (CONTENDED GPU, Release, random-weight profile model, one MTP round = verify forward + LM head + rewind S-1, general and compiled interleaved A/B, 15 reps × 16 rounds, median): S=2 6.145→5.450 ms (ratio 0.877); S=4 6.721→6.260 (0.933); S=6 7.221→6.816 (0.944). Rerun in a quiet window pending. Uncommitted harness copy; ^nwx4gvd owns the real verifyForward profile.
    - next: /review.
  timestamp: 2026-12-01T17:44:47.717597+00:00
position_column: done
position_ordinal: ffffff9c80
title: 'qwen4_exp: compiled MTP verify through the decode schedule'
---
Follow-up of ^trrkyav. Qwen4ExpDecodeSchedule (Libraries/MLXLLM/Models/Qwen4ExpCompiledDecode.swift) compiles only one-token decode steps. An MTP verify (2...6 tokens, keepsSnapshots) runs layer by layer: the GDN snapshot kernel runs, but the hyper connections, PLE, MoE and attention heads/tails are uncompiled. Port Qwen 3.5's compiled verify (KeyedCompiledDecodeSegmentCaches keyed by CompiledVerifyShape): linear segments also return the GDN snapshot trace arrays and the PLE conv/n-gram windows (MambaCache.saveSpeculativeWindow before saveSpeculativeSnapshots), and the attention step takes the causal mask. Also consider wrapping the verify in MultiRowQuantizedMatvec.run(asSpeculativeVerify:) as Qwen35TextModel does, so verify rows keep decode bits. Keep Qwen4ExpVerifyRewindTests, Qwen4ExpMTP*Tests and shard-check --tiny qwen4_exp (eval-order) green; time an MTP round on the random-weight profile (IntegrationTesting Qwen4ExpDecodeProfileTests). #qwen4-exp #qwen4-exp-perf