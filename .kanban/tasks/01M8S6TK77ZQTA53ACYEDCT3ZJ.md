---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8sp0am92g4xj5nw1gw1jtbe
  text: |-
    Implementation written on local branch qwen4-exp-moe-fusions. NOT built or run yet (no compiles until "build go").

    Changes: Qwen4ExpDecoderLayer.prepareFusedProjections() adds `mlp.sharedExpert.prepareFusedProjection()`; fusedProjectionTraceState(of:) adds `mlp.sharedExpert.fusedProjectionTraceState(of:)`. Qwen3NextMLP gains `fusedProjectionEnabled` (same knob as Qwen4ExpAttention.fusedProjectionEnabled) so tests can compare fused vs separate.

    Tensor parallel: shardAxes splits shared_expert.gate_proj/up_proj rows in place before Qwen4ExpModel.prepare() runs (prepare's doc: "after the checkpoint and any tensor-parallel split"), so the fused matmul holds each rank's rows, like the attention fusion. No TP code change. The group is `.vectorCalls`, so prefill keeps separate matmuls (prefill bits unchanged); decode is bit-identical by the FusedQuantizedProjectionGroup contract. Tiny fixture gate/up are both 4-bit gs32, so they fuse.

    Tests (Tests/MLXLMTests/Qwen4ExpFusedProjectionTests.swift): "the load fuses the gate and up projections of every shared expert"; "a decode step with the fused shared expert has the bits of its separate projections"; "replacing the gate projection of a shared expert turns its fusion off"; "replacing the gate projection of a shared expert drops the compiled decode segments". setFusion now also turns the shared expert fusion off.
  timestamp: 2026-12-01T20:51:10.089736+00:00
- actor: claude-code
  id: 01m8sp0gcaw39418d99bmjr0ck
  text: |-
    ### implement — changed
    - evidence: 4 files — Libraries/MLXLLM/Models/Qwen4Exp.swift, Libraries/MLXLLM/Models/Qwen3Next.swift, Tests/MLXLMTests/Qwen4ExpFusedProjectionTests.swift. Not built; RED/GREEN pending "build go".
    - next: on go, RED on the tests-only state, then GREEN, all five bundles, shard-check --tiny qwen4_exp, decode profile.
  timestamp: 2026-12-01T20:51:15.978752+00:00
- actor: claude-code
  id: 01m8sw5abgtjhwdw6dwxcas11s
  text: |-
    ### test — green
    - evidence: RED before the wiring: "the load fuses the gate and up projections of every shared expert", "replacing the gate projection of a shared expert turns its fusion off" and "replacing the gate projection of a shared expert drops the compiled decode segments" all failed. GREEN: Qwen4ExpFusedProjectionTests 7/7. All five bundles are green (MLXLMTests 3094+1308, Guided 96, FoundationModels 779, CXGrammar 7, Macros 11). shard-check --tiny qwen4_exp with FAST_SYNCH: PASS for all three checks. Commit 059d28b0 (local, not pushed).
    - next: timing A/B once the coordinator sends TIMING GO.
  timestamp: 2026-12-01T22:38:45.104621+00:00
- actor: claude-code
  id: 01m8t485w797hkbck5cm4xmh8r
  text: |-
    ### Timing — random-weight profile (Release, M5, one process, A/B interleaved over 8 rounds; table on ^jj2ynw4)
    These are the combined results for both cards, A = ec0ab75a and B = 059d28b0. Medians: decode 1.928 → 1.922 ms/token (-0.33%); verify T=2 2.408 → 2.381 ms (-1.15%), T=4 2.839 → 2.820 ms (-0.68%), T=6 3.139 → 3.108 ms (-0.99%); prefill T=20 5.568 → 5.529 ms (-0.70%). The profile model has 4 layers; the real model has 48, so the shared-expert matvec saving scales with the layer count. The real-model cluster3f A/B is for the Cluster session.
  timestamp: 2026-12-02T01:00:07.431062+00:00
position_column: done
position_ordinal: ffffffb280
title: 'qwen4_exp: fuse the shared expert''s gate and up projections'
---
## What
`Qwen4ExpSparseMoeBlock.sharedExpert` is a `Qwen3NextMLP` (Libraries/MLXLLM/Models/Qwen3Next.swift). It has a `FusedQuantizedProjectionGroup` for gate+up (`prepareFusedProjection()`), but nothing prepares it in qwen4_exp. `Qwen4ExpDecoderLayer.prepareFusedProjections()` (Libraries/MLXLLM/Models/Qwen4Exp.swift) fuses only the GDN input projections and the attention q/k/v/indexer. So every layer runs two quantized matvecs for the shared expert where one would do: 48 dispatches per decode token. Qwen3.5 fuses the dense `Qwen3NextMLP` of its decoder layers this way. Its MoE shared expert is not fused either, so this lever is new for qwen4_exp.

Changes in `Libraries/MLXLLM/Models/Qwen4Exp.swift`:
1. `Qwen4ExpDecoderLayer.prepareFusedProjections()`: add `_ = try mlp.sharedExpert.prepareFusedProjection()`.
2. `Qwen4ExpDecoderLayer.fusedProjectionTraceState(of:)`: add `mlp.sharedExpert.fusedProjectionTraceState(of: trace)`, so the compiled decode segments drop their trace when the fusion turns off.
3. Tensor parallel: `Qwen4ExpTensorParallel` shards the shared expert's gate/up by rows before `prepare()`. Confirm the fusion holds the rows of each rank, as the attention fusion does.

## Acceptance Criteria
- [ ] After `Qwen4ExpModel.prepare()`, every layer's `mlp.sharedExpert.hasFusedProjection` is true (4-bit build of the tiny fixture).
- [ ] A decode step with the fusion is bit-identical to the separate projections (same check as `Qwen4ExpFusedProjectionTests` "a decode step with the fusion has the bits of the separate projections").
- [ ] Replacing `shared_expert.gate_proj` turns the fusion off and invalidates the compiled decode trace.
- [ ] `Qwen4ExpCompiledDecodeTests`, `Qwen4ExpMTPGenerationTests`, `Qwen4ExpModelTensorParallelTests` and `Qwen4ExpPromptCacheTests` (multi-turn prompt caching) pass.

## Tests
- [ ] Extend `Tests/MLXLMTests/Qwen4ExpFusedProjectionTests.swift` with the three cases above, written first (the first fails today).
- [ ] `swift build --build-tests && xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest`, then the other four bundles. `scripts/shard-check.sh --tiny qwen4_exp` stays green.

## Timing
- Random weights: `greedyDecodeStep` of `IntegrationTesting/IntegrationTestingTests/Qwen4ExpDecodeProfileTests.swift` (its `makeModel()` calls `prepare()`), Release, only when no other session is timing on this Mac.
- Real model: the Cluster session runs cluster3f plain decode tok/s, A/B.

## Workflow
- Use `/tdd`: write failing tests first, then implement to make them pass.
#qwen4-exp-perf #qwen4-exp #perf