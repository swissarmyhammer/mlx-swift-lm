---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8sp0638ykt84wq0atnxty2p
  text: |-
    Implementation written on local branch qwen4-exp-moe-fusions (from qwen4-exp-perf-integration ec0ab75a). NOT built or run yet: the main session forbids compiles/GPU until "build go".

    Design: new `Qwen4ExpSparseMoeBlock.route(_ logits:)` = `moeRouterTopK(logits, k: topK, normalize: false)` + `softmax(scores, precise: true)`. moeRouterTopK already does exactly what the card asks: fused kernel with `.ascending` order when `supportsFusedRouterTopK` (one row, E <= 1024), else `chainRouterTopK`. callAsFunction uses route(). Decode, verify rows and prefill now share one ascending order.

    Tests (Tests/MLXLMTests/Qwen4ExpSparseMoeBlockTests.swift), parameterized over 10-of-512 and 2-of-4:
    - "the decode row's fused router equals the chain router bitwise" (indices; requires supportsFusedRouterTopK)
    - "a decode row through the block has the bits of the chain router" (block output vs chain-routed formula with the same callAndWeightedReduce)
    - "a prefill row and a lone decode of it route alike" (19-row route vs each row routed alone: indices and weights bitwise)

    Deviation to flag: the card asks a 19-token prefill row to equal a lone decode through the whole block bit for bit. That cannot hold independent of the router: the gate, the experts (gather_qmm vs gather_qmv) and the shared expert run matrix kernels for 19 rows and matvec kernels for one row, so their bits differ. The router-level test covers the order consistency the criterion is about.

    Risk for the GPU run: "a prefill equals the reference formula" (atol 0) keeps the mlx-lm descending-order reference; the block now sums in ascending order. If a bf16 ulp flips, stop and report per the card; tolerance not loosened.
  timestamp: 2026-12-01T20:51:05.448493+00:00
- actor: claude-code
  id: 01m8sp0esdptz61v45x9bdarbr
  text: |-
    ### implement — changed
    - evidence: 3 files — Libraries/MLXLLM/Models/Qwen4Exp.swift, Tests/MLXLMTests/Qwen4ExpSparseMoeBlockTests.swift (shared with ^edct3zj: Libraries/MLXLLM/Models/Qwen3Next.swift). Not built; RED/GREEN pending "build go".
    - next: on go, RED on the tests-only state, then GREEN, all five bundles, shard-check --tiny qwen4_exp, decode profile.
  timestamp: 2026-12-01T20:51:14.349196+00:00
- actor: claude-code
  id: 01m8sw57xahjfnm708qpanhvs4
  text: |-
    ### test — green
    - evidence: RED seen with the old descending router in route(): "the decode row's fused router equals the chain router bitwise" failed for 10-of-512 and 2-of-4. GREEN: new suites 4/4. All five bundles pass: MLXLMTests 3094 Swift Testing tests + 1308 XCTest tests, 0 failures (3 existing withKnownIssue in AttentionKernelToleranceTests/ToolTests); MLXGuidedGenerationTests 96; MLXFoundationModelsTests 779; CXGrammarTests 7; MLXHuggingFaceMacrosTests 11 XCTest. "a prefill equals the reference formula" (atol 0) and the Qwen4Exp goldens/MTP reference values pass at their existing tolerances. `MLX_METAL_FAST_SYNCH=1 scripts/shard-check.sh --tiny qwen4_exp`: PASS teacher-forced, announce, eval-order. Commit 059d28b0 (local, not pushed).
    - next: timing A/B (decode profile) once the coordinator sends TIMING GO.
  timestamp: 2026-12-01T22:38:42.602896+00:00
- actor: claude-code
  id: 01m8t483cpv2gse280r4qwqh60
  text: |-
    ### Timing — random-weight profile (Release, M5, the only agent on the GPU)
    One process with A and B interleaved over 8 rounds (order alternates each round), on the Qwen4ExpDecodeProfileTests model (4 layers at real widths, 512 experts top-10, 4-bit). A = ec0ab75a behavior (descending argPartition router, separate shared-expert gate/up), B = 059d28b0 (fused router on the decode row + fused shared-expert gate/up). I flipped A/B with a temporary router switch plus `fusedProjectionEnabled`, invalidating the compiled traces at each switch. That instrumentation was reverted and never committed. Times are medians of 8.
    | shape | A | B | delta |
    |---|---|---|---|
    | decode ms/token | 1.928 | 1.922 | -0.33% |
    | verify T=2 ms | 2.408 | 2.381 | -1.15% |
    | verify T=4 ms | 2.839 | 2.820 | -0.68% |
    | verify T=6 ms | 3.139 | 3.108 | -0.99% |
    | prefill T=20 ms | 5.568 | 5.529 | -0.70% |
    This is the combined effect of both cards, so it applies to ^edct3zj too. Decode ms/token did not rise (acceptance criterion met). The real-model tok/s A/B is for the Cluster session (cluster3f).
  timestamp: 2026-12-02T01:00:04.886236+00:00
position_column: done
position_ordinal: ffffffb180
title: 'qwen4_exp: fused router top-k on the decode row (one kernel instead of argPartition + takeAlong)'
---
## What
`Qwen4ExpSparseMoeBlock.callAsFunction` (Libraries/MLXLLM/Models/Qwen4Exp.swift) routes with `argPartition(-logits, kth: topK - 1)[..<topK]`, `takeAlong`, then a softmax of the 10 picked float32 logits. That runs in all 48 layers per decode token. Qwen3.5 and the other MoE models replace the selection on a single decode row with `fusedRouterTopK` (Libraries/MLXLMCommon/MoERouterTopK.swift, one dispatch, 512 experts <= `maxFusedRouterExperts`).

Bit-exactness: the expert ORDER sets the summation order of the softmax and of `SwitchGLU.callAndWeightedReduce`.
- The kernel's `.ascending` order is bit-identical to `chainRouterTopK`'s `argPartition(gates, kth: E - k)[(E - k)...]` (pinned by `Qwen35RouterTopKBitwiseTests`).
- Neither order equals the current `argPartition(-logits, kth: k - 1)` order.

So, for one consistent order on every path:
1. Select with `chainRouterTopK(logits, k: topK, normalize: false)` on prefill and verify rows, and with `fusedRouterTopK(selection: logits, values: logits, k: topK, normalize: false, order: .ascending)` when `supportsFusedRouterTopK(logits, k: topK)` (one decode row). Then apply `softmax(selected, precise: true)` as today.
2. Decode and prefill then share expert order and bits. That is what a warm-continuation-vs-cold-prefill prompt-cache test needs.

The order change moves the bits against the stored mlx-lm reference values (`Tests/MLXLMTests/Qwen4ExpMTPReferenceValues.swift`, `scripts/qwen4exp_model_goldens.py`). Those tests must still pass at their EXISTING tolerances. If one does not, stop and report rather than loosen it.

## Acceptance Criteria
- [ ] A one-row decode through the MoE block, fused path vs chain path: indices and output bit-identical (bfloat16, float32 router logits, 512 experts top-10 and the tiny fixture's 4 experts top-2).
- [ ] A 19-token prefill row equals the same token decoded alone through the block, bit for bit (decode/prefill order consistency).
- [ ] `Qwen4ExpSparseMoeBlockTests` ("a prefill equals the reference formula") and the reference-value tests pass at unchanged tolerances. `Qwen4ExpCompiledDecodeTests`, `Qwen4ExpMTPGenerationTests` and `Qwen4ExpPromptCacheTests` (multi-turn prompt caching) pass.
- [ ] `QWEN4EXP DECODE PROFILE` ms/token does not rise. Record the change on the card.

## Tests
- [ ] Add to `Tests/MLXLMTests/Qwen4ExpSparseMoeBlockTests.swift`, written first: "the decode row's fused router equals the chain router bitwise" and "a prefill row and a lone decode of it route and reduce alike".
- [ ] `swift build --build-tests && xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest`, then the other four bundles. `scripts/shard-check.sh --tiny qwen4_exp` stays green: the router is replicated across ranks, so both ranks must pick the same experts.

## Timing
- Random weights: `greedyDecodeStep` of `IntegrationTesting/IntegrationTestingTests/Qwen4ExpDecodeProfileTests.swift`, Release, only when no other session is timing on this Mac.
- Real model: the Cluster session runs cluster3f plain decode tok/s, A/B.

## Workflow
- Use `/tdd`: write failing tests first, then implement to make them pass.
#qwen4-exp-perf #qwen4-exp #perf