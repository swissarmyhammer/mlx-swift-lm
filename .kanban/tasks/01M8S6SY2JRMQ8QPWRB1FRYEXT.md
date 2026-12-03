---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8s6went2vaba9rvybhyg0eb
  text: 'Overlap: ^z604a0f (filed by the KV8 cluster-test agent under the same tag) changes `QuantizedKVAttentionKernel`. That kernel reuses `DecodeAttentionKernel.headShapeFits` and `blockSetupSource`. Land the two cards one after the other, not in parallel, and rerun both cards'' kernel tests after the second one lands.'
  timestamp: 2026-12-01T16:26:54.522067+00:00
- actor: claude-code
  id: 01m8snzk8nqbna15qr3j1j9t82
  text: 'Picked up with ^ec8j9ht (route analysis is on that card). Design: headGroups becomes a per-call count, the fewest of [2, 4] with group % count == 0 and (group/count)*(headDim/32) <= 24, passed to the block pass as template argument HEAD_GROUPS (was a header constexpr). 24/4/256 -> 2 (unchanged), 24/2/256 and 12/1/256 -> 4 (one key stream per threadgroup, 3 heads of 8 numbers per lane). QuantizedKVAttentionKernel keeps its decode block pass on 2 head groups explicitly: its 12:1 decode keeps the verify block pass that ^z604a0f chose (a 4-group decode pass would dequantize each packed row in 4 SIMD groups). Bit identity of 24/4/256 is pinned by a SHA-256 digest of the kernel output, recorded on the base kernel at the GPU go (the pattern of PromptCacheSaveInputTests).'
  timestamp: 2026-12-01T20:50:46.165097+00:00
- actor: claude-code
  id: 01m8spgtc0cc7yjg96f5n1c06e
  text: |-
    Implementation landed (uncommitted, local branch qwen4-exp-bf16-attention), NOT built or run: the main session holds builds and the GPU for a bench.
    - DecodeAttentionKernel: headGroups(queryHeads:kvHeads:headDim:) -> Int? picks the fewest of [fewestHeadGroups=2, mostHeadGroups=blockSimdGroups=4]; headShapeFits = headGroups != nil; HEAD_GROUPS is a template argument of the block pass (header constexpr removed), with a static_assert in blockSetupSource. The 2-group kernel text is unchanged apart from that, so 24/4/256 should stay bit-identical.
    - QuantizedKVAttentionKernel.decodeLanesFit == fewestHeadGroups (kept on 2 groups explicitly).
    Tests written first (RED is a compile failure until the build go):
    - DecodeAttentionKernelTests: theHeadGroupCountFollowsTheHeadShape (24/4->2, 24/2->4, 12/1->4, 4/2/128->2, 12/4->nil); theQwen4ExpShapesStayInsideTheToleranceOfTheSDPA (24/2 and 12/1 x keys 1024/2048/2051/8192 x f32/f16/bf16, no mask and mask array).
    - DecodeAttentionKernelOutputPinTests: SHA-256 of the 24/4/256 output at 3001 keys in each dtype. The three digests are placeholders: record them on the BASE kernel (ec0ab75a library + this one test file) before the first green run.
    - Qwen35DecodeAttentionTests: traced decode step at head width 256 (Qwen3.8 6:1 ratio).
    - IntegrationTesting Qwen4ExpDecodeProfileTests.greedyDecodeStepBelowTheBudget prints `QWEN4EXP DECODE PROFILE: 1500 keys: ...` (Release, only when nobody else is timing).
    Left for the GPU run: record pin digests, build, all five bundles, Qwen4ExpCompiledDecode/MTPGeneration/PromptCache suites, the 1500-key profile A/B.
  timestamp: 2026-12-01T21:00:10.496743+00:00
- actor: claude-code
  id: 01m8sw5943m0b373jk8aexk730
  text: |-
    ### implement — changed
    - evidence: commit fab1c111 on local branch qwen4-exp-bf16-attention (not pushed). Pin digests recorded on the base kernel (ec0ab75a library + pin test): f32 16e1eb43…, f16 11831d10…, bf16 4bdc9e9f…; the new kernel matches all three (24/4/256 bit-identical). RED was a compile failure on the missing APIs. Green: MLXLMTests 1308 XCTest + 3100 Swift Testing, 0 failures (3 known issues are existing withKnownIssue tests); MLXFoundationModelsTests 779; MLXGuidedGenerationTests 96; CXGrammarTests 7; MLXHuggingFaceMacrosTests 11.
    - next: QWEN4EXP DECODE PROFILE at 1500 keys (Release, IntegrationTesting) after TIMING GO; cluster3f A/B at 1.4k.
  timestamp: 2026-12-01T22:38:43.843435+00:00
- actor: claude-code
  id: 01m8sw5vnmq4yved5d29jdw7zm
  text: 'Pushed qwen4-exp-bf16-attention (fab1c111) to origin. Queued for TIMING GO: (1) 1500-key decode profile A/B vs ec0ab75a; (2) KV8 12:1 decode with 4 head groups vs the current 2-group route (verify block pass) — keep the faster only if the change is small and the output is bit-exact.'
  timestamp: 2026-12-01T22:39:02.836584+00:00
- actor: claude-code
  id: 01m8sw689ve3z7gcd4ksepzd1d
  text: 'Coordinator decision on the KV8 4-vs-2 head-group switch for 12:1 (queued for TIMING GO): the bar is the existing dequantized-SDPA tolerances, never loosened, plus route tests that give the new kernel output bit for bit. Keep the switch only on a clear timing win. If kept, flag it in the report: KV8 output bits change, so cluster-a7 must recheck the real model.'
  timestamp: 2026-12-01T22:39:15.771874+00:00
- actor: claude-code
  id: 01m8t3zg6caeh3cg10jrpmv0e4
  text: |-
    ### implement — changed
    - evidence: 2734406c pushed (origin/qwen4-exp-bf16-attention). Interleaved Release A/B (Qwen4ExpAttentionRouteProfileTests): the unmasked 4-head-group decode kernel is NOT faster than MLX SDPA at the unmasked qwen4_exp key counts (12/1: 0.94/0.91, 0.91/0.88, 1.04/0.67 at 1500/2051 keys over 3 runs; 24/2: 1.14/1.01, 0.89/0.91, 1.04/0.98). Route now keeps MLX SDPA for unmasked decode in >2 head groups (bit-identical to ec0ab75a); masked calls keep the kernels. KV8 4-vs-2 head groups for 12:1: mixed (unmasked 1.07-1.10x, 8k masked 1.30x, gathered verify rows 0.89x/0.95x, 32k/64k 0.96-1.03x) -> not kept, KV8 unchanged. RED/GREEN on the new route tests; five bundles green again (MLXLMTests 1308+3102, FM 779, Guided 96, CXGrammar 7, Macros 11).
    - AC gap: "QWEN4EXP DECODE PROFILE at 1500 keys shows lower ms/token" is NOT met — the kernel lost, so the route keeps SDPA and the 1500-key path equals ec0ab75a (1.947 ms/token). headShapeFits/parity ACs are met. A follow-up to make the 4-group pass fill the GPU at low KV-head counts (more blocks for 1-2 KV heads) would be new work.
    - next: decide whether to close with this gap or file the occupancy follow-up.
  timestamp: 2026-12-02T00:55:23.084847+00:00
- actor: claude-code
  id: 01m8t40cc04z858qad02tdn34v
  text: 'Decision (orchestrator): close this card. The 4-group layout is in, correct and tested. In Release timing, unmasked decode at 12/1 and 24/2 showed no consistent win over MLX SDPA (0.67x–1.14x), so the route keeps SDPA for unmasked decode that would need more than 2 head groups. That path is bit-identical to ec0ab75a. The masked and past-budget calls use the kernel and are faster: up to 4x for verify at 64k (see ^ec8j9ht). The unmet speed criterion moves to follow-up ^kzjzz19 (split-K / more threadgroups). Branch head: 2734406c.'
  timestamp: 2026-12-02T00:55:51.936156+00:00
position_column: done
position_ordinal: ffffffaa80
title: 'DecodeAttentionKernel: take 12 query heads per KV head so qwen4_exp''s decode attention uses it'
---
## What
qwen4_exp already routes decode attention through `PrefillAttentionKernel.attentionWithCacheUpdate` → `scaledDotProductAttention` → `VerifyAttentionKernel` → `DecodeAttentionKernel`. But `DecodeAttentionKernel.headShapeFits(queryHeads:kvHeads:headDim:)` (Libraries/MLXLMCommon/DecodeAttentionKernel.swift) refuses its shape:
- 24 query heads, 2 KV heads, head dim 256: 12 query heads per KV head;
- with `headGroups = 2`, one lane holds (12 / 2) x (256 / 32) = 48 numbers, more than `mostQueryNumbersPerLane = 24`;
- a 2-Mac tensor-parallel rank (12 / 1) has the same ratio.

So every qwen4_exp decode step with 1024 or more keys falls back to MLX's SDPA. That SDPA reads each K/V row once per query head: 12 times. This covers below the indexer budget (1024-2048 keys) now, and the gathered no-mask attention that ^2a14y8e will feed past the budget (about 2048 keys).

Change: let the kernel pick the head-group count per call instead of the fixed `headGroups = 2`. Take the smallest count in {2, 4} for which `(group / headGroups) * (headDim / metalSimdWidth) <= mostQueryNumbersPerLane`: 4 groups of 3 heads for qwen4_exp, the same 24 numbers per lane as the Qwen3.8 shape. Keep `blockSimdGroups` (4) a multiple of the head groups. Then:
- the threadgroup layout of the block pass gives each SIMD group one head group;
- the combine pass is unchanged;
- `QuantizedKVAttentionKernel` reuses `DecodeAttentionKernel.headShapeFits` / `blockSetupSource`: keep its 8-bit path correct for the new count, or keep it on 2 groups explicitly.

Qwen3.8's 24/4/256 shape must keep its current layout, and with it its numbers.

## Acceptance Criteria
- [ ] `headShapeFits(queryHeads: 24, kvHeads: 2, headDim: 256)` and `(12, 1, 256)` are true; `(24, 4, 256)` still picks 2 head groups.
- [ ] For 24/2/256 and 12/1/256, keys 1024, 2048, 2051 and 8192, bfloat16 and float16, the kernel output matches MLX SDPA within `AttentionKernelTolerance` (the tolerance `DecodeAttentionKernelTests` uses; never loosened).
- [ ] The 24/4/256 output is bit-identical before and after the change (pin it with a stored-output comparison in the test).
- [ ] `Qwen4ExpCompiledDecodeTests`, `Qwen4ExpMTPGenerationTests` and `Qwen4ExpPromptCacheTests` (multi-turn prompt caching) pass.
- [ ] `QWEN4EXP DECODE PROFILE` at a 1500-key cache shows lower ms/token. Add a `promptTokens` variant to the profile if needed.

## Tests
- [ ] Extend `Tests/MLXLMTests/DecodeAttentionKernelTests.swift` with the shape cases above, written first (they fail on `headShapeFits` today). Extend `Tests/MLXLMTests/Qwen35DecodeAttentionTests.swift` for the unchanged Qwen3.8 shape.
- [ ] `swift build --build-tests && xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest`, then the other four bundles.

## Timing
- Random weights: `IntegrationTesting/IntegrationTestingTests/Qwen4ExpDecodeProfileTests.swift`, with a longer prompt (1500 tokens, under the budget), Release, only when no other session is timing on this Mac.
- Real model: the Cluster session runs cluster3f decode tok/s at 1.4k context and, once ^2a14y8e lands, at 16k and 64k, A/B.

## Workflow
- Use `/tdd`: write failing tests first, then implement to make them pass.
#qwen4-exp-perf #qwen4-exp #perf #metal