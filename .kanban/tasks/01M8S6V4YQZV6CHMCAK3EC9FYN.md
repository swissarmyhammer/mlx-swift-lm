---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8sp1bfbe1j004djkgd51zvf
  text: |-
    Picked up on branch qwen4-exp-rope-trace (from qwen4-exp-perf-integration ec0ab75a). Written, NOT yet built or run (bench on this Mac; waiting for "build go").

    Design:
    - Qwen4ExpAttention: `attend(_:)` = `rotated(_:offset:)` + new `attend(rotated:mask:cache:leftPadding:)`; general path unchanged in behavior.
    - `Qwen4ExpDecoderLayer.attentionHead(_:ropeOffset:)` rotates inside the trace with `.batch(offset)`.
    - Schedule: a segment that closes with a head takes its `[B]` int32 offsets LAST, after its slots (`Qwen4ExpDecodeSchedule.ropeOffsets(of:rows:)`), so slot indices are unchanged and the last segment gets no unused input. Compiled decode and compiled verify (`CompiledVerifyShape`) both use it.
    - Note: `compiledDecodeSegmentCount` counts compiled traces (≤ segment count), so it cannot observe an MLX retrace; the 32-step bit-for-bit tests are what catch a baked-in offset.

    Tests (Qwen4ExpCompiledDecodeTests): rope array-vs-scalar bit check (o ∈ {0,1,2047,70000} × bf16/f32 × 1 and mostTokens tokens, 64 of 256, theta 1e7); attend(rotated:) at array offset == attend bit-exact; 32 steps streams bit-exact; 32 steps caches bit-exact; trace count unchanged after 32 steps.
  timestamp: 2026-12-01T20:51:43.723344+00:00
- actor: claude-code
  id: 01m8sw0bdfvfr0xfhkjs5tbm0y
  text: |-
    ### implement — changed
    - evidence: commit 4e994549 on qwen4-exp-rope-trace. RED: the test build failed with "value of type 'Qwen4ExpAttention' has no member 'rotated'" and "extraneous argument label 'rotated:'". GREEN: RoPE array vs scalar offset bit-identical (16 cases); attend(rotated:) bit-equal to attend; 32 compiled steps bit for bit for streams and for caches; trace count unchanged. All five bundles green (MLXLMTests 3094 + 1308 XCTest, FoundationModels 779, GuidedGeneration 96, CXGrammar 7, HFMacros 11); shard-check --tiny qwen4_exp PASS.
    - next: QWEN4EXP DECODE PROFILE ms/token A/B after TIMING GO; cluster3f plain decode A/B by the Cluster session.
  timestamp: 2026-12-01T22:36:02.351557+00:00
- actor: claude-code
  id: 01m8szsrz1t3r9fphh625nfbz0
  text: |-
    ### timing — QWEN4EXP DECODE PROFILE A/B (Release, random weights, 4-layer real-width profile, GPU quiet)
    Method: an uncommitted per-model switch restored RoPE outside the trace (A, the ec0ab75a behavior) beside the new in-trace RoPE (B). Two models in one xcodebuild Release process, 9 interleaved rounds of greedyDecodeStep's 128 timed steps. The switch and the test were reverted afterwards; the tree is clean at 25521313.
    - A outside: median 1.933, min 1.928 ms/token (runs 1.942 1.933 1.939 1.937 1.929 1.930 1.935 1.929 1.928)
    - B inside: median 1.932, min 1.923 ms/token (runs 1.938 1.932 1.940 1.932 1.923 1.928 1.933 1.930 1.934)
    - Change: median -0.001 ms/token (-0.05%), min -0.005 ms/token (-0.26%), within noise. ms/token does not rise, which meets the acceptance criterion. The profile has 1 attention layer, so this measures 2 removed dispatches per token; the real 48-layer model has 12 attention layers, so it removes 24 dispatches per token.
    - next: cluster3f plain decode tok/s A/B, run by the Cluster session.
  timestamp: 2026-12-01T23:42:21.153263+00:00
position_column: done
position_ordinal: ffffffad80
title: 'qwen4_exp: move the q/k RoPE of a decode step into the compiled head trace (array offset)'
---
## What
Qwen3.5's fused decode q/k norm + M-RoPE + head-layout kernel (`Qwen35DecodeHeadsKernel`, Libraries/MLXVLM/Models/Qwen35DecodeHeadsKernel.swift, ^6jf4g0c) replaced a long op chain: the VLM's M-RoPE runs as slices, products, a negation and concatenations. qwen4_exp has most of that already:
- the q/k RMSNorms and the head transposes run inside the compiled head trace (`Qwen4ExpAttention.project(_:)`, via `Qwen4ExpDecoderLayer.attentionHead(_:)`);
- RoPE is `MLXFast.rope` (one dispatch each for q and k; text-only positions make M-RoPE plain RoPE).

What is left is 2 RoPE dispatches per attention layer, 24 per token, encoded outside the trace in `Qwen4ExpAttention.attend(_:mask:cache:leftPadding:)` because the offset moves each token. Porting the VLM kernel would not pay.

Change: pass the RoPE offset into the compiled segment as an `MLXArray` argument (`RoPEOffset.batch`, which `applyRotaryPosition(_:to:offset:)` supports), and apply RoPE to the queries and keys inside the head trace.
- `Libraries/MLXLLM/Models/Qwen4ExpCompiledDecode.swift`: add an `Argument` slot for the offsets; `Qwen4ExpDecodeSchedule.run` builds `[B]` int32 offsets from each closing attention cache's `offset`; `decodeSegmentBody` rotates before returning `HeadOutput.queries/keys`.
- `Libraries/MLXLLM/Models/Qwen4ExpAttention.swift`: split `attend` so the compiled path skips its RoPE (for example `attend(rotated:...)`); the general path is unchanged.

The trace must not retrace per step: the offset is an input, not a constant. Assert it with `compiledDecodeSegmentCount` after several steps.

## Acceptance Criteria
- [ ] `MLXFast.rope` with an array offset `[o]` is bit-identical to the scalar offset `o`, for o in {0, 1, 2047, 70000}, bfloat16 and float32, at qwen4_exp's rotary width (64 of 256). If not bit-identical, stop: the card does not pay.
- [ ] 32 compiled decode steps give the streams and caches of the general path bit for bit (`Qwen4ExpCompiledDecodeTests`), and `compiledDecodeSegmentCount` does not grow after the first step.
- [ ] `Qwen4ExpMTPGenerationTests` and `Qwen4ExpPromptCacheTests` (multi-turn prompt caching) pass. `scripts/shard-check.sh --tiny qwen4_exp` stays green.
- [ ] `QWEN4EXP DECODE PROFILE` ms/token does not rise. Record the change.

## Tests
- [ ] Add to `Tests/MLXLMTests/Qwen4ExpCompiledDecodeTests.swift`, written first: the array-vs-scalar RoPE bit check, and "the compiled head trace does not retrace as the offset moves".
- [ ] `swift build --build-tests && xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest`, then the other four bundles.

## Timing
- Random weights: `greedyDecodeStep` of `IntegrationTesting/IntegrationTestingTests/Qwen4ExpDecodeProfileTests.swift`, Release, only when no other session is timing on this Mac. The expected gain is small and CPU-side; a 4-layer profile has only 1 attention layer, so also count the 24-dispatch saving.
- Real model: the Cluster session runs cluster3f plain decode tok/s, A/B.

## Workflow
- Use `/tdd`: write failing tests first, then implement to make them pass.
#qwen4-exp-perf #qwen4-exp #perf