---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8s7pyseqrbjrv516qd2scna
  text: |-
    Implementation notes (branch qwen4-exp-hyper-kernel off qwen4-exp-next):
    - New `HyperConnectionInjectNormKernel` (MLXLMCommon): threadgroup y norms stream y%STREAMS of row y/STREAMS (also the index of its scale). `T scaled = block*scale; T injected = hyper + scaled` (two roundings in T, as Multiply then Add), then the MLX rms_single_row reduction, `T(x*inverse) * weight` (unit weight makes the fast-math reorder moot).
    - Shared the MLX RMS-norm thread layout and reduction with ResidualRMSNormKernel through a new `RMSNormRowKernel` enum (threads(width:), header, name, inverseSource, runs(dtype)); the Qwen3.5 kernel's Metal text is unchanged in effect and its tests stay green.
    - `Qwen4ExpHyperStreams` (Qwen4ExpHyperConnection.swift) mirrors `ResidualStream`: streams plus a pending (block, scales) inject that the next `hc_norm` runs via `Qwen4ExpGroupedRMSNorm.normalizingInject`. Layers carry it across: `forward(_:...)`, `feedForward`, `linearDecodeBody`, `attentionHead` (now also returns the materialized streams), `attentionTail`, `generalStreams`, and the compiled segment body including the final mixer. A layer with a PLE materializes the streams first (unfused, as the card says).
    - Keep the snapshot test on the stream token count, not `ids.dim(1)`: the MTP head passes ids of shape [1, 0].
    - Parity: a temporary digest test (not committed) of the tiny model's general and compiled decode streams, merged mixes, logits and every cache state gave identical FNV digests before and after, in float32 and bf16.
  timestamp: 2026-12-01T16:41:22.990359+00:00
- actor: claude-code
  id: 01m8sbfb0t0h4sm8997ycepee1
  text: |-
    ### implement — changed
    - evidence: commit 8ccf2796 on qwen4-exp-hyper-kernel (not pushed). Files: Libraries/MLXLMCommon/HyperConnectionInjectNormKernel.swift (new), Libraries/MLXLMCommon/ResidualRMSNormKernel.swift (shared RMSNormRowKernel), Libraries/MLXLLM/Models/Qwen4ExpHyperConnection.swift, Qwen4Exp.swift, Qwen4ExpCompiledDecode.swift, Tests/MLXLMTests/HyperConnectionInjectNormKernelTests.swift (new), Tests/MLXLMTests/Qwen4ExpHyperConnectionTests.swift.
    - Tests: kernel bit-identical for bf16/f16/f32, rows 1...6, widths 64 and 2560, 4 streams. Decoder layer and general path bit-identical to the op path, and the RMSNorm node count drops by the fused boundaries. A temporary digest of the tiny model's decode (general and compiled streams, mixes, logits, every cache state; f32 and bf16) was identical before and after. Five bundles: the only failures are the known MLX-rebase baseline (^nn1zfh2: LFM3 conv state, Qwen35FusedProjection 8-bit VLM, VerifyAttentionAccuracy rows 6-8, safetensors save error text). Qwen4Exp* suites all pass, including the compiled decode, MTP generation, prompt cache and verify rewind suites. shard-check --tiny qwen4_exp: PASS for all three checks.
    - Timing (CONTENDED GPU, same-process A/B interleaved, 14 reps each, Release, Qwen4ExpDecodeProfileTests random weights, op path through a temporary uncommitted toggle): unfused median 3.701 ms/token, fused 3.654 ms/token, median paired ratio fused/unfused 0.975. A clean rerun in a quiet window is still due.
    - next: /review
  timestamp: 2026-12-01T17:47:07.674050+00:00
position_column: done
position_ordinal: ffffff9d80
title: 'qwen4_exp: one Metal kernel for the hyper-connection inject and the next grouped hc_norm'
---
## What
Qwen3.5's `ResidualRMSNormKernel` (Libraries/MLXLMCommon/ResidualRMSNormKernel.swift, wired through `HybridDecodeLayer`) writes `residual + addend` and its RMSNorm in one dispatch. It does not apply to qwen4_exp as is. qwen4_exp has no residual add plus RMSNorm: it has hyper connections. Each block output is injected into 4 streams with a per-stream scale (`Qwen4ExpGatedResidual.inject(_:into:scales:)`, Libraries/MLXLLM/Models/Qwen4ExpHyperConnection.swift). The next hyper connection's `hc_norm` (`Qwen4ExpGroupedRMSNorm`, Libraries/MLXLLM/Models/Qwen4ExpPLE.swift) then normalizes each 2560-wide stream with a unit weight and multiplies by the full-width weight.

Inside the compiled decode trace, the inject compiles to one elementwise kernel. The `MLXFast.rmsNorm` is its own primitive, and `* weight` is another elementwise kernel. That is 3 dispatches where one would do, at every hyper-connection boundary: 2 per layer x 48 layers, plus the final `hyperConnectionMixer`.

Add `package struct HyperConnectionInjectNormKernel` in `Libraries/MLXLMCommon/HyperConnectionInjectNormKernel.swift`. For each row it writes:
- `streams = hyper + broadcast(block) * scales`, rounded in `T` as the MLX ops round;
- `normed = T(rmsNorm(stream_g, unit)) * weight`, for each stream group `g`, with the bits of `MLXFast.rmsNorm` (follow the `fma` and `precise::rsqrt(sum * (1 / width) + eps)` notes of `ResidualRMSNormKernel`).

Use it in `Qwen4ExpDecoderLayer` (Libraries/MLXLLM/Models/Qwen4Exp.swift) where an inject is followed by a `mixedWithInject` / `mixed`:
- `callAsFunction` (attention inject → `feedForward`'s `hc_norm`);
- `linearDecodeBody`;
- `attentionTail`;
- the hand-off from one layer's MLP inject to the next layer's `attnHyperConnection`. The next layer may open with a PLE (`h + ple(...)`): leave that boundary unfused.

Add `Qwen4ExpGatedResidual.mixedWithInject(normed:)` / `mixed(normed:)` entry points that take the pre-normed streams. Fall back to the op path when the kernel does not fit (dtype, width).

## Acceptance Criteria
- [ ] The kernel output (`streams`, `normed`) is bit-identical to `Qwen4ExpGatedResidual.inject` followed by `Qwen4ExpGroupedRMSNorm` for bfloat16, float16 and float32, rows 1...6, hidden 64 and 2560, 4 streams.
- [ ] Compiled decode streams and caches are unchanged bit for bit (`Qwen4ExpCompiledDecodeTests`). Greedy MTP equals plain greedy (`Qwen4ExpMTPGenerationTests`). `Qwen4ExpHyperConnectionTests` passes.
- [ ] Multi-turn prompt caching: `Qwen4ExpPromptCacheTests` passes.
- [ ] `QWEN4EXP DECODE PROFILE` median ms/token drops.

## Tests
- [ ] New `Tests/MLXLMTests/HyperConnectionInjectNormKernelTests.swift` (bitwise vs the op path, the shapes and dtypes above), written first.
- [ ] A test in `Tests/MLXLMTests/Qwen4ExpHyperConnectionTests.swift` that a decoder layer's output with the kernel equals the op path bitwise.
- [ ] `swift build --build-tests && xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest`, then the other four bundles. `scripts/shard-check.sh --tiny qwen4_exp` stays green.

## Timing
- Random weights: `greedyDecodeStep` of `IntegrationTesting/IntegrationTestingTests/Qwen4ExpDecodeProfileTests.swift` (Release command in its header), before and after, only when no other session is timing on this Mac.
- Real model: the Cluster session runs cluster3f plain greedy and MTP decode tok/s, A/B.

## Workflow
- Use `/tdd`: write failing tests first, then implement to make them pass.
#qwen4-exp-perf #qwen4-exp #perf #metal