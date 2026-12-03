---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8wd4qhrh0xhvm8511skq5yy
  text: |-
    ### Measurement and decision: KEEP the MLX default (int8 QMM on); no library change
    Setup: branch qmm-measurements, commit f6bfb2b6 (efdeb61c..f6bfb2b6), adds `IntegrationTesting/IntegrationTestingTests/Int8QuantizedMatmulProfileTests.swift`. M5 Ultra (`applegpu_g17d`, 64 GPU cores), Release build, each run under the shared GPU lock. Random weights, per-rank widths of 2-way tensor parallelism, no checkpoint downloads.

    **How the path is switched (harness pitfall).** MLX reads `MLX_ENABLE_INT8_QMM` through `config::get`, which caches the environment value at the first read for the rest of the process. A `setenv` after that changes nothing; my first run measured int8 on for both settings because of it. The harness instead calls the exported `mlx::core::config::update` (found with `dlsym`). A test of int8 vs off therefore needs either that call or a separate process for each setting.

    **When the path engages** (`use_qmm_int_nax`): 4/6/8-bit, group size ≥ 64, bf16/fp16 input, K and N multiples of 64, at least 32 rows, and at least 96 output tiles on 64 cores. This was confirmed per projection by output != off.
    - Qwen3.8-27B (gs64), rank shapes: q_proj (N 6144) and gate/up (N 8704) from 32 rows; in_proj_qkv (5120), in_proj_z (3072), out_proj, o_proj and down from 128 rows (idle at 64); k_proj/v_proj (N 512) only from 1024 rows (idle at 512).
    - **Qwen3.8-Flash-Next (qwen4_exp): never.** Every projection is 4-bit gs32, and the 8-bit gs64 router is called with float32 input (`gate(x.asType(.float32))`, Qwen4Exp.swift:418). The model-level prefill and reuse runs are bit-identical on and off (max |diff| 0). qwen4_exp has nothing to decide.

    **Projection speed, off/on** (ms per call, 4-bit Qwen3.8 rank):
    | proj | 512 rows | 2048 rows |
    |---|---|---|
    | in_proj_qkv | 0.496/0.429 = 1.16x | 1.270/1.068 = 1.19x |
    | q_proj | 1.11x | 1.20x |
    | gate/up | 1.20x | 1.23x |
    | down | 1.15x | 1.19x |
    | o_proj | 1.04x | 1.15x |
    | k/v (N 512) | idle | 0.293/0.325 = 0.90x (int8 slower) |

    8-bit is similar (1.08–1.18x at 2048), and k/v at 2048 rows is 0.87x.

    **Projection error vs float32** (dequantized weights × the same bf16 rows), relative RMS: int8 6.3e-3 against bf16 path 1.66e-3. The int8 activation rounding is about 3.8x the bf16 output rounding, at 4-bit and at 8-bit alike.

    **Prefill, Qwen3.8-27B-4bit rank, 64 layers, step 2048:**
    - 1536 tokens: on 418.7 ms (3668 tok/s), off 481.4 ms (3191 tok/s). **+15.0%**.
    - 8192 tokens: on 2462 ms (3327 tok/s), off 2764 ms (2964 tok/s). **+12.3%**.
    - Last logits on vs off: 1536 tokens max |diff| 0.41, KL 3.5e-3 nats, argmax agrees. 8192 tokens max |diff| 0.32, KL 2.9e-3, argmax differs.

    **Prompt-cache reuse** (1536-token prefix, then a warm continuation of C tokens, against a cold prefill of 1536+C):
    | C | warm vs cold, int8 off: max diff / KL | warm vs cold, int8 on: max diff / KL | argmax |
    |---|---|---|---|
    | 24 | 0.133 / 3.9e-4 | 0.353 / 2.9e-3 | agrees (on and off) |
    | 48 | 0.131 / 4.1e-4 | 0.406 / 3.6e-3 | agrees |
    | 200 | 0.104 / 2.5e-4 | 0.234 / 1.1e-3 | agrees |
    | 1000 | 0.102 / 2.5e-4 | 0.217 / 1.05e-3 | agrees |
    - With int8 on, the warm/cold divergence is 4–9x the KL of the bf16 chunk-boundary noise floor (2.5–4e-4).
    - The largest gap is at 24–48 tokens: the continuation runs few or no int8 projections, while the cold 2048-row step runs all of them.
    - **The existing test tolerances do not apply to these runs.** `Qwen4ExpPromptCacheTests` (1e-4) and `MatmulPrecision.splitTolerance` (1e-3, or 2e-2 reduced) are for tiny float32 models. Those models cannot take the int8 path (float32 input, and MLXTestPrecision sets it to 0). At real widths in bf16, even the int8-off warm/cold gap (0.10–0.13) is far above them.
    - Prompt-cache reuse itself is decided by token ledgers and cache offsets, not by values, so it keeps working with int8 on. Only the numeric equality of warm and cold changes, as measured above. All five bundles pass unchanged.

    **Decision: keep it on in production. Do not disable it, and do not route it per projection.**
    - Evidence for keeping it: +12–15% prefill per Qwen3.8 rank. Output change KL ≈ 3e-3 nats per token on random weights.
    - Disabling it per projection would only help k/v (N 512), which is 10% slower at ≥1024 rows. That is about 0.03 ms × 16 layers per 2048-row step, under 0.1% of the step.
    - A per-projection or per-call switch would need `config::scoped_update`, which the C API of mlx-swift does not expose. A process-wide toggle would also change other models.
    - qwen4_exp is unaffected either way.
    - No library code changed.

    Open item (not covered here; the card asked for it under real-model conditions): a real-checkpoint comparison of logits/KL and a short eval on Qwen3.8-27B-4bit with the path on and off, when the Macs are free. Random weights give flatter logits than a real model, so the KL figures above only bound the order of magnitude.

    Tests before the commit (Debug, `xcrun xctest`, under the lock):
    - MLXLMTests: 1308 XCTest + 3198 Swift Testing, passed (3 known issues).
    - MLXGuidedGenerationTests: 96, passed.
    - MLXFoundationModelsTests: 779, passed.
    - CXGrammarTests: 7, passed.
    - MLXHuggingFaceMacrosTests: 11, passed.
    Review: not yet run. The coordinator runs it from the main checkout on efdeb61c..f6bfb2b6.
  timestamp: 2026-12-02T22:14:00.504515+00:00
- actor: claude-code
  id: 01m8wdbxfmazd3px76s91vzct6
  text: |-
    ### review — findings
    - evidence: review sha efdeb61c..f6bfb2b6 — 3 findings (3 confirmed, 4 refuted): IntegrationTesting/IntegrationTestingTests/Int8QuantizedMatmulProfileTests.swift:126, :150, :500
    - next: resolve the 3 unchecked items in the Review Findings (2026-12-02 16:14) section, then re-review
  timestamp: 2026-12-02T22:17:55.956266+00:00
- actor: claude-code
  id: 01m8wvqgwm76z5t04553d75myc
  text: |-
    ### implement — changed (review findings of 2026-12-02 16:14)
    - Commit f1484d91 on qmm-measurements, pushed. The range is now efdeb61c..f1484d91.
    - swift/fluent-usage: `milliseconds(_:)` is renamed `measure(_:)` and its call site is updated.
    - swift/immutability, every `var` in the file:
      - `times` in `interleavedMedians`: (setting, ms) pairs built by `flatMap`/`map` in the same A B / B A order; the medians come from filtering them by setting.
      - `outputs` in the projection profile: `settings.map`.
      - `logits` in the prefill profile: `settings.map`.
      - `results` in the reuse profile: `settings.map`.
      - `start` in `prefill`: `stride` up to the last step's start, with the same chunks as before.
    - Evidence:
      - The IntegrationTesting Release build compiles with no warnings in the file.
      - Re-running `qwen4ExpPrefill()` gives the same numbers as before (prefill 8192 on 145.5 ms, off 145.6 ms, on vs off bit-identical; reuse 1536+24 warm vs cold 1.05e-01 / KL 2.40e-04), so the prefill chunking is unchanged.
      - All five bundles pass under the GPU lock: MLXLMTests 1308 XCTest + 3198 Swift Testing (3 known issues), MLXGuidedGenerationTests 96, MLXFoundationModelsTests 779, CXGrammarTests 7, MLXHuggingFaceMacrosTests 11.
      - swift-format applied.
    - next: coordinator re-review of efdeb61c..f1484d91 (or f6bfb2b6..f1484d91).
  timestamp: 2026-12-03T02:28:56.340446+00:00
- actor: claude-code
  id: 01m8wvs55abkj0174kf7vp5jkh
  text: |-
    ### review — clean
    - evidence: review sha f6bfb2b6..f1484d91 — 0 findings (attempted 7, failed 0, skipped 0); all prior Review Findings items checked
    - next: none — moved to done
  timestamp: 2026-12-03T02:29:49.866079+00:00
position_column: done
position_ordinal: ffffffb580
title: 'Measure the int8 NAX quantized_matmul path (MLX #4802) for prefill quality and prompt-cache reuse'
---
The rebased MLX (582a060) adds c91080830 "[Metal] Add int8 NAX path for affine quantized_matmul (#4802)". For 4/6/8-bit weights it quantizes the bf16 activations to int8 when there are at least 32 rows and the output width is a multiple of 64 and wide enough. MLX_ENABLE_INT8_QMM=0 turns it off. It is on by default for every prefill on M5. Test bundles turn it off through MLXTestPrecision (^nn1zfh2), as they do TF32.
Open questions:
1. Does int8 prefill change output quality? Compare the logits and KL of a real prompt with it on and off, on Qwen 27B and qwen4_exp, and check a short eval.
2. Prompt-cache reuse: whether a projection qualifies depends on the row count and the output width (fused 1544 does not, unfused 1024 does). A warm continuation, a chunked prefill and a cold prefill can therefore take different paths. Measure how far apart they are, as was done for TF32, and whether any reuse test breaks with it on.
3. The speed gain on prefill.
Then decide: keep it on by default, turn it off in the library, or turn it off for some projections. Real-model runs only when the Macs are free (coordinate with foundationmodelsacpagent-a1). #mlx-rebase

## Review Findings (2026-12-02 16:14)

> Scope: `review sha efdeb61c..f6bfb2b6` — reviewed the diffs only — lines this change added or modified. 1 file(s) reviewed, 0 not reviewed.

- [x] `IntegrationTesting/IntegrationTestingTests/Int8QuantizedMatmulProfileTests.swift:126` `swift/fluent-usage` — `milliseconds(_:)` is named as a side-effect-free noun phrase, but it runs the `body` closure and returns the elapsed time. The rule reserves noun phrases for side-effect-free operations and imperative verb phrases for effectful ones. At the call site on line 155, `milliseconds(body)` reads as a property of `body`, not as an action that times it. Rename it as a verb phrase that says it measures, for example `private static func measure(_ body: () throws -> Void) rethrows -> Double`, and update the call site on line 155.
- [x] `IntegrationTesting/IntegrationTestingTests/Int8QuantizedMatmulProfileTests.swift:150` `swift/immutability` — `var times` is a mutable accumulator filled by nested loops (lines 151 to 157) before the medians are computed. The rule asks for a value built in one expression, so a reader must follow both loops to learn the final value. Keep the timing loop, since its order and side effects must stay visible, and move the appends into a `let` built by `map` over each setting's samples, or leave the accumulator and accept that the timing loop is inherently stateful. The rule's own example, a filter-and-map, does not match this loop, so the reviewer may judge it as a deliberate exception.
- [x] `IntegrationTesting/IntegrationTestingTests/Int8QuantizedMatmulProfileTests.swift:500` `swift/immutability` — `var logits` is a mutable accumulator appended to in a `for enabled in settings` loop. The rule asks for `map` in place of a `var` accumulator; the final array is only known after the whole loop body is read. Write `let logits = try settings.map { enabled in try setInt8(enabled); return prefill(model, prompt, cache: try model.newCache(parameters: nil)) }`.
