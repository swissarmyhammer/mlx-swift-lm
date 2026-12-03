---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8s0bvqmym19a8sqmbf7mkf9
  text: |-
    Research (code + MLX fork archaeology, 523e17288..582a0601; GPU runs on hold per coordinator):
    1. VerifyAttentionAccuracy rows 6-8: upstream 065ec4683 "[Metal] Add sdpa_split kernels for mid rows for speculative decoding (#4723)" (+9ef1889e7 threshold). use_split(): q.shape(2) <= 8 && qL*gqa > 32 (M3+) && D in {..,256} && no array mask. Qwen3.8 gqa=6 -> qL 6,7,8 (36..48 rows) now go to steel_attention_split(_nax) instead of the unfused fallback. The split NAX kernel keeps P (softmax weights) in float32 for P@V (Stile is AccumType=float) and writes float32 partials. The old routes rounded: unfused fallback rounds scores+softmax to bf16; vector 2-pass (rows 2-5) writes partials in q.dtype. Our VerifyAttentionKernel (shared PrefillAttentionKernel.loopSource) rounds weights to T for the value product -> now extra rounding the SDPA lacks. Hypothesis: SDPA got more accurate; fix = float32 weights in the value product (values widened exactly). Prepared, pending RED/GREEN runs and error numbers.
    2. LFM3 conv state: 6f84a1fcd "[Metal] Enable FP32 gemv_wide for small M (#4977)" + 6371f1ce7 (fix of its dtype check). float32 matmuls with 2 <= M <= 12 (tile cap 4, <= 3 passes), K%4==0, gen>=15 now take gemv_wide (K split across 16/32 lanes + simd reduction) instead of steel GEMM. Test chunks 1,2,5 -> M=2,4,10 (gemv_wide), full reference M=22 (GEMM): different summation order for inProj. Plan: compute the expected state from the same chunked inProj calls (keeps exact equality).
    3. Qwen35 8-bit VLM over 8-bit KV (prompt 1024): c91080830 "[Metal] Add int8 NAX path for affine quantized_matmul (#4802)". use_qmm_int_nax: NAX, bits 4/6/8, gs>=64, bf16/f16 x, K%64==0, N%64==0, M>=32, 2*(N/64)*ceil(M/64) >= 3*cores. It QUANTIZES x TO INT8 (lossy, documented in precision.rst, MLX_ENABLE_INT8_QMM=0 disables). GDN group is FusedRows.everyCall: fused N=1024+512+4+4=1544 (N%64!=0 -> fp path) while separate in_proj_qkv (1024) and in_proj_z (512) take the int8 path at M=1024 on this 64-core M5 Ultra. Not reassociation: a precision change chosen by output width. Pending confirmation with MLX_ENABLE_INT8_QMM=0.
    4. save_safetensors: 1c141875c "Keep the existing file when save, save_safetensors or save_gguf fails (#4773)": save now writes <file>.tmp<random> then renames (io::write_and_replace), so the error names the tmp path: "[save_safetensors] Failed to open file <partial>.tmpNNN".
  timestamp: 2026-12-01T14:32:59.380756+00:00
- actor: claude-code
  id: 01m8s6697hh9p17mmg5jaqdz45
  text: |-
    Patches applied on branch mlx-rebase-fixes (uncommitted, swift-format run): item 1 float32 softmax weights in PrefillAttentionKernel.loopSource (+docs), item 2 LFM3 state reference from the chunked inProj calls, item 3 option (a) per coordinator: MLXTestPrecision sets MLX_ENABLE_INT8_QMM=0 when unset + mlx_test_precision_int8_qmm_is_disabled() + a check in both Float32PrecisionTests suites + CLAUDE.md/Package.swift notes, item 4 save_safetensors prefix without the " at " (MLX now writes <file>.tmp<random>). Temporary probe tests ZZRebase*Tests.swift sit untracked in Tests/MLXLMTests (never committed).
    Evidence already in hand from the earlier new-pin run log (rebase2): bf16 rows 6-8 kernel error 2.13e-3..2.26e-3 vs SDPA 1.66e-3..1.71e-3 (ratio ~1.27, f16 passes); LFM3 off by 1.19e-7/1.79e-7; Qwen35 8-bit step 0 (prefill) 474634 bits, later steps 368-1331; save message "...Failed to open file <...>.partial.safetensors.tmp2830436495 at .../mlx-c/mlx/c/io.cpp:135".
    Comparison trees created (detached at origin/stable 5a532f47, probes copied): scratchpad/nn1-before (d2e005b, unchanged code = RED/before), scratchpad/nn1-oldpin (Package.resolved pinned to e0150ab = MLX 523e17288).
    The first build was stopped at the coordinator's request (CPU-sensitive cluster baseline); no swift-build/swift-frontend left running. Waiting for "build go", then "GPU go".
  timestamp: 2026-12-01T16:14:48.049477+00:00
- actor: claude-code
  id: 01m8s9zmwbtxttg87keazssmnr
  text: |-
    Results (branch mlx-rebase-fixes, commit 1809ddb5, pushed; not merged).

    Errors vs float32 reference (relative RMS, bf16, causal, 2048 keys; f16 shows the same pattern):
    | rows | kernel e0150ab | kernel d2e005b before | kernel d2e005b after | SDPA e0150ab | SDPA d2e005b |
    | 2-5 | 2.16e-3 | 2.16e-3 | 1.66e-3 | 2.32e-3 | 2.32e-3 |
    | 6-8 | 2.17e-3 | 2.17e-3 | 1.67e-3 | 4.2-4.3e-3 | 1.68-1.70e-3 |
    Kernel unchanged across pins; SDPA at 6-8 rows moved from the unfused fallback to the split kernel (065ec4683) and got 2.5x more accurate. Fix: float32 softmax weights in the shared value product.

    Unit timings of the shared-loop change (12 interleaved rounds, median, other compiles idle; other agents may have shared the GPU): verify 2-8 rows at 8k and 32k keys after/before 0.988-1.008; prefill 512x4k 0.944, 2048x8k 1.008 (noise +-5%). No slowdown.

    RED on unchanged d2e005b: LFM3 1.19e-7/1.79e-7; Qwen35 8-bit step 0 474634 bits; Qwen35 passes with MLX_ENABLE_INT8_QMM=0 alone (confirms c91080830). Old pin: both pass.
    LFM3 cause 6f84a1fcd+6371f1ce7 (gemv_wide for float32 M 2..12): failures only for chunk sizes 1,2,5 (M 2/4/10), chunk 11 (M 22, GEMM like the reference) exact.

    Five bundles on 1809ddb5's tree (d2e005b): MLXLMTests XCTest 1293/0 failures + Swift Testing 2993 passed (3 known issues, pre-existing); MLXFoundationModelsTests 777 passed; MLXGuidedGenerationTests 96 passed; CXGrammarTests 7 passed; MLXHuggingFaceMacrosTests 11 passed. No skips.

    Slowdown: NOT concluded (the coordinator reports up to five other agents on the GPU during the bundle timings). Suspect found: 5ee1e8edf debug-time graph verification is compiled in because SwiftPM never defines NDEBUG for Cmlx, release included (verify_graph present in FoundationModelsACPAgent Release Cmlx.o). Carded as ^1akc96a. Also carded ^x79eqyj: MLX's split SDPA is faster than our verify kernel for 6-8 tokens (32k: 1.75 ms vs 2.8-3.2 ms over 8 layers).
    Note: stable's MTPRoundBufferReuseTests fails on the e0150ab pin (used only for timing) - stable code now expects the new MLX.
  timestamp: 2026-12-01T17:21:04.907973+00:00
- actor: claude-code
  id: 01m8s9zqrg71ytbcz75zkget3y
  text: |-
    ### implement — changed
    - evidence: 12 files in 1809ddb5 — Libraries/MLXLMCommon/{PrefillAttentionKernel,VerifyAttentionKernel,QuantizedKVAttentionKernel}.swift, Tests/MLXLMTests/{LFM3Tests,VerifyAttentionAccuracyTests,Float32PrecisionTests}.swift, Tests/MLXFoundationModelsTests/{ExecutorPromptCacheFileTests,Float32PrecisionTests}.swift, Tests/MLXTestPrecision/{MLXTestPrecision.c,include/MLXTestPrecision.h}, Package.swift, CLAUDE.md; five bundles green on d2e005b
    - next: review; quiet-window timing per ^1akc96a
  timestamp: 2026-12-01T17:21:07.856673+00:00
position_column: done
position_ordinal: ffffffa580
title: Fix the test failures from the MLX rebase (mlx-swift stable d2e005b, MLX 582a060)
---
On stable 5a532f47 with mlx-swift d2e005b (MLX fork stable 582a060, rebased on upstream MLX main), five bundles: Guided, CXGrammar and Macros pass. These fail; all passed on e0150ab (MLX 523e17288):
1. VerifyAttentionAccuracyTests.theKernelIsAsAccurateAsTheSDPA(rows:keys:): 15 cases, rows 6/7/8 × keys 1024/1500/2048/2100/8195. `isNoLessAccurate(kernel, than: sdpa)` fails at VerifyAttentionAccuracyTests.swift:149.
2. LFM3Tests.testConvolutionStateMatchesExplicitCausalSum (LFM3Tests.swift:742): exact equality is now off by 1.2e-7 / 1.8e-7.
3. Qwen35FusedProjectionTests.testEightBitVLMCompiledStepsOverAnEightBitKVCacheHaveTheBitsOfTheUnfusedModel (Qwen35FusedProjectionTests.swift:457): the 8-bit VLM fused and unfused compiled steps differ in 368–474634 bits per step.
4. ExecutorPromptCacheFileTests.swift:602 (MLXFoundationModelsTests): the test expects the message to start with "MLX Error: [save_safetensors] Fai…"; the new MLX words it differently.
For each, find the upstream MLX change that caused it, then decide: a real regression (fix in our code, or report it to the MLX fork), or a legitimate numeric or wording change (update the test with a stated reason). Don't loosen tolerances blindly. Also check whether MLXLMTests (419 s vs 175 s) and MLXFoundationModelsTests (1150 s vs 255 s) got slower because of the rebase or because a cluster run was using the GPU at the same time. #mlx-rebase