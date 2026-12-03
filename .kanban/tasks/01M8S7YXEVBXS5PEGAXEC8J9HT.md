---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8snzfvbjgsp9zcpmnak4jwh
  text: |-
    Picked up together with ^1fryext on local branch qwen4-exp-bf16-attention (from qwen4-exp-perf-integration ec0ab75a). Route analysis of every qwen4_exp bf16 attention call (no GPU yet, by reading the routes):
    - decode, keys < 1024: MLX SDPA by design (fewestKeys).
    - decode, 1024..2048 keys (below budget), mask .none: Decode route -> headShapeFits(24/2 or 12/1) false -> MLX. [^1fryext]
    - verify 2-6 tokens below budget, causal: VerifyAttentionKernel already runs it.
    - past budget, gathered (default), decode without padding: gathered rows ~2048-2051 slots, mask .none -> Decode route -> headShapeFits false -> MLX. [^1fryext]
    - past budget, gathered verify (each query a row of its own) or padded decode: 1 row per query + boolean mask [rows,1,1,slots] -> Decode route refuses a mask array -> MLX. [this card + ^1fryext]
    - past budget, reference path (gathersSparseAttention false) or any non-gathering cache: decode with mask [1,1,1,L] and verify with [1,1,T,L] over the full cache -> MLX. [this card]
    - prefill chunks > 16 tokens past budget with a mask array: MLX (out of scope: prefill kernel, not 1 or 2-6 rows).
    Plan: share CallMask (QuantizedKV) as AttentionCallMask in AttentionKeyMask.swift, share the decode/verify key-mask rows parts, add masked plain decode and verify block-pass kernels (verify uses windowedLoopSource), routes accept .array.
  timestamp: 2026-12-01T20:50:42.667996+00:00
- actor: claude-code
  id: 01m8sph10wg58wsq1cydekg97d
  text: |-
    Implementation landed (uncommitted, same branch as ^1fryext), NOT built or run (builds/GPU on hold for a bench).
    - AttentionKeyMask.swift: AttentionMaskForm (flag/array: mask input names, kernel name prefix, key-mask rows part, verify loop = loopSource / windowedLoopSource) and AttentionCallMask (moved from QuantizedKVAttentionKernel.CallMask).
    - DecodeAttentionKernel: flag + masked block-pass kernels from blockPassSource(rows:form:); canRun(queries:keys:values:mask:) takes .none or an AttentionKeyMask array (causal keeps MLX); attention(...mask:); the route takes .array. Shared decode key-mask part (was QuantizedKV.decodeMaskSource).
    - VerifyAttentionKernel: flag + masked block-pass kernels from blockPassSource(rows:form:) (masked = windowedLoopSource); canRun accepts an AttentionKeyMask array; attention(...mask:); the route takes .array. Shared verify key-mask part.
    - PrefillAttentionKernel.tileRowsSource is now internal and holds only the plain readers; setupSource text unchanged.
    - QuantizedKVAttentionKernel uses the shared form/call-mask/sources; kernel names and sources unchanged. BlockPass.outputNames / inputNames(cache:form:) shared by all three.
    - Qwen4ExpGatheredAttention.rows(_:at:) internal (tests); docs updated.
    Tests written first: AttentionSparseMaskKernelTests (indexer mask at 2.5k/15k/60k, 1-6 rows, 24/2 and 12/1 vs float32 SDPA at the dtype tolerance; each dtype; positive control; per-head mask x both head shares; additive mask; refusals; route bit-for-bit), Qwen4ExpGatheredAttentionTests (gathered rows over KVCacheSimple bit-for-bit with the decode kernel, and inside tolerance of the masked SDPA), VerifyAttentionKernelTests/DecodeAttentionKernelTests tables gain the .array kernel (route tests now expect the kernel for .array), Qwen35 verify/decode docs updated.
  timestamp: 2026-12-01T21:00:17.308726+00:00
- actor: claude-code
  id: 01m8sw5bgez2nqmtgv0w66v1f2
  text: |-
    ### implement — changed
    - evidence: commit fab1c111 (with ^1fryext), not pushed. AttentionSparseMaskKernelTests (36 indexer-mask cases at 2.5k/15k/60k, 1-6 rows, 24/2 and 12/1, plus dtype, per-head, additive, refusal, route tests) and Qwen4ExpGatheredAttentionTests pass at the unchanged dtype tolerances; all five bundles green (MLXLMTests 1308+3100, FM 779, Guided 96, CXGrammar 7, Macros 11).
    - next: past-budget decode/verify timing (context sweep, cluster 16k/64k A/B) after TIMING GO.
  timestamp: 2026-12-01T22:38:46.286962+00:00
- actor: claude-code
  id: 01m8t3zk0t8pvxdt6k03r2ye8r
  text: |-
    ### implement — changed
    - evidence: 2734406c pushed. Interleaved Release A/B, ms/layer (MLX SDPA -> kernel): gathered verify rows 4x2052 slots 24/2 0.0721->0.0688 (1.05x), 12/1 0.0605->0.0563 (1.08x); masked decode 24/2 8k/32k/64k 1.04x/1.71x/2.27x, 12/1 1.06x/1.44x/1.92x; masked verify 24/2 1.92x/4.06x/4.12x, 12/1 1.58x/2.06x/2.48x. Model sweep (new build, random weights): gathered 2.207/2.539/2.982 ms/token at 8k/32k/64k vs reference path 2.672/4.286/7.208. Five bundles green.
    - next: review; cluster 16k/64k A/B in the Cluster session.
  timestamp: 2026-12-02T00:55:25.978539+00:00
position_column: done
position_ordinal: ffffffae80
title: 'Plain (bf16) attention kernels: take the qwen4_exp QSA sparse mask past 2048 tokens'
---
Found while doing ^z604a0f. With a bfloat16 KV cache, every qwen4_exp decode and verify step past the 2048-token indexer budget still leaves the kernels. `VerifyAttentionKernel.canRun` and `DecodeAttentionKernel.scaledDotProductAttention` take only a causal mask or no mask, so the boolean sparse mask falls back to MLX SDPA, which reads all L keys.

^z604a0f added what this needs:
- `AttentionKeyMask` (MLXLMCommon): the mask in the kernel layout, and the Metal `KeyMask<M>`/`NoKeyMask` readers.
- `PrefillAttentionKernel.windowedLoopSource`: reads only the tiles that hold a kept key.
- the decode-step route of `QuantizedKVAttentionKernel` through the verify block pass. A GQA of 12 (24/2, 12/1 per rank) does not fit `DecodeAttentionKernel.headShapeFits`, even with no mask.

The plain kernels need masked variants (inputs + ["mask"], the rows part from `key_mask(...)`), and their routes need to accept `.array`. Test-first against MLX SDPA with the same mask, at 2.5k/15k/60k keys, for 1 and 2–6 rows, with 24/2 and 12/1 heads. #qwen4-exp-perf