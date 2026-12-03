---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8x77364tgf78bc60zaqs997
  text: 'Implemented on branch host-range-arange, efdeb61c..ca606f1a (pushed). MiniMaxM3 selectBlocks/buildBlockMask (6 ranges), GlmOcr (3), plus the other context-scaled ranges: Qwen35MTP, QwenVL, Qwen2VL, Qwen25VL, Qwen3VL (3), Qwen3VLMoE, QuantizedKVCache causal mask, RotatingKVCache window masks, ArraysCache.makeMask, EmbeddingGemma2, Gemma4 audio visibleKeys, MLXEmbedders AttentionMask, LoraTrain. New HostRangeArangeTests checks the results are bit-exact. All 5 bundles green. Decode at long context was not measured (no checkpoint).'
  timestamp: 2026-12-03T05:49:40.932742+00:00
- actor: claude-code
  id: 01m8x7bz1segajtjcam35k3n40
  text: |-
    ### review — clean
    - evidence: review sha efdeb61c..ca606f1a — 16 files, 28 validator tasks attempted, 0 failed; 0 findings (confirmed 0, refuted 0)
    - next: none; card moved to done
  timestamp: 2026-12-03T05:52:20.537463+00:00
position_column: done
position_ordinal: ffffffba80
title: 'MiniMaxM3, GlmOcr: build long index ranges with MLXArray.arange, not host-built MLXArray(a ..< b)'
---
Found in ^kzjzz19: `MLXArray(Int32(0) ..< Int32(n))` builds the array on the host at about 50 ns per element (Swift Array(sequence) path). In qwen4_exp indexer selection it was 0.47 ms per layer at 7.5k elements and 1.14 ms at 22.5k, on every decode step. The same pattern appears in hot paths of other models: MiniMaxM3.swift ~1820-1888 (qPositions, kPositions over totalLen/keyLength, block ranges over numBlocks) and GlmOcr.swift ~310/388 (positions over offset..offset+seqLen). Replace ranges that scale with context with `MLXArray.arange(start, stop, dtype: .int32)` (same int32 values, built in MLX) and measure decode at long context. #perf