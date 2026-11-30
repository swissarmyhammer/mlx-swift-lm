---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8pqn3bf6dhp4tdnyc5z7r7s
  text: |-
    Research + implementation notes:
    - Fork cache facts: CacheList(KVCacheSimple, KVCacheSimple) works with trim (CacheList.trim trims both), copy, state/metaState (CacheList.restore), and KVCacheStorage checkpoint/restore (both leaves classify as .trim). BUT KVCacheStorage.beginRound refuses CacheList entries ("Nested CacheList topologies are refused"), so MTP staged rounds will fall back to unstaged decoding for qwen4_exp full-attention layers. That is for the MTP card to decide (keep CacheList and accept the fallback, or teach beginRound/KVCacheRoundStrategy about a two-leaf CacheList).
    - Indexer value placeholder is one wide ([B,1,T,1]); a side effect is that affine KV quantization (maybeAffineQuantizeKVCache) skips the indexer child (toQuantized throws on head dim 1) while it quantizes the attention child. TurboQuant/varianceNormalized paths were not checked for the indexer child.
    - No left-padded attention cache exists in the fork (only ArraysCache has leftPadding), so left padding is an explicit `leftPadding: MLXArray?` argument (per-row pad), positions = cache.offset - pad, as the reference BatchKVCache.
    - Golden generator: scratchpad goldens-qsa/qsa_goldens.py. The ref clone's mlx_lm/__init__ needs a missing _version.py, so the script loads mlx_lm as a bare namespace; it needs `uv run --python 3.12` (default python is too old for `tuple[...]` annotations). Weights/inputs come from an integer hash reproduced bit for bit in Swift; the generator asserts a top-k score gap > 1e-3 so masks compare exactly.
    - Mutation check: block RoPE scale 1 instead of compress_ratio makes 7 of 16 tests fail.
  timestamp: 2026-11-30T17:22:16.047173+00:00
- actor: claude-code
  id: 01m8prb715hhst4ke92az2en49
  text: |-
    ### implement — changed
    - evidence: commit 11aac5ae on worktree-agent-aa5cc3070138a977a (based on qwen4-exp 4a627e5f); 3 files — Libraries/MLXLLM/Models/Qwen4ExpAttention.swift, Tests/MLXLMTests/Qwen4ExpAttentionTests.swift, Tests/MLXLMTests/Qwen4ExpAttentionReferenceValues.swift. Qwen4ExpAttentionTests 16/16 pass; full run: MLXLMTests 1288 XCTest + 2874 Swift Testing pass (3 pre-existing known issues), MLXGuidedGenerationTests 96, MLXFoundationModelsTests 776, CXGrammarTests 7, MLXHuggingFaceMacrosTests 11 — all pass.
    - next: review. Open items for later cards: MTP staged rounds refuse CacheList entries (fallback to unstaged); fused q/k/v(+index_qk) projection not added; TurboQuant handling of the indexer child unverified.
  timestamp: 2026-11-30T17:34:20.709268+00:00
position_column: review
position_ordinal: '80'
title: 'qwen4_exp: QSA sparse attention (indexer + gated attention) and its cache'
---
Part of ^bwxh369 (umbrella). Branch: qwen4-exp.

Reference: mlx-lm bf0446b at /private/tmp/claude-501/-Users-wballard-github-swissarmyhammer-mlx-swift-lm/cec423ac-677b-4ab7-8064-e88048281eea/scratchpad/ref/mlx-lm/mlx_lm/models/qwen4_exp/layers.py (QSAIndexer, Attention) and model.py (the cache for a full-attention layer is CacheList(KVCache, KVCache): attention K/V, then the indexer keys). mlx-vlm also has a QSA kernel and a QSAKVCache, at /System/Volumes/Data/Users/wballard/.cache/uv/archive-v0/5gvEHnhvvg8s1VF1/mlx_vlm/models/qwen4_exp/ (language.py, qsa_kernel.py). Use them for performance ideas only; correctness follows mlx-lm.

Scope: new Swift file(s) in Libraries/MLXLLM/Models/ (e.g. Qwen4ExpAttention.swift), standalone. Do not register the model type.
- Attention: q_proj carries the output gate (2× width), q_norm/k_norm (folded 1 + w RMSNorm), partial RoPE (partial_rotary_factor 0.25 of head_dim 256, theta 1e7), o_proj(out * sigmoid(gate)). Real config: 24 heads, 2 KV heads.
- QSAIndexer: index_qk_proj (4 query heads + 1 key head, head_dim 128), the key cache, mean-pooled blocks of compress_ratio 4, block_rope with scale = compress_ratio, relu-sum scores, top-k blocks (budget 2048 / 4 = 512 blocks), the boolean keep mask plus each query's own partial block, left-padding handling. When kv_len ≤ budget it returns nil and the causal mask is used.
- The cache: use the fork's existing cache types (CacheList, KVCacheSimple) so the fork's prompt cache, checkpoints and trim/rewind work. The indexer key cache must trim and rewind in step with the attention cache (MTP verify rewinds). Values are unused: store a minimal placeholder, not a full copy.
- Fast path: below the budget (most decode steps under 2k context) this must cost no more than plain attention. Route the dense case through the fork's attention helpers (see Qwen35.swift attend / PrefillAttentionKernel.attentionWithCacheUpdate) where the shapes allow it.

TDD: goldens from the Python reference on a tiny config with a small budget (e.g. budget 8, ratio 2) so the sparse path is hit, over a multi-step prefill plus decode with a cache. Run the reference with `uv run --with mlx --with numpy` and PYTHONPATH set to the clone; keep scripts in the scratchpad. Required tests: the indexer mask equals the reference (exact booleans); attention output matches the reference to tolerance, sparse and dense; chunked prefill plus decode equals a one-shot run; trimming both caches by n and re-decoding gives the same output as never having decoded those tokens.

Build and test per CLAUDE.md. swift-format before committing. Commit on qwen4-exp. #qwen4-exp