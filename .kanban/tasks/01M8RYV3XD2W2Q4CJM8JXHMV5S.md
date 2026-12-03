---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8w2jsysxnp7yjgvxjba3kt6
  text: 'Design: the attention-side carrier is `Qwen4ExpIndexerKeyCache.leftPadding` on the first full-attention layer (the indexer cache already rides beside every attention cache, is model-specific, and is an AuxiliaryKVCache, so KV quantization and windows leave it alone). `Qwen4ExpModelInner.batchLeftPadding(_:)` reads the carrier, else the first linear cache''s `sequenceLeftPadding`; the general path latches the padding into the carrier at the first call. The carrier survives finalize, copy and prompt cache files (metaState gains an optional third entry; 2-entry files still restore); a trim that empties the cache drops it. A padded batch never takes the compiled decode path (it has no padding support), also after finalize. RED test: `Qwen4ExpCacheParametersTests.testPreparedLeftPaddedDecodeMatchesTheRowsAlone` (decode diff 0.111 before the fix).'
  timestamp: 2026-12-02T19:09:27.385441+00:00
- actor: claude-code
  id: 01m8w9w894fmfxyggt699xkqr5
  text: |-
    ### review — clean
    - evidence: review sha efdeb61c..0889c7aa — 3 files, 0 findings (4 refuted). Commit 0889c7aa on origin/qwen4-exp-left-padding. Tests: MLXLMTests 1315 XCTest + 3198 Swift Testing (3 known issues, pre-existing), MLXGuidedGenerationTests 96, MLXFoundationModelsTests 779, CXGrammarTests 7, MLXHuggingFaceMacrosTests 11 — all pass.
    - next: none (branch pushed; not merged to stable)
  timestamp: 2026-12-02T21:16:56.996567+00:00
- actor: claude-code
  id: 01m8wcgkzpxk44yjq7wmqgsdwh
  text: |-
    ### review — reopened
    - evidence: the clean review (efdeb61c..0889c7aa) ran from a worktree, but the review engine reads file contents from the main checkout's working tree, which held efdeb61c, so it never saw this card's code.
    - next: re-review efdeb61c..0889c7aa with the main checkout on qwen4-exp-left-padding.
  timestamp: 2026-12-02T22:03:01.494024+00:00
- actor: claude-code
  id: 01m8wcs0bnbjwqw3szhmzss96r
  text: |-
    ### review — findings
    - evidence: review sha efdeb61c..0889c7aa (main checkout, branch review-jxhmv5s at 0889c7aa); 4 findings (4 confirmed, 1 refuted) — Libraries/MLXLLM/Models/Qwen4Exp.swift:891, Libraries/MLXLLM/Models/Qwen4ExpAttention.swift:350, Tests/MLXLMTests/Qwen4ExpCacheParametersTests.swift:130, Tests/MLXLMTests/Qwen4ExpCacheParametersTests.swift:269
    - next: implement the four items in the "Review Findings (2026-12-02 16:05)" section; card stays in review
  timestamp: 2026-12-02T22:07:36.309774+00:00
- actor: claude-code
  id: 01m8wye3a0jb5x9760rhh0p9z2
  text: |-
    ### implement — changed
    - evidence: commit f6716024 on origin/qwen4-exp-left-padding resolves the 4 findings of 2026-12-02 16:05: (1) firstAttentionChild/firstLinearCache helpers used by generalStreams, paddingCarrier, batchLeftPadding; (2) restore refuses a padding row count != keys batch (test-first: testIndexerCacheRefusesALeftPaddingOfOtherRows was RED, now green; plus testIndexerCacheWithKeysRestoresItsLeftPadding); (3) alone logits via rows.map, no var/append; (4) newPaddedCaches(_:leftPadding:) used by paddedRun and testFinalizeKeepsTheLeftPaddingOnTheAttentionSide. Tests: MLXLMTests 1317 XCTest + 3198 Swift Testing (3 known issues), MLXGuidedGenerationTests 96, MLXFoundationModelsTests 779, CXGrammarTests 7, MLXHuggingFaceMacrosTests 11 — all pass. Earlier "clean" review comment was invalid (engine read the main checkout).
    - next: coordinator re-reviews efdeb61c..f6716024 in the main checkout
  timestamp: 2026-12-03T03:16:13.248547+00:00
- actor: claude-code
  id: 01m8wygv947905rhrezxntjneh
  text: |-
    ### review — clean
    - evidence: review sha 0889c7aa..f6716024 — 0 findings (0 confirmed, 1 refuted; 7 attempted, 0 failed, 0 skipped); 3 files reviewed; all 4 prior findings checked
    - next: none — moved to done
  timestamp: 2026-12-03T03:17:43.332827+00:00
position_column: done
position_ordinal: ffffffb680
title: 'qwen4_exp: keep the left padding of a batch across ArraysCache.finalize (an attention-side carrier)'
---
Follow-up of ^25rdvae. The fork has no BatchKVCache, so Qwen4ExpModelInner reads the left padding of a batch from the first linear cache (`ArraysCache.sequenceLeftPadding` = leftPadding + offset). `ArraysCache.finalize()` clears leftPadding, as mlx-lm does, and `withPreparedCache` calls it after each prepared call. A left-padded batch that runs through `withPreparedCache` therefore loses the padding mask of its attention layers after its first prepared call. mlx-lm keeps the padding in BatchKVCache.left_padding, which survives finalize. Today no generation path of the fork drives a left-padded batch (TokenIterator is single-row), so nothing breaks yet. A padded batch with a rotating window is refused by a precondition in `Qwen4ExpModelInner.paddedCausalMask` (a ring presents its keys out of order). Decide on a persistent carrier (a batch attention cache, as mlx-lm has) before a batch generator lands. #qwen4-exp

## Review Findings (2026-12-02 16:05)

> Scope: `review sha efdeb61c..0889c7aa` — reviewed the diffs only — lines this change added or modified. 3 file(s) reviewed, 0 not reviewed.

- [x] `Libraries/MLXLLM/Models/Qwen4Exp.swift:891` `reuse/reuse` — The new `paddingCarrier` repeats the child lookup that `generalStreams` already does for the attention cache. It is the same `firstAttentionLayer.flatMap { (cache?[$0] as? CacheList)?[child] }` pattern, differing only in the child index, so it is a near-match that was copied rather than extended by a parameter. Add a private helper such as `firstAttentionChild(_ cache: [KVCache]?, _ child: Int) -> KVCache?` that performs the `firstAttentionLayer`/`CacheList` lookup. Have `generalStreams` and `paddingCarrier` both call it, with `paddingCarrier` applying `as? Qwen4ExpIndexerKeyCache` to the result.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpAttention.swift:350` `completeness/invariant-propagation` — validatePromptCacheRestore checks that the saved left padding parses as non-negative counts, but it never checks that the number of padding rows equals the batch dimension of the saved keys. The offset check guards the token axis (`$0.dim(Self.tokenAxis) == offset`), and the batch axis has no matching guard. A prompt cache file whose padding has the wrong row count passes validation, and the mismatch surfaces later in the padded mask or the batch positions instead of being refused at restore. When the file saves keys, also require that the padding row count equals `state[0].dim(0)` (the batch axis of the `[batch, 1, tokens, dim]` keys), and throw KVCacheError otherwise. Add one restore test with a padding row count that differs from the batch size.
- [x] `Tests/MLXLMTests/Qwen4ExpCacheParametersTests.swift:130` `swift/immutability` — The changed line appends into the `var alonePrefill` accumulator inside a `for row in rows` loop. The accumulator stays mutable for the whole loop, so a reader must walk the loop body to learn its final value. The rule's own example is this shape: a `var` collection filled by `append` in a `for` loop. Build the array with `map`: `let alonePrefill = try rows.map { row in let caches = try model.newCache(parameters: nil); return logits(model, row, caches: caches, prepared: prepared) }`, then declare `alonePrefill` with `let`. The per-row `caches` stays local to the closure, and the `try` moves into the `map` closure.
- [x] `Tests/MLXLMTests/Qwen4ExpCacheParametersTests.swift:269` `reuse/reuse` — The new test repeats the loop that gives every `ArraysCache` of a new cache list a left padding. `paddedRun` already does this at lines 114-116, so the same setup is written twice and can drift between the two. Extract a `private static func newPaddedCaches(_ model: Qwen4ExpModel, leftPadding: [Int]) throws -> [KVCache]` helper that calls `model.newCache(parameters: nil)` and sets the padding on each `ArraysCache`. Use it from both `paddedRun` and `testFinalizeKeepsTheLeftPaddingOnTheAttentionSide`.
