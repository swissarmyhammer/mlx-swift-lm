---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8pqqv5bk5hfyj072wj61g3z
  text: |-
    Research (2026-11-30):
    - Reference hash constants equal the real checkpoint exactly: layers.1.ple.ple_embedding.layer_multipliers = [23703573157769, 20109073645365, 8052911324071], vocab sizes = 16 primes after 19,999,999 (20000003 ... 20000171), offsets cumulative. Sum of sizes 320,001,446; the 128 shards hold 128 x 2,500,012 = 320,001,536 rows, so the last shard has 90 padding rows that _split_rows drops.
    - Shards are 4-bit gs32: weight U32 [2500012, 20], scales/biases BF16 [2500012, 5] -> head_dim 160.
    - block_inject_weight is [4, 1280] packed (hc_count 4 rows); input_mix_weight_down [320, 1280] packed (hc_lowrank 320); after the merge down has 324 rows.
    - config.json carries `make_ngram_vocab_size_divisible_by: 128` and `split_ngram_parts: 128`; the reference ignores both (sizes are primes, not rounded).
    - The mlx-lm clone has no generated _version.py and its package __init__ imports the CLI; the golden script registers `mlx_lm` as a bare package (sys.modules) to import qwen4_exp alone. Needs Python >= 3.11 for `python -P` (`uv run --python 3.12`).
    - The hash never overflows by construction (multiplier < Int64.max / vocab / 2), XOR of non-negative int64 stays non-negative, so `%` never sees a negative operand for in-vocab tokens; Swift uses MLX int64 ops (`*`, `^`, `%`) so any out-of-range id still follows mx semantics.
    - Fixtures inline in Swift (Tests/MLXLMTests/Qwen4ExpGoldens.swift) to avoid editing Package.swift resources (shared with the parallel ^h31nqgp worktree). Generator: scratchpad/goldens/qwen4exp_ple_goldens.py.
  timestamp: 2026-11-30T17:23:45.963754+00:00
- actor: claude-code
  id: 01m8ptd8ym5wbpnmbyan2mj308
  text: |-
    Implementation landed on branch worktree-agent-a547938ebd6c39fb2 (based on qwen4-exp 4a627e5f): d75fadb0 (PLE, n-gram embedding, GatedResidual), 49626a86 (sanitize helpers).
    Files: Libraries/MLXLLM/Models/Qwen4ExpPLE.swift, Qwen4ExpHyperConnection.swift, Qwen4ExpCheckpoint.swift; Tests/MLXLMTests/Qwen4ExpPLETests.swift, Qwen4ExpHyperConnectionTests.swift, Qwen4ExpCheckpointTests.swift, Qwen4ExpGoldens.swift (generated), Qwen4ExpGoldenSupport.swift. No registry edits.
    What did not work: Qwen4ExpNGramMath.primes first written as `sequence(first:).lazy.filter(isPrime).dropFirst(n).prefix(k)` hung forever in the test (sample showed it spinning in isPrime); replaced by an explicit nextPrime loop.
    Sharding seam: Qwen4ExpNGramEmbedding.callAsFunction = hasher.rows(history:) then lookup(rows:). A later card adds per-head row windows (first global row, row count) to lookup: local = rows[..., h] + headOffsets[h] - rankFirstRow; mask valid rows, gather clipped, zero the rest, then all-sum the [B,S,ple_embed_dim] result before key_proj/value_proj. With the 64/64 split of the 128 shards (2,500,012 rows each, rank boundary at global row 160,000,768), heads 0-7 sit on rank 0, head 8 straddles (offset 160,000,374), heads 9-15 on rank 1.
  timestamp: 2026-11-30T18:10:25.364256+00:00
- actor: claude-code
  id: 01m8ptdbkzg9tav6g2jsxf0m3r
  text: |-
    ### implement — changed
    - evidence: 8 files — Libraries/MLXLLM/Models/Qwen4ExpPLE.swift, Qwen4ExpHyperConnection.swift, Qwen4ExpCheckpoint.swift, Tests/MLXLMTests/Qwen4ExpPLETests.swift, Qwen4ExpHyperConnectionTests.swift, Qwen4ExpCheckpointTests.swift, Qwen4ExpGoldens.swift, Qwen4ExpGoldenSupport.swift. swift build --build-tests clean; xcrun xctest MLXLMTests: XCTest 1272/0 failures, Swift Testing 2906 passed (3 pre-existing known issues), all 32 new Qwen4Exp tests pass; MLXFoundationModelsTests, MLXGuidedGenerationTests, CXGrammarTests, MLXHuggingFaceMacrosTests all exit 0. Commits d75fadb0, 49626a86.
    - next: review
  timestamp: 2026-11-30T18:10:28.095866+00:00
- actor: claude-code
  id: 01m8w3kv0nts3yxnycfzx5rbba
  text: |-
    ### review — findings
    - requirements check on origin/stable efdeb61c: grouped RMSNorm Qwen4ExpPLE.swift:130-164; splitmix64/multipliers/primes/offsets :622-684; per-head sizes+offsets :193-206; rows = hash % size :233-248; EOS-shifted history :252-262; slot 3 = token ^ eos :344-355; one Embedding per head :277,295; PLELayer key/value/norms/sqrt-sign gate/dilated conv slot 2/padding mask :431-564; GatedResidual combine on/off + _inject Qwen4ExpHyperConnection.swift:19-121; _split_rows Qwen4ExpCheckpoint.swift:103; block_inject merge :125; constant check :156; TP seam lookup(rows:)/keepRows Qwen4ExpPLE.swift:365-426. Required tests present in Qwen4ExpPLETests/HyperConnectionTests/CheckpointTests.
    - evidence: review file on the 6 files (branch qwen4-exp-card-gate) — 18 findings: Qwen4ExpPLE.swift:194,259,504,534,547,599,646,650,661,662,666; Qwen4ExpHyperConnection.swift:119; Qwen4ExpCheckpoint.swift:143; Qwen4ExpPLETests.swift:13,14,18,19; Qwen4ExpHyperConnectionTests.swift:98. Qwen4ExpCheckpointTests.swift clean.
    - next: fix on branch qwen4-exp-card-gate, re-review
  timestamp: 2026-12-02T19:27:29.814001+00:00
- actor: claude-code
  id: 01m8wnyjbwaejdqyx20mdsa2r4
  text: |-
    ### implement — changed
    - evidence: branch qwen4-exp-card-gate, commit 611b1b34 (range efdeb61c..611b1b34), pushed. Fixes every finding of the 13:08-13:20 sections, plus findings of a second review pass that ran before the coordinator stopped worktree reviews: epsilon rename (Qwen4ExpGroupedRMSNorm, Qwen4ExpGatedResidual), keyProjection/valueProjection, one eosToken(dtype:) on the hasher, mergeBlockInject throws linearPartMissing for a missing part (tests blockInjectMergeRejectsABlockInjectWithoutAMixDown / ...WithoutTheInjectScales), realRows(ids:) test helper. Five bundles green: MLXLMTests 1308 XCTest + 3201 Swift Testing (3 pre-existing known issues), MLXGuidedGenerationTests 96, MLXFoundationModelsTests 779, CXGrammarTests 7, MLXHuggingFaceMacrosTests 11.
    - next: coordinator re-reviews in the main checkout (files: Qwen4ExpPLE.swift, Qwen4ExpHyperConnection.swift, Qwen4ExpCheckpoint.swift, Qwen4ExpPLETests.swift, Qwen4ExpHyperConnectionTests.swift, Qwen4ExpCheckpointTests.swift).
  timestamp: 2026-12-03T00:47:55.772143+00:00
- actor: claude-code
  id: 01m8wt10wsa8kx6fe8s78rybbf
  text: |-
    ### review — findings
    - evidence: review sha efdeb61c..611b1b34 (11 runs, each 1/14 tasks failed: duplication validator batch did not parse), restricted to this card's files — 4 findings: Libraries/MLXLLM/Models/Qwen4ExpCheckpoint.swift:138 (x2: completeness/invariant-propagation, completeness/public-output-contract), Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:664, Tests/MLXLMTests/Qwen4ExpPLETests.swift:22. HyperConnection files and HyperConnectionInjectNormKernelTests.swift: 0 findings.
    - next: resolve the 2026-12-02 19:49 Review Findings, re-review; the duplication validator gap needs a working engine run
  timestamp: 2026-12-03T01:59:10.489422+00:00
- actor: claude-code
  id: 01m8x4zq0sb4cpytg0vpmry4ya
  text: |-
    ### review — clean
    - evidence: review sha 611b1b34..276ed7d5 (2 findings, 3 refuted, 14 attempted, 0 failed); 0 findings in this card's files; all prior items checked
    - next: done
  timestamp: 2026-12-03T05:10:41.945437+00:00
position_column: done
position_ordinal: ffffffb780
title: 'qwen4_exp: n-gram PLE embedding, PLE layer and hyper-connection GatedResidual'
---
Part of ^bwxh369 (umbrella; read its comments for the agreed cluster placement). Branch: qwen4-exp.

Reference (port from this, line for line): mlx-lm bf0446b, cloned at /private/tmp/claude-501/-Users-wballard-github-swissarmyhammer-mlx-swift-lm/cec423ac-677b-4ab7-8064-e88048281eea/scratchpad/ref/mlx-lm/mlx_lm/models/qwen4_exp/ (layers.py: RMSNorm with group_size, _keep_last, NGramEmbedding, PLELayer, GatedResidual, _inject; checkpoint.py: _split_rows, the block_inject merge, the n-gram constant check; config.py).

Scope: new Swift file(s) in Libraries/MLXLLM/Models/ (e.g. Qwen4ExpPLE.swift, Qwen4ExpHyperConnection.swift), standalone modules only. Model assembly is a separate card, so do not register the model type here.
- Grouped RMSNorm (weight holds the folded 1 + w).
- NGramEmbedding: splitmix64, _ngram_multipliers, _nth_prime_after, per-head vocabulary sizes and offsets, rows = hash % size, EOS-shifted history (HF _shift_right_ignore_eos), cache slot 3 holding token ^ eos, one table per head (16 heads × 160 dims for the real config: ngram_size 3, heads_per_ngram 8, ple_embed_dim 2560, ngram_vocab_size_base 20,000,000, seed 1234 + 10007·ple_index). Watch int64 overflow semantics: Python ints are wrapped with & MASK64, and mx int64 multiplies wrap.
- PLELayer: key/value projections, grouped norms, the sqrt-sign gate, dilated depthwise conv1d (kernel 4, dilation ngram_size) with cache slot 2, padding mask.
- GatedResidual (use_combine true/false) and _inject. input_mix_weight_down holds lowrank + hc rows after the block_inject merge.
- Sanitize helpers the assembly card will call: _split_rows (128 equal row shards to per-head tables, for weight, scales and biases of a 4-bit gs32 table) and the n-gram constant check (layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets, against the rebuilt values).
- Design for tensor-parallel sharding (a later card): the cluster splits the 128 row shards by K across ranks. Each rank gathers only the rows it holds, writes zeros for the others, and the ranks all-sum. Keep the lookup expressed so that a rank-local mask plus an all-sum can be added without restructuring.

TDD: write the tests first. Golden values come from the Python reference run on tiny random configs (small vocab, ngram_size 3, small dims; fixed seed). Run it with uv, e.g. `uv run --with mlx --with numpy python script.py`, with PYTHONPATH set to the cloned mlx-lm (use -I hygiene where possible; keep the scripts in the scratchpad, not the repo). Check the fixtures in as small JSON or inline arrays. Required tests: the hash rows and multipliers equal the reference exactly (integers); NGramEmbedding output, multi-step with a cache, equals a one-shot run; PLELayer output, with and without a cache, matches the reference to tolerance; GatedResidual both modes; _split_rows on a quantized table equals the reference; the constant check rejects a wrong seed.

Build and test per CLAUDE.md (swift build --build-tests, then xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest). No real checkpoints in this card. Run swift-format before committing. Commit on branch qwen4-exp and do not push stable. #qwen4-exp

## Review Findings (2026-12-02 13:08)

> Scope: `review file Libraries/MLXLLM/Models/Qwen4ExpPLE.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:194` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:259` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:504` `reuse/reuse` — The cache write and speculative-snapshot block is written twice, once in `Qwen4ExpNGramEmbedding.callAsFunction` and again in `Qwen4ExpPLELayer.callAsFunction`. Both store the new slot values, then call `saveVerifyWindow` under `keepsSnapshots`. A fix to one copy, such as the snapshot condition or the state-row count, would have to be repeated in the other. This is a near-match that was not generalized into a shared helper. Add one helper that takes the cache, the slot-value pairs and the window pairs, and writes them. Have both `callAsFunction` methods call it, or have the embedding path expose its step so the layer writes its own slots and the snapshot.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:534` `reuse/reuse` — The EOS-token array is built the same way in two places, `MLXArray(Int32(eosTokenId)).asType(dtype)`. The conversion is repeated instead of being named once on the hasher or the embedding, so a change to the EOS dtype or conversion has to be made twice. Add a helper such as `eosArray(dtype:)` on `Qwen4ExpNGramHasher` and call it from both sites. `forward` can then drop its own copy and reach the hasher through `pleEmbedding.hasher`.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:547` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:599` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:646` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:650` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:661` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:662` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:666` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.

## Review Findings (2026-12-02 13:15)

> Scope: `review file Libraries/MLXLLM/Models/Qwen4ExpHyperConnection.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Libraries/MLXLLM/Models/Qwen4ExpHyperConnection.swift:119` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.

## Review Findings (2026-12-02 13:16)

> Scope: `review file Libraries/MLXLLM/Models/Qwen4ExpCheckpoint.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Libraries/MLXLLM/Models/Qwen4ExpCheckpoint.swift:143` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.

## Review Findings (2026-12-02 13:17)

> Scope: `review file Tests/MLXLMTests/Qwen4ExpPLETests.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/Qwen4ExpPLETests.swift:13` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpPLETests.swift:14` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpPLETests.swift:18` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpPLETests.swift:19` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.

## Review Findings (2026-12-02 13:20)

> Scope: `review file Tests/MLXLMTests/Qwen4ExpHyperConnectionTests.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/Qwen4ExpHyperConnectionTests.swift:98` `swift/naming-clarity` — The local `var h` abbreviates `hyper` to a single letter and is reassigned across the function body (lines 98-112). The rule forbids abbreviating to save characters, and a reader must trace `h` to learn it holds the hyper-connection streams. Rename `h` to `streams` (or `hyper`, matching the parameter name) throughout `opPath(_:_:ids:)`, so each use reads as the hyper-connection streams it carries.

## Review Findings (2026-12-02 19:49)

> Scope: `review sha efdeb61c..611b1b34` — reviewed the diffs only — lines this change added or modified, restricted to this card's files. Items are the distinct confirmed findings of 11 engine runs over the range.

> ⚠️ 1/14 review tasks failed in every run — results are INCOMPLETE. The failed task is the `duplication` validator on the batch of `Libraries/MLXLLM/Models/Qwen4Exp*.swift`, `Package.swift` and most `Tests/MLXLMTests/Qwen4Exp*` files ("fleet task response did not parse into findings").

- [x] `Libraries/MLXLLM/Models/Qwen4ExpCheckpoint.swift:138` `completeness/invariant-propagation` — mergeBlockInject only visits keys ending in `block_inject_weight.weight`, so a block inject that has `scales` or `biases` but no `weight` is never visited. Its parts are neither merged nor removed, and no linearPartMissing is thrown. That breaks the new contract that a part present on one side only is an error, not an unmerged tensor. Iterate over the block-inject prefixes instead of the `.weight` key. For example, collect the prefixes of every key ending in `block_inject_weight.<part>` for part in linearParts, then call mergeLinears for each so a one-sided block inject throws. Add a test where the block inject has only `scales` and the mix down has all parts, expecting linearPartMissing.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpCheckpoint.swift:138` `completeness/public-output-contract` — mergeBlockInject finds block injects only by their `block_inject_weight.weight` key. A block inject that has `scales` or `biases` but no `weight` is never visited, so its parts stay in the checkpoint unmerged and no linearPartMissing error is raised. The doc comment promises a throw whenever one side of a merge has a part the other lacks. Drive the merge from the stem of every `block_inject_weight.<part>` key (or from the union of both sides' parts), so that an inject part without its `weight` is either merged or reported with linearPartMissing. Add a test in which a quantized inject has `scales` and `biases` but no `weight`.
  - a63292eb: test blockInjectMergeRejectsABlockInjectWithoutItsWeight (scales only); it failed on 611b1b34 and passes now.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpPLE.swift:664` `swift/naming-clarity` — The splitmix64 shift constants `shift1`, `shift2` and `shift3` are named by ordinal, so each name states its position in the sequence but not what the shift does. Clarity over brevity requires a name that carries the role at the use site, and a reader of `mixed ^ (mixed >> shift2)` learns nothing from the number. Name each by its role in the mixing step, for example `xorShiftBeforeFirstMultiply`, `xorShiftBeforeSecondMultiply` and `finalXorShift`, or keep the ordinals and state in the doc comment that each is the reference's `>> 30`, `>> 27` and `>> 31` step. Use the same convention as `mix1` and `mix2` on the adjacent lines, which predate this change.
- [x] `Tests/MLXLMTests/Qwen4ExpPLETests.swift:22` `swift/naming-clarity` — `pleEmbedDim` abbreviates `embedding dimensions` to `Dim`. The rest of the code base spells this out as `embeddingDimensions` (for example the `embeddingDimensions:` argument of `Qwen4ExpNGramConfiguration` used on lines 33 and 58), so the name is both abbreviated and inconsistent with the API it feeds. Rename to `pleEmbeddingDimensions`, and keep the `ple_embed_dim` config key only in the doc comment.