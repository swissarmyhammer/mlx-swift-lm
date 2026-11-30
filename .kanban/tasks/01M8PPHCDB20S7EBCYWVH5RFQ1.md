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
position_column: review
position_ordinal: '8180'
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