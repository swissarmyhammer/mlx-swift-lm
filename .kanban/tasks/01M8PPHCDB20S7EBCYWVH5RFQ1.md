---
assignees:
- claude-code
position_column: todo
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