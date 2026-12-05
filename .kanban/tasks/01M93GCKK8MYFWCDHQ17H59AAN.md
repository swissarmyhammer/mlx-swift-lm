---
assignees:
- claude-code
position_column: done
position_ordinal: ffffffc580
title: Register Qwen4-35B-A3B-affine8-mtp and -oQ3e-mtp with the 4-bit tokenizer
---
Two checkpoints, both registered with the 4-bit repo's tokenizer, as in 92f89be1.

1. mlx-community/Qwen4-35B-A3B-affine8-mtp at revision 493eceb3 goes first, for a single-Mac SWE-bench.
   - It keeps the HF layout, with the stacked experts (`experts.gate_up_proj` and `experts.down_proj`) quantized in place, plus their `.scales` and `.biases`.
   - The router gate is quantized: 75 vs 76 MTP tensors, with nothing missing.
   - The main sanitize must split the quantized parts. Share the MTP drafter's StackedExpertTensor via Qwen4ExpCheckpoint.splitStackedExperts.
2. mlx-community/Qwen4-35B-A3B-oQ3e-mtp at revision ef6dc3d4 follows. It is the small default profile.

For each: TDD, a GPU check (loads, MTP drafts), and a merge to stable. #qwen4-moe