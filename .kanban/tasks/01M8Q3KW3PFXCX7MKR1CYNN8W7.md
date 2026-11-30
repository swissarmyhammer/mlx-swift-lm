---
assignees:
- claude-code
position_column: todo
position_ordinal: '8380'
title: qwen4_exp 2-Mac decode hangs with MLX_METAL_FAST_SYNCH=1 (JACCL all_sum vs GPU fence)
---
Mirror of FoundationModelsCluster ^5kb1ev1 (foundationmodelscluster-a7). On mlx-swift-lm a59790d2, 2 Macs (m5u1 + m5u2, JACCL mesh, worker 5d14119, mlx-swift e0150ab), Qwen3.8-Flash-Next-4bit-mtp:
- Fast synch OFF: plain greedy runs 64 steps × 2, correct output at 26.4 tok/s; MTP accepts 17/17 drafts at 55–68 tok/s. Fine.
- Fast synch ON (MLX_METAL_FAST_SYNCH=1, the cluster default): 3 of 3 runs hung in decode, after 2, 1 and 23 tokens. One rank's stream thread is in jaccl MeshGroup::all_sum (all_reduce<bfloat16, SumOp>), the other in FenceImpl::cpu_value (fence.cpp:113) waiting on a GPU fence. Which rank was which varied. qwen3_5/3_8 and inkling2 run fine with fast synch on.
Tiny repro attempt (2026-11-30): scripts/shard-check.sh --tiny qwen4_exp with MLX_METAL_FAST_SYNCH=1 on both ranks, SHARD_CHECK_DECODE_STEPS=64, 3 runs: all PASS (teacher-forced and announce, 65/65 steps). That uses the localhost ring backend, not JACCL, at tiny sizes, so it does not reproduce.
Leads: qwen4_exp has more collectives per token than qwen3_5, which means more GPU→CPU→GPU fence crossings: per layer, the attention/GDN all-sum and the MoE all-sum, plus the PLE all-sum on layer 1. The float32-routing MoE adds a dtype change next to the all-sum. Ideas: count the collectives and fences per decode step against qwen3_5; try JACCL on 2 processes on one Mac if the worker supports it; build an MLX-level minimal repro (alternating GPU work and bf16 all_sum under fast synch); check whether the mlx-swift e0150ab fence code has a known fast-synch race fixed upstream.
Until this is fixed, the cluster bench runs with fast synch off. #qwen4-exp #cluster