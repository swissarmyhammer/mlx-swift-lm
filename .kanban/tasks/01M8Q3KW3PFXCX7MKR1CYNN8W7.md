---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8q3s0jtxe2p7g7h9whjzsxq
  text: 'From foundationmodelscluster-a7 (2026-11-30): DrafterFamily.qwen4Exp landed on FoundationModelsCluster main as 67dd911, against stable 1f39944c. JACCL cannot run 2 ranks on one Mac: it needs an RDMA device per peer, which is the Thunderbolt link rdma_en5 (m5u1) ↔ rdma_en6 (m5u2), and there is no loopback. So the minimal repro must run on m5u1 + m5u2, and needs foundationmodelsacpagent-a1''s go-ahead for the Macs. Shape to build: an executable (or a tiny shard-check model) that takes the same MLX_IBV_DEVICES matrix the worker gets, alternates GPU work with a bf16 all_sum on both ranks with MLX_METAL_FAST_SYNCH=1, and loops until it wedges (with a deadline). Cluster-a7 runs it through fmcluster-dev over SSH. Variants: GPU work between the collectives as qwen4_exp does per layer (two all-sums per layer, float32 → bf16 casts next to the MoE all-sum), versus one all-sum per layer as in qwen3_5.'
  timestamp: 2026-11-30T20:54:07.194824+00:00
- actor: claude-code
  id: 01m8rrwb19qdh6yp26t56z71sm
  text: |-
    2026-12-01, fast synch stays always on (the user's decision, via a1). Findings:
    - qwen4_exp's collective layout matches qwen3_5, with no CPU-stream ops. The one structural difference is the PLE all-sum's input: a `depends` op that encodes no kernel.
    - In mlx 523e17288, gpu::eval commits before maybe_update_fence. So a fence_update can land in an encoder with no registered outputs: one that follows a commit, or one after a no-kernel producer such as `depends`. #4689's wait_in_flight then doesn't order a later spin-wait after that encoder. This is a hypothesis.
    - Probe (Tests/MLXLMTests/FastSynchFenceProbe.swift, not committed): on one Mac, GPU → depends → CPU op → GPU, fast synch on, ops/buffer 1/2/7/50, 2000 steps: no hang.
    - The vendored mlx has #4552 and #4689. It lacks #4882 (atomic task count), but the old count is mutex-guarded.
    - Experiment branch fast-synch-ple-kernel b2240ce0 (depends × 1) is sent to cluster-a7 for the 2-Mac test. Also requested: full symbolicated stacks, plus the MLX_MAX_OPS_PER_BUFFER=2 and =1000 variants.
  timestamp: 2026-12-01T12:22:10.729891+00:00
- actor: claude-code
  id: 01m8rs9vwfc37wnrvzpm8rya91
  text: 'Root cause (foundationmodelscluster-a7, 2026-12-01): a second GPU stream, not the PLE `depends`. In the router, `gate(x.asType(.float32))` goes through QuantizedLinear → C++ quantized_matmul, which calls astype(x, dtype) with no stream. That falls back to the thread-local default_stream(gpu), and on the worker''s cooperative threads that is a new stream. Fences between GPU streams 1 and 2 then deadlock through the CPU fence under fast synch; a fence dump shows 3 streams. Upstream fixed it in 303763f1a "Fix C++ op implementations missing stream arg (#4746)", which our mlx 523e17288 lacks; mlx-db is cherry-picking it. No model change is needed. The fast-synch-ple-kernel experiment branch and the probe are deleted. Remaining here: bump the mlx-swift pin on stable once mlx-db''s cherry-pick lands, run the five bundles, and have a7 re-run the 2-Mac test with fast synch on.'
  timestamp: 2026-12-01T12:29:33.967167+00:00
- actor: claude-code
  id: 01m8rsskg70t1gqnm1dg2ge7g8
  text: 'Resolved on the cluster side (a7, 2026-12-01): FoundationModelsCluster 4b309c3 pins each worker thread''s MLX default streams (ThreadStreams.pin()). With stable 1f39944c and unpatched mlx, 2-Mac qwen4_exp with fast synch on: greedy 5×512 tokens at 21.8 ms/token; MTP 17/17 accepted at 98–104 tok/s. No mlx-swift-lm change was needed. The mlx-swift pin bump for #4746 is a separate card.'
  timestamp: 2026-12-01T12:38:09.671321+00:00
position_column: done
position_ordinal: ffffff9980
title: qwen4_exp 2-Mac decode hangs with MLX_METAL_FAST_SYNCH=1 (JACCL all_sum vs GPU fence)
---
Mirror of FoundationModelsCluster ^5kb1ev1 (foundationmodelscluster-a7). On mlx-swift-lm a59790d2, 2 Macs (m5u1 + m5u2, JACCL mesh, worker 5d14119, mlx-swift e0150ab), Qwen3.8-Flash-Next-4bit-mtp:
- Fast synch OFF: plain greedy runs 64 steps × 2, correct output at 26.4 tok/s; MTP accepts 17/17 drafts at 55–68 tok/s. Fine.
- Fast synch ON (MLX_METAL_FAST_SYNCH=1, the cluster default): 3 of 3 runs hung in decode, after 2, 1 and 23 tokens. One rank's stream thread is in jaccl MeshGroup::all_sum (all_reduce<bfloat16, SumOp>), the other in FenceImpl::cpu_value (fence.cpp:113) waiting on a GPU fence. Which rank was which varied. qwen3_5/3_8 and inkling2 run fine with fast synch on.
Tiny repro attempt (2026-11-30): scripts/shard-check.sh --tiny qwen4_exp with MLX_METAL_FAST_SYNCH=1 on both ranks, SHARD_CHECK_DECODE_STEPS=64, 3 runs: all PASS (teacher-forced and announce, 65/65 steps). That uses the localhost ring backend, not JACCL, at tiny sizes, so it does not reproduce.
Leads: qwen4_exp has more collectives per token than qwen3_5, which means more GPU→CPU→GPU fence crossings: per layer, the attention/GDN all-sum and the MoE all-sum, plus the PLE all-sum on layer 1. The float32-routing MoE adds a dtype change next to the all-sum. Ideas: count the collectives and fences per decode step against qwen3_5; try JACCL on 2 processes on one Mac if the worker supports it; build an MLX-level minimal repro (alternating GPU work and bf16 all_sum under fast synch); check whether the mlx-swift e0150ab fence code has a known fast-synch race fixed upstream.
Until this is fixed, the cluster bench runs with fast synch off. #qwen4-exp #cluster