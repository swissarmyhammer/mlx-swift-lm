---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8w4022zdx5j5rrg6kp72b1d
  text: |-
    I read the ec0ab75a..efdeb61c diff of the prefill / first-token path:
    - The client path is unchanged. prepare, feedingAllButTheLastChunk and the 1-step first op are identical; nextStepCount already returned 1 for a hybrid cache at ec0ab75a.
    - A 1024-token prefill chunk past the budget still takes MLX SDPA with the indexer mask array. VerifyAttentionKernel runs 2–8 queries only, and DecodeAttentionKernel runs 1 query only.
    - The qwen4_exp prefill changes that remain are the MoE router (argPartition(-logits,kth:K-1) → chainRouterTopK ascending) and the shared-expert gate/up fusion. A prefill keeps the separate matmuls, on views of the fused storage.

    I ran a single-Mac A/B (Release) at real widths: qwen4_exp with 4 layers (hidden 2560, 512×640 experts top-10, QSA budget 2048, 4-bit/8-bit as the checkpoint), a 12288-token prefill in 1024-token chunks, interleaved, 3 runs each, total ms:
    - new (efdeb61c): 627.2
    - old router: 625.0
    - unfused shared expert: 626.1
    - old router + unfused (= ec0ab75a model): 626.5
    - per past-budget chunk: 53.2–53.5 ms in every configuration.

    Conclusion: no prefill compute regression on one Mac (±0.3%, noise). The first prefill in a fresh process cost +820 ms (1444 vs 627 ms) for kernel JIT and warm-up. If any of the cluster TTFT runs was the first in its worker process, that dominates a 0.1–0.4 s delta. The remaining suspects are cluster-only: per-op collectives or transport.
  timestamp: 2026-12-02T19:34:10.271760+00:00
- actor: claude-code
  id: 01m8wqm1eegwqsxqxs9z35dtf6
  text: 'No code change for this card. Reading the diff and the single-Mac A/B find no prefill cause; details in the comment above. The verdict needs a 2-Mac A/B of ec0ab75a vs efdeb61c (and f2ad8e27), qwen4_exp plain, 15k and 60k: 5+ runs each, after one discarded warm-up generation in the same worker process, alternating shas, and recording promptTime and the per-forward-op worker time if the logs have it. If the delta is gone after warm-up, it was first-use kernel JIT plus noise, and the card can close with that evidence.'
  timestamp: 2026-12-03T01:17:07.918788+00:00
- actor: claude-code
  id: 01m8xf0kttse0q0rk992dt39y0
  text: |-
    ### closed on 2-Mac evidence (foundationmodelscluster-a7), no code change
    qwen4_exp plain greedy, promptTime after one discarded warm-up per fresh worker process, n=6 per sha, all on mlx-swift 4256565:
    - 15k: ec0ab75a 7.51 s, efdeb61c 7.52 s, 424211cc 7.41 s
    - 60k: ec0ab75a 38.23 s, efdeb61c 38.19 s, 424211cc 35.95 s
    The +0.13/+0.37 s delta does not survive warm-up on the same mlx-swift (−0.01 to +0.01 s); it came from the mlx-swift difference plus first-run warm-up (warm-up runs read 0.1–0.4 s slower). The integration branch 424211cc lowers TTFT by 0.1 s at 15k and 2.2 s at 60k.
  timestamp: 2026-12-03T08:05:57.210358+00:00
position_column: done
position_ordinal: ffffffbf80
title: 'qwen4_exp: residual TTFT +0.13 s (15k) / +0.37 s (60k) since ec0ab75a on the 2-Mac cluster'
---
cluster-a7 measured TTFT (GenerateCompletionInfo.promptTime) on 2 Macs, 3 runs each:

| context | ec0ab75a | 317d659c (wave2 + v7) | efdeb61c (+ 1-step first op) |
|---|---|---|---|
| 15k | 7.36 s | 7.57 s | 7.49 s |
| 60k | 37.62 s | 38.1 s | 37.99 s |

The first-op ramp removed the multi-step part. The rest appears in 317d659c too, and v7 does not touch the prefill forwards, so the likely sources are wave 2 prefill changes:
- moe-fusions: the router order on 20-row prefill (single-Mac profile showed prefill T=20 −0.7%, faster; so check at real chunk sizes);
- bf16-attention prefill route or mask handling;
- RoPE in trace (decode/verify only).

Bisect on the cluster by building ec0ab75a + each wave-2 branch alone, prefill only at 60k, or single-Mac with a 60k prefill profile in Release. Fix or accept with evidence. Multi-turn prompt caching must keep working. #qwen4-exp #perf