---
position_column: todo
position_ordinal: '80'
title: qwen4_exp worker hits the Metal buffer-count limit (499000) after ~400 cluster agent calls on 1d684ccb
---
The 2-Mac bench cluster24n (Qwen3.8-Flash-Next-4bit + own MTP + kvBits 8; fmcluster-worker on mlx-swift-lm 1d684ccb, mlx-swift 4256565, Cluster 556b866) lost its m5u1 worker at 2026-12-03 07:26:40 CST with:

MLX/ErrorHandler.swift:345: Fatal error: [metal::malloc] Resource limit (499000) exceeded. (mlx-c transforms.cpp:15)

- The run began at 06:02. The crash came after 387 generation calls with prompt-cache reuse, at 50k-63k context. The last call: 63360 in, 62117 cached, 1144 out.
- 499000 is the Metal limit on live buffers, not on bytes, so buffers are leaking or piling up per call or per step.
- Suspects: what efdeb61c..1d684ccb added per step (the top-k kernel, MLXArray.arange index ranges, KV cache masks, decode checkpoints) or a cache that keeps old arrays alive.
- Single-call A/B runs miss it; it needs hundreds of calls on one cache.

Repro: one worker process, a few hundred MTP+KV8 generation calls with prompt-cache reuse at 50-60k. Log the MLX active buffer count every call and find what grows.
Done when: the fix is test-first, a long-run test shows a flat buffer count, and it is on stable.
Evidence: FoundationModelsACPAgent bench/run.cluster24n.log and bench/preds.cluster24n.telemetry.jsonl. #bug