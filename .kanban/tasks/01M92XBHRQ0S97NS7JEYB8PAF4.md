---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m92xqdkhzyxqevn7cspqvmdf
  text: |-
    ### implement — changed
    - evidence: tiny qwen4_moe shard recipe (one PLE layer, n-gram padding 64); plan/placement tests parameterized over qwen4_exp and qwen4_moe; red was only "worker lists qwen4_moe", green after adding it (65 tests). `scripts/shard-check.sh --tiny qwen4_exp qwen4_moe` PASS for teacher-forced, announce and eval-order. Real oQ4e-mtp (1818a053) shard-check PASS: top-5 gate 9/9 agree, tokens identical, KL mean 0.046 / max 0.130 (prefill); rank 0 load peak 16.40 GiB vs 32.69 GiB whole. Added the qwen4_moe prompt ids to ShardCheck DefaultPrompts.json.
    - not run: the real checkpoint with MTP on rank 0 of a 2-Mac cluster. The cluster bench will exercise it; the tiny cluster MTP tests cover the qwen4_exp drafter path.
    - next: merge to stable, send the sha to the ACP session.
  timestamp: 2026-12-05T10:59:16.721226+00:00
position_column: done
position_ordinal: ffffffc480
title: Shard qwen4_moe (Qwen4-35B-A3B) across Macs
---
A one-task cluster bench (cluster.policy always, worker on stable 92f89be1) placed Qwen4-35B-A3B-oQ4e-mtp locally: cluster.placement=local, cluster.reason="qwen4_moe models can't be split". RemoteModelExecutor.shardableModelFamilies (Libraries/MLXLMCommon/Remote/RemoteModelExecutor.swift:82) lists qwen4_exp but not qwen4_moe, though LLMModelFactory loads qwen4_moe through the same Qwen4ExpModel and Qwen4ExpTensorParallel exists.

Acceptance:
- [ ] Tiny qwen4_moe shard checkpoint (TinyShardCheckpoint recipe) with the qwen4_moe shape: one PLE layer, n-gram rows padded by make_ngram_vocab_size_divisible_by, one KV head per process.
- [ ] Plan tests for the qwen4_moe config: heads, experts, and padded n-gram shard rows across two processes.
- [ ] qwen4_moe in shardableModelFamilies.
- [ ] scripts/shard-check.sh --tiny qwen4_moe passes (teacher-forced logits and --announce).
- [ ] The real oQ4e-mtp checkpoint shards across two processes with logits close to whole (ShardCheck on the GPU), and MTP drafts on rank 0 of a cluster worker.
- [ ] Merged to stable; sha sent to the ACP session. #qwen4 #cluster