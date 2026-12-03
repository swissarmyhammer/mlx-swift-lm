---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8s0kvwcapj315rr2drmnmdv
  text: Owned by foundationmodelscluster-a7 (FoundationModelsCluster ^5braqst), on a branch of mlx-swift-lm cut from stable after qwen4-exp-next and ^65ea10y. This session reviews and merges. Settled with a1 on 2026-12-01 as option 2. This mirror card is archived.
  timestamp: 2026-12-01T14:37:21.676606+00:00
- actor: claude-code
  id: 01m8s0m4e6b6xnfe1vwa2d9fsm
  text: 'FINAL (a1, 2026-12-01, after crossed messages): option 1. This session does the library side on branch drafter-feed-on-demand, after ^65ea10y. foundationmodelscluster-a7 does only the worker and transport side plus the 2-Mac numbers. Unarchived.'
  timestamp: 2026-12-01T14:37:30.438150+00:00
- actor: claude-code
  id: 01m8s21scc8bnk3j95xkajhs2p
  text: |-
    Code written on drafter-feed-on-demand as local commit e183682a (not pushed, not built: GPU hold). TDD deviation: production code was written before the tests ran, since nothing can build or run under the hold; RED/GREEN runs happen at "go".
    Design: protocol v6 (the app accepts 5...6). New op RemoteModelOp.decode(RemoteDecodeStep{cache, tokens, stepCount 1...64, sampling}) and reply .decoded(status, tokens). Optional RemoteDraftRound.sampling with reply .verified(status, drafts, targetTokens). RemoteSampling = temperature/topP/topK/minP/seed/suppressedTokens/drawIndex. Rank 0 rebuilds GenerateParameters.makeSampler() plus SuppressTokensProcessor, keeps a RemoteSamplingStream per handle, and skips randomState keys up to drawIndex, so seeded draws match the head. Rank identity comes from the entry point: handle() is the leader, apply(announcement:) is a follower. The announce carries the sampler (opcode 13; step count in word 9), and followers take each sampled token from RemoteDraftExchange.sampledToken (N-1 exchanges per op).
    Head: ClusterDecodeTokenIterator (8 steps per op, 1 while the cache awaits quantization, finalize trims the unconsumed fed tokens). It is selected in MTPSpeculation.makeTokenIterator (adapter path, generateTokens, generate) and ChatSession.defaultGeneration. ClusterMTPTokenIterator verifies on rank 0 when its batched one-draw verify applies.
    Agent-path processors (from the code): the FoundationModels adapter passes the default GenerationComponents. Penalties default to nil. The per-token logits consumers are SuppressTokensProcessor (a static mask, which rank 0 applies), ClosedReasoningEndProcessor (only for reasoning configs with masksEndDelimiterAfterClose, i.e. Flint; that stream stays on logits), and the sampler. Tool-call parsing, stop strings and EOS work on ids/text after sampling. So Qwen tool-call decode qualifies for the ids path.
  timestamp: 2026-12-01T15:02:26.444163+00:00
- actor: claude-code
  id: 01m8sgghzh222tws1kmfjbxsvr
  text: |-
    ### implement — changed
    - evidence: pushed drafter-feed-on-demand at 89449738 (e183682a + 89449738). All five bundles green and shard-check PASS (same run as ^65ea10y). ClusterDecodeTests cover: ids path == logits path for greedy, seeded and seeded top-p/top-k (on the hybrid model at 1 step per op, and on an attention-only target at 8 steps per op); MTP tokens and accepted drafts == logits path; ledger and follower offsets after an early stop (hybrid and attention-only); follow-up decode on the kept cache; log probabilities and app processors stay on logits; announce read-back.
    - Two fixes found by the tests: (1) the iterator now returns a token only once it is fed (TokenIterator semantics); before, ChatSession's cachedPromptTokenCount was one short of the local session. (2) An op runs several steps only when the cache can rewind them. The hybrid fixture's recurrent layer could not trim the overshoot ("worker trimmed 0 of 3").
    - LIMIT: qwen4_exp is hybrid (linear-attention layers), so it gets 1 step per op: no logits copy and no head-side sampling, but still one round trip per token. Multi-step on recurrent caches needs snapshot rewind of the decode steps, or stop ids on rank 0; that needs a new card.
    - TDD deviation: production code was written before the tests ran, because of the GPU hold.
    - next: review
  timestamp: 2026-12-01T19:15:10.449519+00:00
position_column: done
position_ordinal: ffffffa480
title: 'Cluster decode: sample on rank 0 and reply with token ids (no per-token logits copy or head sync) when the sampler allows'
---
Mirror of FoundationModelsCluster ^5braqst (foundationmodelscluster-a7). It goes to us because it edits Libraries/MLXLMCommon/Remote/ alongside ^65ea10y.
Today the head syncs every token (ClusterLanguageModel.tokenIDs asArray; RemoteKVCache.forward logits.array()), and the worker sends about 0.5 MB of full-vocab logits per step (RemoteCacheStatus.swift:227–233), with a full settle before it.
Plan:
- RemoteModelProtocol: a new logits scope or op that samples on rank 0, on device, and replies with token ids (plus anything the head needs for its ledger).
- RemoteModelExecutor: sampling on rank 0 with the same sampler semantics as the head (temperature, top-k, top-p, seed), so outputs match the head-sampled path.
- ClusterLanguageModel / ClusterMTPTokenIterator: take ids instead of logits.
- Keep the logits path for guided generation, head-side logit processors and logprobs.
- Optional: N decode steps per op, with rank 0 broadcasting each id so followers stay in step.
- Pipeline where possible, so there's no blocking sync per token.
MTP must keep matching sampled target tokens. Prompt-cache and ledger offsets stay exact. Keep the protocol backward-compatible or version it. a7 does any worker-loop or transport change in FoundationModelsCluster and the 2-Mac before and after numbers. #cluster #perf