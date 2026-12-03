---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8sp2t3jzqcw9hctp1vz6f0v
  text: |-
    ## Design (read-only review against origin/stable 89449738 + cluster-hybrid-probe 6799d0f2)

    ### Verdict
    Do (a), keep the stop-ids idea (b) out. (b) cannot be correct alone: most early stops are decided by the consumer after the tokens were fed (stop strings in the handler, tool-call handlers via `handler.onToken`/`additionalStopTokenIDs`, steering `requestsEarlyBoundary`, cancellation). Only a rewind covers them. (b) saves at most K-1 wasted GPU steps once per generation, needs a `RemoteDecodeStep` field, new announce words and a sentinel through the draft exchange, and the stop ids are built in the generation loop (`buildStopTokenIds` + handler), not in the iterator. Not worth a wire change now.

    I also looked at keeping one op-start checkpoint and replaying the taken tokens after a rewind. It costs less memory, but the replay runs as one multi-token forward. Its attention, MoE and GDN results are not bit-identical to one-token steps, and it adds a forward at the end of each turn. Rejected.

    ### Mechanism: step checkpoints on MambaCache (worker side, every rank)
    The verify snapshots (`keepsSnapshots`, `GatedDeltaDecodeKernel.Snapshots`) are the states after each token of ONE multi-token forward. A decode op is K separate one-token forwards, so the kernel slots don't apply. They don't need to: each step replaces `cache[slot]` with new arrays (`Qwen4Exp` linear layer sets `cache[convStateSlot]`/`cache[recurrentStateSlot]`; `Qwen4ExpPLE` sets its extra slots; the compiled decode assigns `cache[slot] = outputs[...]`). Holding the old array references is therefore an exact, zero-compute checkpoint.

    1. `Libraries/MLXLMCommon/ArraysCache.swift`, `MambaCache`: add a private `stepCheckpoints: StepCheckpoints?`, which holds `start: Position` and `states: [[MLXArray?]]`. Each entry holds every slot, so the PLE conv and n-gram slots are covered too.
       - `package func pushStepCheckpoint()` captures the current slots. It clears `speculative`, because the two kinds are exclusive.
       - `speculativeSlotCount` reports `checkpoints + 1` while step checkpoints exist.
       - `selectSpeculativeSlot(rollingBack:)` restores `states[count - r]` and sets `position = start.advanced(by: ...)`. No `contiguous` copy is needed: the arrays are standalone buffers. It then drops the checkpoints after the restored one.
       - `discardSpeculativeCheckpoint()` clears both kinds.
       - `copy()`, the state, saved prompt caches and `residentByteCount` exclude the checkpoints, as they exclude the verify slots.
       - Cap the depth at `GatedDeltaDecodeKernel.mostRewoundTokens` (5). Exclude `RewindableConvolutionCache`, as `rewindSpeculativeEntries` does.
    2. `Libraries/MLXLMCommon/Remote/RemoteModelExecutor.swift`, `decode(_:rank:)`: the first step discards as today. Before each step with index > 0, push a step checkpoint on every MambaCache leaf (`KVCacheTree.leaves`). `feed(...)` gains a flag so steps after the first do not call `discardSpeculativePromptCacheCheckpoints`. The `trim` op needs no change: `Self.rewind` → `trimPromptCache` returns 0 on a hybrid → `rewindSpeculativePromptCache` trims attention and selects the Mamba checkpoint. The checkpoints live until the next op, as verify slots do.
    3. `Libraries/MLXLMCommon/KVCache.swift`: no change beyond the docs of `rewindSpeculativePromptCache` (Mamba entries now select a verify slot or a decode-step checkpoint).
    4. Head side, `Libraries/MLXLMCommon/Remote/ClusterDecodeTokenIterator.swift`, `nextStepCount`: replace `remote.isTrimmable(after:)` with a new `remote.isDecodeRewindable(after: nextFeed.count + steps - 1)`, and clamp `steps` to the limit (do not fall back to 1). `finalizeGeneration` is unchanged. Its assertion `trimmed == discarded` now holds on a hybrid cache.

    ### Points checked
    - **Prompt-cache ledger:** the iterator still returns only fed tokens. `finalizeGeneration` trims `pending - taken` (≤ K-1), and the checkpoints cover exactly 1..K-1. The offset equals the ledger length on every rank, because followers run the same loop and push the same checkpoints.
    - **maxTokens:** already exact. `nextStepCount` clamps to `maxTokens - tokenCount`, and the held last token is never fed.
    - **Stop strings, tool calls, steering, cancellation:** covered by the rewind in `finalizeGeneration`. `stopTokenFedToCache` and `hasCachedLastToken` are unchanged.
    - **Grammar/guided generation and app logit processors:** `ClusterDecodeTokenIterator.make` already returns nil for them, so they keep the logits path at one round trip per token. Nothing changes for them; moving them to rank 0 would mean shipping the matcher.
    - **Memory (qwen4_exp, from the checkpoint config):** 36 GDN layers × 48 value heads × 128 × 128 float32 = 3 MiB/layer, which is 108 MiB per checkpoint on one Mac. With 2-rank TP (`Qwen4ExpTensorParallel` splits `linearValueHeads`) that is about 54 MiB per rank. At depth 5 (K = 6), the transient cost is about 270 MiB per rank, freed at the next op. That is below the 6-slot snapshot buffer that an MTP verify already allocates, so the peak does not grow. K = 8 would cost about 378 MiB per rank. Keep the cap a constant.
    - **Pipeline sharding caveat:** the status comes from rank 0's layers only. That is an existing limitation (`rewindLimit` has it too); qwen4_exp runs TP.

    ### Wire change (for the Cluster session)
    No new enum case. `RemoteModelOp`, `RemoteModelReply`, `RemoteRewindLimit`, `RemoteLogitsScope`, `RemoteDecodeStep`, `RemoteSampling` and the announce layout are all unchanged.
    - `RemoteModelProtocol.version`: 6 → 7. Add `decodeRewindVersion: Int32 = 7`. `oldestSupportedVersion` stays 5.
    - `RemoteCacheStatus`: new stored property `public let decodeRewindLimit: RemoteRewindLimit`. It is how many positions one decode op may append and still rewind all but its first. On a cache with no MambaCache leaf it equals `rewindLimit`; on a hybrid cache it is `min(attention limit, .within(depth + 1))`.
      - The memberwise init gains a trailing `decodeRewindLimit: RemoteRewindLimit? = nil` (nil means `rewindLimit`), so FMC's `FrameChannelTests` and `ForwardTokenCountTests` keep compiling.
      - Add a custom `init(from:)` using `decodeIfPresent` with fallback `rewindLimit`, so v5/v6 replies still decode.
      - `addingResidentBytes` and `init(describing:)` carry the field.
    - `RemoteModelCapabilities`: new computed `rewindsDecodeSteps` (`protocolVersion >= 7`), not on the wire. The head uses multi-step on a hybrid cache only when both this and the status allow it.
    - `RemoteKVCache`: new `isDecodeRewindable(after:)`, which reads the status.
    - FMC: `ClusterSession` requires an exact version match, so the app and the worker rebuild together. `ForwardTokenCount` is unchanged, because steps are still one-token forwards and `.decoded` still carries `stepCount` tokens. The worker memory budget should allow about +270 MiB per rank transient during plain decode.

    ### Tests to write first (MLXLMTests)
    1. `MambaCacheStepCheckpointTests` (new):
       - push N checkpoints, rewind r ∈ 1...N, and each slot's arrays and the offset equal a cache stepped N+1-r times (bitwise);
       - a rewind past the depth returns false and leaves the cache untouched;
       - `discardSpeculativeCheckpoint` clears the checkpoints;
       - `copy()` and `residentByteCount` exclude them;
       - a verify snapshot replaces the checkpoints, and the reverse.
    2. `ClusterDecodeTests`:
       - "a decode of several steps an op on a hybrid cache writes the tokens of the logits path" (all `Sampling`, `Qwen35MTPFixture().target`, followerCount 1), and assert that some `.decode` request has `stepCount > 1`;
       - extend the `TargetKind` ledger tests to assert multi-step ops ran on `.hybrid`;
       - "after an early stop the recurrent state of every rank equals a stream fed the prompt and the taken tokens": compare `layerCaches(of:)` MambaCache slots bitwise with a local cache;
       - "a v6 worker on a hybrid cache decodes one step per op".
    3. `RemoteCacheStatus` tests:
       - a hybrid status reports `.within(depth + 1)` and an attention-only one reports `rewindLimit`;
       - a status encoded without the key (PropertyList and JSON) decodes with the fallback.
    4. Run the `IntegrationTesting` Qwen3.8 cache suites (`Qwen35SessionPromptCacheTests` etc.) after the change.

    ### Expected gain
    Plain (non-MTP) cluster decode of qwen4_exp and Qwen 3.5 goes from 1 head round trip per token to 1 per 6 tokens (≈0.17/token, K = 6 at depth 5), or 1 per 8 at depth 7. The cost is at most 5 wasted steps at the end of each generation. The per-step draft-exchange all-sum between the ranks stays. MTP rounds are unaffected.
  timestamp: 2026-12-01T20:52:31.474222+00:00
- actor: claude-code
  id: 01m8spmj90hadmqjr6x7gsaew2
  text: |-
    Picked up on branch cluster-decode-rewind (from qwen4-exp-perf-integration ec0ab75a). Code and tests written per the design; NOT built yet (main session holds the GPU/build for a bench; waiting for "build go").

    Discoveries:
    - Every qwen4_exp / Qwen3.5 / PLE / compiled-decode step replaces cache slots (`cache[slot] = new`), never subscript-assigns into the slot array, so holding the old MLXArray refs is an exact checkpoint. Holding a ref also blocks MLX buffer donation, so no in-place reuse can corrupt a checkpoint.
    - `rewindSpeculativeEntries` walks TOP-LEVEL entries, not leaves. decodeRewindLimit therefore grants Mamba depth only for top-level MambaCache entries; a MambaCache nested in a CacheList falls under "others" (isTrimmable(after:) false -> .never -> 1 step), consistent with what the rewind can do.
    - Added `MambaCache.rewindingBySlots(_:)` to replace the repeated `as? MambaCache, !(is RewindableConvolutionCache)` test (KVCache.swift x2, status, executor push).
    - Head clamp: `nextStepCount` now takes the largest s in 2...steps whose positions the limit allows (no all-or-1 fallback). On a v6 worker the head reads `rewindLimit` (gate `rewindsDecodeSteps`), so a hybrid stays at 1 step/op.
    - Pre-existing gap (not in scope): `SpeculativeConvolutionCache.isTrimmable(after:)` reports its verify window, but `advance` drops the windows, so a multi-step decode op on such a cache (Inkling2 VLM only) could not rewind. Filed as a separate task.
  timestamp: 2026-12-01T21:02:13.280177+00:00
- actor: claude-code
  id: 01m8styem0r271ddpsd2fcqqfs
  text: 'RED verified (build go received): with pushStepCheckpoint a no-op, the head clamp on isTrimmable only, and decodeRewindLimit = rewindLimit, MLXLMTests failed exactly the new tests: MambaCacheStepCheckpointTests (14 issues), "a decode on a hybrid cache runs several steps an op", "before an early stop the stream ran ops of several steps" (.hybrid), and the hybrid decodeRewindLimit status test. 3116 Swift Testing + 1308 XCTest, no other failures. The token-equality, recurrent-state and v6 tests pass under the stub as expected (1 step/op is trivially exact); they guard the GREEN behavior. Stubs reverted; GREEN run of all five bundles in progress.'
  timestamp: 2026-12-01T22:17:31.520067+00:00
- actor: claude-code
  id: 01m8swr235xn7z7tqt3synhjk8
  text: 'GREEN run 1: every new test passed. CXGrammar (7), GuidedGeneration (96) and HuggingFaceMacros were green. Three older tests failed because they assumed one cluster op per token on the hybrid fixture. With 6 steps per op, 16 tokens now take about 4 decode ops, so their failure budget was never reached: MLXLMTests "a forward that fails mid-decode cancels the generation" (failOps after 3 + 4), and in MLXFoundationModelsTests, ClusterExecutorTests aResponseWhoseForwardLosesAMemberThrowsTheLoss and aStreamWhoseForwardLosesAMemberThrowsTheLossAfterItsSnapshots (forwardsBeforeLoss = 8). The budgets now count ops: the decode op that carries the prompt plus one op of several steps succeed, and the next decode op fails in the middle of the answer. Qwen35 has preparesEveryPrompt false and the prompt fits one op, so no prefill forward comes first. The assertions are unchanged. Re-running both bundles.'
  timestamp: 2026-12-01T22:48:59.237228+00:00
- actor: claude-code
  id: 01m8szhgenc75fp3n0g2v9a9b7
  text: |-
    ### implement — changed
    - evidence: commit 3dfe25af on origin/cluster-decode-rewind (pushed; stable untouched). 13 files changed: ArraysCache.swift, KVCache.swift, Remote/{ClusterDecodeTokenIterator,RemoteCacheStatus,RemoteKVCache,RemoteModelExecutor,RemoteModelProtocol}.swift, distributed-inference.md, new MambaCacheStepCheckpointTests and RemoteCacheStatusDecodeRewindTests, ClusterDecodeTests, ClusterLanguageModelTests, ClusterExecutorTests.
    - tests: MLXLMTests 3116 Swift Testing tests passed with 3 known issues (ToolTests, AttentionKernelToleranceTests) + 1308 XCTest, 0 failures; MLXFoundationModelsTests 779 passed; MLXGuidedGenerationTests 96 passed; CXGrammarTests 7 passed; MLXHuggingFaceMacrosTests 0 failures. MLX_METAL_FAST_SYNCH=1 scripts/shard-check.sh --tiny qwen4_exp: PASS for teacher-forced, announce and eval-order.
    - test budgets: ClusterLanguageModelTests "a forward that fails mid-decode" failOps went from 3+4 to 3+1 decode ops. ClusterExecutorTests response/stream member loss went from 8 forwards to the measured prompt forwards + 2 decode ops. The guided schema loss test keeps forwardsBeforeLoss = 8 (logits path, unaffected). No assertion or tolerance changed.
    - next: IntegrationTesting Qwen3.8 prompt-cache suites were not run (they need the real checkpoint); the FoundationModelsCluster side must be on v7 before stable; /review.
  timestamp: 2026-12-01T23:37:50.293118+00:00
- actor: claude-code
  id: 01m8t7fvr1bakx3gqh7fkw0z3x
  text: |-
    TTFT follow-up (cluster-a7 measured promptTime +0.21 s at 15k and +0.5 s at 60k on v7 vs ec0ab75a). Cause confirmed: GenerationTiming.promptTime = prefill + the wait for the first next(). On v7 the first next() ran a decode op of 6 steps (8 on attention-only), and an op returns its tokens together. Fix: in nextStepCount, `guard tokenCount > 0` makes the op that feeds the first token run 1 step. Later ops are unchanged, and pending and the finalize rewind are untouched. I did not ramp after other 1-step ops: those are maxTokens clamps or quantization waits, so ramping after them only adds round trips.

    Second-cause check of the v7 diff between the last prefill forward and the first token:
    - The first step of an op pushes no checkpoint.
    - The status after each op adds one RemoteRewindLimit binary search over the non-recurrent layers. That is CPU-only, about 31 isTrimmable(after:) probes per layer at most, so microseconds.
    - The head clamp evaluates at most 7 predicates.
    None of this is near 0.2 s, so the 6-step first op is the only cause.

    New tests in ClusterDecodeTests: "the op that gives the first token runs one step" for both TargetKinds (RED before the fix: [1,6] on hybrid and [1,8] on attention-only), and "the op after the first token on a hybrid cache runs every step its checkpoints rewind" (== 6, a guard that the ramp keeps the speedup). The budgets of the two op-counting loss tests each go up by one for the extra 1-step op: ClusterLanguageModelTests decodeOpsAfterThePrompt 1 → 2, ClusterExecutorTests decodeOpsBeforeLoss 2 → 3. Their assertions are unchanged.

    Branch rebased onto origin/qwen4-exp-wave2 317d659c, which already merged 3dfe25af. Local commit b47a082d. NOT built, run or pushed: waiting for BUILD GO. At BUILD GO: show RED by removing the guard, then GREEN, all 5 bundles, shard-check, push.
  timestamp: 2026-12-02T01:56:44.929827+00:00
- actor: claude-code
  id: 01m8t8415tr9bjfk8480qp46xv
  text: 'Ramp fix b47a082d RED/GREEN (BUILD GO). RED, guard `tokenCount > 0` removed, ClusterDecodeTests 22 tests: "the op that gives the first token runs one step" failed with step counts [1, 6] (hybrid) vs [1, 1] expected, and on attentionOnly too. "the op after the first token on a hybrid cache runs every step its checkpoints rewind" failed with .first → nil: without the ramp the 5 taken tokens come from only 2 ops, so there is no third op. GREEN, guard restored: 22/22 pass. Discovery: `xcrun xctest -XCTest "MLXLMTests.<SuiteType>" <bundle>` filters Swift Testing suites too, so a single suite runs in seconds.'
  timestamp: 2026-12-02T02:07:45.850073+00:00
- actor: claude-code
  id: 01m8ta978btfnsj4dhpkn6yhzv
  text: |-
    ### implement — changed (ramp + rebase)
    - evidence: origin/cluster-decode-rewind is at efdeb61c (b47a082d is the ramp; efdeb61c is ^qsv6hfe), on qwen4-exp-wave2 317d659c, fast-forward from 3dfe25af. All 5 bundles are green: MLXLMTests 3198 Swift Testing tests passed with 3 known issues (ToolTests, AttentionKernelToleranceTests) + 1308 XCTest, 0 failures; FMC 779, Guided 96, CXGrammar 7, Macros 0 failures. shard-check --tiny qwen4_exp: 3/3 PASS. The updated loss budgets (decodeOpsAfterThePrompt 2, decodeOpsBeforeLoss 3) pass.
    - next: /review; cluster-a7 to re-measure promptTime.
  timestamp: 2026-12-02T02:45:33.067380+00:00
position_column: done
position_ordinal: ffffffab80
title: 'Cluster decode: several steps per op on a recurrent (hybrid) cache'
---
Follow-up to ^eskc1a4. ClusterDecodeTokenIterator runs several decode steps per op only when the cache can rewind the steps the consumer may not take. qwen4_exp and Qwen 3.5 have recurrent layers, which cannot trim, so they decode one step per op: no logits copy, but still one head round trip per token. Options: keep the recurrent snapshot slots across the steps of a decode op (as a verify does with mtpVerifyKeepsSnapshotsKey), so finalize can rewind the overshoot; or send the stop token ids to rank 0, so it ends the op at EOS (this does not cover text stop strings). The prompt-cache ledger must stay exact. Test on the hybrid fixture: an early stop after a multi-step op leaves the cache at prompt + taken tokens on every rank. #cluster #perf