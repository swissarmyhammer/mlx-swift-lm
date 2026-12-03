---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8w3zxp4n29bfqxfw1h9rap9
  text: |-
    Profile (branch cluster-v7-cost, single Mac, Release, in-process RemoteModelExecutor, random bf16 Qwen3.5 24 layers × 1024, 512-token prompt, greedy, 120 tokens, median of 3):

    | op shape | ms/token |
    |---|---|
    | 1 step/op, eval + item each step (v6 worker cost) | 3.89 |
    | 6 steps/op, eval + item each step (efdeb61c v7) | 3.80–3.84 |
    | 6 steps/op, pipelined (this branch) | 3.00 (−22%) |

    Findings:
    - pushStepCheckpoint already keeps references; no copy. 6-step v7 is not slower than 1-step locally, so the checkpoints cost about nothing.
    - The real per-step cost was the host sync: each step ran eval, then token.item, then a separate host all-sum (RemoteOpAnnouncement.sum → checkedEval) of the sampled token, before the CPU could build the next step's graph. GPU idles while the host builds each graph, and on 2 Macs each step pays one more blocking collective round trip. That is the round trip the op was meant to save, so the gain was about cancelled.
    - Fix: RemoteDraftExchange gets an array exchange. `.group` adds MLXDistributed.allSum to the graph of the next step, and `.alone` is the identity. The executor decode builds step i+1 while step i runs (asyncEval) and reads the tokens once at the end of the op. The drafter of rank 0 takes the step tokens in order after the op. The model state carries per step. No wire or protocol change: the collective is the same 2-word int32 all-sum, in the same order.
  timestamp: 2026-12-02T19:34:05.764977+00:00
- actor: claude-code
  id: 01m8wqky8pc08nxs7qayc7fg60
  text: 'Committed f2ad8e27 on branch cluster-v7-cost (efdeb61c..f2ad8e27) and pushed to origin. Bundles: MLXLMTests 1308 XCTest + 3202 Swift Testing (3 known issues that were already there), MLXGuidedGenerationTests 96, MLXFoundationModelsTests 779, CXGrammarTests 7, MLXHuggingFaceMacrosTests 11; all green. The review is for the coordinator to run in the main checkout. The verdict needs 2-Mac numbers: plain decode end to end on qwen4_exp at 15k and 60k, Inkling-2-Mini 2k plain, MTP+KV8 60k, and promptCacheReuse 55/55, each as A/B of efdeb61c vs f2ad8e27.'
  timestamp: 2026-12-03T01:17:04.662846+00:00
- actor: claude-code
  id: 01m8wtansqzp6rpmxnd10me3s4
  text: |-
    ### review — findings
    - evidence: review sha efdeb61c..f2ad8e27 — 3 findings (3 confirmed, 2 refuted, 0 failed): Libraries/MLXLMCommon/Remote/RemoteDraftExchange.swift:162, Libraries/MLXLMCommon/Remote/RemoteModelExecutor.swift:375, Tests/MLXLMTestSupport/InProcessRemoteModelWorker.swift:146. distributed-inference.md not reviewed (no validator matches).
    - next: fix the 3 reuse findings, then re-review; card also awaits 2-Mac numbers before done.
  timestamp: 2026-12-03T02:04:26.807052+00:00
- actor: claude-code
  id: 01m8wynhzg2q9ckc8575s0z84h
  text: |-
    ### review — clean
    - review — clean (code); awaiting 2-Mac numbers
    - evidence: review sha f2ad8e27..feb7627d — 0 findings (5 files reviewed, 0 not reviewed; 7 tasks attempted, 0 failed; 1 candidate refuted); all prior findings checked
    - next: stays in review until the 2-Mac measurements are run against the bar
  timestamp: 2026-12-03T03:20:17.648255+00:00
- actor: claude-code
  id: 01m8xgs7tyhewmy9q4svdj1hrj
  text: |-
    ### closed on 2-Mac evidence (foundationmodelscluster-a7); the pipelining change is rejected
    - The checkpoint cost was not real: pushStepCheckpoint keeps references and copies nothing. On the same mlx-swift (4256565), efdeb61c and ec0ab75a decode Inkling-2-Mini 2k plain at the same rate (83.3 vs 83.5 tok/s), so the "v7 −3%" came from the mlx-swift version difference, not from v7.
    - The pipelined decode op (cluster-v7-cost, f2ad8e27/feb7627d) measured: Inkling 2k plain 80.8 tok/s with it, 83.6 with it reverted (n=9, alternating; tokens identical). That is −3%. qwen4_exp plain gained only +1.5–1.8% decode rate with nothing measurable end to end, and MTP+KV8 gained 0 (MTP uses speculate rounds, not the .decode op).
    - Decision: the pipeline is reverted on the integration branch (1d684ccb) and does not go to stable. The branch cluster-v7-cost stays on origin as a record. v7 multi-step decode on stable is kept as is.
  timestamp: 2026-12-03T08:36:52.702468+00:00
position_column: done
position_ordinal: ffffffc080
title: 'Cluster v7: profile multi-step decode checkpoint cost against saved round trips (Inkling −3%, plain break-even)'
---
On stable efdeb61c, cluster-a7 measured on 2 Macs, greedy, 128 tokens:
- qwen4_exp plain decode end to end is break-even with v6 (ec0ab75a): 15k 9.95 → 10.05 s, 60k 41.49 → 41.83 s.
- Inkling-2-Mini 2k plain decode: 84.1 → 81.5 tok/s (−3%).
The earlier "+4–5%" was a promptTime artifact, now gone with the ramp (b47a082d).

So per-step `pushStepCheckpoint` (MambaCache and SpeculativeConvolutionCache) plus the extra eval cost about what the 5-of-6 saved round trips gain.

Profile one 6-step `.decode` op on a worker (Instruments or signposts): checkpoint copy/retain cost, eval boundaries per step, and whether checkpoints force extra evals or allocations. Options:
- checkpoints that retain array references without copying (slot writes already replace whole arrays);
- fewer evals per step;
- an adaptive stepsPerOp by context;
- or making v7 multi-step opt-in per model when it doesn't pay.

Bar: end-to-end plain decode beats ec0ab75a at 15k and 60k on qwen4_exp, and Inkling is no slower than v6. MTP+KV8 (the bench setting) must not regress. Multi-turn prompt caching must keep working (promptCacheReuse parity 55/55). #cluster #perf

## Review Findings (2026-12-02 20:02)

> Scope: `review sha efdeb61c..f2ad8e27` — reviewed the diffs only — lines this change added or modified. 4 file(s) reviewed, 1 not reviewed.

> 1 file(s) not reviewed — no validator matched:
> - `Libraries/MLXLMCommon/Documentation.docc/distributed-inference.md` — no validator matches this file

- [x] `Libraries/MLXLMCommon/Remote/RemoteDraftExchange.swift:162` `reuse/reuse` — `checkSampledToken` builds its error count with `values.first.map(Int.init) ?? -1` and then throws `draftWords(count:)`. This repeats the error construction already used in `drafts` (line 119, `words.first.map(Int.init) ?? -1`). The same count-from-first-word error is written twice in one file. Add a private static helper, such as `draftWordsError(_ words: [Int32])`, that builds the error from the first word, and call it from both `drafts` and `checkSampledToken`. — fixed in feb7627d: `draftWordsError(_:)` used by both.
- [x] `Libraries/MLXLMCommon/Remote/RemoteModelExecutor.swift:375` `reuse/reuse` — The decode loop re-implements the model-state keep that `settle` already does. `handles[id]?.state = executed.output.state?.withoutMTPExchange` is the same statement as the first line of `settle` (line 478). The duplicate has to change in step with it, so a later change to how the state is kept could reach one path and miss the other. Extract the one-line state keep into a private helper and call it from both `decode`'s loop (line 375) and `settle` (line 478). — fixed in feb7627d: `keepState(of:after:)` used by both.
- [x] `Tests/MLXLMTestSupport/InProcessRemoteModelWorker.swift:146` `reuse/reuse` — The follower array exchange repeats the zero-words fallback a second time, the same way as the rank-0 closure at line 135. It duplicates `RemoteDraftExchange.zeroWords(_:)`, so the zero-words construction now appears in two places within this file and once more in the production file. Use the shared zero-words helper here as well, once it is reachable from the test support (see the note on line 135). — fixed in feb7627d: `zeroWords(_:)` is now package and used by both closures; the same fix applies to the host zero words, `package zeroWordValues(_:)`, used by .alone, .group, `RemoteOpAnnouncement.exchange` and the test.
