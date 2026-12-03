---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8yfinish0pickup000000001
  text: 'Picked up by /finish (single-task). Moved to `doing`. Note: the sah kanban MCP in this session is bound to FoundationModelsACPAgent, so this board is edited through its .md file.'
  timestamp: 2026-12-03T14:00:00+00:00
- actor: claude-code
  id: 01m8yimpl0research00000001
  text: |-
    Research and measurements (implement agent, no fix yet):
    - No buffer-count API: `num_resources_` is private in mlx `MetalAllocator` (allocator.h), and neither mlx-c nor mlx-swift `Memory` exposes it. It counts cached buffers too, but malloc releases the whole cache before it throws, so the 499000 limit means live buffers. The closest public measure is `Memory.activeMemory` after `Memory.clearCache()`.
    - cluster24f (mlx-swift-lm efdeb61c, same Router cd165b60 and Extras) ran 1424 generation calls without this crash; between the two builds Cluster changed only 9da142a (follower announcement error) and mlx-swift only an xcconfig. So the cause is in mlx-swift-lm efdeb61c..1d684ccb. `Libraries/MLXLMCommon/Remote/` is unchanged in that range; the changes are in the Qwen4Exp* model files (top-k kernel, float32 pooled blocks, left-padding carrier, arange ranges, refactors).
    - In-process probes (InProcessRemoteModelWorker, kvBits 8, prompt-cache reuse by copying a prefix cache each call) stay flat within about 1 KB of active memory: (1) the tiny fixture, MTP, 40 calls; (2) real widths over 4 layers on random weights (indexer budget 2048, a 2600-token prefix past the budget, so the top-k kernel runs), with and without MTP, 20 calls of 128 tokens each; (3) the same with one rank's head shares (12 q, 1 kv, 8/24 GDN heads).
    - Not covered yet: the tensor-parallel model with real distributed all-sums, real draft acceptance (partial accepts; the random drafter is rejected every round), contexts of 50k-64k, and the head's prompt-cache templates and checkpoints. This Mac has 96 GiB and the checkpoint is 105 GB, so the whole real model cannot run here.
    - Timing: the last logged call ended 13:26:37.5Z and the crash came at 13:26:40, in the next call at about 64.5k context (16k indexer blocks). A one-call spike at a context threshold fits the evidence as well as a slow leak; the evidence does not yet tell them apart.
    - Blocker: a second agent session is editing Tests/MLXLMTests/Qwen4ExpClusterBufferGrowthTests.swift in this same checkout (it replaced this agent's probe at 07:45). This agent stopped so the two do not overwrite each other.
  timestamp: 2026-12-03T13:50:00+00:00
- actor: claude-code
  id: 01m8yimpl0steprecord000001
  text: |-
    ### implement — stuck
    - evidence: no root cause yet; in-process probes flat (see the comment above); a second session writes the same test file in this checkout
    - next: the orchestrator picks one agent for this card; that agent probes the TP-sharded path, real acceptance and 50k-64k contexts
  timestamp: 2026-12-03T13:50:30+00:00
- actor: claude-code
  id: 01m8yfinish0ledger00000001
  text: |-
    ### finish iteration 1 — stuck
    - implement: stuck — no root cause yet; in-process probes flat over 20-40 calls; no buffer-count API (num_resources_ private in MetalAllocator); cause narrowed to efdeb61c..1d684ccb Qwen4Exp* files (cluster24f at efdeb61c made 1424 calls with no crash)
    - test: not run
    - commit: none (the untracked Tests/MLXLMTests/Qwen4ExpClusterBufferGrowthTests.swift is the peer session's version; left uncommitted)
    - review: not run
    - blocker: a second session (mlx-swift-lm-7b) edits this card's test file in the same checkout. Asked it by cross-session message whether it owns the card. One owner must be chosen before work continues.
  timestamp: 2026-12-03T13:50:00+00:00
- actor: claude-code
  id: 01m8y3rvrmdhjvse79p7aab3c8
  text: |-
    Research so far (implement session 2):
    - Not a pure single-call spike at ~64k: in the same worker process (cluster24n), calls at 65-104k context ran fine before the crash (e.g. #284 104151 in at 13:02Z). The crash call was 63360 in after a run of 47-60k calls.
    - cluster24f (efdeb61c) ran 1424 calls / 1.35M out tokens in ONE worker process (one "loaded the MTP drafter" line) with no crash; mlx-swift e446eceb->4256565 is .gitignore/xcconfig only (same mlx 582a060, mlx-c a26f2d5); Cluster 9d9b8e1->556b866 only touches ForwardTokenCount/Serve error recording; Router unchanged (cd165b60). So the regression is in the mlx-swift-lm window efdeb61c..1d684ccb (Qwen4Exp* only; Remote/* unchanged after the cluster-v7-cost revert).
    - MLX allocator detail (allocator.cpp malloc): num_resources_ counts live AND cached buffers. At the limit it calls release_cached_buffers(mem_required - gc_limit_): below the gc limit the size_t underflow clears the whole cache, but when the byte cache is at the gc limit (the normal state of a long-running worker) it frees only the byte excess, so cached buffers count toward the crash too.
    - New test tool: Tests/MLXLMTestSupport/MetalBufferCensus.swift swizzles -[MTLDevice/MTLHeap newBufferWithLength:options:] and tracks dealloc via an associated object, so a test can read the exact live MTLBuffer count (= MLX live + cached buffers, excluding mmapped weights). Verified it tracks (tiny fixture: ~600 with cache, ~490 live after clearCache).
    - Probes (tiny fixture, local+cluster, MTP(min draft prob 0, some accepted)+plain, KV8, copy-per-call and one extended cache over 30 calls): activeMemory residual flat. Real-width single attention layer (12 q heads/1 kv/256, indexer 4x128, budget 2048), KV8 and bf16, 8k context, 400 mixed decode/verify steps: live count flat (23/27). Growing-context prefill probe: cached buffers grow ~5 per 64 tokens per layer but they are 0.5-64 MB buffers (cannot reach 499k under byte pressure).
  timestamp: 2026-12-03T14:08:43.284632+00:00
- actor: claude-code
  id: 01m8y4em8b7gnjgjhm8e32r099
  text: |-
    ROOT CAUSE found with MetalBufferCensus (live MTLBuffers after Memory.clearCache):
    - Tiny qwen4_exp fixture, kvBits 8, one cache extended call after call (as the prompt cache extends a session): cluster MTP grew 1051 -> 6784 live buffers over 25 calls (~+225/call of 51 tokens); cluster plain 566 -> 1940 (~+52/call); local stayed flat (~460/524). Copy-per-call from a fixed prefix stays flat, so the growth is held per cache lineage (handle), not globally.
    - Executor-level (RemoteModelExecutor ops directly): forward/decode1/decode4+trim/quantize all grow ~0.5 buffers per token (tiny model: 2 attention layers x 1 block per 4 tokens).
    - Model-level loop (model.nextTokenLogits + eval(logits + cache.flatMap(\.evaluationState)), what the executor's settle() does): grows. Evaluating innerState instead: flat. Evaluating only the Qwen4ExpIndexerKeyCache children's innerState in addition: flat; linear or attention children: still grows.
    - Cause: Qwen4ExpIndexerKeyCache keeps the pooled blocks in `blockStorage` (a KVCacheSimple) with placeholder VALUES (`placeholderValues(for:)` = MLXArray.zeros) that nothing reads. Its `state` (by design) leaves the blocks out, and `evaluationState` defaults to `state`. So nothing ever evaluates the placeholder values: each block append adds a SliceUpdate (or a concatenate on growth) node to an unevaluated graph that holds the zeros' scalar constant buffer of every append. `copied(blockStorage)` copies the lazy slices, so a copy inherits the chain; the chain lives as long as the cache lineage. On the real model that is 12 attention layers x 1 node per 4 tokens per rank, plus MTP verify appends that a trim rewinds and the next round appends again.
    - Two contract gaps make it possible: (1) KVCache.evaluationState doc: "The list must hold every lazy array the cache keeps for a later call" - the indexer cache breaks it; (2) the default `evaluationState` lives in `extension KVCache`, and BaseKVCache does not declare it, so a BaseKVCache subclass cannot override it through `any KVCache`; and CacheList (the parent of the indexer cache) returns its children's `state`, not their `evaluationState`.
    - The leak exists since bb17e720 (^2a14y8e, cached indexer blocks), i.e. it predates efdeb61c too; I could not explain from the code why cluster24f survived 1424 calls (different lineage lengths are the likely factor).
    Plan: test-first suite in MLXLMTests (cluster MTP+KV8 and plain on one extended cache, census flat), then: BaseKVCache declares `open var evaluationState` (default `state`), CacheList forwards its children's evaluationState, Qwen4ExpIndexerKeyCache returns innerState() (the arrays it holds, including the blocks and their values).
  timestamp: 2026-12-03T14:20:36.491793+00:00
- actor: claude-code
  id: 01m8y60knacsmg86s3g719ggk1
  text: |-
    Fix landed (uncommitted, test-first):
    ROOT CAUSE (file:line, current tree):
    - Libraries/MLXLLM/Models/Qwen4ExpAttention.swift:247 `Qwen4ExpIndexerKeyCache.appendBlocks` stores pooled blocks in `blockStorage` with placeholder values (`placeholderValues(for:)`, :218, MLXArray.zeros) that nothing reads; the cache's `state` (:276) leaves blockStorage out, and `evaluationState` defaulted to `state`. The worker's settle() evaluates only `handle.layers.flatMap(\.evaluationState)` (Libraries/MLXLMCommon/Remote/RemoteModelExecutor.swift:431), so the placeholder graph is never evaluated: each block append adds a SliceUpdate/concatenate node that keeps the zeros' constant buffer alive, and `copied(_:)` (:404) copies the lazy slices into every prompt-cache copy. Leak = 1+ buffer per 4 tokens per attention layer per rank, for the life of the cache lineage (12 layers on Qwen3.8-Flash-Next, plus verify appends a trim rewinds). Present since bb17e720 (^2a14y8e).
    - Enablers: the default `evaluationState` lived only in `extension KVCache`, so no BaseKVCache subclass could override it through `any KVCache`; CacheList (the indexer cache's parent) returned its children's `state`.
    FIX:
    - Libraries/MLXLMCommon/KVCache.swift:383 BaseKVCache declares `open var evaluationState` (default `state`, same as before).
    - Libraries/MLXLMCommon/CacheList.swift:38 CacheList returns its children's evaluationState.
    - Libraries/MLXLLM/Models/Qwen4ExpAttention.swift:270 Qwen4ExpIndexerKeyCache.evaluationState = innerState() (keys + placeholder, blocks + placeholder; arrays it already holds, no new op). Output tokens unchanged (only evaluation timing).
    TESTS (Tests/MLXLMTests/Qwen4ExpClusterBufferGrowthTests.swift, XCTest so it runs serially; Tests/MLXLMTestSupport/MetalBufferCensus.swift counts live MTLBuffers via newBufferWithLength:options: swizzle; Qwen4ExpTinyFixture.loadModel(adjusting:) to set the indexer budget):
    - RED on the old code / GREEN on the fix (live buffers, synchronize + clearCache):
      - cluster MTP+KV8 (drafting worker + 1 follower, min draft prob 0): buffers held by the session cache after 12 calls vs 2 calls: 433 vs 119 before, equal after.
      - cluster plain KV8: 200 vs 80 before, equal after.
      - model alone, stepped like the worker (eval logits + evaluationState): +32 buffers over 64 steps before, 0 after.
      - long prefix with Qwen3.8-Flash-Next indexer geometry (budget 2048 = 512 blocks x 4, tiny width/4 layers), KV8, prefix 65,408 tokens in 2048-token prefill chunks, then 96 rounds of (3-token verify keeping snapshots, rewind 2, 1 decode step) crossing 65,536 (16,384 blocks): +194 live buffers before, 0 after. ~6 s.
    - Notes: (1) the cluster tests compare buffers held BY the cache (live with cache minus live after releasing it), because cluster MTP shows a bounded, run-to-run varying set of ~141 tiny buffers (4/8/16-byte constants, up to 3 sets) that appears and disappears across calls independent of the cache - not a lineage leak (flat at 868 over 20 calls), source not identified; (2) counting needs Stream.defaultStream.synchronize() before Memory.clearCache(), else in-flight completion handlers add +/-15 noise.
    - Not reproduced as an actual 499000 crash in-process (would need ~500k buffers); the scaled test shows the per-block growth across the 16k-block boundary.
  timestamp: 2026-12-03T14:47:54.282743+00:00
- actor: claude-code
  id: 01m8y7dfks58c0x0cy54dyyfxj
  text: |-
    ### implement — changed
    - evidence: `swift build --build-tests` clean; `xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest`: XCTest 1325 tests, 0 failures; Swift Testing 3212 tests in 339 suites passed (3 known issues, which were there before this change). The 4 new tests fail on the old library code: MTP held 433 vs 119, plain 200 vs 80, model +32, long prefix +194. They pass on the fix.
    - One change after the first full run: in the full bundle, the cluster MTP case held 67 vs 64 buffers. A pending verify in rank 0's drafter state keeps 3 arrays (previousBoundary, hidden, drafts), and a call may end with it or without it. So that case now allows up to `pendingVerifyArrays = 3` of difference. The leak it guards against is about +31 per call.
    - files: Libraries/MLXLMCommon/KVCache.swift, Libraries/MLXLMCommon/CacheList.swift, Libraries/MLXLLM/Models/Qwen4ExpAttention.swift, Tests/MLXLMTestSupport/MetalBufferCensus.swift (new), Tests/MLXLMTests/Qwen4ExpClusterBufferGrowthTests.swift (new), Tests/MLXLMTests/Qwen4ExpTinyFixture.swift
    - open, not done here: the real-model check is the 24-task cluster bench after stable (per the coordinator). The source of the bounded ~141-buffer set (4/8/16-byte buffers) on cluster MTP is not identified.
    - next: review
  timestamp: 2026-12-03T15:12:24.697916+00:00
- actor: claude-code
  id: 01m8y965154em8wefeyk992gjj
  text: |-
    ### test — green
    - evidence: `swift build --build-tests` (changed files touched to force recompile) exit 0, zero compiler warnings (only SwiftPM build-system note "missing creator for mutated node ... mlx-swift_Cmlx.bundle"). `xcrun xctest` per bundle: MLXLMTests XCTest 1325 pass/0 fail + Swift Testing 3212 tests/339 suites passed; MLXGuidedGenerationTests Swift Testing 96 passed; MLXFoundationModelsTests Swift Testing 779 passed; CXGrammarTests Swift Testing 7 passed; MLXHuggingFaceMacrosTests XCTest 11 passed. Qwen4ExpClusterBufferGrowthTests: 4/4 pass. No skipped tests.
    - note: MLXLMTests reports "3 known issues" from pre-existing `withKnownIssue` blocks in untouched files (AttentionKernelToleranceTests aNearTieRejectsATokenOutsideTheTwoBest; MiniCPM5ToolCallParserTests keeps a function close tag inside CDATA); the run passes.
    - next: review/commit
  timestamp: 2026-12-03T15:43:21.637157+00:00
- actor: claude-code
  id: 01m8y9bwjzrw1r8ehqs9x66xe3
  text: |-
    ### review — findings
    - evidence: review sha HEAD~1..HEAD (f091c693); 1 finding (1 confirmed, 1 refuted) — Tests/MLXLMTestSupport/MetalBufferCensus.swift:102 code-hygiene/disallowed-constructs-swift no_unchecked_sendable
    - next: resolve the unchecked item in the 2026-12-03 09:44 Review Findings section, then re-review
  timestamp: 2026-12-03T15:46:29.599312+00:00
- actor: claude-code
  id: 01m8y9c72ms7q8mqf5hdenyqry
  text: |-
    ### finish iteration 1 — findings
    - implement: changed — 6 files (KVCache.swift, CacheList.swift, Qwen4ExpAttention.swift, MetalBufferCensus.swift, Qwen4ExpClusterBufferGrowthTests.swift, Qwen4ExpTinyFixture.swift)
    - test: green — all five bundles; MLXLMTests XCTest 1325/0, Swift Testing 3212 passed
    - commit: f091c693
    - review: findings — Tests/MLXLMTestSupport/MetalBufferCensus.swift:102
  timestamp: 2026-12-03T15:46:40.340661+00:00
- actor: claude-code
  id: 01m8y9grenr1xnrapedkzh838a
  text: 'Resolved the no_unchecked_sendable finding in Tests/MLXLMTestSupport/MetalBufferCensus.swift: LockedCounter (the only @unchecked Sendable in the file) is now a checked `final class LockedCounter: Sendable` whose only stored property is `let count = OSAllocatedUnfairLock(initialState: 0)` (`import os`). This follows the pattern already in the repo (SampleTests.CallCounter, GenerationBufferPoolClearingTests). `Mutex` (Synchronization) was not used: it needs macOS 15, and the package floor is macOS 14 / iOS 17. No disable comment was needed. The census does the same thing as before: +1 when a buffer is made, -1 in Tracker.deinit, and reads are under the lock. Fail-proof check: a temporary XCTFail probe in testModelSteps... showed that the census reads 294 live buffers (not 0). The probe was reverted.'
  timestamp: 2026-12-03T15:49:09.205629+00:00
- actor: claude-code
  id: 01m8y9gtpfgmw3vkeqhvaye4e8
  text: |-
    ### implement — changed
    - evidence: 1 file — Tests/MLXLMTestSupport/MetalBufferCensus.swift (swift-format applied); `swift build --build-tests` Build complete, zero compiler warnings (only the known SwiftPM note "missing creator for mutated node ... mlx-swift_Cmlx.bundle"); `xcrun xctest -XCTest MLXLMTests.Qwen4ExpClusterBufferGrowthTests .build/out/Products/Debug/MLXLMTests.xctest`: 4 tests, 0 failures; no @unchecked Sendable left in the file
    - next: review
  timestamp: 2026-12-03T15:49:11.503188+00:00
- actor: claude-code
  id: 01m8yb70xehy7dwnj8fd0n34a9
  text: |-
    ### test — green
    - evidence: swift build --build-tests (complete; touched MetalBufferCensus.swift and rebuilt: zero warnings from our sources; only the SwiftPM "missing creator for mutated node" bundle notice). xcrun xctest on each bundle, all exit 0: MLXLMTests 1325 XCTest + 3212 Swift Testing, 0 failures; MLXGuidedGenerationTests 96 passed; MLXFoundationModelsTests 779 passed; CXGrammarTests 7 passed; MLXHuggingFaceMacrosTests 11 XCTest passed. 0 skipped. MLXLMTests reports 3 known issues from withKnownIssue in untouched tests (AttentionKernelToleranceTests aNearTieRejectsATokenOutsideTheTwoBest, a negative test; ToolTests MiniCPM5 CDATA close tag), not caused by this change.
    - next: review
  timestamp: 2026-12-03T16:18:47.342031+00:00
- actor: claude-code
  id: 01m8yb9gf7yrn2sq3k8r8y33d5
  text: |-
    ### review — clean
    - evidence: review sha HEAD~1..HEAD (72a48050): 0 findings (confirmed 0, refuted 1, attempted 7, failed 0); 1 file reviewed, 2 .kanban files skipped (no validator matched). The one prior finding (MetalBufferCensus.swift no_unchecked_sendable) is checked.
    - next: none; card moved to done
  timestamp: 2026-12-03T16:20:08.807306+00:00
- actor: claude-code
  id: 01m8yb9s5qs59phz4kfsdbbndf
  text: |-
    ### finish iteration 2 — clean
    - implement: changed — Tests/MLXLMTestSupport/MetalBufferCensus.swift (OSAllocatedUnfairLock, no @unchecked Sendable)
    - test: green — all five bundles; MLXLMTests XCTest 1325/0, Swift Testing 3212 passed
    - commit: 72a48050
    - review: clean — 0 findings; card done
  timestamp: 2026-12-03T16:20:17.719297+00:00
position_column: done
position_ordinal: ffffffc280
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

## Review Findings (2026-12-03 09:44)

> Scope: `review sha HEAD~1..HEAD` — reviewed the diffs only — lines this change added or modified. 6 file(s) reviewed, 2 not reviewed.

> 2 file(s) not reviewed — no validator matched:
> - `.kanban/tasks/01M8Y1HJXJZG59XM496GKQ2RQ4.jsonl` — no validator matches this file
> - `.kanban/tasks/01M8Y1HJXJZG59XM496GKQ2RQ4.md` — no validator matches this file

- [x] `Tests/MLXLMTestSupport/MetalBufferCensus.swift:102` `code-hygiene/disallowed-constructs-swift` — no_unchecked_sendable: Instead of @unchecked Sendable, write a plain Sendable conformance or a @preconcurrency import. If the type really must be @unchecked Sendable, write // swiftlint:disable:next no_unchecked_sendable above it with the synchronization invariant that makes the type thread-safe.
