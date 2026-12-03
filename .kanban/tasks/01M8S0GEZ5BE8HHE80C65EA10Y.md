---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8s0rzg9675405r04x8st1qh
  text: |-
    Research (branch drafter-feed-on-demand from origin/qwen4-exp-next 8af96cf9):
    - The cost is RemoteDrafterTrack.didForward → append → appendDrafterState (drafter layer + LM head on the last row + seed draw) on every plain forward. The emit flag itself only makes the target return its hidden rows (cheap).
    - The worker cannot know whether a handle will speculate: speculation shows only as a .speculate op. So the fix is a lazy feed in RemoteDrafterTrack: a plain forward keeps its tokens and target hidden rows (a deferred phase), and the first drafting round (prime) catches the drafter up with ONE batched appendDrafterState, which builds the same state as the per-forward appends (doc of appendDrafterState: same as a cold prefill). No protocol change, so FoundationModelsCluster needs nothing.
    - Memory bound: qwen4_exp rows are hidden 2560 x hc_count 4 = 10240 wide (~20 KB/row in bf16). The deferred rows are capped at 4096 tokens (~80 MB); at the cap the track catches up in one batch, so a long plain stretch costs one batched drafter pass per 4096 tokens instead of one per token.
    - Side gain: a trim that stays inside the deferred tokens is exact now (the row of the new last position is known), where an aligned drafter went cold on any trim.
    - Existing coverage for (3): PromptCacheDivergentCopyTests and GuidedPromptCacheReuseTests check drafterStarts == 0 on the cluster worker across turns.
  timestamp: 2026-12-01T14:40:09.225742+00:00
- actor: claude-code
  id: 01m8s107pcdfb1esfjmmr4ry0m
  text: 'Code written (local commit 9ab7e671, not pushed, not built: GPU hold). RemoteDrafterTrack gains a .deferred(DeferredDrafterFeed) phase; didForward defers, prime() catches up before drafting, didTrim trims inside the feed exactly, limit 4096 tokens (defaultFeedDeferralLimit). Executor docs updated; emptyHandle uses a closure because the track init now has a defaulted second parameter. Tests: Tests/MLXLMTests/RemoteDrafterDeferredFeedTests.swift (counting drafter wrapper over the tiny Qwen 3.5 drafter; plain decode feeds 0 tokens; round after plain stretch == drafter prefilled over held tokens; trim inside stretch exact; copy + plain suffix after a speculative turn drafts warm; deferral-limit catch-up). Waiting for "go" to run RED/GREEN and all five bundles.'
  timestamp: 2026-12-01T14:44:06.988274+00:00
- actor: claude-code
  id: 01m8sggckj72sq0zn90w93zywk
  text: |-
    ### implement — changed
    - evidence: pushed drafter-feed-on-demand at 89449738 (9ab7e671 + ac2ea776; origin/stable 1809ddb5 merged in). RED was run against the old track: "a plain decode feeds the drafter no token" and "a round after a trim inside a plain decode…" both failed, and the deferral-limit tests did not compile. GREEN: MLXLMTests 3025 Swift Testing tests + 1301 XCTest, 0 failures (3 known issues, all pre-existing). MLXFoundationModelsTests, MLXGuidedGenerationTests, CXGrammarTests and MLXHuggingFaceMacrosTests also passed. MLX_METAL_FAST_SYNCH=1 shard-check --tiny qwen4_exp: PASS (teacher-forced, announce, eval-order).
    - Discovery: the hybrid Qwen 3.5 fixture cannot trim (recurrent layer), so the trim test now uses Qwen35AttentionOnlyTarget.
    - next: review
  timestamp: 2026-12-01T19:15:04.946400+00:00
position_column: done
position_ordinal: ffffffa380
title: 'Cluster worker: don''t feed the MTP drafter on plain decode when the session isn''t speculating'
---
On rank 0, every plain forward sets the emit flag and feeds the MTP drafter: RemoteModelExecutor.swift:277–279 → RemoteDrafterTrack.swift:160–174 → Qwen4ExpMTP.swift:212–236. That runs a full unsharded decoder layer (QSA plus a 512-expert MoE), the 248k-vocab LM head and a seed draw on every token, even when the head never speculates (cluster3f's profile named no drafter). Rank 1 waits at the next collective, so this adds to every token.
Fix: feed or emit drafter hidden states only when the session or op is speculative, or feed lazily (keep the hidden states and catch the drafter up when speculation starts), so a later switch to MTP stays correct. Check how the prompt-cache drafter continuation (ExecutorPromptCache drafterState) relies on the feed.
Test: a plain decode on a loaded drafter runs no drafter forward. A session that turns on speculation mid-conversation still gets correct drafts. #cluster #mtp #perf