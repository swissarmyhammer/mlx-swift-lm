---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8t88jf969hekttmz056rky2
  text: |-
    Picked up on cluster-decode-rewind (head b47a082d on wave2 317d659c). Choice: real step checkpoints for SpeculativeConvolutionCache (coordinator priority: Inkling-2-Mini is a bench model). This is safe for the same reason as MambaCache: every Inkling2 slot write replaces the whole array (Inkling2DecoderLayer storeWindows and the fused decode path, `convolutionCache[slot] = ...`), and one-token passes never call keepVerifyWindows (`keepsVerifyWindows` needs length > 1). Inkling nests each layer as CacheList(attention, SCC), so the rewind goes through `trimPromptCache` → CacheList.trim → SCC.trim. That path checks maxTrimCount on every entry before trimming, so it is atomic. MambaCache, by contrast, rewinds only at the top level through slot selection, so a MambaCache nested in a CacheList keeps .never.

    rewindLimit has the same false claim: SCC.isTrimmable(after:) answers the verify window (16), so a v6 head used it for decode steps (the crash on ec0ab75a). isTrimmable(after:) must stay the verify answer, because canRewindSpeculativeVerify reads it. A v7 head reads decodeRewindLimit, which this fix makes honest. After a 1-step decode, trim(0) holds: finalize discards 0 and trims nothing.

    RED (stub pushStepCheckpoint/discardStepCheckpoints that do nothing):
    - SpeculativeConvolutionCacheStepCheckpointTests: 16 tests, 8 fail (restore slots ×5, restore offset ×5, trim answer, second trim, maxTrimCount, past depth keeps newest, checkpoint replaces verify windows); the 8 guards pass.
    - RemoteCacheStatusDecodeRewindTests: the CacheList(attention, SCC) limit fails (`.within(6)` expected); the nested-Mamba `.never` guard passes.
    - ClusterDecodeTests with a new TargetKind `.speculativeConvolution` (tiny Inkling 2 at Inkling-2-Mini's window of 1024): the process dies with `ClusterDecodeTokenIterator.swift:272: Fatal error: The worker trimmed 0 of 4 decoded tokens` (exit 133), which is the production crash.
  timestamp: 2026-12-02T02:10:14.633365+00:00
- actor: claude-code
  id: 01m8ta94fxr4f5ndkpbwfxqgqa
  text: |-
    ### implement — changed
    - evidence: commit efdeb61c on origin/cluster-decode-rewind (fast-forward from 3dfe25af; stable untouched). 7 files changed: ArraysCache.swift (shared DecodeStepCheckpoints + ArraysCachePosition, DecodeStepCheckpointing protocol, ArraysCache.keepingStepCheckpoints, SCC push/trim/maxTrimCount/discard), KVCache.swift (discard also drops SCC checkpoints), RemoteModelExecutor.swift (push via keepingStepCheckpoints), RemoteCacheStatus.swift (per-entry step limit; RemoteRewindLimit.intersection replaces capped(at:)), distributed-inference.md, new SpeculativeConvolutionCacheStepCheckpointTests, and edits to ClusterDecodeTests and RemoteCacheStatusDecodeRewindTests.
    - GREEN: SCC suite 16/16, Mamba suite 14/14 (on the shared store), status suite 12/12, ClusterDecodeTests 22 functions including 6 Inkling cases: ledger offset, follower offset, no failed op, several steps per op, first-token ramp, and a bitwise match of every rank's convolution state with a cache fed only the prompt and the taken tokens.
    - Full run: MLXLMTests 3198 Swift Testing tests passed with 3 known issues (ToolTests, AttentionKernelToleranceTests) + 1308 XCTest, 0 failures; MLXFoundationModelsTests 779 passed; MLXGuidedGenerationTests 96 passed; CXGrammarTests 7 passed; MLXHuggingFaceMacrosTests 0 failures. shard-check --tiny qwen4_exp: PASS for teacher-forced, announce and eval-order.
    - Residual: a v5/v6 worker still reports the SCC verify window as rewindLimit, so Inkling on an old worker can still crash. A head-side fix (for example, 1 step on a pre-v7 worker whenever status.canLoseRewind) would also slow sliding-window models on old workers, so I did not add it. FMC pins an exact protocol version, so the pairing does not occur there. The docs say to serve Inkling 2 from a v7 worker.
    - next: /review; a real-hardware rerun of ClusterParityTests.promptCacheReuseMatchesOneMac on Inkling-2-Mini.
  timestamp: 2026-12-02T02:45:30.237094+00:00
position_column: done
position_ordinal: ffffffac80
title: 'Cluster decode: SpeculativeConvolutionCache advertises a rewind a multi-step decode op cannot do'
---
Found while doing ^0wq5y6h. `SpeculativeConvolutionCache.isTrimmable(after:)` answers `positions <= maximumVerifyPositions`, so `RemoteCacheStatus.rewindLimit` (and `decodeRewindLimit`, which equals it on a cache with no slot-rewinding MambaCache) lets `ClusterDecodeTokenIterator` run several decode steps per op. But `SpeculativeConvolutionCache.advance(_:)` drops the verify windows on every forward, so after a multi-step decode op `trim(n)` returns 0 and `finalizeGeneration` hits its `trimmed != discarded` assertion. Only Inkling2 (MLXVLM) makes this cache today, and the cluster path may not load VLMs, so it is latent. Fix: report `.within(1)` for such a leaf in `RemoteCacheStatus.decodeRewindLimit` (and consider `rewindLimit`), with a ClusterDecodeTests case on a model that uses it. #cluster