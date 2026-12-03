---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8sjr65mw6mnytbbkxtxt6sk
  text: 'Design (no protocol change): new package protocol `CacheRewindLossDescribing` (PromptCacheCheckpoint.swift); `PromptCacheCheckpoint.applies(to: model)` asks it first, local models unchanged. `ClusterLanguageModel` conforms: answers a learned value. It learns (a) in `ModelContext.serving(through:)` (now package; the path `loadClusterModelContext` uses) from the unweighted local model of the checkpoint, no op; (b) from the status of any newCache of no quantization. Fallback for connect-only models: one probe newCache, then learned. Old probe cost newCache + release per turn. Tests: MLXLMTests/ClusterPromptCacheCheckpointProbeTests.swift (Qwen3.5 hybrid, qwen4_exp, attention-only answer parity; served model sends 0 newCache; connected model probes once); ClusterExecutorTests.aClusteredSessionOfTwoTurnsMakesOneCacheOnTheWorker (FM fixture now goes through serving(through:)). Multi-turn reuse covered by existing aSecondTurnReusesThePromptCache... tests on that fixture. WIP commit b1dea4ac = tests only (RED); fix uncommitted in tree. Build/GPU blocked until main session says go.'
  timestamp: 2026-12-01T19:54:17.652873+00:00
- actor: claude-code
  id: 01m8skjyfvqvqvsnphpjpk48ah
  text: |-
    ### implement — changed
    - evidence: RED on tests-only build: 3/6 ClusterPromptCacheCheckpointProbeTests failed (op-count tests), ClusterExecutorTests.aClusteredSessionOfTwoTurnsMakesOneCacheOnTheWorker failed. GREEN: MLXLMTests 10 cluster/remote suites 185 tests passed; MLXFoundationModelsTests ClusterExecutorTests+ClusterPromptCacheCopyTests+GuidedGenerationClusterMTPTests 38 passed, ClusteredModelCache 7 passed. Wire types (RemoteCacheStatus, RemoteModelProtocol, RemoteKVCacheQuantization) unchanged. Commit 6799d0f2 pushed to origin/cluster-hybrid-probe. Full five-bundle run deferred to the integration branch per coordinator.
    - files: Libraries/MLXLMCommon/PromptCacheCheckpoint.swift, Libraries/MLXLMCommon/Remote/ClusterLanguageModel.swift, Libraries/MLXLMCommon/Remote/ClusterModelLoading.swift, Tests/MLXFoundationModelsTests/ClusterExecutorTests.swift, Tests/MLXFoundationModelsTests/Qwen35MTPFixture+LanguageModel.swift, Tests/MLXLMTests/ClusterPromptCacheCheckpointProbeTests.swift
    - next: /review
  timestamp: 2026-12-01T20:08:54.523654+00:00
position_column: done
position_ordinal: ffffffa080
title: 'ClusterLanguageModel: answer "is hybrid" without a real newCache round trip to every rank'
---
On every clustered respond turn, `ThinkingRender.checkpointBoundaries` calls `PromptCacheCheckpoint.applies(to: context.model)`, which calls `model.newCache(parameters: nil)`. On a `ClusterLanguageModel` that sends a real `.newCache(id, quantization: nil)` to every rank. The worker allocates full-precision caches for every layer, never feeds them, and releases them when the probe returns. Each turn pays one extra round trip to all ranks plus a transient allocation.

Fix: a model-level answer, from `workerCapabilities` or a cached cache-kind list returned with the first newCache, so `PromptCacheCheckpoint.applies(to:)` asks the model directly.

Test-first: a clustered respond sends exactly one `.newCache` per conversation cache, which the transport fake counts.

Found by the KV8 test agent (qwen4-exp-kv8 be062240, test 6). #qwen4-exp-perf