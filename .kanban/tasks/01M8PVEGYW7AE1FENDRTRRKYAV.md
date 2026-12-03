---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8w7rvrkc1fn13nz12v9gbm2
  text: |-
    ### review — findings
    - requirements check on origin/stable efdeb61c (branch qwen4-exp-fast-decode merged): GDN decode kernel with sigmoid gate — GatedDeltaDecodeKernel.OutputGate.sigmoid (Libraries/MLXLMCommon/GatedDeltaDecodeKernel.swift:64-66), read through Qwen4ExpRMSNormGated.outputGate (Libraries/MLXLLM/Models/Qwen4Exp.swift:25-38, 58); fused MoE reduce — Qwen4ExpSparseMoeBlock.callAsFunction uses switchMLP.callAndWeightedReduce (Qwen4Exp.swift:419-429); fused quantized q/k/v + index_qk_proj and GDN input projection — Qwen4ExpDecoderLayer.prepareFusedProjections (Qwen4Exp.swift:525-528), prepareFusedInputProjection (:208); compiled decode — Qwen4ExpCompiledDecode.swift (Qwen4ExpDecodeSchedule :31, compiledStep :404) wired via compiledSegments (Qwen4Exp.swift:791-818). Tiny goldens Qwen4ExpModelTests, Qwen4ExpPromptCacheTests, Qwen4ExpCompiledDecodeTests, Qwen4ExpFusedProjectionTests, Qwen4ExpSparseMoeBlockTests cover them. 2-Mac decode tok/s measured by cluster-a7 (memory note qwen38-flash-next-status: greedy 21.8 ms/token with fast synch, MTP 98-104 tok/s; ec0ab75a 15k decode 62->68 tok/s; django-13447 bench 95.9% prompt-cache reuse).
    - evidence: review file on Qwen4ExpCompiledDecode.swift, Qwen4ExpCompiledDecodeTests.swift, Qwen4ExpFusedProjectionTests.swift, Qwen4ExpSparseMoeBlockTests.swift — 7 findings: Qwen4ExpCompiledDecode.swift:348,433; Qwen4ExpCompiledDecodeTests.swift:68,191; Qwen4ExpFusedProjectionTests.swift:75,120; Qwen4ExpSparseMoeBlockTests.swift:90.
    - next: fix on branch qwen4-exp-card-gate, re-review
  timestamp: 2026-12-02T20:40:08.723503+00:00
- actor: claude-code
  id: 01m8wnyyaa45aqkyj2hc2xdb12
  text: |-
    ### implement — changed
    - evidence: branch qwen4-exp-card-gate, commit 611b1b34 (range efdeb61c..611b1b34), pushed. Fixes every finding recorded 14:23-14:30: runLinearLayers and runCompiledSegment named methods (and decodeSegmentTraceState built as a let), expectCachesMatch, greedyToken/replaceProjection, combine helpers. Compiled-decode bit-exact tests still pass. Five bundles green (see ^vh5rfq1 comment).
    - next: coordinator re-reviews in the main checkout (files: Qwen4ExpCompiledDecode.swift, Qwen4ExpCompiledDecodeTests.swift, Qwen4ExpFusedProjectionTests.swift, Qwen4ExpSparseMoeBlockTests.swift).
  timestamp: 2026-12-03T00:48:08.010056+00:00
- actor: claude-code
  id: 01m8wt17wxfeqcbgw4en3vddh9
  text: |-
    ### review — findings
    - evidence: review sha efdeb61c..611b1b34 (11 runs, each 1/14 tasks failed: duplication validator batch did not parse), restricted to this card's files — 1 finding: Tests/MLXLMTests/Qwen4ExpFusedProjectionTests.swift:47 (reuse/reuse, surfaced in run 11 only).
    - next: resolve the 2026-12-02 19:49 Review Findings, re-review; the duplication validator gap needs a working engine run
  timestamp: 2026-12-03T01:59:17.661228+00:00
- actor: claude-code
  id: 01m8x4zwcpwwz8h9ptart4j4sj
  text: |-
    ### review — findings
    - evidence: review sha 611b1b34..276ed7d5; 1 finding on this card — Tests/MLXLMTests/ModelAdapterLifecycleTests.swift:70 (code-hygiene/magic-numbers-swift)
    - next: resolve the 2026-12-02 23:07 Review Findings section; card stays in review
  timestamp: 2026-12-03T05:10:47.446144+00:00
- actor: claude-code
  id: 01m8xa2a9vbtts9b7tr9v0svpb
  text: |-
    ### review — clean
    - evidence: `review sha 276ed7d5..7a8a2c34` — 0 findings, 8 files reviewed, 14/14 validator tasks attempted, 0 failed, 0 skipped; every prior finding checked
    - next: done
  timestamp: 2026-12-03T06:39:30.107848+00:00
position_column: done
position_ordinal: ffffffbd80
title: 'qwen4_exp: fast decode path (GDN decode kernel with sigmoid gate, fused projections, compiled decode, fused MoE reduce)'
---
Follow-up of ^nrkamm2. Qwen4ExpGatedDeltaNet runs the op path of gatedDeltaUpdate because Qwen35GatedDeltaNet's decode kernels fuse a SiLU output norm and qwen4_exp's output_gate_type is sigmoid. Qwen4ExpSparseMoeBlock uses switchMLP(x, idx) * w summed, not callAndWeightedReduce; no fused quantized q/k/v (+ index_qk_proj) or GDN input projection; no CompiledDecodeSchedule. Port these the way Qwen35 does, keep the tiny reference goldens (Qwen4ExpModelTests) green, and measure decode tok/s on the 2-Mac split (^rt09ttf). Speed only counts with prompt-cache reuse (Qwen4ExpPromptCacheTests). #qwen4-exp

## Review Findings (2026-12-02 14:23)

> Scope: `review file Libraries/MLXLLM/Models/Qwen4ExpCompiledDecode.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Libraries/MLXLLM/Models/Qwen4ExpCompiledDecode.swift:348` `swift/immutability` — `var slots` is a collection built by `+=` inside a `for` loop, so a reader must walk the loop body to learn its final value. The loop also threads `hyper` and `position`, so a `map` is awkward here, but the accumulator shape still fires. Move the per-layer step into a named helper that returns that layer's outputs and the next `hyper`, then build the list once, for example with `segment.linearLayers.reduce` over a small state struct, or keep the loop and make the result a `let` produced by a named method that returns `(hyper, slots)`.
- [x] `Libraries/MLXLLM/Models/Qwen4ExpCompiledDecode.swift:433` `swift/initialization` — The `segment:` callback closure branches on `verify` with a `guard`, so the trace-selection logic lives inside an anonymous closure that no caller can name or test directly. Replace the closure body with a named method, for example `private func runCompiledSegment(_ index: Int, _ arguments: [MLXArray], verify: CompiledVerifyShape?) -> [MLXArray]` that holds the `guard`, and pass `segment: { index, arguments in self.runCompiledSegment(index, arguments, verify: verify) }`.

## Review Findings (2026-12-02 14:26)

> Scope: `review file Tests/MLXLMTests/Qwen4ExpCompiledDecodeTests.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/Qwen4ExpCompiledDecodeTests.swift:68` `reuse/reuse` — The cache-comparison loop in compiledStepsLeaveTheCachesOfTheGeneralPath repeats the loop in longCompiledDecodeLeavesTheCachesBitForBit (lines 190-196). Both check the same things: matching offsets, matching state counts, and element-wise state equality. Only the comparator differs (qwen4ExpMaxDifference with a tolerance here, arrayEqual bit-for-bit there). Two copies of the same walk can drift apart, for example if one is later changed to check a new cache property. Extract a private static helper, for example `assertCachesMatch(_ compiled: [KVCache], _ general: [KVCache], same: (MLXArray, MLXArray) -> Bool)`, that does the offset, count, and per-state walk. Both tests then pass their comparator: the tolerance check at line 72 or the bit-exact check at line 194.
- [x] `Tests/MLXLMTests/Qwen4ExpCompiledDecodeTests.swift:191` `reuse/reuse` — longCompiledDecodeLeavesTheCachesBitForBit reimplements the cache-comparison walk that compiledStepsLeaveTheCachesOfTheGeneralPath already performs (lines 67-75). The walk is not shared, so a fix to one comparison would not reach the other. Call the shared cache-comparison helper proposed for line 68 with a bit-exact comparator, instead of repeating the loop.

## Review Findings (2026-12-02 14:28)

> Scope: `review file Tests/MLXLMTests/Qwen4ExpFusedProjectionTests.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/Qwen4ExpFusedProjectionTests.swift:75` `reuse/reuse` — The greedy-token extraction `argMax(x[0..., -1, 0...], axis: -1).reshaped(1, 1)` is written out inline a second time in the same function. The same expression also appears in `runCompiledDecodeStep`, so it is repeated in three places with no shared helper. Add a small `greedyToken(_ logits: MLXArray) -> MLXArray` helper that returns `argMax(logits[0..., -1, 0...], axis: -1).reshaped(1, 1)`. Use it at lines 70, 75 and 46-47.
- [x] `Tests/MLXLMTests/Qwen4ExpFusedProjectionTests.swift:120` `reuse/reuse` — The indexer test rebuilds the projection-replacement sequence inline (a `Linear` of the transposed shape, then `update(modules: ModuleChildren.unflattened([key: replacement]), verify: [])`). `replaceSharedExpertGateProjection` already does the same thing for the gate projection. Two copies of the same mechanism will drift apart, for example if the replacement needs a different bias or verify setting. Extract a helper such as `replaceProjection(in module: Module, key: String, of projection: Linear) throws` that builds the replacement and calls `update`. Have `replaceSharedExpertGateProjection` and the indexer test both call it, passing the key path (`"gate_proj"` or `"indexer.index_qk_proj"`) as the parameter.

## Review Findings (2026-12-02 14:30)

> Scope: `review file Tests/MLXLMTests/Qwen4ExpSparseMoeBlockTests.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/Qwen4ExpSparseMoeBlockTests.swift:90` `reuse/reuse` — `chainRouted` repeats the tail of `reference` (routed cast to the input dtype, plus the gated shared expert). The two helpers differ only in how the routed sum is computed, so the shared combination is copied rather than factored out. If the block's combination rule changes, the two helpers can drift apart. Extract `private static func combine(_ block: Qwen4ExpSparseMoeBlock, _ x: MLXArray, routed: MLXArray) -> MLXArray` that returns `routed.asType(x.dtype) + sigmoid(block.sharedExpertGate(x)) * block.sharedExpert(x)`, and call it from both `reference` and `chainRouted`. The routing paths stay separate, since the independent reference computation is intentional.

## Review Findings (2026-12-02 19:49)

> Scope: `review sha efdeb61c..611b1b34` — reviewed the diffs only — lines this change added or modified, restricted to this card's files. Items are the distinct confirmed findings of 11 engine runs over the range.

> ⚠️ 1/14 review tasks failed in every run — results are INCOMPLETE. The failed task is the `duplication` validator on the batch of `Libraries/MLXLLM/Models/Qwen4Exp*.swift`, `Package.swift` and most `Tests/MLXLMTests/Qwen4Exp*` files ("fleet task response did not parse into findings").

- [x] `Tests/MLXLMTests/Qwen4ExpFusedProjectionTests.swift:47` `reuse/reuse` — The new `replaceProjection` helper swaps a named child projection of a module for a plain `Linear` through `update(modules: ModuleChildren…)`. That is the same test-side mechanic another suite already implements for its own model, so the fixture logic now exists in two test files. Extending one shared helper, or moving it into test support, would keep a single copy. Move a generic `replaceProjection(in:key:of:)` into the shared test support target (MLXLMTestSupport) and have ModelAdapterLifecycleTests and Qwen35FusedGDNProjectionTests call it, or extend the existing helper with the parameters it lacks.
  - a63292eb: `Module.replaceChildren(_:)` and `Module.replaceWithPlainProjection(at:shapedLike:)` in Tests/MLXLMTestSupport/ModuleReplacement.swift; called from Qwen4ExpFusedProjectionTests, Qwen35FusedGDNProjectionTests and ModelAdapterLifecycleTests.

## Review Findings (2026-12-02 23:07)

> Scope: `review sha 611b1b34..276ed7d5` — reviewed the diffs only — lines this change added or modified. 21 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/ModelAdapterLifecycleTests.swift:70` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
  - 7a8a2c34: `AdapterLifecycleModel.projectionWidth` for the identity projection, and `PreparationCount` constants for every expected preparation count in the file.