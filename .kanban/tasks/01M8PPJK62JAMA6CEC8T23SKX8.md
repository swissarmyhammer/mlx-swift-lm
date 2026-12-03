---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8prc1yp50rr6swpt3xskd14
  text: 'From ^h31nqgp (merged on qwen4-exp): full-attention layers use CacheList(KVCacheSimple attention, KVCacheSimple indexer keys). The fork''s staged speculative rounds (KVCacheRound / RotatingStagedKVCache) do not accept CacheList entries, so MTP verify on these layers falls back to unstaged, trim-based decoding. Decide here: accept the fallback (measure it), or teach staged rounds about a two-child CacheList. The user''s goal is speed with cache reuse; MTP must not be slower than plain. Also note that the mlx-vlm drafter uses a QSAKVCache for its one layer; in the fork that is Qwen4ExpAttention.makeCache().'
  timestamp: 2026-11-30T17:34:48.278257+00:00
- actor: claude-code
  id: 01m8ptsmqadsyzr64vygygpzd7
  text: |-
    Research (2026-11-30, branch qwen4-exp-mtp from qwen4-exp c301b144):
    - Real 4-bit-mtp: model.safetensors.index.json maps all 3821 keys INCLUDING the 54 mtp.* keys to model-mtp-00001-of-00001.safetensors, and that file name starts with "model", so both the index path and the conventional model*.safetensors fallback of safetensorWeightURLs pick all 23 files (105 GiB, and ModelWeightResidency raises to cover all of it). The Inkling 2 pattern (additionalWeightFiles + excludedCheckpointNamespaces) still resolves through the index, so it does not meet the hard requirement. Plan: a new MLXLMCommon protocol whose model names the ONLY files it loads; loadWeights uses those names for every selection but .skipped and throws if one is missing.
    - mtp file layout: experts already split and quantized as mtp.layers.0.mlp.switch_mlp.{gate,up,down}_proj (4-bit gs32), the three hyper connections' input_mix_weight_down/up and block_inject_weight 4-bit gs32, everything else bf16 (attention q/k/v/o, indexer, fc_embedding/fc_hidden, shared expert, mlp.gate). config.json per-layer quantization keys are "mtp.layers.0...." so the drafter keeps an `mtp` module namespace (as Qwen35MTPDraftModel). Norms are stored centered (mlx-vlm Qwen4ExpRMSNorm uses 1 + w, no conversion), so the drafter sanitize always folds 1 + w on pre_fc_norm_*, hc_norm, q_norm, k_norm, q_layernorm, k_layernorm, and merges block_inject_weight into input_mix_weight_down.
    - mlx-vlm drafter: forward returns (mixer(streams), streams); logits = target lm_head(drafter mixer(streams)); the chained hidden is the drafter's own pre-mixer streams [B,T,4d]. The fork's ShiftedMTPDrafter takes an lmHead Linear, so it needs a head closure (lm_head after the drafter's mixer).
    - mlx-vlm accept_verified_tokens keeps the drafter's own entries for accepted drafts; the fork's commit re-appends from the target verify hidden (equal to a cold prefill). Goldens therefore cover fuse, prefill seed, and the chain; commit equivalence is a Swift-side property test.
    - mlx-vlm imports with bare namespace packages plus `uv run --python 3.12 --with mlx --with numpy --with pillow --with transformers`.
    - Download: a registry entry with downloadPatterns [model-mtp-00001-of-00001.safetensors, config.json] keeps a by-id drafter load from fetching 105 GiB.
    - Target requirement (for ^nrkamm2): protocol Qwen4ExpMTPTarget (embedding, lm_head, stream shape) plus emitting the pre-mixer streams to mtpLastHiddenStatesKey under mtpEmitFlagKey. Sent to main for relay.
  timestamp: 2026-11-30T18:17:10.634520+00:00
- actor: claude-code
  id: 01m8pwb4q2a03me144rz4s6f51
  text: |-
    Drafter landed on branch qwen4-exp-mtp (from qwen4-exp c301b144): 151d8da5 (ExclusiveWeightFilesProviding + WeightFileSelection.named), b979bc42 (drafter, sanitize, registration, tests).
    - Registration name: MTPDrafterRegistration.qwen4Exp (registers model_type qwen4_exp in MTPDrafterTypeRegistry.shared). Registry entry MTPDrafterRegistry.qwen3_8_flash_next_4bit_mtp downloads [model-mtp-00001-of-00001.safetensors, config.json].
    - TARGET REQUIREMENT for ^nrkamm2: adopt `Qwen4ExpMTPTarget` (Libraries/MLXLMCommon/Qwen4ExpMTPTarget.swift; in MLXLMCommon so an MLXVLM target can adopt it): mtpTokenEmbedding, mtpLMHead (nil = tied), mtpHyperStreams (Qwen4ExpHyperStreamShape). When the passed state has mtpEmitFlagKey, write the PRE-MIXER hyper streams [B, T, hc_count*hidden] to mtpLastHiddenStatesKey, and hand each chunk to feedMTPPrefillChunk in a chunked prepare. For in-place verify (SpeculativeCacheRewindModel + GDN snapshot slots, as Qwen35) CacheList is fine: canRewindSpeculativeVerify recurses into CacheList children, so the staged-round refusal only matters when the target does not verify in place.
    - Reuse: Qwen35SparseMoeBlock.init(hiddenSize:expertCount:expertsPerToken:intermediateSize:sharedIntermediateSize:normalizesTopK:) for the drafter MoE (same keys); the drafter's decoder layer is Qwen4ExpMTPDecoderLayer until the model's layer lands.
    - Positions: Qwen4ExpAttention reads positions from its cache offset; a cold start at a warm position shifts every q and k alike, and RoPE scores depend only on distance, so positionOffset does not enter (mlx-vlm uses absolute positions; the difference is rounding only).
    - Goldens: scratchpad goldens-mtp/mtp_goldens.py (mlx-vlm 0.7.12 drafter, bare-namespace import, needs pillow + transformers in uv). Two greedy near-ties hit with a 0.5 head scale; head scale 8 removed them. Mutation check: dropping the 1 + w fold fails 5 tests.
    - Open: progress byte count (safetensorsByteCount) still counts the whole directory for a drafter load, since it runs before the model exists; only the progress fraction is affected (Inkling has the same).
    - Waiting for ^nrkamm2 on qwen4-exp for the end-to-end tests (greedy MTP == plain greedy, two-turn ChatSession reuse, CacheList fallback measurement).
  timestamp: 2026-11-30T18:44:12.642788+00:00
- actor: claude-code
  id: 01m8pxyw50sbxyzcn75c5fge7k
  text: |-
    After ^nrkamm2 (2236adf9): eb21b71c switches the drafter to Qwen4ExpConfiguration + Qwen4ExpDecoderLayer(.fullAttention, pleLayerIndex: nil), so qwen4_exp has ONE MoE (the model's float32 router); the Qwen35SparseMoeBlock size init is reverted. All drafter goldens still pass.

    BLOCKER for the end-to-end acceptance (measured, not guessed): MTPSpeculativeTokenIterator on the tiny Qwen4ExpModel throws `.unsupportedSpeculativeCache` at init (test Qwen4ExpMTPGenerationTests, uncommitted). Cause:
    - The iterator verifies either in place (target conforms to SpeculativeCacheRewindModel, recurrent leaves keep per-token snapshot slots, canRewindSpeculativeVerify) or through a staged round (KVCacheStorage.beginRound).
    - Staged rounds can never serve this target: KVCacheRoundStrategyFactory returns nil for every recurrent leaf (ArraysCache GDN/PLE), independent of CacheList. So "teach staged rounds about a two-child CacheList" would not help.
    - In place already handles CacheList (canRewindSpeculativeVerify and rewindSpeculativeEntries recurse/trim a CacheList). What is missing is target-side: Qwen4ExpModel is not a SpeculativeCacheRewindModel, its GDN does not save GatedDeltaDecodeKernel snapshots under mtpVerifyKeepsSnapshotsKey, and its linear caches are plain ArraysCache (MambaCache.selectSpeculativeSlot restores 2 slots only). The 4-slot PLE caches also need their PLE conv state (slot 2) and n-gram context (slot 3) rewound per verify token.
    DECISION on ^h31nqgp: keep CacheList; do not add CacheList to staged rounds (dead path for a hybrid target). MTP for qwen4_exp requires in-place verify in the target. Asked the coordinator whether I implement that (Qwen4Exp.swift/GDN/PLE caches, owned by ^nrkamm2) or whether it goes to a new card.
  timestamp: 2026-11-30T19:12:27.808878+00:00
- actor: claude-code
  id: 01m8pxz9xwbk3qzrrmv1yy8gt5
  text: |-
    ### implement — stuck
    - evidence: branch qwen4-exp-mtp, commits d428896a (named weight files), 667a6253 (drafter), eb21b71c (drafter on the model's config/decoder layer/MoE); all merged-able on top of qwen4-exp 2236adf9, not pushed. Before the rebase all five bundles were green: MLXLMTests 1293 XCTest + 2929 Swift Testing, 3 known issues already in the suite; MLXGuidedGenerationTests 96; MLXFoundationModelsTests 776; CXGrammarTests 7; MLXHuggingFaceMacrosTests 11. After eb21b71c, all qwen4_exp MTP drafter suites pass. The 2 uncommitted end-to-end tests fail with .unsupportedSpeculativeCache.
    - blocker: the target has no in-place speculative verify (no SpeculativeCacheRewindModel, no GDN snapshot slots, no rewind of the PLE slots), and a staged round cannot hold recurrent leaves. The greedy MTP == plain test, the acceptance rate and the two-turn ChatSession MTP test cannot run until this exists.
    - next: the coordinator decides whether this card implements the target's in-place verify or a new card does it.
  timestamp: 2026-11-30T19:12:41.916141+00:00
- actor: claude-code
  id: 01m8pznanc6yn57xxehb8kr4b3
  text: |-
    In-place verify landed (coordinator decision: do (b) in this card). Branch qwen4-exp-mtp on 41c0cc22: 567e8cdd (MambaCache extra-slot windows), ccac3b43 (qwen4_exp target verifies in place), 81cf4efc (drafter block cap + end-to-end tests).
    - DECISION (CacheList vs staged round, ^h31nqgp): keep CacheList and add NO staged-round support. A staged round cannot hold the recurrent leaves of this hybrid target, so that path stays closed whatever CacheList does. The in-place rewind already trims both children of the CacheList. The coordinator agreed.
    - Target: under mtpVerifyKeepsSnapshotsKey, Qwen4ExpGatedDeltaNet keeps a GatedDeltaDecodeKernel snapshot per verify token (one-token op-path updates, through Snapshots.gatedDeltaUpdate with the conv window). Qwen4ExpPLELayer and Qwen4ExpNGramEmbedding record the input windows of their slots 2 and 3 (saveSpeculativeWindow). The linear caches are MambaCache(slotCount: 2 or 4). Qwen4ExpModel: SpeculativeCacheRewindModel with depth GatedDeltaDecodeKernel.mostRewoundTokens; the drafter's maximumBlockSize is mostTokens. The rewind of a verify pass now also restores the extra slots of a MambaCache.
    - Found by the end-to-end test: the iterator asserts unless the target writes mtpSharedKVSourceIndicesKey. The target now writes an empty one, because the drafter reads no target K/V.
    - Acceptance results (tiny model): greedy MTP equals plain greedy with the qwen4_exp drafter, and with ScriptedRejectionDrafter covering every count of rejected drafts at block sizes 2, 4 and 6. Rewinding a verify by 1 to 3 tokens leaves the cache of a run of the kept tokens: GDN states, PLE slots and attention all within 1e-5. A two-turn ChatSession with MTP reuses the first turn's cache (cachedPromptTokenCount equals the first total), speculates (passthroughReason nil, proposed > 0), and matches a cold greedy run. Acceptance rate with random drafter weights: 0/39 drafts at block 4. That is expected for an untrained head; the real rate needs the 4-bit-mtp on the 2-Mac split.
    - Overlap with ^rt09ttf: the GDN edit is confined to the snapshot path (a new private deltaRule plus the save) and the PLE edit to the slot windows. No change to head storage or to the lookup.
  timestamp: 2026-11-30T19:42:12.140546+00:00
- actor: claude-code
  id: 01m8pznfxcmynj39kdx3dsgnjm
  text: |-
    ### implement — changed
    - evidence: commits 567e8cdd, ccac3b43, 81cf4efc on qwen4-exp-mtp (on 41c0cc22, not pushed), after d428896a, 667a6253, eb21b71c (already merged). The run of all five bundles at 81cf4efc was green: MLXLMTests passed (1293 XCTest, 0 failures; the Swift Testing run passed with the 3 known issues already in the suite), MLXGuidedGenerationTests 96 passed, MLXFoundationModelsTests 776 passed, CXGrammarTests 7 passed, MLXHuggingFaceMacrosTests 11 passed.
    - files: Libraries/MLXLMCommon/{Load.swift, LanguageModel.swift, QwenMTP.swift, ArraysCache.swift, MTPDrafterModelFactory.swift, Qwen4ExpMTPTarget.swift}, Libraries/MLXLLM/{Models/Qwen4ExpMTP.swift, Qwen4ExpMTPRegistration.swift, Models/Qwen4Exp.swift, Models/Qwen4ExpPLE.swift, Models/Qwen35MTP.swift}, Libraries/MLXVLM/Models/Qwen35MTP.swift; tests Qwen4ExpMTP*, Qwen4ExpVerifyRewindTests, MambaCacheSpeculativeWindowTests, LoadWeightsTests, Qwen4ExpPromptCacheTests, Inkling2DraftTests.
    - open: the real acceptance rate (2-Mac 4-bit-mtp run, ^rt09ttf); the load-progress byte count of a drafter load still counts the whole directory; once pushed, send the sha and MTPDrafterRegistration.qwen4Exp to foundationmodelsacpagent-a1 and foundationmodelscluster-a7.
    - next: review
  timestamp: 2026-11-30T19:42:17.516341+00:00
- actor: claude-code
  id: 01m8w7vcbtwb63mzd5e3v85224
  text: |-
    ### review — findings
    - requirements check on origin/stable efdeb61c: drafter Libraries/MLXLLM/Models/Qwen4ExpMTP.swift (pre_fc norms, fc_embedding/fc_hidden per stream, one Qwen4ExpDecoderLayer(.fullAttention, pleLayerIndex: nil), hyper_connection_mixer, target lm_head; sanitize :290-305 strips the mtp prefixes, splits experts, merges block inject); registration Libraries/MLXLLM/Qwen4ExpMTPRegistration.swift (MTPDrafterRegistration.qwen4Exp), target protocol Libraries/MLXLMCommon/Qwen4ExpMTPTarget.swift; HARD requirement: exclusiveWeightFiles == [model-mtp-00001-of-00001.safetensors] (test namesTheMTPFile) and loadsOnlyTheMTPFile loads from a directory with the full index + MTP file; real layout of 54 tensors fills the drafter (realTensorsFillTheDrafter); acceptance: greedyMatchesPlainGreedy, everyRejectedDraftCountMatchesPlainGreedy, speculates (Qwen4ExpMTPGenerationTests), two-turn ChatSession MTP reuse (Qwen4ExpPromptCacheTests), in-place verify rewind (Qwen4ExpVerifyRewindTests). Real-checkpoint MTP on 2 Macs: memory qwen38-flash-next-status (MTP 17/17 accepted at 55-68 tok/s, then 98-104 tok/s with fast synch; bench 81% drafts accepted).
    - evidence: review file on Qwen4ExpMTP.swift, Qwen4ExpMTPRegistration.swift (clean), Qwen4ExpMTPTarget.swift (clean), Qwen4ExpMTPTests.swift, Qwen4ExpMTPGenerationTests.swift, Qwen4ExpVerifyRewindTests.swift (clean), Qwen4ExpMTPFixtures.swift (clean), Qwen4ExpMTPCheckpointLayout.swift — 58 findings: Qwen4ExpMTP.swift:331; Qwen4ExpMTPTests.swift:188,360; Qwen4ExpMTPGenerationTests.swift:53; Qwen4ExpMTPCheckpointLayout.swift:17-70.
    - next: fix on branch qwen4-exp-card-gate, re-review
  timestamp: 2026-12-02T20:41:31.258919+00:00
- actor: claude-code
  id: 01m8wnys8bm768pr0ace9t96me
  text: |-
    ### implement — changed
    - evidence: branch qwen4-exp-card-gate, commit 611b1b34 (range efdeb61c..611b1b34), pushed. Fixes every finding recorded 14:06-14:32: named expert axis + gate/up names in Qwen4ExpMTP.splitExperts; weightMap built in one expression; preparedState generalized; Array(iterator) drains; the real MTP layout moved to data (Tests/MLXLMTests/Resources/Qwen4ExpMTPLayout.json, .copy in Package.swift), Qwen4ExpMTPCheckpointLayout reads it. Five bundles green (see ^vh5rfq1 comment).
    - next: coordinator re-reviews in the main checkout (files: Qwen4ExpMTP.swift, Qwen4ExpMTPTests.swift, Qwen4ExpMTPGenerationTests.swift, Qwen4ExpMTPCheckpointLayout.swift; unchanged and clean: Qwen4ExpMTPRegistration.swift, Qwen4ExpMTPTarget.swift, Qwen4ExpVerifyRewindTests.swift, Qwen4ExpMTPFixtures.swift).
  timestamp: 2026-12-03T00:48:02.827196+00:00
- actor: claude-code
  id: 01m8wt1626v3t9m11saf8xqehn
  text: |-
    ### review — findings
    - evidence: review sha efdeb61c..611b1b34 (11 runs, each 1/14 tasks failed: duplication validator batch did not parse), restricted to this card's files — 1 finding: Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:31 (reuse/reuse, surfaced in run 11 only). Tests/MLXLMTests/Resources/Qwen4ExpMTPLayout.json not reviewed (no validator matches).
    - next: resolve the 2026-12-02 19:49 Review Findings, re-review; the duplication validator gap needs a working engine run
  timestamp: 2026-12-03T01:59:15.782792+00:00
- actor: claude-code
  id: 01m8x4zv2qtvk8z0kefgbsn9ac
  text: |-
    ### review — findings
    - evidence: review sha 611b1b34..276ed7d5; 1 finding on this card — Tests/MLXLMTests/DeepSeekV4IndexerTests.swift:624 (duplication/duplication)
    - next: resolve the 2026-12-02 23:07 Review Findings section; card stays in review
  timestamp: 2026-12-03T05:10:46.103625+00:00
- actor: claude-code
  id: 01m8xa28zstp02k8vzfgm16bdn
  text: |-
    ### review — clean
    - evidence: `review sha 276ed7d5..7a8a2c34` — 0 findings, 8 files reviewed, 14/14 validator tasks attempted, 0 failed, 0 skipped; every prior finding checked
    - next: done
  timestamp: 2026-12-03T06:39:28.761739+00:00
depends_on:
- 01M8PPHCDB20S7EBCYWVH5RFQ1
- 01M8PPHQ511PZDWPZ9BH31NQGP
position_column: done
position_ordinal: ffffffbc80
title: 'qwen4_exp: MTP drafter from the target''s own model-mtp file'
---
Part of ^bwxh369 (umbrella; read its comments). Branch: qwen4-exp.

Reference: mlx-vlm at /System/Volumes/Data/Users/wballard/.cache/uv/archive-v0/5gvEHnhvvg8s1VF1/mlx_vlm/speculative/drafters/qwen4_exp_mtp/ (qwen4_exp_mtp.py, config.py, split.py) and ../mtp_base.py (AutoregressiveMTPDraftModel). The drafter: pre_fc_norm_embedding (d) and pre_fc_norm_hidden (one RMSNorm across all hc·d), fc_embedding, fc_hidden applied per stream, fused = proj_embed[..., None, :] + proj_hidden, one Qwen4Exp decoder layer with QSA attention and no PLE, then hyper_connection_mixer, then the target's lm_head. Input hidden is the target's pre-mixer hyper streams [B, T, 4·2560]. sanitize strips mtp. / model.mtp. / language_model.mtp. and splits experts.gate_up_proj.

Fork integration: follow how Qwen35MTP.swift (Libraries/MLXLLM/Models and MLXVLM) plugs into ResumableMTPDrafterModel / MTPSpeculativeTokenIterator / ShiftedMTPDrafter / QwenMTP.makeCache, and how Inkling 2's drafter names its own mtp.safetensors. Add an MTPDrafterRegistration for qwen4_exp.

HARD requirement from Router: the drafter loader reads model.safetensors.index.json first. When the full model is cached, that index is valid and would load the main weights as the drafter. The qwen4_exp registration must name its own file explicitly (model-mtp-00001-of-00001.safetensors, 54 mtp.* tensors) and never resolve through the index. Test: load the drafter from a directory that holds the full index plus the mtp file, and get exactly the mtp tensors.

Depends on the PLE/GatedResidual and QSA cards for the layer pieces. The target model (assembly card ^ the 'assemble the model' card) is needed for the end-to-end test. Build the drafter module and its unit tests (tiny config, goldens from the mlx-vlm reference via `uv run --with mlx --with numpy`, PYTHONPATH set to the uv archive's parent if usable) as soon as the layer cards land. Do the end-to-end MTP generation after assembly.

Acceptance: greedy MTP output equals plain greedy output on the tiny model; the acceptance rate is reported; MTP with ChatSession prompt-cache reuse across two turns works (user requirement). Real-checkpoint MTP on the 4-bit-mtp needs the 2-Mac cluster (sharding card). On one Mac, check the drafter loads from the 4-bit-mtp directory: index present, mtp file only, 1.61 GiB.

Tell foundationmodelsacpagent-a1 and foundationmodelscluster-a7 (SendMessage) the MTPDrafterRegistration name and the sha when pushed. Build and test per CLAUDE.md; swift-format; commit on qwen4-exp. #qwen4-exp #mtp

## Review Findings (2026-12-02 14:06)

> Scope: `review file Libraries/MLXLLM/Models/Qwen4ExpMTP.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Libraries/MLXLLM/Models/Qwen4ExpMTP.swift:331` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.

## Review Findings (2026-12-02 14:10)

> Scope: `review file Tests/MLXLMTests/Qwen4ExpMTPTests.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/Qwen4ExpMTPTests.swift:188` `swift/immutability` — `weightMap` is a `var` accumulator that is built and then overwritten key by key in a loop. Every reader has to walk the loop to learn the final mapping, and the mutable value is in scope for the whole block. Build the mapping in one expression with `let`, concatenating the two mapped sequences: `let weightMap = Dictionary(uniqueKeysWithValues: mtpWeights.keys.map { ($0, Qwen4ExpMTPCheckpointLayout.fileName) } + targetKeys.enumerated().map { ($1, shards[$0 % shards.count]) })`.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPTests.swift:360` `reuse/reuse` — The cold-prefill path rebuilds the drafter state by hand (`makeState` followed by `prepareDrafterState` with the same argument list). Lines 360-368 repeat the body of the file's own helper `preparedState` (lines 31-34) and differ only in the prompt tokens, the target hidden rows, and the first bonus. This is a near-match that was copied rather than extended, so the two copies can drift apart. Generalize `preparedState` to take `promptTokens`, `targetHidden`, and `firstBonus` as parameters, with the current fixture values as defaults. Then `var cold = try preparedState(drafter, target: target, promptTokens: ..., targetHidden: ..., firstBonus: MLXArray([commitFinalToken]))` replaces lines 360-368.

## Review Findings (2026-12-02 14:13)

> Scope: `review file Tests/MLXLMTests/Qwen4ExpMTPGenerationTests.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/Qwen4ExpMTPGenerationTests.swift:53` `swift/immutability` — `var output: [Int]` is a mutable accumulator filled by a `while let` loop over `iterator.next()`, with no per-token logic that a map cannot express. The collection is mutable for the whole loop. Drain the iterator into a `let`, e.g. `let output = Array(IteratorSequence(iterator))`, once `MTPSpeculativeTokenIterator` is confirmed to conform to `IteratorProtocol`.

## Review Findings (2026-12-02 14:32)

> Scope: `review file Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift` — reviewed the whole of each named file. 1 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:17` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:18` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:19` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:20` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:21` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:22` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:23` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:24` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:25` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:26` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:27` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:28` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:29` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:30` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:31` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:32` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:33` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:34` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:35` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:36` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:37` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:38` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:39` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:40` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:41` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:42` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:43` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:44` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:45` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:46` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:47` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:48` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:49` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:50` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:51` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:52` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:53` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:54` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:55` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:56` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:57` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:58` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:59` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:60` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:61` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:62` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:63` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:64` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:65` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:66` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:67` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:68` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:69` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.
- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:70` `code-hygiene/magic-numbers-swift` — Magic numbers should be replaced by named constants.

## Review Findings (2026-12-02 19:49)

> Scope: `review sha efdeb61c..611b1b34` — reviewed the diffs only — lines this change added or modified, restricted to this card's files. Items are the distinct confirmed findings of 11 engine runs over the range.

> ⚠️ 1/14 review tasks failed in every run — results are INCOMPLETE. The failed task is the `duplication` validator on the batch of `Libraries/MLXLLM/Models/Qwen4Exp*.swift`, `Package.swift` and most `Tests/MLXLMTests/Qwen4Exp*` files ("fleet task response did not parse into findings").

> 1 file(s) not reviewed — no validator matched:
> - `Tests/MLXLMTests/Resources/Qwen4ExpMTPLayout.json` — no validator matches this file

- [x] `Tests/MLXLMTests/Qwen4ExpMTPCheckpointLayout.swift:31` `reuse/reuse` — `resourceData()` reimplements the bundle-resource load (`Bundle.module.url(forResource:withExtension:)`, a `CocoaError` on miss, then `Data(contentsOf:)`). Several other test files already perform this same load for their own JSON fixtures, so the pattern is duplicated rather than shared. Add one shared helper in the test support target that takes a resource name and extension and returns its `Data`, and have this file and the DeepSeekV4 fixtures call it. Keep the per-file decoding in each caller.
  - 276ed7d5: `TestResource.data(named:extension:in:)` in Tests/MLXLMTestSupport/TestResource.swift (it takes the bundle, since `Bundle.module` belongs to each target); called from Qwen4ExpMTPCheckpointLayout and the DeepSeekV4 Configuration, Indexer, Compressor and QuantizationPlan tests, each keeping its own decode.

## Review Findings (2026-12-02 23:07)

> Scope: `review sha 611b1b34..276ed7d5` — reviewed the diffs only — lines this change added or modified. 21 file(s) reviewed, 0 not reviewed.

- [x] `Tests/MLXLMTests/DeepSeekV4IndexerTests.swift:624` `duplication/duplication` — `publishedConfiguration()` repeats the same decode of the same fixture as the other test files. It is a verbatim copy of the body in DeepSeekV4CompressorTests, so any change to the fixture or decode must be made in each copy. Replace the body with a call to the shared fixture-decoding helper (see the finding on DeepSeekV4CompressorTests.swift:473), and delete the local copy.
  - 7a8a2c34: `DeepSeekV4PublishedConfiguration.model()` / `.base()` in Tests/MLXLMTests/DeepSeekV4PublishedConfiguration.swift is the one decode; the local copies in the DeepSeekV4 Configuration, Indexer, Compressor and QuantizationPlan tests and in KVCacheByteCountTests and PromptCacheTemplateRestoreTests are deleted.