---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8pq9sd4s0f5xtrvnpz4dya3
  text: 'mlx-community/Qwen3.8-Flash-Next-OptiQ-2bit is downloaded to the local HF cache (75 GiB, 34 files): snapshot 378a28d455c35545eaa9e2ccb75db9f2490fd2f7. Pin this revision in the IntegrationTesting #hubDownloader() test. The 4-bit-mtp is also cached (models--mlx-community--Qwen3.8-Flash-Next-4bit-mtp).'
  timestamp: 2026-11-30T17:16:05.412500+00:00
- actor: claude-code
  id: 01m8prc5sgkdm14y1pwe6g8mve
  text: 'From ^h31nqgp (merged on qwen4-exp at the merge commit): call Qwen4ExpAttention(Qwen4ExpAttentionConfiguration(...)) and Qwen4ExpAttention.makeCache() -> CacheList(attention, indexer); callAsFunction(x, mask:, cache: CacheList?, leftPadding:). RMSNorm weights are used as stored, so sanitize must do the 1 + w fold (q_norm, k_norm, q_layernorm, k_layernorm) by the reference rule. Open follow-ups: (1) the fused quantized q/k/v projection (+ index_qk_proj), as Qwen35 does, for speed; (2) KV-cache quantization skips the indexer cache (affine); TurboQuant and variance-normalized are unchecked with the indexer cache, so make the cache plan leave the indexer child unquantized; (3) the indexer''s top-k tie order can differ from Python on a real checkpoint (ReLU gives exact-zero ties), so the first-token match against the reference may differ past the 2048-token budget. Compare short prompts.'
  timestamp: 2026-11-30T17:34:52.208748+00:00
- actor: claude-code
  id: 01m8psvxbfahmwfxf3gxs8c33z
  text: |-
    CHANGE (2026-11-30, from foundationmodelsacpagent-a1, on behalf of the user): the user deleted the Qwen3.8-Flash-Next-OptiQ-2bit download. Do NOT download it again, and drop the earlier pin comment. The only real checkpoint is mlx-community/Qwen3.8-Flash-Next-4bit-mtp (105 GiB, on both Macs), which does not fit one Mac. So the first full real-model run is the 2-Mac split in ^rt09ttf.
    This card instead uses tiny fixtures plus teacher-forced checks. A one-Mac real-weight check that fits: load the real 4-bit-mtp config and a subset of its tensors (embed_tokens, the first few layers including PLE layer 1 and at least one full-attention layer, read straight from the safetensors through the index), run them teacher-forced on a short prompt, and compare the hidden streams against the Python reference on the same subset. That exercises the real sanitize (shards.K → per-head tables, block_inject merge, 1 + w fold, mixed 4/8-bit quantization) without the 105 GiB. Message foundationmodelsacpagent-a1 before any GPU run that loads real weights.
  timestamp: 2026-11-30T18:00:56.431838+00:00
- actor: claude-code
  id: 01m8pswd8md4xqmmbxpkv2nbgc
  text: 'CHANGE (2026-11-30, the user via foundationmodelsacpagent-a1: "just test on multi mac"): SKIP the one-Mac teacher-forced subset check against the real 4-bit-mtp tensors. This card uses tiny fixtures and Python-reference goldens only, with no real-weight GPU run. Real-model testing happens only through the 2-Mac split in ^rt09ttf. Make sanitize testable on a synthetic checkpoint in the real naming (language_model.*, shards.K, block_inject_weight, mixed 4/8-bit quantization overrides), so ^rt09ttf hits few surprises. Priority: land this card quickly so ^rt09ttf can start.'
  timestamp: 2026-11-30T18:01:12.724824+00:00
- actor: claude-code
  id: 01m8pvd9sn35jctd5xfptk2hqz
  text: |-
    Picked up on branch qwen4-exp-model (worktree branch reset to c301b144; qwen4-exp itself is checked out in the main repo). Research:
    - Real 4bit-mtp headers: mlx-vlm layout (language_model.*), conv1d already mlx (C,K,1), block_inject_weight quantized 4-bit [4 rows], 128 n-gram shards x 2500012 rows (16 heads of ~20M, head dim 160), mlp.gate + shared_expert_gate 8-bit gs64 via per-layer quant keys `language_model.model.layers.N.mlp.gate`. Since the names carry `language_model.` + `shards.K`, the reference folds 1+w (fold=True) for this checkpoint. text eos_token_id = 248044.
    - The default prepareCheckpoint only rewrites tensors, not per-layer quant keys: a sanitize that strips `language_model.` in weights only would load the 8-bit gates as 4-bit. So prepareCheckpoint maps names with ModelCheckpoint.mapNames (tensors and quant keys together) and moves the shard quant settings to the per-head tables.
    - Qwen35GatedDeltaNet cannot be reused: its output norm (Qwen3NextRMSNormGated + decode kernels) is SiLU; qwen4_exp's output_gate_type is sigmoid. New Qwen4ExpGatedDeltaNet on the op path (gatedDeltaUpdate + GatedDeltaQueryKeyNorm). Perf (fused projections, decode kernels with sigmoid gate, compiled decode) is follow-up work.
    - loadModelContainer tries the VLM factory first; it has no qwen4_exp, so registering qwen4_exp in LLMModelFactory alone resolves it to the text model; vision/mtp namespaces are excluded from reading.
    - Default LLMModel.prepare already calls feedMTPPrefillChunk with the output state, so emitting the hyper streams from callAsFunction(_:cache:state:) covers chunked prefill for the drafter.
    Fixture: tools/qwen4exp_model_goldens.py builds a tiny model in the reference, quantizes it mixed (4/32 + 8/64 gates), writes it in the real naming (language_model.*, shards.K padded, block_inject_weight, w norms, one torch-layout conv, junk mtp/vision tensors + quant keys), reloads it through the reference sanitize (round-trip asserted), and writes goldens (one-shot logits, chunked + decode logits, pre-mixer hyper streams).
  timestamp: 2026-11-30T18:27:54.805256+00:00
- actor: claude-code
  id: 01m8pwj7xkbbtmf4ytcdd07saf
  text: |-
    ## Design note (for ^t23skx8 MTP drafter and ^rt09ttf TP) — branch qwen4-exp-model @ 06232f78
    Types (MLXLLM):
    - Qwen4ExpConfiguration { modelType, textConfiguration: Qwen4ExpTextConfiguration } (Codable; validates ple_layer_ids are linear layers, rope_theta present). Registered "qwen4_exp" in LLMModelFactory; loadModelContainer falls through the VLM factory (no qwen4_exp there) to the text model. No vision tower loaded; mtp/vision namespaces are excluded from reading.
    - Qwen4ExpModel (LLMModel, KVCacheDimensionProvider, LoRAModel): `model: Qwen4ExpModelInner`, `lm_head`, `kvHeads` (internal set), `mtpTokenEmbedding: Embedding`, `mtpLMHead: Linear?`, `newCache` (ArraysCache(2) or ArraysCache(4) with PLE for linear; Qwen4ExpAttention.makeCache() = CacheList(KVCacheSimple, KVCacheSimple) for full), `prepareCheckpoint` / `sanitize` (Qwen4ExpSanitize.swift).
    - Qwen4ExpModelInner: `embed_tokens`, `layers: [Qwen4ExpDecoderLayer]`, `hyper_connection_mixer`; `hyperStreams(_:cache:)` returns the pre-mixer streams.
    - Qwen4ExpDecoderLayer: keys linear_attn / self_attn / mlp / ple / attn_hyper_connection / mlp_hyper_connection. `init(_ text:, kind: Qwen4ExpLayerKind (.linearAttention/.fullAttention), pleLayerIndex: Int?)` — the drafter builds a full-attention layer with no PLE through it; `init(_ text:, layerIndex:)` for the backbone. `callAsFunction(_ hyper, mask:, convMask:, cache:, ids:)`; `makeCache()`.
    - Qwen4ExpGatedDeltaNet (keys as reference; head counts `keyHeads`/`valueHeads` are vars, keyDim/valueDim/convDim derived), Qwen4ExpRMSNormGated (sigmoid|silu), Qwen4ExpSparseMoeBlock (gate / switch_mlp / shared_expert (Qwen3NextMLP) / shared_expert_gate).
    Drafter hyper streams: when LMOutput.State has mtpEmitFlagKey = true, Qwen4ExpModel.callAsFunction(_:cache:state:) writes the PRE-mixer streams [B, T, hc*hidden] to mtpLastHiddenStatesKey; the default LLMModel.prepare passes that state to feedMTPPrefillChunk for every chunk. Tested against the reference streams (Qwen4ExpModelTests). Conformance to Qwen4ExpMTPTarget (MLXLMCommon, from ^t23skx8) is not added yet because the protocol and Qwen4ExpHyperStreamShape are not on this base: when the branches meet, add `extension Qwen4ExpModel: Qwen4ExpMTPTarget { var mtpHyperStreams { .init(hiddenSize:, streamCount: hyperConnectionCount, vocabularySize:) } }`. Sanitize keeps dropping mtp.*.
    MoE reuse: I did not reuse Qwen35SparseMoeBlock. The reference routes on float32 logits (`gate(x.astype(float32))`, top-k, softmax over the top-k); Qwen35SparseMoeBlock runs the router in x's dtype (bf16 on the real checkpoint), and its new init(hiddenSize:expertCount:...) is not on this base. Same parameter keys, so swapping later is a one-line change if that block gets a float32-router option (e.g. `routesInFloat32: true`); TP can shard my block with the Qwen35 expert splits as is.
    TP hooks (^rt09ttf): shard per decoder layer through `model.layers`: GDN by heads (in_proj_qkv split q/k/v segments like Qwen35TensorParallelPlan.gatedDeltaInputSegments, in_proj_z/b/a, conv1d, dt_bias/A_log, norm, out_proj input shard), then set `keyHeads`/`valueHeads`; attention by heads (Qwen4ExpAttention heads are `let` from ^h31nqgp — needs an adopt method; the indexer stays whole or replicated); MoE like Qwen35 (experts' inner width + shared expert, router/shared gate whole, one all-sum). Hyper connections, PLE (n-gram tables could split by head via Qwen4ExpNGramEmbedding.lookup + all-sum), embed and lm_head stay whole. Update `kvHeads` after sharding.
    Follow-ups carded: ^trrkyav (fast decode path), ^25rdvae (GenerateParameters in newCache: maxKVSize / KV quant skipping the indexer; left-padded batches).
  timestamp: 2026-11-30T18:48:05.299787+00:00
- actor: claude-code
  id: 01m8px8nxhfteam1ten7g1hfbs
  text: |-
    Rebased qwen4-exp-model onto qwen4-exp a50827e8. Commits: 5f084e67 (model assembly, sanitize, tests, fixture) and 7d620a66 (Qwen4ExpModel adopts Qwen4ExpMTPTarget; mtpHyperStreams = (hidden_size, hc_count, vocab_size)). MLXLMTests green after the rebase: 1293 XCTest + 2968 Swift Testing tests (3 known issues in other suites, there before this work).
    Qwen35SparseMoeBlock: still not reused. Its router runs in x's dtype (bf16 on the real checkpoint) and softmaxes all 512 logits; the reference routes on float32 logits (`gate(x.astype(float32))`) and softmaxes the top-10. The tiny float32 goldens would not show the difference, but on the real checkpoint bf16 router logits can change near-tie picks and the expert weights. If the drafter agent adds a float32-router option to its init, Qwen4ExpDecoderLayer can switch with one line, because the keys match (gate / switch_mlp / shared_expert / shared_expert_gate).
    Failed approach to note: the first ChatSession test read the last template render as the second-turn prompt, but the session also renders probes (messages with empty content) to find the end of the last message, so the last render is a probe. The test now uses the longest render.
  timestamp: 2026-11-30T19:00:20.529158+00:00
- actor: claude-code
  id: 01m8pxcf7absfbava56a0gdv9d
  text: |-
    ### implement — changed
    - evidence: branch qwen4-exp-model, commits 5f084e67 + 7d620a66 on qwen4-exp a50827e8. Files: Libraries/MLXLLM/Models/{Qwen4Exp,Qwen4ExpConfiguration,Qwen4ExpSanitize}.swift (new), Qwen4ExpCheckpoint.swift (noPLELayer error), LLMModelFactory.swift (qwen4_exp), Package.swift (resources), Tests/MLXLMTests/{Qwen4ExpModelTests,Qwen4ExpSanitizeTests,Qwen4ExpPromptCacheTests,Qwen4ExpTinyFixture}.swift, Resources/Qwen4ExpTiny + Qwen4ExpTinyGoldens.safetensors, HybridRecurrentCacheOffsetTests (qwen4Exp), tools/qwen4exp_model_goldens.py.
    - tests (xcrun xctest, all five bundles, built with swift build --build-tests): MLXLMTests 1293 XCTest + 2968 Swift Testing passed (3 known issues, pre-existing, in other suites); MLXFoundationModelsTests 776 passed; MLXGuidedGenerationTests 96; CXGrammarTests 7; MLXHuggingFaceMacrosTests 11. 0 failures.
    - No real checkpoint downloaded or loaded (per the CHANGE comments); safetensors headers only.
    - next: /review. Real-model run is ^rt09ttf.
  timestamp: 2026-11-30T19:02:24.746023+00:00
depends_on:
- 01M8PPHCDB20S7EBCYWVH5RFQ1
- 01M8PPHQ511PZDWPZ9BH31NQGP
position_column: doing
position_ordinal: '80'
title: 'qwen4_exp: assemble the model, load the checkpoint, generate on one Mac with prompt-cache reuse'
---
Part of ^bwxh369 (umbrella). Branch: qwen4-exp. Builds on ^vh5rfq1 (PLE, GatedResidual) and ^h31nqgp (QSA attention).

Reference: mlx-lm bf0446b at /private/tmp/claude-501/-Users-wballard-github-swissarmyhammer-mlx-swift-lm/cec423ac-677b-4ab7-8064-e88048281eea/scratchpad/ref/mlx-lm/mlx_lm/models/qwen4_exp/ (model.py, config.py, checkpoint.py sanitize, layers.py GatedDeltaNet/SparseMoeBlock/DecoderLayer).

Scope:
- Configuration: model_type qwen4_exp with text_config (qwen4_exp_text). Mixed quantization: 4-bit gs32 default, 8-bit gs64 on mlp.gate and shared_expert_gate. Read the per-key quantization overrides.
- GatedDeltaNet: in_proj_qkv / in_proj_z / in_proj_b / in_proj_a (separate, unlike Qwen3.5's fused in_proj_qkvz), conv1d, RMSNormGated with output_gate_type sigmoid. Reuse the fork's GatedDelta kernels and the Qwen3.5 GDN code where the math matches. The cache is ArraysCache; a PLE layer's cache has 4 slots (conv, recurrent, PLE conv, n-gram history). Fork rule (CLAUDE.md): ArraysCache.advance moves offset; never add a manual offset +=.
- SparseMoeBlock: float32 router logits, argpartition top-10 of 512, softmax over the top-k, SwitchGLU, shared expert with a sigmoid gate. Reuse the fork's SwitchGLU / fused router top-k.
- DecoderLayer and model: tile the embedding into hc_count=4 streams, PLE on ple_layer_ids (1-based; the real config has [2], so layer index 1), attn/mlp GatedResidual + inject, final hyper_connection_mixer (no final norm), lm_head. The model must be able to return the pre-mixer hyper streams [B, T, 4·2560] for the MTP drafter card.
- sanitize: prefixes (language_model., model.language_model.), drop vision and mtp.*, the n-gram shards to per-head tables (helpers from ^vh5rfq1), the block_inject merge, the conv1d transpose, the 1 + w fold rules (fold only for HF / mlx-vlm flat layouts, exactly as the reference decides), expert gate_up split.
- Register qwen4_exp in the LLM model type registry, and in the VLM loading path if that is how Router loads it (Router loads Qwen3.8 through loadModelContainer, the VLM path; for qwen4_exp text-only, make sure loadModelContainer resolves it, with no vision tower loaded).
- newCache: CacheList(KVCacheSimple, KVCacheSimple) for full attention, ArraysCache(2 or 4) for linear. Add qwen4_exp to HybridRecurrentCacheOffsetTests (CLAUDE.md after-merge step 2).
- Prompt-cache reuse (user requirement: speed only counts if multi-turn caching works): a ChatSession second turn must reuse the cache. The prompt cache keeps a cache only when each cache offset equals the length of its token ledger, so check the PLE n-gram history and conv slots survive checkpoint, restore and trim.

TDD: a tiny random-weight config (a few layers, mixing linear and full, one PLE layer, small experts) with a golden logits test against the Python reference (`uv run --with mlx --with numpy`, PYTHONPATH set to the clone). Also: sanitize on a synthetic checkpoint in the real naming (language_model.*, shards.K, block_inject_weight); chunked prefill plus decode equals one-shot; a two-turn ChatSession reuses the cache and matches a cold run.

Real checkpoint (IntegrationTesting, pinned through #hubDownloader(), no env gate): mlx-community/Qwen3.8-Flash-Next-OptiQ-2bit (about 75 GiB; the 4-bit-mtp at 105 GiB does not fit one Mac). Check what is in ~/.cache/huggingface/hub first. Memory: the Mac has 96 GiB and a ~77.8 GiB Metal working set, so keep the context short. Real-model GPU runs are shared with other sessions: before one, message foundationmodelsacpagent-a1 (SendMessage) and do not overlap another big run. Acceptance: coherent greedy text on a short prompt, and the first tokens match the Python reference on the same prompt if it can run here (otherwise record why).

Build and test per CLAUDE.md, all five bundles before calling it done. swift-format. Commit on qwen4-exp. #qwen4-exp