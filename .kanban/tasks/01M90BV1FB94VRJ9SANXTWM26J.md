---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m90eeb69drpd5tsqj8bjt93b
  text: |-
    ### commit — changed
    - evidence: 10e28f9e feat(qwen4_moe): load Qwen4-35B-A3B on the qwen4_exp model, on branch qwen4-moe (pushed; not on stable)
    - next: when the ACP bench releases bench.lock, run MLXLMTests + the other 4 bundles, then IntegrationTesting Qwen4MoECheckpointIntegrationTests (fourBitAnswersGreedily, oQ4eMTPMatchesTheGreedyTarget); then promote to stable
  timestamp: 2026-12-04T11:53:41.833955+00:00
- actor: claude-code
  id: 01m90p2zap8ydcfkc05g7tkvcj
  text: |-
    ### test — green
    - GPU, on the bench lock: Qwen4MoECheckpointIntegrationTests 3/3. -4bit says "Paris" (90 tok/s decode). oQ4e: plain 99 tok/s, MTP 121 tok/s (+22%), 50/63 drafts accepted. It parts from plain once, at token 15, a bf16 near tie (25.25 vs 25.125), so the test uses a 0.75 near-tie gap like Inkling2.
    - oQ4e fixes: `make_ngram_vocab_size_divisible_by` (512) pads the n-gram rows before `split_ngram_parts` (shards of 1,250,028 rows, not 1,250,025). The FP8 `ngram_embedding.weight_scale` is dropped when it is 1 and throws otherwise. TestModelManager.key refuses the tokenizerSource override, so the test builds its own key.
    - Bundles: MLXLMTests 3231 ✔ (3 old known issues), MLXGuidedGeneration 96, MLXFoundationModels 779, CXGrammar 7, MLXHuggingFaceMacros 11.
    - next: commit, fast-forward stable, push.
  timestamp: 2026-12-04T14:07:17.846311+00:00
position_column: done
position_ordinal: ffffffc380
title: Run mlx-community/Qwen4-35B-A3B-4bit and -oQ4e-mtp (model_type qwen4_moe) on the qwen4_exp code
---
qwen4_moe has the same architecture as qwen4_exp (Qwen3.8-Flash-Next) at smaller sizes: hidden 2048, 40 layers, 256 experts/8 per token, 16 query heads / 2 KV heads (8 per KV head, vs 12), hc_lowrank 256, ngram base 10M. 30-33 GiB, fits one M5 Ultra.

Done (code, CPU-verified):
- [x] `qwen4_moe` → Qwen4ExpModel in LLMModelFactory; drafter registration takes `qwen4_moe`
- [x] exclude `model.vision_tower` (mlx-lm layout of the 4bit repo)
- [x] `WeightFileSelection.indexedKeyPrefixes` + `IndexedWeightKeyPrefixesProviding`: the Qwen4Exp drafter reads only the files the index maps `mtp.*` to (Flash-Next: the MTP file; oQ4e: 3 of 7 target shards)
- [x] swift-jinja rejects the Qwen4 template (`for call in`, `call` is a keyword). `Qwen4ChatTemplate` (renamed loop var) + `ChatTemplateOverrideTokenizer` + `LiteralChatTemplateRendering` on the HF bridge macro; `Qwen4ExpModel.promptTokenizer` uses it for qwen4_moe only
- [x] oQ4e has no tokenizer.json/template: takes the 4bit tokenizer (vocab 248044 + 33 added tokens + regex identical, checked)
- [x] IntegrationTesting `templateRendersAsTheReference` passes (token-equal to Python jinja2)
- [x] 4bit real load (before the bench lock): loads as Qwen4ExpModel, 29.8 GB active

Waiting for the GPU (ACP bench holds bench.lock):
- [ ] MLXLMTests full bundle (new: ChatTemplateOverrideTokenizerTests, Qwen4MoEPromptTokenizerTests, indexed-prefix LoadWeights tests, shared-shard drafter load)
- [ ] IntegrationTesting Qwen4MoECheckpointIntegrationTests: fourBitAnswersGreedily, oQ4eMTPMatchesTheGreedyTarget
- [ ] the other four bundles
- [ ] check kernels tuned for 12 heads per KV head fall back correctly at 8 (the greedy/MTP runs cover it)

#qwen4-moe