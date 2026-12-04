---
assignees:
- claude-code
position_column: todo
position_ordinal: '80'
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