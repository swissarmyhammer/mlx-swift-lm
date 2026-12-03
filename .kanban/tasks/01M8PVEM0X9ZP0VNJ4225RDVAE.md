---
assignees:
- claude-code
position_column: done
position_ordinal: ffffffa880
title: 'qwen4_exp: honor GenerateParameters in newCache (maxKVSize, KV quantization skipping the indexer child) and left-padded batches'
---
Follow-up of ^nrkamm2. Qwen4ExpModel.newCache always makes CacheList(KVCacheSimple, KVCacheSimple) for full attention and ignores GenerateParameters (maxKVSize, kvBits). ^h31nqgp noted the indexer child must stay unquantized (affine; TurboQuant/variance-normalized unchecked). Qwen4ExpModelInner passes no leftPadding to Qwen4ExpAttention, so left-padded batch generation is unsupported. Add tests against the reference for both. #qwen4-exp