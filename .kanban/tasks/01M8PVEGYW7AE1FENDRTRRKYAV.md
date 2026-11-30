---
assignees:
- claude-code
position_column: todo
position_ordinal: '8180'
title: 'qwen4_exp: fast decode path (GDN decode kernel with sigmoid gate, fused projections, compiled decode, fused MoE reduce)'
---
Follow-up of ^nrkamm2. Qwen4ExpGatedDeltaNet runs the op path of gatedDeltaUpdate because Qwen35GatedDeltaNet's decode kernels fuse a SiLU output norm and qwen4_exp's output_gate_type is sigmoid. Qwen4ExpSparseMoeBlock uses switchMLP(x, idx) * w summed, not callAndWeightedReduce; no fused quantized q/k/v (+ index_qk_proj) or GDN input projection; no CompiledDecodeSchedule. Port these the way Qwen35 does, keep the tiny reference goldens (Qwen4ExpModelTests) green, and measure decode tok/s on the 2-Mac split (^rt09ttf). Speed only counts with prompt-cache reuse (Qwen4ExpPromptCacheTests). #qwen4-exp