---
assignees:
- claude-code
position_column: done
position_ordinal: ffffffa780
title: 'Bump the mlx-swift pin to the #4746 cherry-pick (C++ ops missing stream arg)'
---
When mlx-db's cherry-pick of mlx 303763f1a "Fix C++ op implementations missing stream arg (#4746)" lands in swissarmyhammer/mlx-swift, move stable's Package.resolved to that mlx-swift sha. Run the five test bundles and scripts/shard-check.sh --tiny qwen4_exp with MLX_METAL_FAST_SYNCH=1, push, and tell foundationmodelscluster-a7 and foundationmodelsacpagent-a1 the sha.
Why: without the fix, quantized_matmul's astype on a float32 input (the qwen4_exp router) runs on the calling thread's default GPU stream. On a new thread that is a second GPU stream, which deadlocks under fast synch (^cynn8w7). The cluster works around it with ThreadStreams.pin() (FoundationModelsCluster 4b309c3), but other hosts that run MLX on many threads still need the library fix. mlx-db is not doing the bump. #qwen4-exp