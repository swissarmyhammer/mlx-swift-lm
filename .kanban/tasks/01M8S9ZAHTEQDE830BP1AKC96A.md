---
assignees:
- claude-code
position_column: done
position_ordinal: ffffffa680
title: 'MLX debug-time graph verification runs in SwiftPM builds (no NDEBUG), release included: measure and define NDEBUG'
---
Found in ^nn1zfh2. Upstream 5ee1e8edf "Debug time graph verification (#4711)" (in MLX 582a060, mlx-swift d2e005b) adds #ifndef NDEBUG code: MetalAllocator::malloc/free track every buffer in a std::map under a shared_mutex, and CommandEncoder::verify_graph runs per primitive eval, calling Allocator::has_invalid_memory over every data pointer registered since the last commit (a map lookup per pointer, so about O(ops^2) per command buffer) plus temporaries checks.

mlx-swift's Package.swift never defines NDEBUG for Cmlx, and SwiftPM does not add it in release: `nm -C FoundationModelsACPAgent/.build/out/Products/Release/Cmlx.o` (built 2026-12-01 07:52 with the new MLX, has qmm_int_nax) lists CommandEncoder::verify_graph, Allocator::track_allocation and Allocator::has_invalid_memory. So production builds pay for it too.

Suspected cause of the MLXLMTests slowdown (old pin 175-193 s XCTest -> new pin 345-419 s; small-model test classes 2-3x slower, e.g. Qwen35PrefillLogitsTests 45.7 -> 125.7 s), but those timings were contaminated by other GPU jobs. Not measured yet.

Work (in a quiet GPU window):
1. Rebuild a d2e005b tree with `swift build --build-tests -Xcc -DNDEBUG -Xcxx -DNDEBUG` and time Qwen35PrefillLogitsTests, SpeculativeDecodingTests and a whole MLXLMTests run against the same tree without it, and against the e0150ab pin (MLX 523e17288). Trees exist: scratchpad nn1-before (d2e005b) and nn1-oldpin (e0150ab) of session cec423ac.
2. Time a real decode/prefill (release build) with and without NDEBUG.
3. If it matters: define NDEBUG for Cmlx in the swissarmyhammer/mlx-swift Package.swift (cxxSettings/cSettings, release at least; consider debug too since the test cost is large), or report upstream to mlx-swift. Mind that NDEBUG also strips MLX asserts. #mlx-rebase