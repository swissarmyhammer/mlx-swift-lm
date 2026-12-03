---
assignees:
- claude-code
comments:
- actor: claude-code
  id: 01m8w40etpem5ja002ngrqb952
  text: |-
    No measurement possible: no GPU without NAX is reachable. Checked on 2026-12-02 from the qmm-measurements worktree (stable efdeb61c, mlx-swift stable e446ece):
    - This Mac: `sysctl machdep.cpu.brand_string` = `Apple M5 Ultra`. IORegistry `AGXAcceleratorG17X`, gpu-core-count 64, macOS 27.2.1. That is generation 17 on macOS 26.2 or later, so `GPUArchitecture.current.hasNeuralAccelerators` is true. `Int8QuantizedMatmulProfileTests/projections` prints and checks this; see ^s04sasn.
    - Cluster Macs m5u1 and m5u2: also M5 Ultra (generation 17, NAX), according to the cluster setup. I could not reach them from this session (`ssh`: Permission denied (publickey,keyboard-interactive)), so a run there would not help anyway.
    `MultiRowQuantizedMatvec.matvecOfMLXIsFaster` returns false whenever `hasNeuralAccelerators` is false. So the non-NAX qmv_mma branch of MLX (`use_qmv_mma`, from 3 or 4 rows on gen 13–16) cannot run on any Mac we have. Timing `Qwen38VerifyRouteProfileTests.verifyProjectionsThroughTheKernelAgainstMLX` against it needs an M1–M4 Mac, plus an Ultra for the Ultra thresholds. I measured nothing. The card stays in todo: it needs non-NAX hardware.
  timestamp: 2026-12-02T19:34:23.318628+00:00
- actor: claude-code
  id: 01m8xw4ef3qc3yaeeeqdje4y61
  text: 'Closed by the user: we don''t target non-NAX GPUs, so timing MultiRowQuantizedMatvec on a pre-M5 GPU is not needed. (Relayed by foundationmodelsacpagent-a1, 2026-12-03.)'
  timestamp: 2026-12-03T11:55:14.275108+00:00
position_column: done
position_ordinal: ffffffc180
title: 'MultiRowQuantizedMatvec on GPUs without NAX: time against MLX qmv_mma'
---
Found in ^et8snyb. The rebased MLX (quantized.cpp `use_qmv_mma`) also runs affine `qmv_mma` without neural accelerators: from 3 rows on gen 13/14 GPUs (4 on their Ultras) and from 4 rows on gen 15+, for N, K >= 512 and N*K >= 2^20 (2^21 before gen 15), and on M3 Ultra and later Ultras only for N, K >= 4096. The verify route (`MultiRowQuantizedMatvec.matvecOfMLXIsFaster`) only hands rows to MLX on NAX GPUs, because only the M5 was measured. Time `Qwen38VerifyRouteProfileTests.verifyProjectionsThroughTheKernelAgainstMLX` on an M3/M4 (and an Ultra) and extend `fewestRowsMLXRunsFaster` by GPU where MLX wins. #perf #mtp #qwen38