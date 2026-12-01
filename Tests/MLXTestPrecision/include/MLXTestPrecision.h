#ifndef MLX_TEST_PRECISION_H
#define MLX_TEST_PRECISION_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Tells if the float32 matrix operations of MLX in this process use float32
/// arithmetic, and not TF32.
///
/// A GPU with neural accelerators (NAX, for example the Apple M5) computes a
/// float32 matrix multiplication, a quantized matrix multiplication and the
/// fused attention in TF32 when `MLX_ENABLE_TF32` is not `0`. TF32 has a
/// 10-bit mantissa. MLX uses the NAX kernel only for some shapes, thus two
/// paths that must give the same float32 result give different results.
///
/// When the test bundle loads, this target sets `MLX_ENABLE_TF32` to `0` if
/// the variable is not set. MLX reads the variable one time, at the first
/// matrix operation, which occurs after the load.
///
/// - Returns: `true` when `MLX_ENABLE_TF32` is `0` in this process.
bool mlx_test_precision_tf32_is_disabled(void);

/// Tells if the quantized matrix multiplications of MLX in this process keep
/// the precision of their input, and do not quantize it to int8.
///
/// A GPU with neural accelerators quantizes the float16 or bfloat16 input of
/// an affine quantized matrix multiplication to int8 when
/// `MLX_ENABLE_INT8_QMM` is not `0`, for 32 rows or more and some output
/// widths only. Thus a fused projection and its separate projections, which
/// must give the same bits, take different input precisions.
///
/// When the test bundle loads, this target sets `MLX_ENABLE_INT8_QMM` to `0`
/// if the variable is not set. MLX reads the variable at the first quantized
/// matrix multiplication that could take the int8 path, after the load.
///
/// - Returns: `true` when `MLX_ENABLE_INT8_QMM` is `0` in this process.
bool mlx_test_precision_int8_qmm_is_disabled(void);

#ifdef __cplusplus
}
#endif

#endif
