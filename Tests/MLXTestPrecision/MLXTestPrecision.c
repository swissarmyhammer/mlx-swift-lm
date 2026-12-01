#include "MLXTestPrecision.h"

#include <stdlib.h>
#include <string.h>

/// The environment variable that MLX reads to enable TF32 on NAX kernels.
static const char *const tf32Variable = "MLX_ENABLE_TF32";

/// The environment variable that MLX reads to let a quantized matmul
/// quantize its input to int8 on NAX kernels.
static const char *const int8QuantizedMatmulVariable = "MLX_ENABLE_INT8_QMM";

/// The value of a precision variable that turns the reduced precision off.
static const char *const precisionReductionDisabled = "0";

/// The `setenv` overwrite flag that keeps a value that the caller set.
static const int keepCallerValue = 0;

/// Tells if a precision variable is `0` in this process.
static bool is_disabled(const char *variable) {
    const char *value = getenv(variable);
    return value != NULL && strcmp(value, precisionReductionDisabled) == 0;
}

/// Sets `MLX_ENABLE_TF32` and `MLX_ENABLE_INT8_QMM` to `0` when the test
/// bundle loads.
///
/// The float32 tests compare two computation paths with float32 tolerances,
/// and the fused projection tests compare two quantized matmuls bit for bit.
/// A value that the caller set stays, thus a person can run the tests with
/// TF32 or int8 quantized matmuls on purpose.
__attribute__((constructor)) static void mlx_test_precision_disable_reductions(void) {
    setenv(tf32Variable, precisionReductionDisabled, keepCallerValue);
    setenv(int8QuantizedMatmulVariable, precisionReductionDisabled, keepCallerValue);
}

bool mlx_test_precision_tf32_is_disabled(void) {
    return is_disabled(tf32Variable);
}

bool mlx_test_precision_int8_qmm_is_disabled(void) {
    return is_disabled(int8QuantizedMatmulVariable);
}
