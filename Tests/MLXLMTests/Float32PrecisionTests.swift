import MLXTestPrecision
import Testing

/// The float32 tests of this bundle compare two computation paths with float32
/// tolerances. On a GPU with neural accelerators (for example the Apple M5),
/// MLX computes float32 matrix operations in TF32 for some shapes only, and
/// the two paths then differ by several TF32 units of roundoff (2^-11).
///
/// The bit-exact tests of this bundle compare a fused quantized projection with
/// its separate projections. On such a GPU, MLX quantizes the input of a
/// quantized matmul to int8 for some output widths only, and the fused and the
/// separate projections then take different input precisions.
///
/// The `MLXTestPrecision` target sets `MLX_ENABLE_TF32=0` and
/// `MLX_ENABLE_INT8_QMM=0` when the bundle loads. This suite makes sure that
/// the settings are in effect. A failure here explains the tolerance and bit
/// failures in the model tests.
@Suite("Float32 precision of the test process")
struct Float32PrecisionTests {

    @Test("MLX computes float32 matrix operations in float32, not TF32")
    func tf32IsDisabledForTheTestProcess() {
        #expect(mlx_test_precision_tf32_is_disabled())
    }

    @Test("MLX keeps the input precision of a quantized matmul, not int8")
    func int8QuantizedMatmulIsDisabledForTheTestProcess() {
        #expect(mlx_test_precision_int8_qmm_is_disabled())
    }
}
