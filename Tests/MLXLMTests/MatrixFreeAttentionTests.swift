// Copyright © 2026 Apple Inc.
//
// The attention of a prefill step with heads of 192 and 256 numbers: it holds no score matrix,
// over a plain cache and over a quantized one, with each mask, and gives the output of the
// matmuls that build one.
//
// XCTest, not Swift Testing: the memory checks read the process-wide peak, and XCTest runs its
// cases one at a time.

import MLX
import XCTest

@testable import MLXLMCommon

final class MatrixFreeAttentionTests: XCTestCase {
    private let queryHeads = 8
    private let kvHeads = 2
    private let stepTokens = 1024
    private let keyCount = 8192

    /// The bytes of the bfloat16 score matrix of one step.
    private var matrixBytes: Int { queryHeads * stepTokens * keyCount * DType.bfloat16.size }

    private func operands(headDim: Int, tokens: Int, keyCount: Int) -> (
        queries: MLXArray, keys: MLXArray, values: MLXArray
    ) {
        func random(_ heads: Int, _ rows: Int, seed: UInt64) -> MLXArray {
            MLXRandom.normal([1, heads, rows, headDim], key: MLXRandom.key(seed)).asType(.bfloat16)
        }
        let operands = (
            queries: random(queryHeads, tokens, seed: 1), keys: random(kvHeads, keyCount, seed: 2),
            values: random(kvHeads, keyCount, seed: 3)
        )
        eval(operands.queries, operands.keys, operands.values)
        return operands
    }

    /// The masks of a step: none, causal, and an array that keeps a third of the keys.
    private func masks(tokens: Int, keyCount: Int) -> [MLXFast.ScaledDotProductAttentionMaskMode] {
        let kept =
            MLXRandom.uniform(low: 0, high: 1, [1, 1, tokens, keyCount], key: MLXRandom.key(4))
            .< 0.3
        eval(kept)
        return [.none, .causal, .array(kept)]
    }

    /// The output of `attention`, and the most memory it held over its inputs.
    private func peakGrowth(_ attention: () -> MLXArray) -> (output: MLXArray, bytes: Int) {
        Stream.defaultStream(.gpu).synchronize()
        Memory.clearCache()
        let held = Memory.activeMemory
        Memory.peakMemory = 0
        let output = attention()
        eval(output)
        return (output, Memory.peakMemory - held)
    }

    func testAPlainStepHoldsNoScoreMatrix() {
        for headDim in [192, 256] {
            let (queries, keys, values) = operands(
                headDim: headDim, tokens: stepTokens, keyCount: keyCount)
            let scale = 1 / Float(headDim).squareRoot()
            for mask in masks(tokens: stepTokens, keyCount: keyCount) {
                let (output, bytes) = peakGrowth {
                    matrixFreeScaledDotProductAttention(
                        queries: queries, keys: keys, values: values, scale: scale, mask: mask)
                }
                let reference = MLXFast.scaledDotProductAttention(
                    queries: queries.asType(.float32), keys: keys.asType(.float32),
                    values: values.asType(.float32), scale: scale, mask: mask)

                XCTAssertLessThan(bytes, matrixBytes / 2, "heads of \(headDim), \(mask)")
                XCTAssertEqual(output.dtype, .bfloat16)
                XCTAssertLessThanOrEqual(
                    AttentionKernelTolerance.worstGap(output, reference),
                    AttentionKernelTolerance.bfloat16, "heads of \(headDim), \(mask)")
            }
        }
    }

    /// The step dequantizes its layer, which is all the memory it adds.
    func testAStepOverAnEightBitCacheHoldsItsLayerAndNoScoreMatrix() {
        for headDim in [192, 256] {
            let (queries, keys, values) = operands(
                headDim: headDim, tokens: stepTokens, keyCount: keyCount)
            let cache = QuantizedKVCache(groupSize: 64, bits: 8)
            let (packedKeys, packedValues) = cache.updateQuantized(keys: keys, values: values)
            eval(cache.state)
            let layerBytes = keys.nbytes + values.nbytes
            for mask in masks(tokens: stepTokens, keyCount: keyCount) {
                let (_, bytes) = peakGrowth {
                    quantizedCacheAttention(
                        queries: queries, quantizedKeys: packedKeys, quantizedValues: packedValues,
                        scale: 1 / Float(headDim).squareRoot(), mask: mask, groupSize: 64, bits: 8,
                        mode: .affine)
                }
                XCTAssertLessThan(
                    bytes, layerBytes + matrixBytes / 2, "heads of \(headDim), \(mask)")
            }
        }
    }

    /// MLX has no fused kernel for a causal call of more queries than keys, and stops the
    /// process when one is asked for.
    func testACausalStepOfMoreQueriesThanKeysKeepsTheMatmuls() {
        let (queries, keys, values) = operands(headDim: 256, tokens: 300, keyCount: 299)
        let output = matrixFreeScaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: 1 / 16, mask: .causal)
        let plain = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: 1 / 16, mask: .causal)
        XCTAssertTrue(arrayEqual(output, plain).item(Bool.self))
    }

    /// A caller that sizes a model pays for the step only where the matmuls run.
    func testTheEstimateGrowsWithTheStepOnlyWithoutAKernel() {
        func bytes(step: Int, headDim: Int, quantizesCache: Bool) -> Int {
            PrefillAttentionMemory.bytes(
                step: step, context: keyCount, queryHeads: queryHeads, kvHeads: kvHeads,
                headDim: headDim, quantizesCache: quantizesCache)
        }
        for quantizesCache in [false, true] {
            for headDim in [64, 128, 192, 256] {
                XCTAssertEqual(
                    bytes(step: stepTokens, headDim: headDim, quantizesCache: quantizesCache),
                    bytes(step: 1, headDim: headDim, quantizesCache: quantizesCache))
            }
            XCTAssertGreaterThanOrEqual(
                bytes(step: stepTokens, headDim: 100, quantizesCache: quantizesCache), matrixBytes)
        }
    }
}
