// Copyright © 2026 Apple Inc.
//
// The time and the memory of one prefill step in one full-attention layer with heads of 256
// numbers, through each route that a step can take:
//
//  - `matrix`: the matmuls of MLX, which build the whole score matrix, over the 8-bit cache or
//    over the bfloat16 one,
//  - `fused`: the attention kernel of MLX, which its own choice passes over for these heads,
//  - `kernel`: ``PrefillAttentionKernel``, for the head groups it reads.
//
// `fused` and `kernel` read bfloat16 numbers, so over the 8-bit cache they dequantize the layer
// first, and their time and memory count that.
//
// The shapes are those of Qwen4-35B-A3B (with the mask of its indexer), of Qwen3.5-9B and of
// Qwen3.8-27B. The profile downloads nothing and holds nothing of the figures: it prints them.
// Build for Release, or the numbers measure the debug build. Each line starts with
// `PREFILL ATTENTION ROUTE:`.
//
// `swift test` is BLIND to this file. No SwiftPM target holds `IntegrationTesting/`.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite(.serialized)
struct PrefillAttentionRouteProfileTests {
    /// The attention of one model.
    struct Shape: CustomTestStringConvertible, Sendable {
        let testDescription: String
        let queryHeads: Int
        let kvHeads: Int
        /// The tokens of a step.
        let steps: [Int]
        /// Whether the indexer of the model gives a mask array.
        let isMasked: Bool
    }

    private static let shapes = [
        Shape(
            testDescription: "Qwen4-35B-A3B", queryHeads: 16, kvHeads: 2,
            steps: [16, 64, 128, 192, 256, 512, 1024, 2048],
            isMasked: true),
        Shape(
            testDescription: "Qwen3.5-9B", queryHeads: 16, kvHeads: 4,
            steps: [16, 64, 128, 192, 256, 512, 1024, 2048],
            isMasked: false),
        Shape(
            testDescription: "Qwen3.8-27B", queryHeads: 24, kvHeads: 4,
            steps: [16, 64, 128, 192, 256, 512, 1024, 2048],
            isMasked: false),
    ]

    private static let headDim = 256
    private static let keyCounts = [8192, 32_768, 65_536]
    private static let timedPasses = 5

    /// The tokens of one block that the indexer keeps or drops as a whole.
    private static let maskBlock = 32

    @Test(arguments: shapes)
    func routes(_ shape: Shape) throws {
        for keyCount in Self.keyCounts {
            let keys = Self.random([1, shape.kvHeads, keyCount, Self.headDim])
            let values = Self.random([1, shape.kvHeads, keyCount, Self.headDim])
            let packedKeys = quantized(keys, groupSize: 64, bits: 8)
            let packedValues = quantized(values, groupSize: 64, bits: 8)
            eval(
                keys, values, packedKeys.wq, packedKeys.scales, packedKeys.biases!,
                packedValues.wq, packedValues.scales, packedValues.biases!)
            for step in shape.steps {
                let queries = Self.random([1, shape.queryHeads, step, Self.headDim])
                let mask = shape.isMasked ? Self.blockMask(step: step, keyCount: keyCount) : nil
                eval([queries, mask].compactMap { $0 })
                let mode: MLXFast.ScaledDotProductAttentionMaskMode =
                    mask.map { .array($0) } ?? .causal
                let scale = 1 / Float(Self.headDim).squareRoot()

                func plain(fused: Bool, _ keys: MLXArray, _ values: MLXArray) -> MLXArray {
                    MLXFast.scaledDotProductAttention(
                        queries: queries, keys: keys, values: values, scale: scale, mask: mode,
                        forceFused: fused)
                }
                func unpacked(_ rows: (wq: MLXArray, scales: MLXArray, biases: MLXArray?))
                    -> MLXArray
                {
                    dequantized(
                        rows.wq, scales: rows.scales, biases: rows.biases, groupSize: 64, bits: 8,
                        dtype: queries.dtype)
                }
                var routes: [(String, () -> MLXArray)] = [
                    (
                        "8-bit matrix",
                        {
                            quantizedScaledDotProductAttention(
                                queries: queries,
                                quantizedKeys: (
                                    packedKeys.wq, packedKeys.scales, packedKeys.biases
                                ),
                                quantizedValues: (
                                    packedValues.wq, packedValues.scales, packedValues.biases
                                ), scale: scale, mask: mode)
                        }
                    ),
                    (
                        "8-bit fused",
                        { plain(fused: true, unpacked(packedKeys), unpacked(packedValues)) }
                    ),
                    ("bf16 choice of MLX", { plain(fused: false, keys, values) }),
                    ("bf16 fused", { plain(fused: true, keys, values) }),
                ]
                if PrefillAttentionKernel.canRun(
                    queries: queries, keys: keys, values: values, mask: mode)
                {
                    routes += [
                        (
                            "8-bit kernel",
                            {
                                PrefillAttentionKernel.attention(
                                    queries: queries, keys: unpacked(packedKeys),
                                    values: unpacked(packedValues), scale: scale, causal: true)
                            }
                        ),
                        (
                            "bf16 kernel",
                            {
                                PrefillAttentionKernel.attention(
                                    queries: queries, keys: keys, values: values, scale: scale,
                                    causal: true)
                            }
                        ),
                    ]
                }
                for (name, route) in routes {
                    let (milliseconds, mebibytes) = Self.measure(route)
                    print(
                        "PREFILL ATTENTION ROUTE: \(shape.testDescription) step \(step) keys \(keyCount) \(name): "
                            + "\(milliseconds.formatted(.number.precision(.fractionLength(1)))) ms "
                            + "\(mebibytes) MiB")
                }
            }
        }
    }

    /// The median time of one pass of `route`, and the most memory it held over its inputs.
    private static func measure(_ route: () -> MLXArray) -> (milliseconds: Double, mebibytes: Int) {
        eval(route())
        // The GPU gives the buffers of a pass back some time after its result is there.
        Stream.defaultStream(.gpu).synchronize()
        Memory.clearCache()
        let held = Memory.activeMemory
        Memory.peakMemory = 0
        let clock = ContinuousClock()
        let times = (0 ..< timedPasses).map { _ in clock.measure { eval(route()) } }.sorted()
        return (times[timedPasses / 2] / .milliseconds(1), (Memory.peakMemory - held) >> 20)
    }

    private static func random(_ shape: [Int]) -> MLXArray {
        MLXRandom.normal(shape).asType(.bfloat16)
    }

    /// A mask that keeps about a third of the blocks of each query, as the indexer does.
    private static func blockMask(step: Int, keyCount: Int) -> MLXArray {
        let blocks = MLXRandom.uniform(low: 0, high: 1, [1, 1, step, keyCount / maskBlock]) .< 0.3
        return repeated(blocks, count: maskBlock, axis: -1)
    }
}
