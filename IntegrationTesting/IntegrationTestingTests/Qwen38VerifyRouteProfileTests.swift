// Copyright © 2026 Apple Inc.
//
// The A/B timing behind the verify routes of Qwen3.8 (`qwen3_5`):
//
//  - The quantized projections of a verify of 2 to 8 rows, through the kernel
//    of ``MultiRowQuantizedMatvec`` (A) and through the matvec of MLX (B),
//    which runs `qmv_nax` from 4 rows for 4-bit affine weights and from 6
//    rows for 8-bit ones on a GPU with neural accelerators. The projections
//    are those of one group of four decoder layers of Qwen3.8-27B (three
//    gated delta net layers, then one full-attention layer, each with its
//    MLP) and the LM head, at the real widths, on random weights quantized
//    as the checkpoints are: affine, in groups of 64, at 4 and at 8 bits.
//    A call of fewer rows than ``FusedQuantizedProjectionGroup/fewestMatrixRows``
//    runs the fused q/k/v and gate/up projections, as the model does.
//  - The attention of a verify of 2 to 8 tokens over the caches of the 16
//    full-attention layers of Qwen3.8, through ``VerifyAttentionKernel`` (A)
//    and through the SDPA of MLX (B), which runs its split kernel for 6 to 8
//    tokens, from 1k to 100k keys.
//
// The two paths alternate in one process, in the order A B, then B A, so a
// load another process puts on the GPU falls on both alike. Each line gives
// the median milliseconds of each path over ``timedSamples`` samples, the
// ratio A/B, the path the route of the package picks, and whether that pick
// is the faster path (`agree`) or not (`DISAGREE`). The profile holds
// nothing of the times: it prints them, and the thresholds of
// ``MultiRowQuantizedMatvec/fewestRowsMLXRunsFaster`` and
// ``VerifyAttentionKernel/splitSDPAFewestKeys`` come from its lines.
//
// It downloads nothing. Build for Release, or the numbers measure the debug
// build:
//
//     xcodebuild test -skipPackagePluginValidation \
//         -project IntegrationTesting/IntegrationTesting.xcodeproj \
//         -scheme IntegrationTesting -destination 'platform=macOS' \
//         -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
//         -only-testing:IntegrationTestingTests/Qwen38VerifyRouteProfileTests
//
// Each measurement line starts with `QWEN38 VERIFY ROUTE PROFILE:`.
//
// `swift test` is BLIND to this file. No SwiftPM target holds `IntegrationTesting/`.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite(.serialized)
struct Qwen38VerifyRouteProfileTests {

    // MARK: - The Qwen3.8-27B widths

    /// The width of the residual stream.
    private static let hiddenSize = 5120

    /// The width of the MLP.
    private static let intermediateSize = 17_408

    /// The width of the values of a gated delta net layer: 48 heads of 128.
    private static let gatedDeltaValueWidth = 6144

    /// The outputs of the fused input projection of a gated delta net layer:
    /// the queries and the keys (16 heads of 128 each), the values and `z`
    /// (48 heads of 128 each), and `b` and `a` (48 each).
    private static let gatedDeltaInputOutputs = 16_480

    /// The outputs of the query projection: 24 heads of 256, with the gate.
    private static let queryOutputs = 12_288

    /// The outputs of the key projection, and of the value projection: 4 heads
    /// of 256.
    private static let keyValueOutputs = 1024

    /// The width of the attention output: 24 heads of 256.
    private static let attentionOutputWidth = 6144

    /// The vocabulary.
    private static let vocabularySize = 248_320

    /// The gated delta net layers of one group of four decoder layers.
    private static let gatedDeltaLayers = 3

    /// The decoder layers of one group, each with its MLP.
    private static let decoderLayers = 4

    /// The full-attention layers of Qwen3.8-27B, each with its own cache.
    private static let attentionLayers = 16

    /// The query heads of Qwen3.8.
    private static let queryHeads = 24

    /// The KV heads of Qwen3.8.
    private static let kvHeads = 4

    /// The width of one attention head.
    private static let headDim = 256

    // MARK: - The profile

    /// The group size of the checkpoints.
    private static let groupSize = 64

    /// The bit widths of the checkpoints: `Qwen3.8-27B-4bit` and
    /// `Qwen3.8-27B-8bit`.
    private static let bitWidths = [4, 8]

    /// The rows of the verifies: the bonus token and one to seven drafts.
    private static let verifyRows = Array(2 ... VerifyAttentionKernel.mostQueries)

    /// The cached keys of the attention profile.
    private static let keyCounts = [1024, 2048, 4096, 8192, 16_384, 32_768, 100_000]

    /// The untimed passes of each path before its samples.
    private static let warmUpPasses = 3

    /// The timed samples of each path; the median counts.
    private static let timedSamples = 16

    /// The passes of one sample of a projection measurement, each evaluated
    /// before the next.
    private static let projectionPassesPerSample = 4

    /// The passes of one sample of an attention measurement.
    private static let attentionPassesPerSample = 2

    /// The random seed of the weights, the rows and the caches.
    private static let seed: UInt64 = 2026_12_01

    /// The tensors of one attention cache: its keys and its values.
    private static let tensorsPerCache = 2

    /// The milliseconds of one second.
    private static let millisecondsPerSecond = 1e3

    /// The attoseconds of one millisecond.
    private static let attosecondsPerMillisecond = 1e15

    /// The prefix of each measurement line.
    private static let prefix = "QWEN38 VERIFY ROUTE PROFILE:"

    // MARK: - Timing

    /// The milliseconds that `body` takes.
    private static func milliseconds(_ body: () -> Void) -> Double {
        let clock = ContinuousClock()
        let start = clock.now
        body()
        let elapsed = (clock.now - start).components
        return Double(elapsed.seconds) * millisecondsPerSecond
            + Double(elapsed.attoseconds) / attosecondsPerMillisecond
    }

    /// The median milliseconds of one pass of each of two paths, timed in
    /// turn: A then B in one sample, B then A in the next.
    ///
    /// - Parameters:
    ///   - passesPerSample: The passes of one sample; a sample is their mean.
    ///   - kernel: Builds the outputs of one pass of path A.
    ///   - mlx: Builds the outputs of one pass of path B.
    /// - Returns: The median of path A and of path B.
    private static func interleavedMedians(
        passesPerSample: Int, kernel: @escaping () -> [MLXArray],
        mlx: @escaping () -> [MLXArray]
    ) -> (kernel: Double, mlx: Double) {
        let paths = [kernel, mlx]
        for path in paths {
            for _ in 0 ..< warmUpPasses { eval(path()) }
        }
        var samples: [[Double]] = [[], []]
        for sample in 0 ..< timedSamples {
            let order = sample.isMultiple(of: 2) ? [0, 1] : [1, 0]
            for index in order {
                let total = milliseconds {
                    for _ in 0 ..< passesPerSample { eval(paths[index]()) }
                }
                samples[index].append(total / Double(passesPerSample))
            }
        }
        let medians = samples.map { $0.sorted()[$0.count / 2] }
        return (medians[0], medians[1])
    }

    /// Prints one measurement line.
    private static func log(_ line: String) {
        // swiftlint:disable:next no_direct_standard_out_logs — a profile; its output is the measurement.
        print(prefix, line)
    }

    /// The line of one A/B measurement.
    ///
    /// - Parameters:
    ///   - what: The measurement.
    ///   - medians: The medians of the kernel and of MLX.
    ///   - routePicksMLX: True when the route of the package picks MLX.
    private static func line(
        _ what: String, _ medians: (kernel: Double, mlx: Double), routePicksMLX: Bool
    ) -> String {
        let mlxIsFaster = medians.mlx < medians.kernel
        return "\(what): kernel \(String(format: "%.3f", medians.kernel)) ms, "
            + "MLX \(String(format: "%.3f", medians.mlx)) ms, "
            + "kernel/MLX \(String(format: "%.3f", medians.kernel / medians.mlx)), "
            + "route \(routePicksMLX ? "MLX" : "kernel"), "
            + (routePicksMLX == mlxIsFaster ? "agree" : "DISAGREE")
    }

    // MARK: - Projections

    /// The projections of one input width in a verify: the layers of a call
    /// of few rows and of a call of many rows.
    private struct ProjectionKind {
        /// The name in a measurement line.
        let name: String
        /// The input width.
        let width: Int
        /// The layers of a call of fewer rows than
        /// ``FusedQuantizedProjectionGroup/fewestMatrixRows``.
        let fewRowLayers: [QuantizedLinear]
        /// The layers of a call of more rows.
        let manyRowLayers: [QuantizedLinear]

        /// The layers of a call of `rows` rows.
        func layers(rows: Int) -> [QuantizedLinear] {
            rows < FusedQuantizedProjectionGroup.fewestMatrixRows ? fewRowLayers : manyRowLayers
        }
    }

    /// A quantized layer of random weights.
    private static func layer(inputs: Int, outputs: Int, bits: Int) -> QuantizedLinear {
        let weight = MLXRandom.normal([outputs, inputs]).asType(.bfloat16)
        let layer = QuantizedLinear(
            weight: weight, bias: nil, groupSize: groupSize, bits: bits, mode: .affine)
        eval(layer)
        return layer
    }

    /// `copies` layers of each output width of `outputs`.
    private static func layers(
        copies: Int, inputs: Int, outputs: [Int], bits: Int
    ) -> [QuantizedLinear] {
        (0 ..< copies).flatMap { _ in
            outputs.map { layer(inputs: inputs, outputs: $0, bits: bits) }
        }
    }

    /// The projections of one group of four decoder layers of Qwen3.8 and
    /// of its LM head, at `bits` bits.
    private static func projectionKinds(bits: Int) -> [ProjectionKind] {
        MLXRandom.seed(seed)
        let gatedDeltaInput = layers(
            copies: gatedDeltaLayers, inputs: hiddenSize, outputs: [gatedDeltaInputOutputs],
            bits: bits)
        let gatedDeltaOutput = layers(
            copies: gatedDeltaLayers, inputs: gatedDeltaValueWidth, outputs: [hiddenSize],
            bits: bits)
        let attentionOutput = layers(
            copies: 1, inputs: attentionOutputWidth, outputs: [hiddenSize], bits: bits)
        let down = layers(
            copies: decoderLayers, inputs: intermediateSize, outputs: [hiddenSize], bits: bits)
        let head = layers(copies: 1, inputs: hiddenSize, outputs: [vocabularySize], bits: bits)
        return [
            ProjectionKind(
                name: "GDN input", width: hiddenSize, fewRowLayers: gatedDeltaInput,
                manyRowLayers: gatedDeltaInput),
            ProjectionKind(
                name: "GDN output", width: gatedDeltaValueWidth, fewRowLayers: gatedDeltaOutput,
                manyRowLayers: gatedDeltaOutput),
            ProjectionKind(
                name: "attention q/k/v", width: hiddenSize,
                fewRowLayers: layers(
                    copies: 1, inputs: hiddenSize,
                    outputs: [queryOutputs + 2 * keyValueOutputs], bits: bits),
                manyRowLayers: layers(
                    copies: 1, inputs: hiddenSize,
                    outputs: [queryOutputs, keyValueOutputs, keyValueOutputs], bits: bits)),
            ProjectionKind(
                name: "attention output", width: attentionOutputWidth,
                fewRowLayers: attentionOutput, manyRowLayers: attentionOutput),
            ProjectionKind(
                name: "MLP gate/up", width: hiddenSize,
                fewRowLayers: layers(
                    copies: decoderLayers, inputs: hiddenSize, outputs: [2 * intermediateSize],
                    bits: bits),
                manyRowLayers: layers(
                    copies: decoderLayers, inputs: hiddenSize,
                    outputs: [intermediateSize, intermediateSize], bits: bits)),
            ProjectionKind(
                name: "MLP down", width: intermediateSize, fewRowLayers: down,
                manyRowLayers: down),
            ProjectionKind(
                name: "LM head", width: hiddenSize, fewRowLayers: head, manyRowLayers: head),
        ]
    }

    /// The rows of a verify of `rows` tokens for each input width of
    /// `kinds`, shape `(1, rows, width)`.
    private static func inputs(rows: Int, kinds: [ProjectionKind]) -> [Int: MLXArray] {
        let widths = Set(kinds.map(\.width))
        let rowsByWidth = Dictionary(
            uniqueKeysWithValues: widths.map {
                ($0, MLXRandom.normal([1, rows, $0], key: MLXRandom.key(seed)).asType(.bfloat16))
            })
        eval(Array(rowsByWidth.values))
        return rowsByWidth
    }

    /// One pass of the projections of `kinds` over `inputs`.
    ///
    /// - Parameters:
    ///   - kinds: The projections.
    ///   - rows: The rows of the verify.
    ///   - inputs: The rows of each input width.
    ///   - kernel: True for the kernel, false for the matvec of MLX.
    /// - Returns: The output of each projection.
    private static func projectionPass(
        _ kinds: [ProjectionKind], rows: Int, inputs: [Int: MLXArray], kernel: Bool
    ) -> [MLXArray] {
        kinds.flatMap { kind -> [MLXArray] in
            guard let x = inputs[kind.width] else { return [] }
            return kind.layers(rows: rows).map {
                kernel ? MultiRowQuantizedMatvec.quantizedMatmulRows(x, $0) : $0(x)
            }
        }
    }

    /// True when the route of a verify picks the matvec of MLX for every
    /// projection of `kinds` at `rows` rows.
    private static func routePicksMLX(_ kinds: [ProjectionKind], rows: Int, bits: Int) -> Bool {
        kinds.allSatisfy { kind in
            kind.layers(rows: rows).allSatisfy {
                MultiRowQuantizedMatvec.matvecOfMLXIsFaster(
                    rows: rows, outputs: $0.weight.dim(0), width: kind.width, bits: bits,
                    mode: .affine, gpu: GPUArchitecture.current)
            }
        }
    }

    /// Times the projections of a verify of each row count, through the
    /// kernel and through the matvec of MLX, at each bit width: all of them
    /// together, then each kind alone.
    @Test func verifyProjectionsThroughTheKernelAgainstMLX() {
        for bits in Self.bitWidths {
            let kinds = Self.projectionKinds(bits: bits)
            for rows in Self.verifyRows {
                let inputs = Self.inputs(rows: rows, kinds: kinds)
                for (name, measured) in [("all", kinds)] + kinds.map({ ($0.name, [$0]) }) {
                    let medians = Self.interleavedMedians(
                        passesPerSample: Self.projectionPassesPerSample,
                        kernel: {
                            Self.projectionPass(measured, rows: rows, inputs: inputs, kernel: true)
                        },
                        mlx: {
                            Self.projectionPass(measured, rows: rows, inputs: inputs, kernel: false)
                        })
                    Self.log(
                        Self.line(
                            "projections \(bits)-bit T=\(rows) \(name)", medians,
                            routePicksMLX: Self.routePicksMLX(measured, rows: rows, bits: bits)))
                    #expect(medians.kernel > 0 && medians.mlx > 0)
                }
            }
            Memory.clearCache()
        }
    }

    // MARK: - Attention

    /// The key and value caches of every full-attention layer.
    private static func caches(keys: Int) -> [(keys: MLXArray, values: MLXArray)] {
        (0 ..< attentionLayers).map { layer in
            let shape = [1, kvHeads, keys, headDim]
            let first = UInt64(tensorsPerCache * layer)
            let pair = (
                MLXRandom.normal(shape, key: MLXRandom.key(seed + first)).asType(.bfloat16),
                MLXRandom.normal(shape, key: MLXRandom.key(seed + first + 1)).asType(.bfloat16)
            )
            eval(pair.0, pair.1)
            return pair
        }
    }

    /// The queries of a verify of `rows` tokens, as the model gives them.
    private static func queries(rows: Int) -> MLXArray {
        let queries = MLXRandom.normal([1, rows, queryHeads, headDim], key: MLXRandom.key(seed))
            .asType(.bfloat16).swappedAxes(1, 2)
        eval(queries)
        return queries
    }

    /// Times the attention of a verify of each row count over the caches of
    /// the full-attention layers at each key count, through the verify
    /// kernel and through the SDPA of MLX, with the causal mask.
    @Test func verifyAttentionThroughTheKernelAgainstMLX() {
        let scale = 1 / Float(Self.headDim).squareRoot()
        for keyCount in Self.keyCounts {
            let caches = Self.caches(keys: keyCount)
            for rows in Self.verifyRows {
                let queries = Self.queries(rows: rows)
                let medians = Self.interleavedMedians(
                    passesPerSample: Self.attentionPassesPerSample,
                    kernel: {
                        caches.map {
                            VerifyAttentionKernel.attention(
                                queries: queries, keys: $0.keys, values: $0.values, scale: scale,
                                causal: true)
                        }
                    },
                    mlx: {
                        caches.map {
                            MLXFast.scaledDotProductAttention(
                                queries: queries, keys: $0.keys, values: $0.values, scale: scale,
                                mask: .causal)
                        }
                    })
                let routePicksMLX = VerifyAttentionKernel.splitSDPAIsFaster(
                    tokens: rows, queryHeads: Self.queryHeads, kvHeads: Self.kvHeads,
                    keys: keyCount, dtype: .bfloat16, gpu: GPUArchitecture.current)
                Self.log(
                    Self.line(
                        "attention keys \(keyCount) T=\(rows)", medians,
                        routePicksMLX: routePicksMLX))
                #expect(medians.kernel > 0 && medians.mlx > 0)
            }
            Memory.clearCache()
        }
    }
}
