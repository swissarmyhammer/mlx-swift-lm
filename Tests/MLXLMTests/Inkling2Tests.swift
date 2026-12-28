// Copyright © 2026 Apple Inc.

import CoreImage
import Foundation
import IntegrationTestHelpers
import MLX
import MLXLMTestSupport
import MLXNN
import Testing
import XCTest
import os

@testable import MLXLMCommon
@testable import MLXVLM

// The kernels are checked against plain MLX computations of the same math, and the model
// against itself: a full-sequence forward must match token-by-token decoding through the
// caches, which exercises the sliding-window ring, the per-pass caches of the loop and the
// convolution states.

// MARK: - Configuration

@Suite("Inkling2 configuration")
struct Inkling2ConfigurationTests {

    /// `config.json` of `mlx-community/Inkling-2-Mini-4bit`, trimmed to the fields the port reads.
    static let miniJSON = """
        {
          "model_type": "inkling2_loop",
          "text_config": {
            "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024,
            "unpadded_vocab_size": 200058, "num_attention_heads": 24, "num_key_value_heads": 8,
            "head_dim": 128, "swa_head_dim": 128, "swa_num_attention_heads": 24,
            "swa_num_key_value_heads": 8, "sliding_window_size": 1024,
            "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
            "d_rel": 16, "rel_extent": 1024, "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-06,
            "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
            "sconv_kernel_size": 4, "n_layers_per_attn_res_block": 6, "n_routed_experts": 128,
            "num_experts_per_tok": 8, "intermediate_size": 1152, "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0, "route_scale": 8.0, "final_logit_softcapping": 30.0,
            "loop_config": {
              "core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64,
              "is_varloop": false
            }
          },
          "vision_config": {
            "native_patch_size": 20, "adapter_merge_size": 2, "projection_hidden_dim": 4096,
            "hidden_size": 1024, "num_hidden_layers": 23, "num_attention_heads": 16
          }
        }
        """

    @Test("The loop core runs once per pass between the prelude and the coda")
    func layerVisits() throws {
        let config = try JSONDecoder().decode(
            Inkling2Configuration.self, from: Data(Self.miniJSON.utf8))
        let text = config.textConfiguration
        let visits = text.layerVisits
        #expect(visits.count == 48)
        #expect(Array(visits.prefix(7)) == [0, 1, 2, 3, 4, 5, 6])
        #expect(Array(visits[18 ..< 20]) == [6, 7])
        #expect(Array(visits.suffix(6)) == Array(18 ..< 24))
        #expect(config.imageTokenId == 200054)
        #expect(config.visionConfiguration?.blockSize == 40)
        #expect(text.isSliding(0) && !text.isSliding(5) && !text.isSliding(23))
    }

    @Test("The processor configuration reads the vision settings of config.json")
    func processorConfiguration() throws {
        let config = try JSONDecoder().decode(
            Inkling2ProcessorConfiguration.self, from: Data(Self.miniJSON.utf8))
        #expect(config.patchSize == 20)
        #expect(config.mergeSize == 2)
        #expect(config.imageTokenId == 200054)
    }

    @Test("Expert formats follow the tensor shapes")
    func expertFormats() {
        let experts = 4
        let nvfp4: [String: MLXArray] = [
            "e.weight": MLXArray.zeros([experts, 8, 64 / 8], dtype: .uint32),
            "e.scales": MLXArray.zeros([experts, 8, 64 / 16], dtype: .uint8),
            "e.global_scale": MLXArray.ones([experts]),
        ]
        #expect(
            Inkling2ExpertFormat(path: "e", weights: nvfp4, inputDims: 64)
                == Inkling2ExpertFormat(mode: .nvfp4, bits: 4, groupSize: 16, hasGlobalScale: true))

        let mxfp8: [String: MLXArray] = [
            "e.weight": MLXArray.zeros([experts, 8, 64 / 4], dtype: .uint32),
            "e.scales": MLXArray.zeros([experts, 8, 64 / 32], dtype: .uint8),
        ]
        #expect(
            Inkling2ExpertFormat(path: "e", weights: mxfp8, inputDims: 64)
                == Inkling2ExpertFormat(mode: .mxfp8, bits: 8, groupSize: 32, hasGlobalScale: false)
        )
        #expect(Inkling2ExpertFormat(path: "missing", weights: mxfp8, inputDims: 64) == nil)
    }
}

// MARK: - Kernels

/// Attention with a relative bias and a sink, materialized in float32.
///
/// - Parameter distance: `[L, S]`, each query's distance to each key.
private func referenceRelativeAttention(
    q: MLXArray, k: MLXArray, v: MLXArray, rel: MLXArray, sinks: MLXArray, scale: Float,
    window: Int, distance: MLXArray
) -> MLXArray {
    let (b, hq, l, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
    let (hkv, s) = (k.dim(1), k.dim(2))
    let extent = rel.dim(-1)
    let group = hq / hkv
    let kk = repeated(k.asType(.float32), count: group, axis: 1)
    let vv = repeated(v.asType(.float32), count: group, axis: 1)
    var logits = matmul(q.asType(.float32), kk.swappedAxes(-1, -2)) * scale
    let index = broadcast(clip(distance, min: 0, max: extent - 1), to: [b, hq, l, s])
    var bias = takeAlong(rel.asType(.float32).transposed(0, 2, 1, 3), index, axis: -1)
    bias = which(distance .< extent, bias, MLXArray(Float(0)))
    var visible = distance .>= 0
    if window > 0 {
        visible = logicalAnd(visible, distance .< window)
    }
    logits = which(visible, logits + bias, MLXArray(-Float.infinity))
    let sinkLogits = sinks.asType(.float32).transposed(0, 2, 1)[.ellipsis, .newAxis]
    let weights = softmax(concatenated([logits, sinkLogits], axis: -1), axis: -1)[
        .ellipsis, ..<s]
    return matmul(weights, vv).transposed(0, 2, 1, 3).reshaped(b, l, hq, d)
}

/// The rows of each router logits call.
private let routerLogitsRows = 3

/// An input width the router logits kernel reads in whole `float4` vectors, and one it does not.
private let routerAlignedWidth = 128
private let routerUnalignedWidth = 6

/// An expert count that fills whole router logits threadgroups, and one that does not.
private let routerAlignedExperts = 16
private let routerUnalignedExperts = 5

/// The rows, input width and experts of the router logits shapes: one the kernel reads as it
/// is, one whose width is not a whole number of `float4` reads, and one whose experts do not
/// fill whole threadgroups.
private let routerLogitsShapes = [
    (routerLogitsRows, routerAlignedWidth, routerAlignedExperts),
    (routerLogitsRows, routerUnalignedWidth, routerAlignedExperts),
    (routerLogitsRows, routerAlignedWidth, routerUnalignedExperts),
]

/// The largest difference of the router logits from a float32 matmul.
private let routerLogitsTolerance: Float = 1e-4

/// The random seed of the router logits inputs.
private let routerLogitsSeed: UInt64 = 5

/// A random quantized projection `[experts, rows, columns]` of all experts.
private func quantizedExperts(
    _ shape: [Int], mode: QuantizationMode, bits: Int, groupSize: Int
) -> Inkling2ExpertTensors {
    let dense = (MLXRandom.normal(shape) * 0.1).asType(.bfloat16)
    let (weight, scales, biases) = MLX.quantized(
        dense, groupSize: groupSize, bits: bits, mode: mode)
    let global = mode == .nvfp4 ? MLXRandom.uniform(2000 ..< 3000, [shape[0]]) : nil
    return .init(
        weight: weight, scales: scales, biases: biases, globalScale: global,
        format: .init(
            mode: mode, bits: bits, groupSize: groupSize, hasGlobalScale: global != nil))
}

@Suite("Inkling2 kernels")
struct Inkling2KernelTests {

    @Test("Depth attention matches the softmax over the sources", arguments: [1, 2, 4])
    func depthAttention(queriesPerGroup: Int) {
        MLXRandom.seed(1)
        let blocks = MLXRandom.normal([3, 2, 5, 256])
        let partial = MLXRandom.normal([2, 5, 256])
        let queries = MLXRandom.normal([4, 256])
        let scale = 1 / Float(256).squareRoot()
        let out = inkling2DepthAttention(
            blocks: blocks, partial: partial, queries: queries, scale: scale,
            queriesPerGroup: queriesPerGroup)

        let sources = movedAxis(
            concatenated([blocks, partial.expandedDimensions(axis: 0)]), source: 0,
            destination: -2)
        let weights = softmax(matmul(sources, queries.transposed()) * scale, axis: -2)
        let expected = matmul(weights.swappedAxes(-1, -2), sources)
        #expect(out.shape == [2, 5, 4, 256])
        // MLX runs float32 matmuls in TF32 on GPUs with neural accelerators.
        #expect(maxAbsoluteDifference(out, expected) < 1e-2)
    }

    /// `x` through 8-bit affine codes and back.
    private func roundedToCodes(_ x: MLXArray) -> MLXArray {
        let (codes, scales, biases) = quantized(x, groupSize: 32, bits: 8)
        return dequantized(codes, scales: scales, biases: biases, groupSize: 32, bits: 8)
    }

    /// The rows as a cache of `storage` holds them, and the numbers that they stand for.
    private func cachedRows(
        _ keys: MLXArray, _ values: MLXArray, _ storage: Inkling2RowStorage
    ) -> (stored: Inkling2CachedRows, keys: MLXArray, values: MLXArray) {
        let cache: KVCache? =
            switch storage {
            case .plain: nil
            case .affine: QuantizedKVCache(groupSize: 32, bits: 8)
            }
        let stored = Inkling2CachedRows(appending: keys, values, to: cache)
        #expect(stored.storage == storage)
        let numbers =
            storage == .plain ? (keys, values) : (roundedToCodes(keys), roundedToCodes(values))
        return (stored, numbers.0, numbers.1)
    }

    /// Every storage without the neural accelerators, and with them where the GPU has them.
    private static let attentionVariants = Inkling2RowStorage.allCases.flatMap { storage in
        Set([false, inkling2HasNeuralAccelerators]).map {
            (storage: storage, neuralAccelerators: $0)
        }
    }

    @Test(
        "Prefill attention matches the reference",
        arguments: [
            (window: 0, cached: 0, keep: 0, evicted: 0),
            (window: 16, cached: 0, keep: 0, evicted: 0),
            (window: 16, cached: 23, keep: 0, evicted: 0),
            (window: 0, cached: 23, keep: 4, evicted: 3),
            (window: 0, cached: 1100, keep: 0, evicted: 0),
        ], attentionVariants)
    func prefillAttention(
        _ shape: (window: Int, cached: Int, keep: Int, evicted: Int),
        _ variant: (storage: Inkling2RowStorage, neuralAccelerators: Bool)
    ) {
        let (window, cached, keep, evicted) = shape
        MLXRandom.seed(2)
        let (b, hq, hkv, l, d, extent) = (1, 4, 2, 40, 64, 24)
        let s = cached + l
        let q = (MLXRandom.normal([b, hq, l, d]) * 0.3).asType(.bfloat16)
        let k = (MLXRandom.normal([b, hkv, s, d]) * 0.3).asType(.bfloat16)
        let v = MLXRandom.normal([b, hkv, s, d]).asType(.bfloat16)
        let rel = MLXRandom.normal([b, l, hq, extent]).asType(.bfloat16)
        let sinks = MLXRandom.normal([b, l, hq]).asType(.bfloat16)

        let rows = cachedRows(k, v, variant.storage)
        let out = inkling2RelativeAttention(
            q: q, rows: rows.stored, rel: rel, sinks: sinks, scale: 0.125, window: window,
            keyStart: MLXArray([Int32(-evicted)]), keep: keep, evicted: evicted,
            neuralAccelerators: variant.neuralAccelerators)
        // The pinned keys hold positions 0 ..< keep and the others end at the last query.
        let queries = MLXArray.arange(l, dtype: .int32) + Int32(s - l + evicted)
        let slots = MLXArray.arange(s, dtype: .int32)
        let positions = which(slots .< Int32(keep), slots, slots + Int32(evicted))
        let distance = queries[0..., .newAxis] - positions[.newAxis]
        let expected = referenceRelativeAttention(
            q: q, k: rows.keys, v: rows.values, rel: rel, sinks: sinks, scale: 0.125,
            window: window, distance: distance)
        #expect(maxAbsoluteDifference(out, expected) < 2e-2)
    }

    @Test(
        "Decode attention matches the reference",
        arguments: [
            (keys: 37, ring: false, window: 0, keep: 0, evicted: 0),
            (keys: 37, ring: true, window: 0, keep: 0, evicted: 0),
            (keys: 64, ring: true, window: 48, keep: 0, evicted: 0),
            (keys: 3000, ring: false, window: 0, keep: 0, evicted: 0),
            (keys: 1500, ring: true, window: 1100, keep: 0, evicted: 0),
            (keys: 37, ring: false, window: 0, keep: 4, evicted: 2),
            (keys: 37, ring: true, window: 0, keep: 4, evicted: 2),
            (keys: 3000, ring: true, window: 0, keep: 4, evicted: 900),
        ], Inkling2RowStorage.allCases)
    func decodeAttention(
        _ shape: (keys: Int, ring: Bool, window: Int, keep: Int, evicted: Int),
        storage: Inkling2RowStorage
    ) {
        let (s, ring, window, keep, evicted) = shape
        MLXRandom.seed(3)
        let (b, hq, hkv, d, extent) = (2, 6, 2, 64, 40)
        let q = (MLXRandom.normal([b, hq, 1, d]) * 0.3).asType(.bfloat16)
        // The cache view is a slice of a longer buffer, as KVCacheSimple returns it.
        let kBuffer = (MLXRandom.normal([b, hkv, s + 5, d]) * 0.3).asType(.bfloat16)
        let vBuffer = MLXRandom.normal([b, hkv, s + 5, d]).asType(.bfloat16)
        let k = kBuffer[0..., 0..., ..<s, 0...]
        let v = vBuffer[0..., 0..., ..<s, 0...]
        let relative = (MLXRandom.normal([b, hq, 8]) * 0.25).asType(.bfloat16)
        let table = MLXRandom.normal([8, extent]).asType(.bfloat16)
        let rel = matmul(relative.asType(.float32), table.asType(.float32)).expandedDimensions(
            axis: 1)
        let sinks = MLXRandom.normal([b, 1, hq]).asType(.bfloat16)

        // The pinned keys come first; the ring after them holds its oldest key at ringIndex.
        let ringIndex = ring ? 11 : nil
        var ringK = k
        var ringV = v
        if let ringIndex {
            let n = s - keep
            let order = MLXArray(
                (0 ..< s).map { Int32($0 < keep ? $0 : keep + ($0 - ringIndex + n) % n) })
            ringK = k.take(order, axis: 2)
            ringV = v.take(order, axis: 2)
        }
        let gate = (MLXRandom.normal([b, 1, hq * d]) * 0.5).asType(.bfloat16)
        let out = inkling2DecodeAttention(
            q: q.squeezed(axis: 2), rows: cachedRows(ringK, ringV, storage).stored,
            relative: relative, table: table,
            sinks: sinks, gate: gate, scale: 0.125, ringIndex: ringIndex, window: window,
            keep: keep, evicted: evicted)

        let slots = MLXArray.arange(s, dtype: .int32)
        let distance =
            (MLXArray(Int32(s - 1)) - slots + which(slots .< Int32(keep), Int32(evicted), Int32(0)))[
                .newAxis]
        let rows = cachedRows(k, v, storage)
        let expected = referenceRelativeAttention(
            q: q, k: rows.keys, v: rows.values, rel: rel, sinks: sinks, scale: 0.125,
            window: window, distance: distance)
        let gated =
            expected.asType(.float32).reshaped(b, hq * d)
            * sigmoid(gate.asType(.float32)).reshaped(b, hq * d)
        #expect(out.shape == [b, hq * d])
        #expect(maxAbsoluteDifference(out, gated) < 1e-2)
    }

    @Test("Expert routing picks the top bias-corrected scores")
    func expertRouting() {
        MLXRandom.seed(4)
        let logits = MLXRandom.normal([3, 2, 128]) * 3
        let bias = MLXRandom.normal([128]) * 0.1
        let (indices, weights) = inkling2ExpertRouting(
            logits: logits, bias: bias, topK: 8, scoreEps: 1e-20, routeScale: 8)

        let scores = sigmoid(logits)
        let order = argSort(-(scores + bias), axis: -1)[.ellipsis, ..<8]
        let selected = takeAlong(scores, order, axis: -1)
        let expected = selected / selected.sum(axis: -1, keepDims: true) * 8
        #expect(
            indices.asType(.int32).asArray(Int32.self) == order.asType(.int32).asArray(Int32.self))
        #expect(maxAbsoluteDifference(weights, expected) < 1e-5)
    }

    /// A row of the fused kernel reads the weights of the experts it chooses. The bank here holds
    /// one expert more than the logits, thus a choice of the expert after the last one fails the
    /// test and reads no memory of another buffer.
    @Test(
        "NaN router logits give experts that exist, and leave the other rows as they are",
        .ownRandomState, arguments: [128, 48])
    func expertRoutingKeepsNaNInRange(experts: Int) {
        OwnRandomState.seed(5)
        let (width, k) = (64, 8)
        let rows = NaNRouterLogits(experts: experts)
        let bias = MLXRandom.normal([experts]) * 0.1
        let (indices, weights) = inkling2ExpertRouting(
            logits: rows.logits, bias: bias, topK: k, scoreEps: 1e-20, routeScale: 8)
        rows.expectExpertsThatExist(indices: indices, weights: weights)

        let gateUp = quantizedExperts(
            [experts + 1, 2 * width, width], mode: .mxfp8, bits: 8, groupSize: 32)
        let x = MLXRandom.normal([rows.logits.dim(0), width]).asType(.bfloat16)
        let softcaps = MLXArray([Float(4), 25])
        let routed = inkling2RoutedExpertGateUp(
            x, experts: gateUp, logits: rows.logits, bias: bias, topK: k, scoreEps: 1e-20,
            routeScale: 8, softcaps: softcaps)
        #expect(arrayEqual(routed.indices, indices).item(Bool.self))
        #expect(arrayEqual(routed.weights, weights, equalNAN: true).item(Bool.self))
        let activations = inkling2ExpertGateUp(
            x, experts: gateUp, indices: indices, softcaps: softcaps)
        #expect(arrayEqual(routed.activations, activations).item(Bool.self))
    }

    @Test(
        "Router logits equal the float32 matmul at any width and expert count",
        arguments: routerLogitsShapes)
    func routerLogits(rows: Int, width: Int, experts: Int) {
        MLXRandom.seed(routerLogitsSeed)
        let x = MLXRandom.normal([rows, width])
        let weight = MLXRandom.normal([experts, width])
        let logits = inkling2RouterLogits(x, weight: weight)
        #expect(
            maxAbsoluteDifference(logits, matmul(x, weight.transposed())) < routerLogitsTolerance)
    }

    @Test(
        "The fused expert kernels match the gathered quantized matmuls",
        arguments: [
            (QuantizationMode.nvfp4, 4, 16), (.mxfp8, 8, 32), (.affine, 4, 64), (.affine, 8, 32),
        ])
    func fusedExperts(mode: QuantizationMode, bits: Int, groupSize: Int) {
        MLXRandom.seed(8)
        let (rows, d, inner, experts, k) = (2, 128, 64, 6, 3)
        func quantize(_ shape: [Int]) -> Inkling2ExpertTensors {
            quantizedExperts(shape, mode: mode, bits: bits, groupSize: groupSize)
        }
        let gateUp = quantize([experts, 2 * inner, d])
        let down = quantize([experts, d, inner])
        let x = MLXRandom.normal([rows, d]).asType(.bfloat16)
        let indices = MLXArray([0, 4, 2, 5, 1, 4] as [UInt32]).reshaped(rows, k)
        let weights = MLXRandom.uniform(0 ..< 1, [rows, k])
        let residual = MLXRandom.normal([rows, d])
        let state = MLXRandom.normal([rows, 3, d]).asType(.bfloat16)
        let convolution = (MLXRandom.normal([d, 4, 1]) * 0.5).asType(.bfloat16)
        func gathered(_ x: MLXArray, _ experts: Inkling2ExpertTensors) -> MLXArray {
            gatherQuantizedMM(
                x, experts.weight, scales: experts.scales, biases: experts.biases,
                rhsIndices: indices, transpose: true, groupSize: groupSize, bits: bits,
                mode: mode, globalScale: experts.globalScale
            ).squeezed(axis: -2)
        }

        let activations = inkling2ExpertGateUp(
            x, experts: gateUp, indices: indices, softcaps: MLXArray([Float(4), 25]))
        let g = gathered(x.reshaped(rows, 1, 1, d), gateUp).asType(.float32)
        let (gate, up) = (
            g[.ellipsis, .stride(from: 0, by: 2)], g[.ellipsis, .stride(from: 1, by: 2)]
        )
        let expectedActivations = tanh(gate / 4) * 4 * sigmoid(gate) * tanh(up / 25) * 25
        #expect(activations.shape == [rows, k, inner])
        // One bfloat16 step at the largest activations is 0.03.
        #expect(maxAbsoluteDifference(activations, expectedActivations) < 5e-2)

        let fused = inkling2ExpertDown(
            activations, experts: down, indices: indices, weights: weights, residual: residual,
            state: state, convolutionWeight: convolution)
        let expected = inkling2ExpertEpilogue(
            outputs: gathered(activations.reshaped(rows, k, 1, inner), down), weights: weights,
            residual: residual, state: state, convolutionWeight: convolution)
        #expect(maxAbsoluteDifference(fused.hidden, expected.hidden) < 2e-2)
        #expect(maxAbsoluteDifference(fused.state, expected.state) < 2e-2)
    }

    @Test(
        "The prefill convolution matches the causal convolution of its inputs",
        arguments: [(37, true, false), (2, true, true), (19, false, true), (37, true, true)])
    func rowConvolution(length l: Int, hasState: Bool, experts: Bool) {
        MLXRandom.seed(9)
        let (b, c, k) = (2, 64, 3)
        let state = hasState ? MLXRandom.normal([b, 3, c]).asType(.bfloat16) : nil
        let weight = (MLXRandom.normal([c, 4, 1]) * 0.5).asType(.bfloat16)
        let base = MLXRandom.normal([b, l, c])

        // With experts, each input row is the weighted sum of K outputs stored in shuffled rows.
        var x = MLXRandom.normal([b, l, c]).asType(.bfloat16)
        var routing: (weights: MLXArray, order: MLXArray?)?
        var input = x
        if experts {
            let outputs = MLXRandom.normal([b * l * k, c]).asType(.bfloat16)
            let weights = MLXRandom.uniform(0 ..< 1, [b, l, k])
            let order = MLXArray((0 ..< (b * l * k)).reversed().map { UInt32($0) })
            routing = (weights, order)
            x = outputs
            input =
                (outputs[order].reshaped(b, l, k, c).asType(.float32)
                * weights.expandedDimensions(axis: -1)).sum(axis: 2).asType(.bfloat16)
        }
        let (out, nextState) = inkling2RowConvolution(
            x, state: state, weight: weight, base: base, outputType: .float32, experts: routing)

        let window = concatenated(
            [state ?? MLXArray.zeros([b, 3, c], dtype: .bfloat16), input], axis: 1)
        let taps = weight.squeezed(axis: -1).transposed().asType(.float32)
        var acc = window[0..., 0 ..< l, 0...].asType(.float32) * taps[0]
        for tap in 1 ..< 4 {
            acc = acc + window[0..., tap ..< (tap + l), 0...].asType(.float32) * taps[tap]
        }
        let y =
            ((acc.asType(.bfloat16).asType(.float32) + input.asType(.float32))
            / Float(5).squareRoot()).asType(.bfloat16)
        #expect(out.shape == [b, l, c])
        #expect(maxAbsoluteDifference(out, base + y.asType(.float32)) < 2e-2)
        #expect(maxAbsoluteDifference(nextState, window[0..., l...]) < 2e-2)
    }

    @Test("The prefill convolution adds the dynamic taps of each head")
    func dynamicRowConvolution() {
        MLXRandom.seed(10)
        let (b, l, c, heads) = (2, 21, 64, 4)
        let x = MLXRandom.normal([b, l, c]).asType(.bfloat16)
        let state = MLXRandom.normal([b, 3, c]).asType(.bfloat16)
        let staticTaps = (MLXRandom.normal([4, c]) * 0.5).asType(.bfloat16)
        // A strided view, as the projection of the layer input returns it.
        let taps = (MLXRandom.normal([b, l, heads * 4 + 3]) * 0.5).asType(.bfloat16)[
            .ellipsis, ..<(heads * 4)]
        let (out, nextState) = inkling2RowConvolution(
            x, state: state, weight: staticTaps, outputType: .bfloat16, dynamicTaps: taps)

        let window = concatenated([state, x], axis: 1).asType(.float32)
        let perChannel = repeated(
            taps.asType(.float32).reshaped(b, l, heads, 1, 4), count: c / heads, axis: 3
        )
        .reshaped(b, l, c, 4)
        var acc = MLXArray.zeros([b, l, c])
        for lag in 0 ..< 4 {
            let weights = staticTaps[lag].asType(.float32) + perChannel[.ellipsis, lag]
            acc = acc + window[0..., (3 - lag) ..< (3 - lag + l), 0...] * weights
        }
        let expected = ((acc + x.asType(.float32)) / 3).asType(.bfloat16)
        #expect(maxAbsoluteDifference(out, expected) < 2e-2)
        #expect(maxAbsoluteDifference(nextState, window[0..., l...]) == 0)
    }

    @Test(
        "The prefill prologue clips, scales and normalizes the attention inputs",
        arguments: [false, true])
    func prefillPrologue(full: Bool) {
        MLXRandom.seed(11)
        let (b, l, hq, hkv, dh, dr) = (2, 5, 4, 2, 64, 16)
        // Strided views, as the fused projection returns them.
        let projection = (MLXRandom.normal([b, l, hq * (dh + dr) + 8]) * 4).asType(.bfloat16)
        let q = projection[.ellipsis, ..<(hq * dh)]
        let r = projection[.ellipsis, (hq * dh) ..< (hq * (dh + dr))]
        let k = (MLXRandom.normal([b, l, hkv * dh]) * 4).asType(.bfloat16)
        let v = (MLXRandom.normal([b, l, hkv * dh]) * 4).asType(.bfloat16)
        let qScale = MLXRandom.uniform(0.5 ..< 1.5, [hq, dh])
        let rScale = MLXRandom.uniform(0.5 ..< 1.5, [hq, dr])
        let tau = full ? MLXRandom.uniform(1 ..< 1.5, [l]) : nil
        let out = inkling2PrefillPrologue(
            q: q, r: r, k: k, v: v, qScale: qScale, rScale: rScale, tau: tau, heads: hq,
            kvHeads: hkv, headDim: dh, relativeDim: dr, qkThreshold: 20, relativeThreshold: 8)

        func clipped(_ x: MLXArray, _ scale: MLXArray?, _ threshold: Float) -> MLXArray {
            var states = x.asType(.float32)
            if let scale { states = states * scale }
            let norm = sqrt(states.square().sum(axis: -1, keepDims: true))
            var y = (states * minimum(threshold / (norm + 1e-6), 1)).asType(.bfloat16)
            if let tau { y = (y.asType(.float32) * tau.reshaped(1, l, 1, 1)).asType(.bfloat16) }
            return y
        }
        let keys = k.reshaped(b, l, hkv, dh).asType(.float32)
        let norm = sqrt(keys.square().sum(axis: -1, keepDims: true))
        let values = v.reshaped(b, l, hkv, dh).asType(.float32)
        #expect(maxAbsoluteDifference(out[0], clipped(q.reshaped(b, l, hq, dh), qScale, 20)) < 5e-2)
        #expect(maxAbsoluteDifference(out[1], clipped(r.reshaped(b, l, hq, dr), rScale, 8)) < 5e-2)
        #expect(maxAbsoluteDifference(out[2], keys * minimum(20 / (norm + 1e-6), 1)) < 5e-2)
        #expect(
            maxAbsoluteDifference(
                out[3], values * rsqrt(values.square().mean(axis: -1, keepDims: true) + 1e-6))
                < 5e-2)
    }

    @Test("Message controllers match the gated blend", arguments: [(3, false), (1, true)])
    func messageControllers(streams: Int, f32Copy: Bool) {
        MLXRandom.seed(6)
        let (rows, d, rank, first) = (2, 320, 8, 1)
        let inputs = MLXRandom.normal([streams, rows, d])
        let messages = MLXRandom.normal([rows, 6, d])
        let down = (MLXRandom.normal([streams, rank, 2 * d]) * 0.1).asType(.bfloat16)
        let forget = (MLXRandom.normal([streams, rank, d]) * 0.3).asType(.bfloat16)
        let gain = (MLXRandom.normal([streams, rank, d]) * 0.3).asType(.bfloat16)
        let normWeight = MLXRandom.uniform(0.5 ..< 1.5, [streams, d]).asType(.bfloat16)
        let (out, outF32) = inkling2MessageControllers(
            inputs: inputs, messages: messages, first: first, down: down, forget: forget,
            gain: gain, normWeight: normWeight, eps: 1e-6, f32Copy: f32Copy)

        func rmsNormed(_ x: MLXArray) -> MLXArray {
            x * rsqrt(x.square().mean(axis: -1, keepDims: true) + 1e-6)
        }
        let message = messages[0..., first ..< (first + streams), 0...].transposed(1, 0, 2)
        let pair = concatenated([rmsNormed(inputs), rmsNormed(message)], axis: -1)
            .asType(.bfloat16).asType(.float32)
        let h = matmul(pair, down.asType(.float32).transposed(0, 2, 1))
            .asType(.bfloat16).asType(.float32)
        let blend =
            (1 - tanh(matmul(h, forget.asType(.float32)))) * inputs
            + tanh(matmul(h, gain.asType(.float32))) * message
        let expected = normWeight.asType(.float32).expandedDimensions(axis: 1) * rmsNormed(blend)

        #expect(out.dtype == .bfloat16)
        #expect(maxAbsoluteDifference(out, expected) < 2e-2)
        #expect((outF32 != nil) == f32Copy)
        if let outF32 {
            #expect(maxAbsoluteDifference(outF32, out) == 0)
        }
    }

    @Test("The depth mix matches the softmax over the blocks and the residual")
    func depthMix() {
        MLXRandom.seed(7)
        let (rows, d, k, q) = (2, 320, 3, 3)
        let blocks = MLXRandom.normal([k, rows, d])
        let base = MLXRandom.normal([rows, d]).asType(.bfloat16)
        let x = MLXRandom.normal([rows, d]).asType(.bfloat16)
        let state = MLXRandom.normal([rows, 3, d]).asType(.bfloat16)
        let weight = (MLXRandom.normal([d, 4, 1]) * 0.5).asType(.bfloat16)
        let queries = MLXRandom.normal([q, d]) * 0.2
        let normWeight = MLXRandom.uniform(0.5 ..< 1.5, [q, d]).asType(.bfloat16)
        let mix = inkling2DepthMix(
            blocks: blocks, base: base, convolution: (x, state, weight), queries: queries,
            normWeight: normWeight, f32Copy: true, eps: 1e-6)

        let window = concatenated([state, x.expandedDimensions(axis: 1)], axis: 1)
            .asType(.float32)
        let taps = weight.asType(.float32).reshaped(d, 4).transposed()
        let convolved = (window * taps).sum(axis: 1).asType(.bfloat16).asType(.float32)
        let residual =
            base.asType(.float32)
            + ((convolved + x.asType(.float32)) / Float(5).squareRoot())
            .asType(.bfloat16).asType(.float32)
        let normed = residual * rsqrt(residual.square().mean(axis: -1, keepDims: true) + 1e-6)
        let sources = concatenated([blocks, normed.expandedDimensions(axis: 0)])
        let weights = softmax(
            matmul(sources, queries.transposed()) / Float(d).squareRoot(), axis: 0)
        let readout =
            (weights.expandedDimensions(axis: -1)
            * sources.expandedDimensions(axis: 2)).sum(axis: 0)
        let expected =
            normWeight.asType(.float32)
            * readout * rsqrt(readout.square().mean(axis: -1, keepDims: true) + 1e-6)

        #expect(maxAbsoluteDifference(mix.residual, residual) < 1e-4)
        #expect(maxAbsoluteDifference(mix.normed, normed) < 1e-4)
        #expect(maxAbsoluteDifference(mix.readout, expected) < 2e-2)
        #expect(maxAbsoluteDifference(mix.readoutF32!, mix.readout) == 0)
        let expectedState = concatenated(
            [state[0..., 1...], x.expandedDimensions(axis: 1)], axis: 1)
        #expect(maxAbsoluteDifference(mix.state!, expectedState) == 0)
    }
}

// MARK: - Model

@Suite("Inkling2 model")
struct Inkling2ModelTests {

    /// The `config.json` of the tiny target; see ``Inkling2TinyModels/targetJSON``.
    static let tinyJSON = Inkling2TinyModels.targetJSON

    /// A tiny model with random weights and NVFP4 experts. In bfloat16, the tensors that the
    /// checkpoint stores in float32 stay float32, and the model is prepared as after a load.
    ///
    /// - Parameters:
    ///   - bfloat16: whether the model runs in bfloat16 as a loaded checkpoint does.
    ///   - json: the `config.json` of the model, by default ``tinyJSON``.
    static func makeModel(bfloat16: Bool = false, json: String = tinyJSON) throws -> Inkling2 {
        try Inkling2TinyModels.target(json: json, bfloat16: bfloat16)
    }

    /// A cluster worker and a prompt checkpoint chunk the prompt by the default step size, so
    /// it must be the step size `prepare` chunks by, or their logits differ from a local run.
    @Test("The default prefill step size is the step size prepare chunks by")
    func defaultPrefillStepSizeIsThePrepareStep() throws {
        let model = try Self.makeModel()
        #expect(model.defaultPrefillStepSize == Inkling2.prefillStepSize)
    }

    /// The least change of a logit that zeroing every expert must cause. An expert output that
    /// the tiny target rounds away leaves the logits bit-identical, and then no test sees a
    /// break of the expert path, such as a dropped all-sum of sharded experts.
    private static let expertLogitEffect: Float = 0.1

    /// The tiny target with the scales of every expert down projection zeroed, so that every
    /// expert outputs zero.
    private static func makeModelWithoutExperts(bfloat16: Bool) throws -> Inkling2 {
        let model = try makeModel(bfloat16: bfloat16)
        let zeroed = model.parameters().flattened()
            .filter { $0.0.hasSuffix("mlp.experts.down_proj.scales") }
            .map { ($0.0, MLXArray.zeros(like: $0.1)) }
        try model.update(
            parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: zeroed)),
            verify: .none)
        eval(model)
        return model
    }

    @Test("The experts of the tiny target reach its logits", arguments: [false, true])
    func expertsReachTheLogits(bfloat16: Bool) throws {
        let tokens = MLXArray((0 ..< 8).map { Int32(($0 * 7 + 3) % 48) }).reshaped(1, -1)
        let logits = try Self.makeModel(bfloat16: bfloat16)(tokens, cache: nil)
        let withoutExperts = try Self.makeModelWithoutExperts(bfloat16: bfloat16)(
            tokens, cache: nil)
        #expect(maxAbsoluteDifference(logits, withoutExperts) > Self.expertLogitEffect)
    }

    /// The tiny target with its NVFP4 experts dequantized to plain float32 weights, loaded the way
    /// a checkpoint of plain weights loads.
    private static func makeModelWithPlainExperts() throws -> Inkling2 {
        let model = try makeModel()
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        for path in weights.keys.filter({ $0.contains(".mlp.experts.") && $0.hasSuffix(".scales") })
            .map({ String($0.dropLast(".scales".count)) })
        {
            let weight = try #require(weights["\(path).weight"])
            let scales = try #require(weights["\(path).scales"])
            let globalScale = try #require(weights["\(path).global_scale"])
            weights["\(path).weight"] = stacked(
                (0 ..< weight.dim(0)).map {
                    dequantized(
                        weight[$0], scales: scales[$0], biases: nil, groupSize: 16, bits: 4,
                        mode: .nvfp4, globalScale: globalScale[$0], dtype: .float32)
                })
            weights["\(path).scales"] = nil
            weights["\(path).global_scale"] = nil
        }
        let checkpoint = try model.prepareCheckpoint(ModelCheckpoint(weights: weights))
        try model.update(
            parameters: ModuleParameters.unflattened(checkpoint.weights), verify: .all)
        eval(model)
        return model
    }

    @Test("Plain expert weights compute what their quantized form computes")
    func plainExperts() throws {
        let tokens = MLXArray((0 ..< 21).map { Int32(($0 * 7 + 3) % 48) }).reshaped(1, -1)
        let quantized = try Self.makeModel()(tokens, cache: nil)
        let model = try Self.makeModelWithPlainExperts()
        #expect(maxAbsoluteDifference(model(tokens, cache: nil), quantized) < 1e-2)

        let cache = try model.newCache(parameters: nil)
        _ = model(tokens[0..., ..<5], cache: cache)
        for position in 5 ..< 21 {
            let step = position ..< (position + 1)
            #expect(
                maxAbsoluteDifference(
                    model(tokens[0..., step], cache: cache), quantized[0..., step]) < 1e-2,
                "position \(position)")
        }
    }

    @Test("Pinned keys keep their positions in the reference distances")
    func pinnedDistances() {
        let masks = Inkling2DecodeMasks()
        let ring = masks.distance(keys: 7, queries: 1, ringIndex: 6, keep: 2, evicted: 10)
        #expect(ring.asArray(Int32.self) == [16, 15, 3, 2, 1, 0, 4])
        let prefill = masks.distance(keys: 6, queries: 2, ringIndex: nil, keep: 2, evicted: 3)
        #expect(prefill.asArray(Int32.self) == [7, 6, 2, 1, 0, -1, 8, 7, 3, 2, 1, 0])
    }

    @Test(
        "A pinned prefix reads the same through the ring and the rewind view",
        arguments: [false, true])
    func pinnedPrefix(bfloat16: Bool) throws {
        let model = try Self.makeModel(bfloat16: bfloat16)
        let tokens = MLXArray((0 ..< 30).map { Int32(($0 * 7 + 3) % 48) }).reshaped(1, -1)
        let capacity = try KVCacheConfiguration.Capacity(maxTokens: 12, preservedPrefixTokens: 4)
        func decode(rewind: Int?) throws -> [MLXArray] {
            let configuration = KVCacheConfiguration(
                capacity: capacity, rewind: try rewind.map { try .init(maxTokens: $0) })
            let cache = try model.newCache(parameters: .init(kvCache: configuration))
            try validateKVCacheCompatibility(cache, configuration: configuration)
            _ = model(tokens[0..., ..<5], cache: cache)
            return (5 ..< 30).map { position in
                let step = model(tokens[0..., position ..< (position + 1)], cache: cache)
                eval(step)
                return step
            }
        }
        let ring = try decode(rewind: nil)
        let view = try decode(rewind: 8)
        let tolerance: Float = bfloat16 ? 0.1 : 1e-2
        for (position, (a, b)) in zip(5..., zip(ring, view)) {
            #expect(maxAbsoluteDifference(a, b) < tolerance, "position \(position)")
        }
    }

    /// The kernels read 8-bit rows alone, so a global layer starts compressed at 8 bits and no
    /// other. A sliding layer stays at full precision.
    @Test(
        "The global layers start at 8 bits, and at full precision for 4", arguments: [nil, 4, 8])
    func cachesStartCompressed(kvBits: Int?) throws {
        let model = try Self.makeModel(bfloat16: true)
        let layers = try model.newCache(parameters: .init(kvBits: kvBits)).map { layer in
            try #require((layer as? CacheList)?[0])
        }
        let text = model.config.textConfiguration
        let sliding = text.layerVisits.map(text.isSliding)
        #expect(layers.map { $0 is RotatingKVCache } == sliding)
        #expect(
            layers.map { $0 is QuantizedKVCache } == sliding.map { !$0 && kvBits == 8 })
        #expect(layers.allSatisfy(Inkling2Attention.supportsDecode))
    }

    @Test("Decoding through the caches matches the full-sequence forward")
    func incrementalDecoding() throws {
        let model = try Self.makeModel()
        let tokens = MLXArray((0 ..< 21).map { Int32(($0 * 7 + 3) % 48) }).reshaped(1, -1)
        let full = model(tokens, cache: nil)
        #expect(full.shape == [1, 21, 48])

        let cache = try model.newCache(parameters: nil)
        #expect(cache.count == 8)
        // Prefill 5 tokens, then decode the rest one at a time past the window of 8.
        let prefill = model(tokens[0..., ..<5], cache: cache)
        // The tolerance allows for TF32 float32 matmuls; a wrong cache is off by far more.
        #expect(maxAbsoluteDifference(prefill, full[0..., ..<5]) < 1e-2)
        for position in 5 ..< 21 {
            let step = model(tokens[0..., position ..< (position + 1)], cache: cache)
            #expect(
                maxAbsoluteDifference(step, full[0..., position ..< (position + 1)]) < 1e-2,
                "position \(position)")
        }
    }

    @Test(
        "The bfloat16 decode kernels match the full-sequence forward", arguments: [nil, 8])
    func bfloat16DecodeKernels(kvBits: Int?) throws {
        let model = try Self.makeModel(bfloat16: true)
        let tokens = MLXArray((0 ..< 21).map { Int32(($0 * 7 + 3) % 48) }).reshaped(1, -1)
        let full = model(tokens, cache: nil)

        let cache = try model.newCache(parameters: .init(kvBits: kvBits))
        _ = model(tokens[0..., ..<5], cache: cache)
        var worst: Float = 0
        for position in 5 ..< 21 {
            let step = model(tokens[0..., position ..< (position + 1)], cache: cache)
            worst = max(worst, maxAbsoluteDifference(step, full[0..., position ..< (position + 1)]))
        }
        // The full-sequence forward has no cache, so its rows are not rounded to 8 bits.
        #expect(worst < (kvBits == nil ? 0.1 : 0.2))
    }

    /// A verify pass of several tokens past the sliding window of 8 agrees with decode steps at
    /// its positions up to bfloat16 rounding. Plain decoding reads the sliding keys from a wrapped
    /// ring and the verify reads them oldest first, so the attention sums run in another order;
    /// summing a verify in ring order costs the long-context verify about 4% (^2r778tc), thus the
    /// port keeps the two orders.
    @Test(
        "A verify pass past the sliding window matches decode steps up to rounding",
        arguments: [nil, 8])
    func verifyPastTheWindowMatchesDecodeSteps(kvBits: Int?) throws {
        let model = try Self.makeModel(bfloat16: true)
        let tokens = MLXArray((0 ..< 40).map { Int32(($0 * 7 + 3) % 48) }).reshaped(1, -1)
        let prefill = 12
        let verifyWidth = 4
        for start in [prefill, 21, 33] {
            let steps = (prefill ..< start).map { tokens[0..., $0 ..< ($0 + 1)] }
            let difference = try verifyDifferenceFromDecodeSteps(
                model, prefix: [tokens[0..., ..<prefill]] + steps,
                verify: tokens[0..., start ..< (start + verifyWidth)],
                parameters: .init(kvBits: kvBits))
            #expect(difference < 0.1, "verify at \(start)")
        }
    }

    /// A decision reads the logits after a whole prompt, and those of every position would not fit
    /// in memory.
    @Test("The next-token logits hold the last position alone", arguments: [false, true])
    func nextTokenLogits(emitsDrafterState: Bool) throws {
        let model = try Self.makeModel()
        let tokens = MLXArray((0 ..< 30).map { Int32(($0 * 5 + 1) % 48) }).reshaped(1, -1)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = emitsDrafterState
        let caches = try (0 ..< 2).map { _ in try model.newCache(parameters: nil) }
        let every = model(.init(tokens: tokens), cache: caches[0], state: state)
        let last = model.nextTokenLogits(.init(tokens: tokens), cache: caches[1], state: state)

        #expect(last.logits.shape == [1, 1, 48])
        #expect(maxAbsoluteDifference(last.logits, every.logits[0..., (-1)..., 0...]) < 1e-2)
        #expect(caches[0].map(\.offset) == caches[1].map(\.offset))
        let taps = [last, every].map { $0.state?[mtpLastHiddenStatesKey]?.shape }
        #expect(taps[0] == taps[1])
        #expect((taps[0] != nil) == emitsDrafterState)
    }

    /// A decision runs with the cache settings of its profile. With 8-bit rows it is compared with
    /// one pass over a cache of 8-bit rows too, so only the prefill steps differ.
    @Test(
        "The logits after a prefill match those of one pass", arguments: [4, 512], [nil, 8])
    func logitsAfterPrefill(stepSize: Int, kvBits: Int?) throws {
        let model = try Self.makeModel()
        let tokens = MLXArray((0 ..< 30).map { Int32(($0 * 5 + 1) % 48) })
        let parameters = GenerateParameters(kvBits: kvBits, kvGroupSize: 32)
        let cache = try model.newCache(parameters: parameters)
        #expect(
            cache.contains { ($0 as? CacheList)?[0] is QuantizedKVCacheProtocol } == (kvBits != nil)
        )
        let logits = try model.nextTokenLogits(
            afterPrefilling: LMInput(tokens: tokens), cache: cache,
            prefill: .init(stepSize: stepSize))

        let once = model(
            tokens.reshaped(1, -1), cache: try model.newCache(parameters: parameters))
        #expect(logits.shape == [1, 48])
        #expect(maxAbsoluteDifference(logits, once[0..., -1, 0...]) < 1e-2)
        #expect(cache.allSatisfy { $0.offset == 30 })
    }

    @Test("Chunked prefill matches one prefill")
    func chunkedPrefill() throws {
        let model = try Self.makeModel()
        let tokens = MLXArray((0 ..< 30).map { Int32(($0 * 5 + 1) % 48) }).reshaped(1, -1)
        let whole = try model.prepare(
            LMInput(tokens: tokens), cache: model.newCache(parameters: nil), state: nil,
            prefill: .init())
        let chunked = try model.prepare(
            LMInput(tokens: tokens), cache: model.newCache(parameters: nil), state: nil,
            prefill: .init(stepSize: 7))
        guard case .logits(let a) = whole, case .logits(let b) = chunked else {
            Issue.record("prepare did not return logits")
            return
        }
        #expect(a.logits.shape == [1, 1, 48])
        #expect(maxAbsoluteDifference(a.logits, b.logits) < 1e-2)
    }
}

// MARK: - Stream protocol

private final class InklingTestTokenizer: Tokenizer, @unchecked Sendable {
    static let controls = [
        "<|message_model|>": 200_001, "<|content_text|>": 200_004,
        "<|content_model_end_sampling|>": 200_006, "<|content_thinking|>": 200_008,
        "<|end_message|>": 200_010, "<|content_invoke_tool_json|>": 200_049,
    ]
    /// The error `applyChatTemplate` throws, or `nil` to render an empty prompt.
    private let templateError: (any Error)?
    private var nextID = 1
    private var textToID = InklingTestTokenizer.controls
    private var idToText = Dictionary(
        uniqueKeysWithValues: InklingTestTokenizer.controls.map { ($1, $0) })

    init(templateError: (any Error)? = nil) {
        self.templateError = templateError
    }

    func id(_ text: String) -> Int {
        if let id = textToID[text] { return id }
        let id = nextID
        nextID += 1
        textToID[text] = id
        idToText[id] = text
        return id
    }

    func ids(_ pieces: String...) -> [Int] { pieces.map(id) }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [id(text)] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.compactMap { idToText[$0] }.joined()
    }
    func convertTokenToId(_ token: String) -> Int? { textToID[token] }
    func convertIdToToken(_ id: Int) -> String? { idToText[id] }
    var bosToken: String? { nil }
    var eosToken: String? { "<|content_model_end_sampling|>" }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        if let templateError { throw templateError }
        return []
    }
}

/// A template renderer error, spelled as swift-jinja 2.5 spells its runtime errors.
private struct TemplateRenderError: LocalizedError {
    let message: String
    var errorDescription: String? { "Runtime error: \(message)" }
}

@Suite("Inkling2 stream protocol")
struct Inkling2StreamProtocolTests {

    private func events(
        _ tokenizer: InklingTestTokenizer, _ tokens: [Int],
        tools: [[String: any Sendable]]? = nil
    ) throws -> [TokenStreamEvent] {
        var decoder = try #require(
            ToolCallFormat.inkling.makeProtocolTokenStreamDecoder(
                tokenizer: tokenizer, tools: tools, stopStrings: []))
        var events = [TokenStreamEvent]()
        for token in tokens {
            _ = decoder.push(token) {
                events.append($0)
                return true
            }
        }
        _ = decoder.finish {
            events.append($0)
            return true
        }
        return events
    }

    private func text(_ events: [TokenStreamEvent]) -> (reasoning: String, response: String) {
        (
            events.compactMap { if case .reasoning(let t) = $0 { t } else { nil } }.joined(),
            events.compactMap { if case .response(let t) = $0 { t } else { nil } }.joined()
        )
    }

    private static let weatherTool: [String: any Sendable] = [
        "type": "function",
        "function": [
            "name": "get_weather",
            "parameters": [
                "type": "object",
                "properties": ["city": ["type": "string"] as [String: any Sendable]],
            ] as [String: any Sendable],
        ] as [String: any Sendable],
    ]

    @Test("Thinking and text frames become reasoning and response without markers")
    func reasoningAndResponse() throws {
        let tokenizer = InklingTestTokenizer()
        let tokens = tokenizer.ids(
            "<|message_model|>", "<|content_thinking|>", "Plan", " it.", "<|end_message|>",
            "<|message_model|>", "<|content_text|>", "Hello", " there.", "<|end_message|>",
            "<|content_model_end_sampling|>")
        let events = try events(tokenizer, tokens)
        let (reasoning, response) = text(events)
        #expect(reasoning == "Plan it.")
        #expect(response == "Hello there.")
        #expect(!events.contains { if case .protocolError = $0 { true } else { false } })
    }

    @Test("A tool frame becomes a tool call")
    func toolCall() throws {
        let tokenizer = InklingTestTokenizer()
        let tokens = tokenizer.ids(
            "<|message_model|>", "get_weather", "<|content_invoke_tool_json|>",
            #"{"name":"get_weather","args":{"city":"Rome"}}"#, "<|end_message|>",
            "<|content_model_end_sampling|>")
        let events = try events(tokenizer, tokens, tools: [Self.weatherTool])
        let calls = events.compactMap { if case .toolCall(let c) = $0 { c } else { nil } }
        #expect(calls.count == 1)
        #expect(calls.first?.function.name == "get_weather")
        #expect(calls.first?.function.arguments["city"] == .string("Rome"))
        #expect(text(events).response.isEmpty)
    }

    @Test("Only the tokens of a tool frame are inside a call")
    func insideToolCall() throws {
        let tokenizer = InklingTestTokenizer()
        let payload = tokenizer.ids(
            "<|content_invoke_tool_json|>", #"{"name":"get_weather","args":{}}"#)
        let tokens =
            tokenizer.ids(
                "<|message_model|>", "<|content_text|>", "Hello", "<|end_message|>",
                "<|message_model|>", "get_weather") + payload + tokenizer.ids("<|end_message|>")
        var decoder = try #require(
            ToolCallFormat.inkling.makeProtocolTokenStreamDecoder(
                tokenizer: tokenizer, tools: [Self.weatherTool], stopStrings: []))
        let inside = tokens.filter {
            _ = decoder.push($0) { _ in true }
            return decoder.isInsideToolCall
        }
        #expect(inside == payload)
    }

    @Test("Undeclared, malformed and unfinished tool frames are rejected")
    func rejectedToolCalls() throws {
        let tokenizer = InklingTestTokenizer()
        func rejection(_ tokens: [Int]) throws -> RejectedToolCall.Reason? {
            try events(tokenizer, tokens, tools: [Self.weatherTool]).compactMap {
                if case .rejectedToolCall(let r) = $0 { r.reason } else { nil }
            }.first
        }
        #expect(
            try rejection(
                tokenizer.ids(
                    "<|message_model|>", "rm", "<|content_invoke_tool_json|>",
                    #"{"name":"rm","args":{}}"#, "<|end_message|>")) == .undeclaredTool)
        #expect(
            try rejection(
                tokenizer.ids(
                    "<|message_model|>", "get_weather", "<|content_invoke_tool_json|>",
                    #"{"name": "#, "<|end_message|>")) == .malformedSyntax)
        #expect(
            try rejection(
                tokenizer.ids(
                    "<|message_model|>", "get_weather", "<|content_invoke_tool_json|>",
                    #"{"name":"get_weather","#)) == .incompleteOutput)
    }

    /// A budget cut must force the frame boundary and nothing else: the model opens its own
    /// answer frame, and `<|end_message|>` does not end the turn.
    @Test("A thinking budget closes only the thinking frame")
    func budgetTransitionClosesTheFrame() throws {
        let config = try JSONDecoder().decode(
            Inkling2Configuration.self, from: Data(Inkling2ModelTests.tinyJSON.utf8))
        #expect(Inkling2(config).reasoningConfig == InklingReasoningProtocol.inkling2)

        let tokenizer = InklingTestTokenizer()
        let plan = try ThinkingBudgetPlan(
            configuration: ThinkingBudgetConfiguration(maximumTokenCount: 8),
            reasoning: InklingReasoningProtocol.inkling2,
            tokenizer: tokenizer)
        #expect(plan.forcedTransitionTokenIDs == tokenizer.ids("<|end_message|>"))
        let decoder = try #require(
            ToolCallFormat.inkling.makeProtocolTokenStreamDecoder(
                tokenizer: tokenizer, tools: nil, stopStrings: []))
        #expect(!decoder.additionalStopTokenIDs.contains(tokenizer.id("<|end_message|>")))
    }

    /// A continued final message ends the prompt inside its text frame, so the model writes
    /// the rest of the text before any frame marker.
    @Test("A continued text frame streams as response")
    func continuedTextFrame() throws {
        let tokenizer = InklingTestTokenizer()
        let continued = try events(
            tokenizer,
            tokenizer.ids(
                "    return a", "\n}", "<|end_message|>", "<|content_model_end_sampling|>"))
        #expect(text(continued).response == "    return a\n}")
        #expect(text(continued).reasoning.isEmpty)
        #expect(!continued.contains { if case .protocolError = $0 { true } else { false } })

        let closed = try events(
            tokenizer, tokenizer.ids("<|end_message|>", "<|content_model_end_sampling|>"))
        #expect(!closed.contains { if case .protocolError = $0 { true } else { false } })
    }

    @Test("The text parser reads a tool frame")
    func textParser() {
        let call = InklingToolCallParser().parse(
            content: #"<|content_invoke_tool_json|>{"name":"f","args":{"n":2}}<|end_message|>"#,
            tools: nil)
        #expect(call?.function.name == "f")
        #expect(call?.function.arguments["n"] == .int(2))
    }
}

// MARK: - Processor

@Suite("Inkling2 processor")
struct Inkling2ProcessorTests {

    @Test("Images are padded to whole blocks and patchified block by block")
    func patches() throws {
        let processor = Inkling2Processor(
            Inkling2ProcessorConfiguration(), tokenizer: InklingTestTokenizer())
        let image = CIImage(color: CIColor(red: 1, green: 0, blue: 0)).cropped(
            to: CGRect(x: 0, y: 0, width: 50, height: 30))
        let (patches, grid) = try processor.preprocess(image: image, processing: nil)
        // ceil(30 / 40) x ceil(50 / 40) blocks of 2 x 2 patches of 20 x 20 x 3.
        #expect(grid.h == 2 && grid.w == 4)
        #expect(patches.shape == [8, 1200])
        let padding = (Float(-1) / 255 - 0.5) / 0.5
        // The last patch of the second block is right of the image.
        #expect(abs(patches[7].min().item(Float.self) - padding) < 1e-6)
        // The first pixel is red.
        #expect(abs(patches[0, 0].item(Float.self) - 1) < 1e-3)
        #expect(abs(patches[0, 1].item(Float.self) + 1) < 1e-3)
    }

    /// The template writes the reasoning of every past assistant message in its own thinking
    /// frame, thus the render of a later turn holds what the model read while it wrote.
    @Test("The history render keeps the reasoning of a past turn")
    func historyKeepsReasoning() async throws {
        let tokenizer = InklingFrameTokenizer(pieces: ["Look it up.", "What is 2 + 2?", "4"])
        let processor = Inkling2Processor(Inkling2ProcessorConfiguration(), tokenizer: tokenizer)
        let input = UserInput(chat: [
            .user("What is 2 + 2?"), .assistant("4", reasoning: "Look it up."),
            .user("What is 2 + 2?"),
        ])

        let prompt = try await processor.prepare(input: input)

        #expect(prompt.text.tokens.asArray(Int.self).contains(tokenizer.token("Look it up.")))
    }

    @Test("A renderer without tojson separators names the swift-jinja release that has them")
    func separatorsErrorNamesSwiftJinjaRelease() async throws {
        let tokenizer = InklingTestTokenizer(
            templateError: TemplateRenderError(
                message: "Unexpected keyword argument 'separators' for filter."))
        let processor = Inkling2Processor(Inkling2ProcessorConfiguration(), tokenizer: tokenizer)
        let error = await #expect(throws: VLMError.self) {
            try await processor.prepare(input: UserInput(prompt: "hi"))
        }
        #expect(error?.localizedDescription.contains("swift-jinja 3.0.0") == true)
    }

    @Test("Other template errors pass through unchanged")
    func otherTemplateErrorsPassThrough() async throws {
        let tokenizer = InklingTestTokenizer(
            templateError: TemplateRenderError(message: "Unknown filter 'frobnicate'."))
        let processor = Inkling2Processor(Inkling2ProcessorConfiguration(), tokenizer: tokenizer)
        await #expect(throws: TemplateRenderError.self) {
            try await processor.prepare(input: UserInput(prompt: "hi"))
        }
    }
}

// MARK: - Memory that grows with the input

final class Inkling2PrefillMemoryTests: XCTestCase {

    /// A text prefill embeds each chunk on its own, so it never holds the whole prompt's
    /// embeddings. With bounded caches, a 4 times longer prompt then holds the same memory after
    /// each chunk.
    ///
    /// The test reads the memory held once the GPU has done a chunk, not the peak. The peak also
    /// counts the temporaries of a chunk, which MLX frees when it hears that a command buffer is
    /// done. On a loaded Mac that is late, and the peak of any prompt then rises to a multiple.
    func testTextPrefillHoldsTheEmbeddingsOfOneChunk() throws {
        let model = try Inkling2ModelTests.makeModel()
        func mostHeldBytes(_ length: Int) throws -> Int {
            let tokens = MLXArray((0 ..< length).map { Int32(($0 * 5 + 1) % 48) })
                .reshaped(1, -1)
            let parameters = GenerateParameters(
                kvCache: KVCacheConfiguration(capacity: try .init(maxTokens: 64)))
            let cache = try model.newCache(parameters: parameters)
            eval(tokens)
            Stream.gpu.synchronize()
            let baseline = Memory.activeMemory
            let mostHeld = OSAllocatedUnfairLock(initialState: 0)
            let result = try model.prepare(
                LMInput(tokens: tokens), cache: cache, state: nil,
                prefill: .init(
                    stepSize: 64,
                    progress: { _, _ in
                        Stream.gpu.synchronize()
                        let held = Memory.activeMemory - baseline
                        mostHeld.withLock { $0 = max($0, held) }
                    }))
            guard case .logits(let output) = result else {
                XCTFail("prepare did not return logits")
                return 0
            }
            eval(output.logits)
            return mostHeld.withLock { $0 }
        }
        // Active memory is global to the process, and tests running in parallel can raise it, so
        // keep the lowest of a few runs.
        func lowestHeldBytes(_ length: Int) throws -> Int {
            try (0 ..< 3).map { _ in try mostHeldBytes(length) }.min()!
        }
        let (short, long) = (4_096, 16_384)
        let shortHeld = try lowestHeldBytes(short)
        let longHeld = try lowestHeldBytes(long)
        let extraEmbeddingBytes = (long - short) * 64 * MemoryLayout<Float>.size
        XCTAssertLessThan(
            longHeld - shortHeld, extraEmbeddingBytes / 2,
            "the prefill held \(shortHeld) bytes for \(short) tokens, \(longHeld) for \(long)")
    }
}
