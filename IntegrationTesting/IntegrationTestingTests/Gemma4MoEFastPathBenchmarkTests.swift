// Copyright © 2026 Apple Inc.
//
// A benchmark of the Gemma 4 MoE fast path at the dimensions of Gemma 4 26B-A4B. It came from
// `MLXLMTests` (`Gemma4MoEFastPathTests`), where an environment variable gated it; here it
// runs in each run of the `IntegrationTesting` scheme. It needs no checkpoint.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

final class Gemma4MoEFastPathBenchmarkTests: XCTestCase {
    private func assertExact(
        _ actual: MLXArray, _ expected: MLXArray,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.shape, expected.shape, file: file, line: line)
        XCTAssertEqual(actual.dtype, expected.dtype, file: file, line: line)
        XCTAssertTrue(
            allClose(actual, expected, rtol: 0, atol: 0).item(Bool.self), file: file, line: line)
    }

    private func vlmMoEConfig(
        hiddenSize: Int = 64,
        intermediateSize: Int = 96,
        moeIntermediateSize: Int = 32,
        numExperts: Int = 8,
        topK: Int = 8
    ) throws -> MLXVLM.Gemma4TextConfiguration {
        let json = """
            {
                "model_type": "gemma4_text",
                "hidden_size": \(hiddenSize),
                "num_hidden_layers": 2,
                "intermediate_size": \(intermediateSize),
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": 1,
                "head_dim": 32,
                "global_head_dim": 32,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "vocab_size_per_layer_input": 32,
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
                "sliding_window": 16,
                "sliding_window_pattern": 2,
                "layer_types": ["sliding_attention", "full_attention"],
                "max_position_embeddings": 1024,
                "attention_k_eq_v": true,
                "final_logit_softcapping": 30.0,
                "use_double_wide_mlp": false,
                "tie_word_embeddings": true,
                "enable_moe_block": true,
                "num_experts": \(numExperts),
                "top_k_experts": \(topK),
                "moe_intermediate_size": \(moeIntermediateSize),
                "rope_parameters": {
                    "full_attention": {
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 1000000.0,
                        "rope_type": "proportional"
                    },
                    "sliding_attention": {
                        "rope_theta": 10000.0,
                        "rope_type": "default"
                    }
                }
            }
            """
        return try JSONDecoder().decode(MLXVLM.Gemma4TextConfiguration.self, from: Data(json.utf8))
    }

    /// A benchmark at exact Gemma 4 26B-A4B MoE dimensions
    /// (`hidden=2816, moe_intermediate=704, 128 experts, top_k=8`, 4-bit & 8-bit).
    func testGemma4_26B_A4B_MoEFastPathBenchmark() throws {
        let cfg = try vlmMoEConfig(
            hiddenSize: 2816,
            intermediateSize: 2112,
            moeIntermediateSize: 704,
            numExperts: 128,
            topK: 8)
        let rootSize = pow(Float(2816), -0.5)

        for bits in [4, 8] {
            MLXRandom.seed(UInt64(100 + bits))
            let router = Gemma4TextRouter(config: cfg)
            let experts = Gemma4TextExperts(config: cfg)
            router.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
            experts.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
            quantize(model: router, groupSize: 64, bits: bits)
            quantize(model: experts, groupSize: 64, bits: bits)
            router.train(false)
            experts.train(false)
            eval(router, experts)

            let unfusedSwitch = SwitchGLU(
                inputDims: 2816, hiddenDims: 704, numExperts: 128,
                activation: geluApproximate, bias: false)
            unfusedSwitch.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
            quantize(model: unfusedSwitch, groupSize: 64, bits: bits)
            unfusedSwitch.update(parameters: experts.switchGLU.parameters())
            unfusedSwitch.train(false)
            eval(unfusedSwitch)

            func legacyMoE(_ x: MLXArray) -> MLXArray {
                let normed = MLXFast.rmsNorm(
                    x, weight: (router.scale * rootSize).asType(x.dtype), eps: 1e-6)
                let scores = router.proj(normed)
                let idx = MLX.argPartition(scores, kth: -8, axis: -1)[.ellipsis, (-8)...]
                var w = MLX.takeAlong(scores, idx, axis: -1)
                w = MLX.softmax(w, axis: -1)
                w = w * router.perExpertScale[idx].asType(w.dtype)
                let (b, l, h) = (x.dim(0), x.dim(1), x.dim(2))
                let out = unfusedSwitch(x.reshaped(b * l, h), idx.reshaped(b * l, 8))
                return weightedExpertSum(out, w.reshaped(b * l, 8).asType(out.dtype))
                    .reshaped(b, l, h)
            }

            func fastMoE(_ x: MLXArray) -> MLXArray {
                let (idx, w) = router(x)
                return experts(x, topKIndices: idx, topKWeights: w)
            }

            let x1 = MLXRandom.normal([1, 1, 2816]).asType(.bfloat16)
            let x512 = MLXRandom.normal([1, 512, 2816]).asType(.bfloat16)
            eval(x1, x512)

            assertExact(fastMoE(x1), legacyMoE(x1))
            assertExact(fastMoE(x512), legacyMoE(x512))

            // 30x decode chained in one eval (matches 30 layers per token)
            for _ in 0 ..< 5 {
                var a = x1
                var b = x1
                for _ in 0 ..< 30 {
                    a = legacyMoE(a)
                    b = fastMoE(b)
                }
                eval(a, b)
            }
            var decSamples = [[Double]](repeating: [], count: 2)
            for round in 0 ..< 9 {
                for arm in (round.isMultiple(of: 2) ? [0, 1] : [1, 0]) {
                    let start = ProcessInfo.processInfo.systemUptime
                    for _ in 0 ..< 5 {
                        var h = x1
                        for _ in 0 ..< 30 { h = arm == 0 ? legacyMoE(h) : fastMoE(h) }
                        eval(h)
                    }
                    decSamples[arm].append((ProcessInfo.processInfo.systemUptime - start) * 200)
                }
            }
            let decMed = decSamples.map { $0.sorted()[4] }
            print(
                String(
                    format:
                        "[Gemma4 26B-A4B %d-bit 30L MoE decode L=1  ] base %6.2f ms | fast %6.2f ms (%.2fx, %+.2f ms)",
                    bits, decMed[0], decMed[1], decMed[0] / decMed[1], decMed[1] - decMed[0]))

            // 6x prefill L=512 in one eval (1/5th stack)
            for _ in 0 ..< 2 {
                eval((0 ..< 6).map { _ in legacyMoE(x512) })
                eval((0 ..< 6).map { _ in fastMoE(x512) })
            }
            var pfSamples = [[Double]](repeating: [], count: 2)
            for round in 0 ..< 7 {
                for arm in (round.isMultiple(of: 2) ? [0, 1] : [1, 0]) {
                    let start = ProcessInfo.processInfo.systemUptime
                    let outs = (0 ..< 6).map { _ in arm == 0 ? legacyMoE(x512) : fastMoE(x512) }
                    eval(outs)
                    pfSamples[arm].append((ProcessInfo.processInfo.systemUptime - start) * 1000)
                }
            }
            let pfMed = pfSamples.map { $0.sorted()[3] }
            print(
                String(
                    format:
                        "[Gemma4 26B-A4B %d-bit  6L MoE prefill L=512] base %6.2f ms | fast %6.2f ms (%.2fx, %+.2f ms, ×30L %+.1f ms)",
                    bits, pfMed[0], pfMed[1], pfMed[0] / pfMed[1], pfMed[1] - pfMed[0],
                    (pfMed[1] - pfMed[0]) * 5))
            Memory.clearCache()
        }
    }
}
