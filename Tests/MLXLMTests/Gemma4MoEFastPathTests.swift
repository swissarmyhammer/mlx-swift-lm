// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

final class Gemma4MoEFastPathTests: XCTestCase {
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

    private func llmMoEConfig() throws -> MLXLLM.Gemma4TextConfiguration {
        let json = """
            {
                "model_type": "gemma4_text",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "intermediate_size": 96,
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
                "num_experts": 8,
                "top_k_experts": 8,
                "moe_intermediate_size": 32,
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
        return try JSONDecoder().decode(MLXLLM.Gemma4TextConfiguration.self, from: Data(json.utf8))
    }

    private func assertExact(
        _ actual: MLXArray, _ expected: MLXArray,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.shape, expected.shape, file: file, line: line)
        XCTAssertEqual(actual.dtype, expected.dtype, file: file, line: line)
        XCTAssertTrue(
            allClose(actual, expected, rtol: 0, atol: 0).item(Bool.self), file: file, line: line)
    }

    func testCompiledGeluApproximateProductMatchesUnfusedAndGradients() {
        MLXRandom.seed(11)
        for dtype in [DType.float16, .bfloat16, .float32] {
            for shape in [[1, 1, 704], [1, 19, 64], [4, 8, 128]] {
                let gate = MLXRandom.normal(shape).asType(dtype)
                let up = MLXRandom.normal(shape).asType(dtype)
                assertExact(compiledGeluApproximateProduct(gate, up), geluApproximate(gate) * up)
            }
        }

        let gate = MLXRandom.normal([2, 64])
        let up = MLXRandom.normal([2, 64])
        let fusedGrad = valueAndGrad(
            { (inputs: [MLXArray]) in
                [compiledGeluApproximateProduct(inputs[0], inputs[1]).sum()]
            }, argumentNumbers: [0, 1])([gate, up]).1
        let refGrad = valueAndGrad(
            { (inputs: [MLXArray]) in
                [(geluApproximate(inputs[0]) * inputs[1]).sum()]
            }, argumentNumbers: [0, 1])([gate, up]).1
        assertExact(fusedGrad[0], refGrad[0])
        assertExact(fusedGrad[1], refGrad[1])
    }

    func testSwitchGLUCompiledGeGLUMatchesUnfused() {
        MLXRandom.seed(17)
        for quantized in [false, true] {
            let unfused = SwitchGLU(
                inputDims: 64, hiddenDims: 32, numExperts: 8,
                activation: geluApproximate, bias: false)
            let fused = SwitchGLU(
                inputDims: 64, hiddenDims: 32, numExperts: 8,
                activation: geluApproximate,
                activationProduct: compiledGeluApproximateProduct,
                bias: false)
            fused.update(parameters: unfused.parameters())
            if quantized {
                quantize(model: unfused, groupSize: 32, bits: 4)
                quantize(model: fused, groupSize: 32, bits: 4)
            }
            unfused.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
            fused.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
            eval(unfused, fused)

            for tokens in [1, 19] {
                let x = MLXRandom.normal([tokens, 64]).asType(.bfloat16)
                let indices = MLXArray((0 ..< tokens * 8).map { UInt32(($0 * 5 + $0 / 8) % 8) })
                    .reshaped(tokens, 8)
                assertExact(fused(x, indices), unfused(x, indices))
            }
        }
    }

    func testVLMRouterAndExpertsMatchLegacyBitwise() throws {
        let config = try vlmMoEConfig()
        for dtype in [DType.bfloat16, .float16] {
            for quantized in [true, false] {
                MLXRandom.seed(quantized ? 23 : 29)
                let router = Gemma4TextRouter(config: config)
                let experts = Gemma4TextExperts(config: config)
                router.apply { $0.dtype.isFloatingPoint ? $0.asType(dtype) : $0 }
                experts.apply { $0.dtype.isFloatingPoint ? $0.asType(dtype) : $0 }
                if quantized {
                    quantize(model: router, groupSize: 32, bits: 4)
                    quantize(model: experts, groupSize: 32, bits: 4)
                }
                router.train(false)
                experts.train(false)
                eval(router, experts)

                let rootSize = pow(Float(config.hiddenSize), -0.5)
                for length in [1, 19] {
                    let x = MLXRandom.normal([1, length, 64]).asType(dtype)

                    let (gotIdx, gotW) = router(x)
                    let normed = MLXFast.rmsNorm(
                        x, weight: (router.scale * rootSize).asType(x.dtype),
                        eps: config.rmsNormEps)
                    let scores = router.proj(normed)
                    if length == 1 {
                        XCTAssertTrue(supportsFusedRouterTopK(scores, k: 8))
                    }
                    let refIdx = MLX.argPartition(scores, kth: -8, axis: -1)[.ellipsis, (-8)...]
                    var refW = MLX.takeAlong(scores, refIdx, axis: -1)
                    refW = MLX.softmax(refW, axis: -1)
                    refW = refW * router.perExpertScale[refIdx].asType(refW.dtype)
                    eval(gotIdx, gotW, refIdx, refW)
                    XCTAssertEqual(
                        gotIdx.reshaped(-1).asArray(UInt32.self),
                        refIdx.reshaped(-1).asArray(UInt32.self))
                    assertExact(gotW, refW)

                    let flatX = x.reshaped(length, 64)
                    let flatIdx = gotIdx.reshaped(length, 8)
                    let flatW = gotW.reshaped(length, 8).asType(dtype)
                    XCTAssertEqual(
                        experts.switchGLU.supportsDirectWeightedReduction(
                            flatX, flatIdx, weights: flatW),
                        quantized && dtype == .bfloat16 && length >= 8)

                    let gotOut = experts(x, topKIndices: gotIdx, topKWeights: gotW)
                    let legacyOut = weightedExpertSum(
                        experts.switchGLU(flatX, flatIdx), flatW
                    ).reshaped(1, length, 64)
                    assertExact(gotOut, legacyOut)
                }
            }
        }
    }

    func testLLMMoEDecodeAndPrefillAndCPUFallback() throws {
        let llmCfg = try llmMoEConfig()
        let vlmCfg = try vlmMoEConfig()
        MLXRandom.seed(31)
        let llm = Gemma4TextModel(llmCfg)
        llm.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        quantize(model: llm, groupSize: 32, bits: 4)
        llm.train(false)
        eval(llm)

        let prefillTokens = MLXArray((0 ..< 19).map { Int32($0 % 32) }).reshaped(1, 19)
        let decodeToken = MLXArray([Int32(5)]).reshaped(1, 1)

        // GPU quantized prefill (direct expert reduction) + single-token decode (fused router top-k)
        let gpuCacheA = try llm.newCache(parameters: nil)
        let gpuCacheB = try llm.newCache(parameters: nil)
        let pA = llm(prefillTokens, cache: gpuCacheA)
        let dA = llm(decodeToken, cache: gpuCacheA)
        let pB = llm(prefillTokens, cache: gpuCacheB)
        let dB = llm(decodeToken, cache: gpuCacheB)
        assertExact(pA, pB)
        assertExact(dA, dB)

        // CPU device must keep supportsFusedRouterTopK / supportsDirectWeightedReduction false
        // and execute without dispatching Metal kernels.
        let vlmRouter = Gemma4TextRouter(config: vlmCfg)
        let vlmExperts = Gemma4TextExperts(config: vlmCfg)
        vlmRouter.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        vlmExperts.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        quantize(model: vlmRouter, groupSize: 32, bits: 4)
        quantize(model: vlmExperts, groupSize: 32, bits: 4)
        vlmRouter.train(false)
        vlmExperts.train(false)
        eval(vlmRouter, vlmExperts)

        try Stream.withNewDefaultStream(device: .cpu) {
            let xDecode = MLXRandom.normal([1, 1, 64]).asType(.bfloat16)
            let xPrefill = MLXRandom.normal([1, 19, 64]).asType(.bfloat16)
            let scores = MLXRandom.normal([1, 1, 128]).asType(.bfloat16)
            XCTAssertFalse(supportsFusedRouterTopK(scores, k: 8))

            let (dIdx, dW) = vlmRouter(xDecode)
            let dOut = vlmExperts(xDecode, topKIndices: dIdx, topKWeights: dW)
            let (pIdx, pW) = vlmRouter(xPrefill)
            XCTAssertFalse(
                vlmExperts.switchGLU.supportsDirectWeightedReduction(
                    xPrefill.reshaped(19, 64), pIdx.reshaped(19, 8),
                    weights: pW.reshaped(19, 8).asType(.bfloat16)))
            let pOut = vlmExperts(xPrefill, topKIndices: pIdx, topKWeights: pW)
            eval(dOut, pOut)
            XCTAssertEqual(dOut.shape, [1, 1, 64])
            XCTAssertEqual(pOut.shape, [1, 19, 64])

            let cpuCache = try llm.newCache(parameters: nil)
            let llmP = llm(prefillTokens, cache: cpuCache)
            let llmD = llm(decodeToken, cache: cpuCache)
            eval(llmP, llmD)
            XCTAssertEqual(llmP.shape, [1, 19, 32])
            XCTAssertEqual(llmD.shape, [1, 1, 32])
        }
    }
}
