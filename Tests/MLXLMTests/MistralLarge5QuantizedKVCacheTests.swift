// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `kvBits` on a `mistral_large5` model: the plan turns the K/V cache and the indexer key cache
/// of each attention block into `QuantizedKVCache`s, and the attention and the indexer read them
/// through the quantized paths.
@Suite("mistral_large5 quantized KV cache", .serialized, .ownRandomState)
struct MistralLarge5QuantizedKVCacheTests {
    /// The KV bits of the profile that stopped the process.
    static let kvBits = 8

    /// The group size of the cache, the smallest MLX takes. The real checkpoint (head dims 256
    /// and 128) takes the default 64.
    static let kvGroupSize = 32

    /// The tiny model with an indexer head dim of 32, so that a group of 32 quantizes the
    /// indexer key cache too.
    static let json = MistralLarge5TinyFixture.json
        .replacingOccurrences(of: "\"index_head_dim\": 16", with: "\"index_head_dim\": 32")
        .replacingOccurrences(of: "\"head_dim\": 16,", with: "\"head_dim\": 32,")

    static func model(
        precision: MistralLarge5TinyFixture.Precision = .float32
    ) throws -> MistralLarge5Model {
        try MistralLarge5TinyFixture.model(json: json, precision: precision)
    }

    /// The largest logit gap of an 8-bit cache from the float cache on the tiny model.
    static let quantizedTolerance: Float = 0.05

    /// The prompt of each test: two tokens keep the attention dense (no more keys than the
    /// indexer top-k of 4).
    static let prompt: [Int32] = [1, 7]

    /// The parameters of a generation with an 8-bit cache: with them, the model makes the
    /// `KVCacheSimple`s that the plan converts.
    static var quantizedParameters: GenerateParameters {
        GenerateParameters(kvBits: kvBits, kvGroupSize: kvGroupSize, quantizedKVStart: 0)
    }

    /// Quantizes `cache` the way generation does after the prompt.
    static func quantize(_ cache: inout [KVCache]) {
        maybeQuantizeKVCache(
            cache: &cache, kvBits: kvBits, kvGroupSize: kvGroupSize, quantizedKVStart: 0)
    }

    static func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    @Test("kvBits quantizes the K/V cache and the indexer key cache of each attention block")
    func planQuantizesBothAttentionCaches() throws {
        let model = try Self.model()
        var cache = try model.newCache(parameters: Self.quantizedParameters)
        eval(model(MLXArray(Self.prompt)[.newAxis], cache: cache))

        Self.quantize(&cache)

        let list = try #require(cache[2] as? CacheList)
        #expect(list[0] is QuantizedKVCacheProtocol)
        #expect(list[1] is QuantizedKVCacheProtocol)
        #expect(cache[0] is MambaCache && cache[1] is MambaCache && cache[3] is MambaCache)
    }

    @Test(
        "Dense, sparse, chunked and one-token steps over an 8-bit cache track the float cache",
        arguments: MistralLarge5TinyFixture.Precision.allCases)
    func quantizedCacheTracksTheFloatCache(
        precision: MistralLarge5TinyFixture.Precision
    ) throws {
        let model = try Self.model(precision: precision)
        let floatCache = try model.newCache(parameters: nil)
        var quantizedCache = try model.newCache(parameters: Self.quantizedParameters)
        let promptTokens = MLXArray(Self.prompt)[.newAxis]
        eval(model(promptTokens, cache: floatCache), model(promptTokens, cache: quantizedCache))
        Self.quantize(&quantizedCache)

        // One token on the dense path (3 keys), a chunk of three that crosses the top-k of 4
        // onto the sparse path, then one token at a time on the sparse path.
        let steps: [[Int32]] = [[3], [9, 2, 11], [5], [13], [4], [8]]
        for (index, step) in steps.enumerated() {
            let tokens = MLXArray(step)[.newAxis]
            let expected = model(tokens, cache: floatCache)
            let got = model(tokens, cache: quantizedCache)
            #expect(got.shape == expected.shape, "step \(index)")
            #expect(
                Self.maxDifference(got, expected)
                    < precision.tolerance(Self.quantizedTolerance, for: expected),
                "step \(index)")
        }
        #expect(quantizedCache.map(\.offset) == floatCache.map(\.offset))
    }

    @Test(
        "A verify over an 8-bit cache rewound by each count of rejected drafts holds the kept tokens",
        arguments: MistralLarge5TinyFixture.Precision.allCases)
    func rewoundVerifyOverAQuantizedCache(
        precision: MistralLarge5TinyFixture.Precision
    ) throws {
        let model = try Self.model(precision: precision)
        let prompt: [Int32] = [1, 7, 3, 9, 2, 11]
        let verify: [Int32] = [4, 8, 6, 10]

        func verifiedCache(_ tokens: ArraySlice<Int32>) throws -> [KVCache] {
            var cache = try model.newCache(parameters: Self.quantizedParameters)
            eval(model(MLXArray(prompt)[.newAxis], cache: cache))
            Self.quantize(&cache)
            var state = LMOutput.State()
            state[mtpEmitFlagKey] = true
            state[mtpVerifyKeepsSnapshotsKey] = true
            let output = model(
                LMInput.Text(tokens: MLXArray(Array(tokens))[.newAxis]), cache: cache,
                state: state)
            eval(output.logits)
            return cache
        }

        for rollback in 1 ..< verify.count {
            let rewound = try verifiedCache(verify[...])
            #expect(rewindSpeculativePromptCache(rewound, numTokens: rollback) == rollback)
            let kept = try verifiedCache(verify.dropLast(rollback))
            #expect(rewound.map(\.offset) == kept.map(\.offset), "rollback \(rollback)")
            let next = MLXArray([Int32(12)])[.newAxis]
            let expected = model(next, cache: kept)
            #expect(
                Self.maxDifference(model(next, cache: rewound), expected)
                    < precision.tolerance(1e-4, for: expected), "rollback \(rollback)")
        }
    }

    @Test("MTP generation with kvBits 8 runs the drafter and the verify over a quantized cache")
    func mtpGenerationWithKVBits() throws {
        let target = try Self.model()
        let drafter = MistralLarge5MTPDraftModel(
            try MistralLarge5TinyFixture.configuration(json: Self.json))
        drafter.train(false)
        OwnRandomState.seed(11)
        drafter.update(
            parameters: ModuleParameters.unflattened(
                drafter.parameters().flattened().map { ($0.0, MLXRandom.normal($0.1.shape) * 0.1) }
            ))
        eval(drafter)
        let maxTokens = 12
        let parameters = GenerateParameters(
            maxTokens: maxTokens, kvBits: Self.kvBits, kvGroupSize: Self.kvGroupSize,
            quantizedKVStart: 0, temperature: 0)
        let input = LMInput(tokens: MLXArray([Int32(1), 7, 3, 9, 2, 11]))

        var iterator = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: drafter, parameters: parameters,
            blockSize: 3)
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }

        #expect(tokens.count == maxTokens)
        #expect(iterator.proposedCount > 0)
    }
}
