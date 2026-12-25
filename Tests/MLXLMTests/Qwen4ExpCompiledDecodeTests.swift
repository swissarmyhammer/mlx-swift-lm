// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The compiled decode schedule of the tiny `qwen4_exp` model: each decode step runs its
/// linear layers (with their PLE) and the heads and tails of its attention layers in compiled
/// segments, with the attention over each cache between them, and gives what the general path
/// gives, for the streams and for every cache.
@Suite(.serialized)
struct Qwen4ExpCompiledDecodeTests {
    /// The largest difference of a stream or a cache state of the two paths: both compute in
    /// float32 from the same weights; a compiled trace may fuse the elementwise chains.
    private static let tolerance: Float = 1e-5

    /// The decode steps after the prompt.
    private static let decodeSteps = 6

    /// The decode steps of the long comparison: enough for the RoPE offset of every
    /// full-attention layer to move well past the offset of the first trace.
    private static let longDecodeSteps = 32

    /// The streams of each of `steps` decode steps after the golden prompt, and the caches after
    /// them.
    private static func decode(
        _ model: Qwen4ExpModel, compiled: Bool, steps: Int = decodeSteps
    ) throws -> (streams: [MLXArray], caches: [KVCache]) {
        let cache = try model.newCache(parameters: nil)
        var streams = model.model.hyperStreams(
            try Qwen4ExpTinyFixture.golden("ids"), cache: cache)
        var outputs: [MLXArray] = []
        for _ in 0 ..< steps {
            let token = argMax(model.logits(ofStreams: streams)[0..., -1, 0...], axis: -1)
                .reshaped(1, 1)
            streams = model.model.hyperStreams(token, cache: cache, compiledDecode: compiled)
            eval(streams)
            outputs.append(streams)
        }
        return (outputs, cache)
    }

    /// Expects the caches of a compiled decode to have the offsets of the caches of the general
    /// path, and each of their states to be `same` as the general path's.
    ///
    /// - Parameters:
    ///   - compiled: the caches after the compiled decode.
    ///   - general: the caches after the general path.
    ///   - same: whether a state of the compiled decode matches the state of the general path.
    private static func expectCachesMatch(
        _ compiled: [KVCache], _ general: [KVCache], same: (MLXArray, MLXArray) -> Bool
    ) throws {
        #expect(compiled.map(\.offset) == general.map(\.offset))
        for (layer, (got, expected)) in zip(compiled, general).enumerated() {
            try #require(got.state.count == expected.state.count, "layer \(layer)")
            for (gotState, expectedState) in zip(got.state, expected.state) {
                #expect(same(gotState, expectedState), "layer \(layer)")
            }
        }
    }

    @Test("decode steps through the compiled schedule give the streams of the general path")
    func compiledStepsMatchTheGeneralPath() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()

        let general = try Self.decode(model, compiled: false)
        let compiled = try Self.decode(model, compiled: true)

        #expect(model.model.compiledDecodeSegmentCount > 0)
        for (step, (got, expected)) in zip(compiled.streams, general.streams).enumerated() {
            #expect(qwen4ExpMaxDifference(got, expected) <= Self.tolerance, "step \(step)")
        }
    }

    @Test("decode steps through the compiled schedule leave the caches of the general path")
    func compiledStepsLeaveTheCachesOfTheGeneralPath() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()

        let general = try Self.decode(model, compiled: false)
        let compiled = try Self.decode(model, compiled: true)

        try Self.expectCachesMatch(compiled.caches, general.caches) {
            qwen4ExpMaxDifference($0, $1.asType(.float32)) <= Self.tolerance
        }
    }

    @Test("a prompt of several tokens takes the general path")
    func aPromptTakesTheGeneralPath() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let cache = try model.newCache(parameters: nil)

        eval(model.model.hyperStreams(try Qwen4ExpTinyFixture.golden("ids"), cache: cache))

        #expect(model.model.compiledDecodeSegmentCount == 0)
    }

    // MARK: - RoPE inside the head trace

    /// The query heads of a real `qwen4_exp` attention layer.
    private static let realQueryHeads = 24

    /// The head width of a real `qwen4_exp` attention layer.
    private static let realHeadDim = 256

    /// The rotated part of each real head: a partial rotary factor of 0.25.
    private static let realRotaryDimensions = 64

    /// The RoPE base of a real `qwen4_exp` checkpoint.
    private static let realRopeTheta: Float = 10_000_000

    /// The offsets of the RoPE check: the first token, the second, the last token inside the
    /// indexer budget and a long context.
    private static let ropeOffsets = [0, 1, 2047, 70_000]

    /// The dtypes of the RoPE check: those of a checkpoint and of the random-weight tests.
    private static let ropeDTypes: [DType] = [.bfloat16, .float32]

    /// The token of the attention check, fed after the golden prompt.
    private static let nextToken: Int32 = 5

    /// The seed of the random heads of the RoPE check.
    private static let ropeSeed: UInt64 = 2026_12_01

    /// One shape of the RoPE check.
    struct RoPECase: CustomTestStringConvertible, Sendable {
        let offset: Int
        let dtype: DType
        let tokens: Int
        var testDescription: String { "offset \(offset), \(dtype), \(tokens) tokens" }
    }

    /// Every offset and dtype of the check, for a decode step and for the longest compiled
    /// verify.
    static let ropeCases = ropeOffsets.flatMap { offset in
        ropeDTypes.flatMap { dtype in
            [GatedDeltaDecodeKernel.decodeTokens, GatedDeltaDecodeKernel.mostTokens].map {
                RoPECase(offset: offset, dtype: dtype, tokens: $0)
            }
        }
    }

    @Test(
        "RoPE at an array offset [o] is bit-identical to RoPE at the scalar offset o",
        arguments: ropeCases)
    func ropeAtAnArrayOffsetMatchesTheScalarOffset(_ ropeCase: RoPECase) {
        let rope = RoPE(
            dimensions: Self.realRotaryDimensions, traditional: false, base: Self.realRopeTheta)
        let heads = MLXRandom.normal(
            [1, Self.realQueryHeads, ropeCase.tokens, Self.realHeadDim],
            key: MLXRandom.key(Self.ropeSeed)
        ).asType(ropeCase.dtype)

        let scalar = rope(heads, offset: ropeCase.offset)
        let array = rope(heads, offset: MLXArray([Int32(ropeCase.offset)]))

        #expect(arrayEqual(array, scalar).item(Bool.self))
    }

    @Test("attention over projections rotated at an array offset gives the general path's output")
    func attentionOverRotatedProjectionsMatchesTheGeneralPath() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let layer = try #require(model.model.firstAttentionLayer)
        let attention = try #require(model.model.layers[layer].selfAttn)
        let cache = try model.newCache(parameters: nil)
        eval(model.model.hyperStreams(try Qwen4ExpTinyFixture.golden("ids"), cache: cache))
        let general = try #require(cache[layer] as? CacheList)
        let compiled = try #require(general.copy() as? CacheList)
        let projections = attention.project(
            model.model.embedTokens(MLXArray([Self.nextToken]).reshaped(1, 1)))
        let offset = Int32(compiled[Qwen4ExpAttentionCacheChild.attention].offset)

        let expected = attention.attend(projections, mask: .none, cache: general)
        let got = attention.attend(
            rotated: attention.rotated(projections, offset: .batch(MLXArray([offset]))),
            mask: .none, cache: compiled)

        #expect(arrayEqual(got, expected).item(Bool.self))
    }

    @Test(
        "32 compiled decode steps give the streams of the general path bit for bit",
        arguments: Qwen4ExpTinyFixture.Build.allCases)
    func longCompiledDecodeGivesTheStreamsBitForBit(build: Qwen4ExpTinyFixture.Build) async throws {
        let model = try await Qwen4ExpTinyFixture.model(build)

        let general = try Self.decode(model, compiled: false, steps: Self.longDecodeSteps)
        let compiled = try Self.decode(model, compiled: true, steps: Self.longDecodeSteps)

        for (step, (got, expected)) in zip(compiled.streams, general.streams).enumerated() {
            #expect(arrayEqual(got, expected).item(Bool.self), "step \(step)")
        }
    }

    @Test(
        "32 compiled decode steps leave the caches of the general path bit for bit",
        arguments: Qwen4ExpTinyFixture.Build.allCases)
    func longCompiledDecodeLeavesTheCachesBitForBit(build: Qwen4ExpTinyFixture.Build) async throws {
        let model = try await Qwen4ExpTinyFixture.model(build)

        let general = try Self.decode(model, compiled: false, steps: Self.longDecodeSteps)
        let compiled = try Self.decode(model, compiled: true, steps: Self.longDecodeSteps)

        try Self.expectCachesMatch(compiled.caches, general.caches) {
            arrayEqual($0, $1).item(Bool.self)
        }
    }

    /// The RoPE offset is an argument of the head trace, not a constant of it: a trace that
    /// baked in the offset of its first step would rotate every later step at that offset,
    /// which the bit-for-bit comparisons above catch, and a trace keyed on it would add traces
    /// as the offset moves, which this test catches.
    @Test("the compiled head traces do not grow in number as the RoPE offset moves")
    func compiledTracesDoNotGrowAsTheOffsetMoves() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        _ = try Self.decode(model, compiled: true, steps: 1)
        let traced = model.model.compiledDecodeSegmentCount

        _ = try Self.decode(model, compiled: true, steps: Self.longDecodeSteps)

        #expect(model.model.compiledDecodeSegmentCount == traced)
    }
}
