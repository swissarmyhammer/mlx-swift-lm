// Copyright © 2026 Apple Inc.

import Foundation
import MLX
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

    /// The streams of each decode step after the golden prompt, and the caches after them.
    private static func decode(_ model: Qwen4ExpModel, compiled: Bool) throws -> (
        streams: [MLXArray], caches: [KVCache]
    ) {
        let cache = try model.newCache(parameters: nil)
        var streams = model.model.hyperStreams(
            try Qwen4ExpTinyFixture.golden("ids"), cache: cache)
        var outputs: [MLXArray] = []
        for _ in 0 ..< decodeSteps {
            let token = argMax(model.logits(ofStreams: streams)[0..., -1, 0...], axis: -1)
                .reshaped(1, 1)
            streams = model.model.hyperStreams(token, cache: cache, compiledDecode: compiled)
            eval(streams)
            outputs.append(streams)
        }
        return (outputs, cache)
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

        #expect(compiled.caches.map(\.offset) == general.caches.map(\.offset))
        for (layer, (got, expected)) in zip(compiled.caches, general.caches).enumerated() {
            try #require(got.state.count == expected.state.count, "layer \(layer)")
            for (gotState, expectedState) in zip(got.state, expected.state) {
                #expect(
                    qwen4ExpMaxDifference(gotState, expectedState.asType(.float32))
                        <= Self.tolerance, "layer \(layer)")
            }
        }
    }

    @Test("a prompt of several tokens takes the general path")
    func aPromptTakesTheGeneralPath() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let cache = try model.newCache(parameters: nil)

        eval(model.model.hyperStreams(try Qwen4ExpTinyFixture.golden("ids"), cache: cache))

        #expect(model.model.compiledDecodeSegmentCount == 0)
    }
}
