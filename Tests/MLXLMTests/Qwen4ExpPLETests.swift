// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The n-gram hash parameters of the real Qwen3.8-Flash-Next text config.
private let realNGramConfiguration = Qwen4ExpNGramConfiguration(
    vocabularySize: 248_320, eosTokenId: 248_044, ngramSize: 3, headsPerNgram: 8,
    embeddingDimensions: 2560, vocabularySizeBase: 20_000_000, seed: 1234)

/// The n-gram hash parameters of the tiny config that `Qwen4ExpGoldens` was made with.
let tinyNGramConfiguration = Qwen4ExpNGramConfiguration(
    vocabularySize: 50, eosTokenId: 7, ngramSize: 3, headsPerNgram: 2,
    embeddingDimensions: 8, vocabularySizeBase: 11, seed: 1234)

/// The PLE index of the tiny goldens: index 1 exercises the per-layer seed and the table offset.
let tinyPLELayerIndex = 1

/// The tolerance of a float32 comparison with the reference.
private let float32Tolerance: Float = 1e-5

/// The hash constants and rows of the `qwen4_exp` n-gram embedding equal the mlx-lm reference
/// exactly.
@Suite struct Qwen4ExpNGramHashTests {
    private let realLayer0 = Qwen4ExpNGramHasher(
        configuration: realNGramConfiguration, pleLayerIndex: 0)
    private let realLayer1 = Qwen4ExpNGramHasher(
        configuration: realNGramConfiguration, pleLayerIndex: 1)
    private let tiny = Qwen4ExpNGramHasher(
        configuration: tinyNGramConfiguration, pleLayerIndex: tinyPLELayerIndex)

    @Test func realMultipliersEqualTheReference() {
        #expect(realLayer0.multipliers == Qwen4ExpGoldens.realMultipliers.values)
    }

    @Test func realMultipliersOfLayerOneEqualTheReference() {
        #expect(realLayer1.multipliers == Qwen4ExpGoldens.realMultipliersLayer1.values)
    }

    @Test func realVocabularySizesEqualTheReference() {
        #expect(realLayer0.headVocabularySizes == Qwen4ExpGoldens.realVocabSizes.ints)
    }

    @Test func realVocabularySizesOfLayerOneEqualTheReference() {
        #expect(realLayer1.headVocabularySizes == Qwen4ExpGoldens.realVocabSizesLayer1.ints)
    }

    @Test func realOffsetsEqualTheReference() {
        #expect(realLayer0.headOffsets == Qwen4ExpGoldens.realOffsets.ints)
    }

    @Test func realRowsEqualTheReference() {
        let ids = Qwen4ExpGoldens.realIds.int32Array
        let rows = realLayer0.rows(history: realLayer0.history(ids: ids, context: nil))
        #expect(rows.asArray(Int64.self) == Qwen4ExpGoldens.realRows.values)
    }

    /// Ids past the vocabulary make the int64 products wrap and the XOR negative; the rows
    /// then follow the mx `%`, which keeps the sign of the divisor.
    @Test func wrappedRowsEqualTheReference() {
        let ids = Qwen4ExpGoldens.overflowIds.int32Array
        let rows = realLayer0.rows(history: realLayer0.history(ids: ids, context: nil))
        #expect(rows.asArray(Int64.self) == Qwen4ExpGoldens.overflowRows.values)
    }

    @Test func tinyMultipliersEqualTheReference() {
        #expect(tiny.multipliers == Qwen4ExpGoldens.tinyMultipliers.values)
    }

    @Test func tinyVocabularySizesEqualTheReference() {
        #expect(tiny.headVocabularySizes == Qwen4ExpGoldens.tinyVocabSizes.ints)
    }

    @Test func tinyOffsetsEqualTheReference() {
        #expect(tiny.headOffsets == Qwen4ExpGoldens.tinyOffsets.ints)
    }
}

/// The tiny `qwen4_exp` n-gram embedding equals the mlx-lm reference, with and without a cache.
@Suite struct Qwen4ExpNGramEmbeddingTests {
    private func makeEmbedding() throws -> Qwen4ExpNGramEmbedding {
        let embedding = Qwen4ExpNGramEmbedding(
            tinyNGramConfiguration, pleLayerIndex: tinyPLELayerIndex)
        try embedding.loadGolden(Qwen4ExpGoldens.embeddingParameters)
        return embedding
    }

    @Test func oneShotOutputEqualsTheReference() throws {
        let output = try makeEmbedding()(Qwen4ExpGoldens.embeddingIds.int32Array, cache: nil)
        #expect(
            qwen4ExpMaxDifference(output, Qwen4ExpGoldens.embeddingOutput.array) == 0)
    }

    @Test func cachedStepsEqualTheOneShotOutput() throws {
        let embedding = try makeEmbedding()
        let ids = Qwen4ExpGoldens.embeddingIds.int32Array
        let cache = ArraysCache(size: Qwen4ExpPLECacheSlot.count)
        let steps = [0 ..< 2, 2 ..< 3, 3 ..< 6].map { range in
            embedding(ids[0..., range], cache: cache)
        }
        #expect(
            qwen4ExpMaxDifference(
                concatenated(steps, axis: 1), embedding(ids, cache: nil)) == 0)
    }

    @Test func cacheHoldsTheLastTokensXorEOS() throws {
        let ids = Qwen4ExpGoldens.embeddingIds.int32Array
        let cache = ArraysCache(size: Qwen4ExpPLECacheSlot.count)
        _ = try makeEmbedding()(ids, cache: cache)
        let eos = MLXArray(Int32(tinyNGramConfiguration.eosTokenId))
        let expected = ids[0..., (-(tinyNGramConfiguration.ngramSize - 1))...] ^ eos
        let context = try #require(cache[Qwen4ExpPLECacheSlot.ngramContext])
        #expect(context.asArray(Int32.self) == expected.asArray(Int32.self))
    }
}

/// The tiny `qwen4_exp` PLE layer equals the mlx-lm reference, with and without a cache, and
/// with right padding.
@Suite struct Qwen4ExpPLELayerTests {
    private static let configuration = Qwen4ExpPLEConfiguration(
        ngram: tinyNGramConfiguration, hiddenSize: 4, streamCount: 2, convKernelSize: 4,
        rmsNormEps: 1e-6)

    private func makeLayer() throws -> Qwen4ExpPLELayer {
        let layer = Qwen4ExpPLELayer(Self.configuration, pleLayerIndex: tinyPLELayerIndex)
        try layer.loadGolden(Qwen4ExpGoldens.pleParameters)
        return layer
    }

    @Test func outputWithoutACacheMatchesTheReference() throws {
        let output = try makeLayer()(
            Qwen4ExpGoldens.pleHidden.array, ids: Qwen4ExpGoldens.pleIds.int32Array,
            cache: nil, mask: nil)
        #expect(
            qwen4ExpMaxDifference(output, Qwen4ExpGoldens.pleOutput.array) < float32Tolerance)
    }

    @Test func outputThroughACacheMatchesTheReference() throws {
        let layer = try makeLayer()
        let hidden = Qwen4ExpGoldens.pleHidden.array
        let ids = Qwen4ExpGoldens.pleIds.int32Array
        let cache = ArraysCache(size: Qwen4ExpPLECacheSlot.count)
        let steps = [0 ..< 3, 3 ..< 4, 4 ..< 6].map { range in
            layer(hidden[0..., range], ids: ids[0..., range], cache: cache, mask: nil)
        }
        #expect(
            qwen4ExpMaxDifference(
                concatenated(steps, axis: 1), Qwen4ExpGoldens.pleCachedOutput.array)
                < float32Tolerance)
    }

    /// Runs the right-padded prefill of the goldens, and returns its output and its cache.
    private func paddedPrefill(_ layer: Qwen4ExpPLELayer) -> (MLXArray, ArraysCache) {
        let lengths = Qwen4ExpGoldens.pleLengths.int32Array
        let ids = Qwen4ExpGoldens.pleIds.int32Array
        let mask = MLXArray(0 ..< ids.dim(1))[.newAxis] .< lengths[0..., .newAxis]
        let cache = ArraysCache(size: Qwen4ExpPLECacheSlot.count)
        cache.prepare(lengths: lengths)
        let output = layer(Qwen4ExpGoldens.pleHidden.array, ids: ids, cache: cache, mask: mask)
        cache.finalize()
        return (output, cache)
    }

    @Test func rightPaddedPrefillMatchesTheReference() throws {
        let (output, _) = paddedPrefill(try makeLayer())
        #expect(
            qwen4ExpMaxDifference(output, Qwen4ExpGoldens.plePaddedOutput.array)
                < float32Tolerance)
    }

    @Test func decodeAfterARightPaddedPrefillMatchesTheReference() throws {
        let layer = try makeLayer()
        let (_, cache) = paddedPrefill(layer)
        let output = layer(
            Qwen4ExpGoldens.pleNextHidden.array, ids: Qwen4ExpGoldens.pleNextIds.int32Array,
            cache: cache, mask: nil)
        #expect(
            qwen4ExpMaxDifference(output, Qwen4ExpGoldens.pleNextOutput.array)
                < float32Tolerance)
    }
}

/// The grouped RMSNorm normalizes each group on its own, then scales by the folded weight.
@Suite struct Qwen4ExpGroupedRMSNormTests {
    @Test func eachGroupIsNormalizedOnItsOwn() throws {
        let groupSize = 4
        let eps: Float = 1e-6
        let norm = Qwen4ExpGroupedRMSNorm(dimensions: 2 * groupSize, groupSize: groupSize, eps: eps)
        let weight = MLXArray(stride(from: Float(0.5), to: 4.5, by: 0.5))
        try norm.update(
            parameters: ModuleParameters.unflattened(["weight": weight]), verify: [.all])
        let x = MLXArray((0 ..< 16).map { Float($0) - 5 }, [2, 8])
        let groups = x.reshaped(2, 2, groupSize)
        let expected =
            (groups * rsqrt((groups * groups).mean(axis: -1, keepDims: true) + eps))
            .reshaped(2, 8) * weight
        #expect(qwen4ExpMaxDifference(norm(x), expected) < float32Tolerance)
    }
}
