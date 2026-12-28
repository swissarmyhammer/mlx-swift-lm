// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Test
func testSpeculativeResidualDistributionIsNormalized() {
    let target = MLXArray([Float(log(0.2)), Float(log(0.8))])[.newAxis, 0...]
    let draft = MLXArray([Float(log(0.6)), Float(log(0.4))])[.newAxis, 0...]

    let residual = TokenDistribution(logProbabilities: target)
        .residual(subtracting: TokenDistribution(logProbabilities: draft))
    let probabilities = exp(residual.logProbabilities).asArray(Float.self)

    #expect(probabilities[0] == 0)
    #expect(abs(probabilities[1] - 1) < 1e-6)
    #expect(abs(probabilities.reduce(0, +) - 1) < 1e-6)
}

@Test
func testDistributionSamplersExposeNormalizedLogProbabilities() {
    let logits = MLXArray([Float(0), 1, 2, 3])[.newAxis, 0...]

    let categorical = CategoricalSampler(temperature: 0.7, seed: 1)
    let categoricalMass = exp(categorical.logProbabilities(logits: logits)).sum()
        .item(Float.self)
    #expect(abs(categoricalMass - 1) < 1e-5)

    let filtered = TopPSampler(temperature: 0.7, topK: 2, seed: 1)
    let filteredProbabilities = exp(filtered.logProbabilities(logits: logits))
        .asArray(Float.self)
    #expect(abs(filteredProbabilities.reduce(0, +) - 1) < 1e-5)
    #expect(filteredProbabilities.filter { $0 > 0 }.count == 2)
}

/// The selection over blocks picks the values a partition of the whole row picks, also with
/// ties, with a last block that is not full, and with its largest values in one block.
@Test(arguments: [4_096, 5_000, 20_001])
func testLargestValuesOfALongRowAreThoseOfAPartition(length: Int) {
    let count = 20
    let random = MLXRandom.normal([3, length], key: MLXRandom.key(3))
    let rows = concatenated([
        random, round(random * 4), MLXArray.arange(length, dtype: .float32)[.newAxis, 0...],
    ])

    let selected = takeAlong(rows, indicesOfLargest(count, in: rows), axis: -1)
    let expected = sorted(rows, axis: -1)[0..., (-count)...]

    #expect(sorted(selected, axis: -1).asArray(Float.self) == expected.asArray(Float.self))
    let positions = indicesOfLargest(count, in: rows).asType(.int32).asArray(Int32.self)
    #expect(Set(positions.suffix(count)).count == count)
}

/// A distribution that holds its candidates alone gives the lookups and the residual of the
/// distribution over the whole vocabulary.
@Test(arguments: [8, 0])
func testCandidateDistributionsEqualTheirVocabularyDistributions(topK: Int) {
    let logits = MLXRandom.normal([2, 3, 64], key: MLXRandom.key(5)) * 2
    let sampler = TopPSampler(temperature: 0.8, topP: 0.9, topK: topK, minP: 0.01, seed: 1)
    let p = sampler.distribution(of: logits[0])
    let q = sampler.distribution(of: logits[1])
    let wholeP = TokenDistribution(logProbabilities: p.logProbabilities)
    let wholeQ = TokenDistribution(logProbabilities: q.logProbabilities)
    let everyToken = broadcast(MLXArray.arange(64)[.newAxis, 0...], to: [3, 64])

    #expect(
        p.logProbabilities(of: everyToken).asArray(Float.self)
            == p.logProbabilities.asArray(Float.self))
    let residual = exp(p.residual(subtracting: q).logProbabilities)
    let wholeResidual = exp(wholeP.residual(subtracting: wholeQ).logProbabilities)
    #expect(allClose(residual, wholeResidual, atol: 1e-6).item(Bool.self))
    #expect(allClose(residual.sum(axis: -1), MLXArray(Float(1))).item(Bool.self))
}

/// Top-p alone leaves every token a candidate, and the residual of a round then looks up as many
/// tokens as the vocabulary holds. Compared pair by pair, the vocabulary of a real model would
/// need a buffer of 163 GB.
@Test
func testRejectionSamplingWithTopPAloneTakesTheVocabularyOfARealModel() throws {
    let drafts = 4
    let vocabulary = 202_048
    let logits = MLXRandom.normal([2, drafts + 1, vocabulary], key: MLXRandom.key(7)) * 4
    let sampler = TopPSampler(temperature: 0.7, topP: 0.95, seed: 1)

    let round = try MLXFailureScope.run {
        let draft = sampler.distribution(of: logits[1, ..<drafts])
        return BatchedMTPVerification.rejectionSampled(
            target: sampler.distribution(of: logits[0]), draft: draft, draftTokens: draft.draw(),
            randomState: MLXRandom.RandomState(seed: 3))
    }

    #expect(round.tokens.count == round.accepted + 1)
    #expect(round.tokens.allSatisfy { (0 ..< vocabulary).contains($0) })
}
