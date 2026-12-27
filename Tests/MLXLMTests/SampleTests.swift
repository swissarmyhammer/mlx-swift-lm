// Copyright © 2025 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXLMTestSupport
import XCTest
import os

public class SampleTests: XCTestCase {

    private func sampleCounts(sampler: TopPSampler, logits: MLXArray, draws: Int) -> [Int: Int] {
        Dictionary(grouping: sampledTokens(sampler, logits: logits, count: draws), by: { $0 })
            .mapValues(\.count)
    }

    private func frequency(_ counts: [Int: Int], token: Int, draws: Int) -> Float {
        Float(counts[token, default: 0]) / Float(draws)
    }

    private func assertOnlySampled(
        _ counts: [Int: Int], allowedTokens: Set<Int>, file: StaticString = #filePath,
        line: UInt = #line
    ) {
        for token in counts.keys {
            XCTAssertTrue(
                allowedTokens.contains(token), "Unexpected sampled token: \(token)", file: file,
                line: line)
        }
    }

    func testTopKSamplerKeepsOnlyTopToken() {
        let sampler = TopPSampler(temperature: 1.0, topK: 1)
        let logits = MLXArray([0.1 as Float, 2.0 as Float, 1.0 as Float])[.newAxis, .ellipsis]

        for _ in 0 ..< 10 {
            let token = sampler.sample(logits: logits).item(Int.self)
            XCTAssertEqual(token, 1)
        }
    }

    func testTopPSamplerLowThresholdKeepsMaxToken() {
        let probs = MLXArray([0.9 as Float, 0.0 as Float, 0.0 as Float, 0.1 as Float])[
            .newAxis, .ellipsis]
        let sampler = TopPSampler(temperature: 1.0, topP: 0.3)
        let counts = sampleCounts(sampler: sampler, logits: log(probs), draws: 200)

        XCTAssertEqual(counts[0], 200)
        assertOnlySampled(counts, allowedTokens: [0])
    }

    func testTopPSamplerPartialMassKeepsExpectedDistribution() {
        let probs = MLXArray([0.0 as Float, 0.5 as Float, 0.4 as Float, 0.1 as Float])[
            .newAxis, .ellipsis]
        let draws = 4000
        let sampler = TopPSampler(temperature: 1.0, topP: 0.6)
        let counts = sampleCounts(sampler: sampler, logits: log(probs), draws: draws)

        assertOnlySampled(counts, allowedTokens: [1, 2])
        XCTAssertEqual(frequency(counts, token: 1, draws: draws), 0.5556, accuracy: 0.06)
        XCTAssertEqual(frequency(counts, token: 2, draws: draws), 0.4444, accuracy: 0.06)
    }

    func testTopPSamplerHighThresholdKeepsExpectedDistribution() {
        let probs = MLXArray([0.0 as Float, 0.5 as Float, 0.4 as Float, 0.1 as Float])[
            .newAxis, .ellipsis]
        let draws = 4000
        let sampler = TopPSampler(temperature: 1.0, topP: 0.95)
        let counts = sampleCounts(sampler: sampler, logits: log(probs), draws: draws)

        assertOnlySampled(counts, allowedTokens: [1, 2, 3])
        XCTAssertEqual(frequency(counts, token: 1, draws: draws), 0.5, accuracy: 0.06)
        XCTAssertEqual(frequency(counts, token: 2, draws: draws), 0.4, accuracy: 0.06)
        XCTAssertEqual(frequency(counts, token: 3, draws: draws), 0.1, accuracy: 0.04)
    }

    func testTopKSamplerTopTwoKeepsExpectedDistribution() {
        let probs = MLXArray([0.6 as Float, 0.0 as Float, 0.1 as Float, 0.3 as Float])[
            .newAxis, .ellipsis]
        let draws = 4000
        let sampler = TopPSampler(temperature: 1.0, topK: 2)
        let counts = sampleCounts(sampler: sampler, logits: log(probs), draws: draws)

        assertOnlySampled(counts, allowedTokens: [0, 3])
        XCTAssertEqual(frequency(counts, token: 0, draws: draws), 0.6667, accuracy: 0.06)
        XCTAssertEqual(frequency(counts, token: 3, draws: draws), 0.3333, accuracy: 0.06)
    }

    func testMinPSamplerKeepsOnlyHighProbabilityToken() {
        let sampler = TopPSampler(temperature: 1.0, minP: 0.95)
        let logits = MLXArray([0.0 as Float, 0.0 as Float, 4.0 as Float])[.newAxis, .ellipsis]

        for _ in 0 ..< 10 {
            let token = sampler.sample(logits: logits).item(Int.self)
            XCTAssertEqual(token, 2)
        }
    }

    func testMinPSamplerLowThresholdKeepsExpectedDistribution() {
        let probs = MLXArray([0.9 as Float, 0.0 as Float, 0.0 as Float, 0.1 as Float])[
            .newAxis, .ellipsis]
        let draws = 4000
        let sampler = TopPSampler(temperature: 1.0, minP: 0.05)
        let counts = sampleCounts(sampler: sampler, logits: log(probs), draws: draws)

        assertOnlySampled(counts, allowedTokens: [0, 3])
        XCTAssertEqual(frequency(counts, token: 0, draws: draws), 0.9, accuracy: 0.05)
        XCTAssertEqual(frequency(counts, token: 3, draws: draws), 0.1, accuracy: 0.05)
    }

    /// The log-probabilities Python mlx-lm draws from: top-p, then min-p, then top-k, each over
    /// the whole vocabulary, and the temperature after them.
    private func filteredAsMLXLM(
        _ logits: [Float], temperature: Float, topP: Float, topK: Int, minP: Float
    ) -> [Float] {
        func logSoftmax(_ values: [Float]) -> [Float] {
            let total = log(values.map { exp($0) }.reduce(0, +))
            return values.map { $0 - total }
        }
        let likeliest = logits.indices.sorted { logits[$0] > logits[$1] }
        var kept = logSoftmax(logits)
        if topP < 1 {
            var moreLikely: Float = 0
            for token in likeliest {
                let probability = exp(kept[token])
                if moreLikely >= topP { kept[token] = -.infinity }
                moreLikely += probability
            }
        }
        if minP > 0 {
            let threshold = kept[likeliest[0]] + log(minP)
            kept = kept.map { $0 < threshold ? -.infinity : $0 }
        }
        if topK > 0 {
            for token in likeliest.dropFirst(topK) { kept[token] = -.infinity }
        }
        return logSoftmax(kept.map { $0 / temperature })
    }

    func testFiltersKeepTheDistributionOfMLXLM() {
        let temperature: Float = 0.7
        let rows = 3
        let vocabularySize = 64
        let logits = MLXRandom.normal([rows, vocabularySize], key: MLXRandom.key(11)) * 2
        for topP: Float in [1, 0.95, 0.5] {
            for topK in [0, 1, 20, vocabularySize] {
                for minP: Float in [0, 0.1] {
                    let sampler = TopPSampler(
                        temperature: temperature, topP: topP, topK: topK, minP: minP, seed: 1)
                    let actual = sampler.logProbabilities(logits: logits)
                    XCTAssertEqual(actual.shape, logits.shape)
                    let drawn = (0 ..< 50).map { _ in
                        sampler.sample(logits: logits).asArray(Int.self)
                    }
                    for row in 0 ..< rows {
                        let expected = filteredAsMLXLM(
                            logits[row].asArray(Float.self), temperature: temperature, topP: topP,
                            topK: topK, minP: minP)
                        let filters = "top-p \(topP) top-k \(topK) min-p \(minP) row \(row)"
                        for (value, wanted) in zip(actual[row].asArray(Float.self), expected) {
                            XCTAssertEqual(exp(value), exp(wanted), accuracy: 1e-4, filters)
                        }
                        XCTAssertTrue(drawn.allSatisfy { expected[$0[row]] > -.infinity }, filters)
                    }
                }
            }
        }
    }

    func testGenerateParametersCreatesExpectedSampler() {
        XCTAssertTrue(GenerateParameters(temperature: 0.7, topK: 40).makeSampler() is TopPSampler)
        XCTAssertTrue(GenerateParameters(temperature: 0.7, minP: 0.1).makeSampler() is TopPSampler)
        XCTAssertTrue(GenerateParameters(temperature: 0).makeSampler() is ArgMaxSampler)
    }

    /// Prompts a presence-penalty context with the tokens `[1, 1, 3]` in the shape `prompt`
    /// gives them, and checks that the seen tokens 1 and 3 lose the penalty once each.
    ///
    /// - Parameter prompt: shapes the prompt tokens, for example to a `[1, 3]` batch.
    /// - Returns: the context after the prompt, and the logits it penalized.
    private func assertPresencePenaltyPenalizesSeenTokens(
        prompt: (MLXArray) -> MLXArray = { $0 },
        file: StaticString = #filePath, line: UInt = #line
    ) -> (processor: PresencePenaltyContext, logits: MLXArray) {
        var processor = PresencePenaltyContext(presencePenalty: 0.5, presenceContextSize: 20)
        processor.prompt(prompt(MLXArray([1, 1, 3])))

        let logits =
            MLXArray([1.0 as Float, 2.0 as Float, 3.0 as Float, 4.0 as Float])[.newAxis, .ellipsis]
        let processed = processor.process(logits: logits)
        let values = processed[0].asArray(Float.self)
        XCTAssertEqual(values[0], 1.0, accuracy: 1e-6, file: file, line: line)
        XCTAssertEqual(values[1], 1.5, accuracy: 1e-6, file: file, line: line)
        XCTAssertEqual(values[2], 3.0, accuracy: 1e-6, file: file, line: line)
        XCTAssertEqual(values[3], 3.5, accuracy: 1e-6, file: file, line: line)
        return (processor, logits)
    }

    func testPresencePenaltyContextPenalizesSeenTokens() {
        _ = assertPresencePenaltyPenalizesSeenTokens()
    }

    func testFrequencyPenaltyContextPenalizesByCount() {
        var processor = FrequencyPenaltyContext(frequencyPenalty: 0.5, frequencyContextSize: 20)
        processor.prompt(MLXArray([1, 1, 3]))

        let logits =
            MLXArray([1.0 as Float, 2.0 as Float, 3.0 as Float, 4.0 as Float])[.newAxis, .ellipsis]
        let processed = processor.process(logits: logits)
        let values = processed[0].asArray(Float.self)
        XCTAssertEqual(values[0], 1.0, accuracy: 1e-6)
        XCTAssertEqual(values[1], 1.0, accuracy: 1e-6)
        XCTAssertEqual(values[2], 3.0, accuracy: 1e-6)
        XCTAssertEqual(values[3], 3.5, accuracy: 1e-6)
    }

    func testGenerateParametersCreatesExpectedPenaltyProcessor() {
        XCTAssertNotNil(GenerateParameters(repetitionPenalty: 1.1).makeProcessor())
        XCTAssertNotNil(GenerateParameters(presencePenalty: 0.5).makeProcessor())
        XCTAssertNotNil(GenerateParameters(frequencyPenalty: 0.5).makeProcessor())
        XCTAssertNotNil(
            GenerateParameters(
                repetitionPenalty: 1.1, presencePenalty: 0.5, frequencyPenalty: 0.5
            ).makeProcessor()
        )
    }

    func testPresencePenaltyContextPenalizesUniqueSeenTokens() {
        var processor = PresencePenaltyContext(presencePenalty: 0.5, presenceContextSize: 5)
        processor.prompt(MLXArray([0, 0, 0, 1, 1]))

        let logits = MLXArray.zeros([1, 4], type: Float.self)
        let processed = processor.process(logits: logits)
        let values = processed[0].asArray(Float.self)

        XCTAssertEqual(values[0], -0.5, accuracy: 1e-6)
        XCTAssertEqual(values[1], -0.5, accuracy: 1e-6)
        XCTAssertEqual(values[2], 0.0, accuracy: 1e-6)
        XCTAssertEqual(values[3], 0.0, accuracy: 1e-6)
    }

    func testPresencePenaltyDoesNotMutateLogitsViewSource() {
        var processor = PresencePenaltyContext(presencePenalty: 0.5, presenceContextSize: 20)
        processor.prompt(MLXArray([1, 3]))

        let source = MLXArray([
            0.0 as Float, 1.0 as Float, 2.0 as Float, 3.0 as Float,
            10.0 as Float, 11.0 as Float, 12.0 as Float, 13.0 as Float,
        ]).reshaped(1, 2, 4)
        let logitsView = source[0..., 1, 0...]

        let processed = processor.process(logits: logitsView)

        for (value, expected) in zip(
            processed[0].asArray(Float.self), [10.0, 10.5, 12.0, 12.5] as [Float]
        ) {
            XCTAssertEqual(value, expected, accuracy: 1e-6)
        }
        for (value, expected) in zip(
            source.asArray(Float.self),
            [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0] as [Float]
        ) {
            XCTAssertEqual(value, expected, accuracy: 1e-6)
        }
    }

    func testFrequencyPenaltyContextPenalizesByTokenCount() {
        var processor = FrequencyPenaltyContext(frequencyPenalty: 0.5, frequencyContextSize: 5)
        processor.prompt(MLXArray([0, 0, 0, 1, 1]))

        let logits = MLXArray.zeros([1, 4], type: Float.self)
        let processed = processor.process(logits: logits)
        let values = processed[0].asArray(Float.self)

        XCTAssertEqual(values[0], -1.5, accuracy: 1e-6)
        XCTAssertEqual(values[1], -1.0, accuracy: 1e-6)
        XCTAssertEqual(values[2], 0.0, accuracy: 1e-6)
        XCTAssertEqual(values[3], 0.0, accuracy: 1e-6)
    }

    func testGenerateParametersPenaltyProcessorComposesPenaltiesInOrder() {
        var processor = GenerateParameters(
            repetitionPenalty: 1.5, repetitionContextSize: 5,
            presencePenalty: 0.5, presenceContextSize: 5,
            frequencyPenalty: 0.25, frequencyContextSize: 5
        ).makeProcessor()
        XCTAssertNotNil(processor)

        processor?.prompt(MLXArray([0, 0, 0, 1, 1]))
        let logits = MLXArray([1.0 as Float, 0.5 as Float, 0.0 as Float, -0.5 as Float])[
            .newAxis, .ellipsis
        ]
        let processed = processor?.process(logits: logits)
        guard let values = processed?[0].asArray(Float.self) else {
            XCTFail("Expected processed logits")
            return
        }
        XCTAssertEqual(values[0], -0.5833, accuracy: 1e-4)
        XCTAssertEqual(values[1], -0.6667, accuracy: 1e-4)
        XCTAssertEqual(values[2], 0.0, accuracy: 1e-4)
        XCTAssertEqual(values[3], -0.5, accuracy: 1e-4)
    }

    // MARK: - Repetition penalty

    func testRepetitionContextPenalizesSeenTokens() {
        var processor = RepetitionContext(repetitionPenalty: 2.0, repetitionContextSize: 20)
        processor.prompt(MLXArray([1, 1, 3]))

        let logits =
            MLXArray([1.0 as Float, 2.0 as Float, 3.0 as Float, 4.0 as Float])[.newAxis, .ellipsis]
        let processed = processor.process(logits: logits)
        let values = processed[0].asArray(Float.self)
        XCTAssertEqual(values[0], 1.0, accuracy: 1e-6)
        XCTAssertEqual(values[1], 1.0, accuracy: 1e-6)
        XCTAssertEqual(values[2], 3.0, accuracy: 1e-6)
        XCTAssertEqual(values[3], 2.0, accuracy: 1e-6)
    }

    // MARK: - 2D prompt shape tests (issue #168)

    func testRepetitionContextWith2DPrompt() {
        var processor = RepetitionContext(repetitionPenalty: 2.0, repetitionContextSize: 20)
        processor.prompt(MLXArray([1, 1, 3]).reshaped(1, -1))

        let logits =
            MLXArray([1.0 as Float, 2.0 as Float, 3.0 as Float, 4.0 as Float])[.newAxis, .ellipsis]
        let processed = processor.process(logits: logits)
        let values = processed[0].asArray(Float.self)
        XCTAssertEqual(values[0], 1.0, accuracy: 1e-6)
        XCTAssertEqual(values[1], 1.0, accuracy: 1e-6)
        XCTAssertEqual(values[2], 3.0, accuracy: 1e-6)
        XCTAssertEqual(values[3], 2.0, accuracy: 1e-6)

        // Exercise the append path where the original crash occurred
        processor.didSample(token: MLXArray(Int32(2)))
        let afterAppend = processor.process(logits: logits)
        let valuesAfter = afterAppend[0].asArray(Float.self)
        XCTAssertEqual(valuesAfter[2], 1.5, accuracy: 1e-6)
    }

    func testPresencePenaltyContextWith2DPrompt() {
        let prompted = assertPresencePenaltyPenalizesSeenTokens(prompt: { $0.reshaped(1, -1) })
        var processor = prompted.processor
        let logits = prompted.logits

        // Exercise the append path where the original crash occurred
        processor.didSample(token: MLXArray(Int32(2)))
        let afterAppend = processor.process(logits: logits)
        let valuesAfter = afterAppend[0].asArray(Float.self)
        XCTAssertEqual(valuesAfter[2], 2.5, accuracy: 1e-6)
    }

    func testFrequencyPenaltyContextWith2DPrompt() {
        var processor = FrequencyPenaltyContext(frequencyPenalty: 0.5, frequencyContextSize: 20)
        processor.prompt(MLXArray([1, 1, 3]).reshaped(1, -1))

        let logits =
            MLXArray([1.0 as Float, 2.0 as Float, 3.0 as Float, 4.0 as Float])[.newAxis, .ellipsis]
        let processed = processor.process(logits: logits)
        let values = processed[0].asArray(Float.self)
        XCTAssertEqual(values[0], 1.0, accuracy: 1e-6)
        XCTAssertEqual(values[1], 1.0, accuracy: 1e-6)
        XCTAssertEqual(values[2], 3.0, accuracy: 1e-6)
        XCTAssertEqual(values[3], 3.5, accuracy: 1e-6)

        // Exercise the append path where the original crash occurred
        processor.didSample(token: MLXArray(Int32(2)))
        let afterAppend = processor.process(logits: logits)
        let valuesAfter = afterAppend[0].asArray(Float.self)
        XCTAssertEqual(valuesAfter[2], 2.5, accuracy: 1e-6)
    }

    // MARK: - Seeded (reproducible) sampling

    /// Flat 4-way distribution so sampling actually varies between draws (not
    /// argmax-dominated); reproducibility under a fixed seed is then meaningful.
    private func flatLogits() -> MLXArray {
        log(MLXArray([0.25, 0.25, 0.25, 0.25] as [Float]))[.newAxis, .ellipsis]
    }

    private func drawTopP(seed: UInt64?, draws count: Int) -> [Int] {
        sampledTokens(TopPSampler(temperature: 1.0, seed: seed), logits: flatLogits(), count: count)
    }

    func testTopPSamplerSameSeedIsReproducible() {
        XCTAssertEqual(drawTopP(seed: 42, draws: 24), drawTopP(seed: 42, draws: 24))
    }

    func testTopPSamplerDifferentSeedsDiverge() {
        // Over 24 draws across 4 equiprobable tokens, identical sequences from
        // distinct seeds would be ~(1/4)^24 — effectively impossible.
        XCTAssertNotEqual(drawTopP(seed: 1, draws: 24), drawTopP(seed: 2, draws: 24))
    }

    func testCategoricalSamplerSameSeedIsReproducible() {
        let logits = flatLogits()
        func draw(seed: UInt64) -> [Int] {
            sampledTokens(
                CategoricalSampler(temperature: 1.0, seed: seed), logits: logits, count: 24)
        }
        XCTAssertEqual(draw(seed: 7), draw(seed: 7))
    }

    func testGenerateParametersThreadsSeedToSampler() {
        let logits = flatLogits()
        func draw() -> [Int] {
            sampledTokens(
                GenerateParameters(temperature: 1.0, topK: 4, seed: 99).makeSampler(),
                logits: logits, count: 24)
        }
        // Two independently-built samplers carrying the same seed agree.
        XCTAssertEqual(draw(), draw())
    }

    func testNilSeedPreservesUnseededSamplingPath() {
        // nil seed must remain valid (entropy-seeded) and produce in-range tokens.
        let tokens = drawTopP(seed: nil, draws: 8)
        XCTAssertEqual(tokens.count, 8)
        for t in tokens { XCTAssertTrue((0 ..< 4).contains(t)) }
    }

    // MARK: - Custom logit processor

    private struct ScaleProcessor: LogitProcessor {
        let scale: Float
        func prompt(_ prompt: MLXArray) {}
        func process(logits: MLXArray) -> MLXArray { logits * scale }
        func didSample(token: MLXArray) {}
    }

    /// Thread-safe counter for asserting how many times a `@Sendable` factory runs.
    private final class CallCounter: Sendable {
        private let count = OSAllocatedUnfairLock(initialState: 0)

        func increment() {
            count.withLock { $0 += 1 }
        }

        var value: Int {
            count.withLock { $0 }
        }
    }

    func testGenerationComponentsComposition() {
        // no penalties, no factory -> no processor
        XCTAssertNil(GenerationComponents().logitProcessor(parameters: GenerateParameters()))

        // factory alone -> the custom processor, unwrapped
        let parameters = GenerateParameters()
        var components = GenerationComponents()
        components.logitProcessorFactory = { ScaleProcessor(scale: 2.0) }
        XCTAssertNotNil(components.logitProcessor(parameters: parameters) as? ScaleProcessor)

        // penalties + factory -> chained
        let penalized = GenerateParameters(presencePenalty: 0.5)
        XCTAssertNotNil(components.logitProcessor(parameters: penalized) as? ChainedLogitProcessor)
    }

    /// An empty ``GenerationComponents`` must reproduce ``GenerateParameters/makeProcessor()``
    /// exactly -- the guarantee that threading `components` everywhere is non-breaking.
    func testEmptyGenerationComponentsMatchesParametersProcessor() {
        let components = GenerationComponents()

        // no penalties -> nil, same as processor()
        let plain = GenerateParameters()
        XCTAssertNil(plain.makeProcessor())
        XCTAssertNil(components.logitProcessor(parameters: plain))

        // penalties only -> the penalty processor, unwrapped (no chaining)
        let penalized = GenerateParameters(presencePenalty: 0.5, presenceContextSize: 5)
        XCTAssertNotNil(penalized.makeProcessor() as? PenaltyProcessor)
        XCTAssertNotNil(components.logitProcessor(parameters: penalized) as? PenaltyProcessor)
    }

    /// The factory must be invoked on every call so each generation gets a fresh,
    /// independent (stateful) processor instance.
    func testGenerationComponentsInvokesFactoryPerCall() {
        let counter = CallCounter()
        var components = GenerationComponents()
        components.logitProcessorFactory = {
            counter.increment()
            return ScaleProcessor(scale: 2.0)
        }

        let parameters = GenerateParameters()
        _ = components.logitProcessor(parameters: parameters)
        _ = components.logitProcessor(parameters: parameters)

        XCTAssertEqual(counter.value, 2)
    }

    func testGenerationComponentsAppliesCustomProcessorAfterPenalties() {
        let parameters = GenerateParameters(presencePenalty: 0.5, presenceContextSize: 5)
        var components = GenerationComponents()
        components.logitProcessorFactory = { ScaleProcessor(scale: 2.0) }

        var processor = components.logitProcessor(parameters: parameters)
        XCTAssertNotNil(processor)

        processor?.prompt(MLXArray([1]))
        let logits =
            MLXArray([1.0 as Float, 2.0 as Float, 3.0 as Float, 4.0 as Float])[.newAxis, .ellipsis]
        let processed = processor?.process(logits: logits)
        guard let values = processed?[0].asArray(Float.self) else {
            XCTFail("Expected processed logits")
            return
        }

        // penalty first, then scale: token 1 is (2.0 - 0.5) * 2 = 3.0
        // (scale-then-penalty would give 2.0 * 2 - 0.5 = 3.5)
        XCTAssertEqual(values[0], 2.0, accuracy: 1e-6)
        XCTAssertEqual(values[1], 3.0, accuracy: 1e-6)
        XCTAssertEqual(values[2], 6.0, accuracy: 1e-6)
        XCTAssertEqual(values[3], 8.0, accuracy: 1e-6)
    }

    func testChainedLogitProcessorForwardsPromptAndDidSample() {
        var processor = ChainedLogitProcessor(processors: [
            PresencePenaltyContext(presencePenalty: 0.5, presenceContextSize: 5),
            PresencePenaltyContext(presencePenalty: 0.25, presenceContextSize: 5),
        ])

        processor.prompt(MLXArray([1]))
        processor.didSample(token: MLXArray([3]))

        let logits =
            MLXArray([1.0 as Float, 2.0 as Float, 3.0 as Float, 4.0 as Float])[.newAxis, .ellipsis]
        let values = processor.process(logits: logits)[0].asArray(Float.self)

        // both processors saw the prompt (token 1) and the sampled token (token 3)
        XCTAssertEqual(values[0], 1.0, accuracy: 1e-6)
        XCTAssertEqual(values[1], 1.25, accuracy: 1e-6)
        XCTAssertEqual(values[2], 3.0, accuracy: 1e-6)
        XCTAssertEqual(values[3], 3.25, accuracy: 1e-6)
    }

    private struct StatefulStructProcessor: LogitProcessor {
        var seenTokens: [Int] = []

        mutating func prompt(_ prompt: MLXArray) {
            seenTokens.append(contentsOf: prompt.asArray(Int.self))
        }

        func process(logits: MLXArray) -> MLXArray { logits }

        mutating func didSample(token: MLXArray) {
            seenTokens.append(token.item(Int.self))
        }
    }

    private final class StatefulClassProcessorWithCopy: LogitProcessor {
        var seenTokens: [Int]

        init(seenTokens: [Int] = []) {
            self.seenTokens = seenTokens
        }

        func prompt(_ prompt: MLXArray) {
            seenTokens.append(contentsOf: prompt.asArray(Int.self))
        }

        func process(logits: MLXArray) -> MLXArray { logits }

        func didSample(token: MLXArray) {
            seenTokens.append(token.item(Int.self))
        }

        func copy() -> Self {
            StatefulClassProcessorWithCopy(seenTokens: seenTokens) as! Self
        }
    }

    func testStructLogitProcessorCopyValueSemantics() {
        var original = StatefulStructProcessor()
        original.prompt(MLXArray([1, 2]))

        var copy = original.copy()
        copy.didSample(token: MLXArray([3]))

        XCTAssertEqual(original.seenTokens, [1, 2])
        XCTAssertEqual(copy.seenTokens, [1, 2, 3])
    }

    func testClassLogitProcessorCopyWithExplicitImplementation() {
        let original = StatefulClassProcessorWithCopy(seenTokens: [1, 2])
        let copy = original.copy()

        XCTAssertFalse(original === copy, "copy() must return a distinct instance")
        copy.didSample(token: MLXArray([3]))

        XCTAssertEqual(original.seenTokens, [1, 2])
        XCTAssertEqual(copy.seenTokens, [1, 2, 3])
    }

    func testChainedLogitProcessorCopyClonesNestedProcessors() {
        let classProcessor = StatefulClassProcessorWithCopy(seenTokens: [10])
        var structProcessor = StatefulStructProcessor()
        structProcessor.prompt(MLXArray([20]))

        let chained = ChainedLogitProcessor(processors: [classProcessor, structProcessor])
        var clonedChained = chained.copy()

        clonedChained.didSample(token: MLXArray([99]))

        XCTAssertEqual(
            classProcessor.seenTokens, [10],
            "Original class processor should not be modified by clone's didSample")
        let origLogits = MLXArray([1.0 as Float, 2.0 as Float])[.newAxis, .ellipsis]
        _ = chained.process(logits: origLogits)
    }
}
