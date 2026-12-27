// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import MLX
import MLXLMTestSupport
import MLXVLM
import Testing

@testable import MLXGuidedGeneration
@testable import MLXLMCommon

/// Guided generation on a Muse Glimmer target with its DFlash 2 draft: the target has attention
/// layers alone, and its sliding layers hold 8 rows, so every generation wraps them many times.
///
/// The fixtures are the tiny models of ``MuseGlimmerTinyModels`` over the 64 tokens of
/// ``ToolCallAlphabetTokenizer``.
@Suite(.serialized)
struct GuidedGenerationDFlash2Tests {

    /// The tokens of the prompt of each generation.
    private static let prompt = [3, 14, 15, 9, 2, 6, 5, 35]

    /// The rounds of the draft, whole: the decided token and three drafts.
    private static let blockSize = 4

    /// The prefills of the generations: the whole prompt in one forward, and in chunks.
    private static let prefillSteps: [Int?] = [nil, 3]

    /// The largest difference between the logits of a verify row and of a one-token forward.
    private static let logitTolerance: Float = 1e-4

    /// The tiny target and its draft, on the same weights in every test.
    private static func models() throws -> (target: MuseGlimmer, drafter: DFlash2DraftModel) {
        try withRandomState(MLXRandom.RandomState(seed: 29)) {
            let target = try MuseGlimmerTinyModels.target()
            eval(target)
            return (target, try TinyDFlash2Draft.model(MuseGlimmerTinyModels.draftJSON))
        }
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(arguments: GuidedFixtureSchema.allCases, Self.prefillSteps)
    func aGuidedGenerationSpeculatesToThePlainOutput(
        schema: GuidedFixtureSchema, prefillStep: Int?
    ) throws {
        let (target, drafter) = try Self.models()

        let comparison = try GuidedFixtureComparison(
            schema: schema.json, prompt: Self.prompt, blockSize: Self.blockSize, target: target,
            drafter: drafter, prefill: PrefillParameters(stepSize: prefillStep))

        #expect(comparison.speculatedToThePlainOutput)
        #expect(try comparison.speculative.handsOverAnAlignedDrafterContinuation())
        // Some draft was refused, so the rewind of the grammar and of the caches is in the proof.
        let sink = comparison.speculative.sink
        #expect(sink.acceptedDraftTokenCount < sink.draftedTokenCount)
    }

    /// A sampler with a seed, and a penalty that reads the tokens before each decision, decide as
    /// they decide without the draft: the round draws nothing for a refused draft or after it.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(arguments: GuidedFixtureSchema.allCases, [Float?.none, 1.3])
    func aSampledGenerationSpeculatesToThePlainOutput(
        schema: GuidedFixtureSchema, repetitionPenalty: Float?
    ) throws {
        let (target, drafter) = try Self.models()

        let comparison = try GuidedFixtureComparison(
            schema: schema.json, prompt: Self.prompt, blockSize: Self.blockSize, target: target,
            drafter: drafter,
            sampling: GenerateParameters(
                temperature: 0.6, topP: 0.95, repetitionPenalty: repetitionPenalty, seed: 7))

        #expect(comparison.speculatedToThePlainOutput)
        #expect(comparison.speculative.sink.acceptedDraftTokenCount > 0)
    }

    /// A round leaves the caches as the forwards of its kept tokens leave them, one at a time: the
    /// full layers and the sliding layers past their window hold nothing of a refused draft, and
    /// lost no row to it.
    @Test
    func aRefusedDraftLeavesNoTraceInAWrappedWindow() throws {
        let (target, _) = try Self.models()
        let input = LMInput(tokens: MLXArray((0 ..< 23).map { Int32(($0 * 7 + 3) % 60) }))
        func prefilled() throws -> GuidedTarget {
            var guided = try GuidedTarget(model: target, parameters: GenerateParameters())
            _ = try guided.prefill(input, parameters: .init(), drafterFeed: nil)
            return guided
        }
        var stepped = try prefilled()
        var verified = try prefilled()
        let refused: [Int32] = [50, 51, 52]

        // Each round keeps its first tokens, and refuses the drafts after them.
        for kept in [[Int32(12)], [30, 21], [9], [44, 3, 17], [28]] {
            #expect(verified.verifiesInPlace(tokens: Self.blockSize))
            let round = Array((kept + refused).prefix(Self.blockSize))
            let logits = try verified.verify(round).logits[0]
            verified.keepVerified(kept.count, of: round.count)
            for (row, token) in kept.enumerated() {
                let alone = try stepped.feedOneAtATime([token])[0, -1]
                #expect(abs(logits[row] - alone).max().item(Float.self) < Self.logitTolerance)
            }
            #expect(verified.cache.map(\.offset) == stepped.cache.map(\.offset))
        }
    }

    /// The draft of a speculation drafts under a grammar, and the target's forwards emit the
    /// hidden states of the layers it taps.
    @Test
    func theDFlash2DraftDraftsUnderAGrammar() throws {
        let (target, drafter) = try Self.models()
        var guided = try GuidedTarget(model: target, parameters: GenerateParameters())

        let selected = GuidedSpeculation.drafter(
            of: MTPSpeculation(
                drafter: drafter, blockSize: Self.blockSize, minimumDraftProbability: 0),
            for: &guided)

        guard case .local(let local) = selected else {
            Issue.record("The target decodes plainly")
            return
        }
        #expect(local === drafter)
        #expect(guided.drafterTargetLayerIds == drafter.targetLayerIds)
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels, _version: 2)
