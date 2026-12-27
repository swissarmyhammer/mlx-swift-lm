// Copyright © 2026 Apple Inc.

import MLX
import MLXLMTestSupport
import Testing

@testable import MLXLMCommon

extension TinyDFlash2Draft {
    /// The largest difference of a context key after a chunked and after a whole prefill.
    private static let contextTolerance: Float = 1e-3

    /// Holds that a prefill of `prompt` in chunks gives `drafter` the context that one forward
    /// pass over the whole prompt gives it.
    static func expectChunkedPrefillGivesEveryRow(
        to drafter: DFlash2DraftModel, target: any LanguageModel, prompt: [Int32], stepSize: Int
    ) throws {
        var parameters = GenerateParameters(maxTokens: 1, temperature: 0)
        parameters.prefill.stepSize = stepSize

        // The reference: the draft primed from the taps of every prompt row at once.
        var request = LMOutput.State()
        request[mtpEmitFlagKey] = true
        request[mtpTargetLayerIdsKey] = drafter.targetLayerIds
        let tokens = MLXArray(prompt)[.newAxis]
        let whole = target(
            LMInput.Text(tokens: tokens), cache: try target.newCache(parameters: parameters),
            state: request)
        var expected = drafter.makeState(parameters: parameters)
        drafter.prepareDrafterState(
            target: target, promptTokens: tokens,
            targetHidden: try #require(whole.state?[mtpLastHiddenStatesKey]),
            firstBonus: argMax(whole.logits[0..., -1, 0...], axis: -1), positionDeltas: nil,
            state: &expected, sampler: ArgMaxSampler())

        let iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt)), mainModel: target, drafter: drafter,
            parameters: parameters)
        let actual = try #require(iterator.drafterState)

        #expect(actual.nextPosition == expected.nextPosition)
        for (actualCache, expectedCache) in zip(actual.cache, expected.cache) {
            #expect(actualCache.offset == prompt.count)
            #expect(actualCache.offset == expectedCache.offset)
            let actualKeys = try #require(actualCache.currentKeyValues()).keys
            let expectedKeys = try #require(expectedCache.currentKeyValues()).keys
            try #require(actualKeys.shape == expectedKeys.shape)
            let difference = abs(actualKeys - expectedKeys).max().item(Float.self)
            #expect(difference < contextTolerance)
        }
    }
}
