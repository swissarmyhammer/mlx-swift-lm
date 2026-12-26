// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// A step to a checkpoint and back leaves no trace, bit for bit.
///
/// Two runs feed the same tokens in the same chunks. One goes straight through. The other
/// takes a checkpoint, generates past it one token at a time, and goes back. Every array the
/// caches then hold and every logit must be the same bits: a restore only puts arrays back,
/// thus it has no rounding to excuse a difference.
@Suite("A restored checkpoint is bit-equal to a run that never left it", .serialized)
struct PromptCacheCheckpointExactnessTests {

    /// A tiny model whose caches cannot rewind.
    enum Hybrid: CaseIterable, Sendable {
        case qwen35
        case qwen4
        case inkling2

        /// Makes the model.
        func make() throws -> any LanguageModel {
            switch self {
            case .qwen35:
                let configuration = try JSONDecoder().decode(
                    Qwen35TextConfiguration.self,
                    from: Data(
                        Qwen35FixtureJSON.text(
                            mtpLayers: 0, hiddenLayers: 4, fullAttentionInterval: 2
                        ).utf8))
                return withRandomState(MLXRandom.RandomState(seed: 7)) {
                    Qwen35TextModel(configuration)
                }
            case .qwen4:
                return try Qwen4ExpTinyFixture.model()
            case .inkling2:
                return try Inkling2TinyModels.target(
                    json: Inkling2TinyModels.draftJSON(
                        vocabularySize: 128, unpaddedVocabularySize: 128))
            }
        }
    }

    /// The tokens the checkpoint stands after: more than the sliding window of the tiny
    /// Inkling 2 model, and more than the indexer budget of the tiny Qwen4 model.
    private static let checkpointTokens = [1, 7, 3, 9, 2, 11, 5, 13, 4, 8, 7, 7]

    /// The tokens the model writes past the checkpoint before it goes back: more than the
    /// sliding window, thus the window wraps.
    private static let droppedTokens = [6, 10, 3, 3, 12, 1, 9, 2, 5, 11]

    /// The tokens fed from the checkpoint on.
    private static let nextTokens = [12, 7, 14, 2, 9]

    /// The caches and the logits after ``checkpointTokens`` and ``nextTokens``.
    ///
    /// - Parameters:
    ///   - model: The model that reads the tokens.
    ///   - dropped: The tokens to write past the checkpoint before going back to it, or nil to
    ///     go straight through.
    private static func run(
        _ model: any LanguageModel, droppingFromTheCheckpoint dropped: [Int]?
    ) throws -> (caches: [KVCache], logits: MLXArray) {
        var caches = try model.newCache(parameters: nil)
        var state = try PromptCacheCheckpoint.prefill(
            checkpointTokens, into: caches, state: nil, model: model, prefill: .init())
        if let dropped {
            let checkpoint = try #require(
                PromptCacheCheckpoint(caches: caches, tokens: checkpointTokens, state: state))
            for token in dropped {
                state = forward([token], model: model, caches: caches, state: state).state
            }
            caches = try #require(checkpoint.restored(onto: caches))
            state = checkpoint.state
        }
        return (caches, forward(nextTokens, model: model, caches: caches, state: state).logits)
    }

    /// Feeds `tokens` in one chunk and evaluates what it leaves.
    private static func forward(
        _ tokens: [Int], model: any LanguageModel, caches: [KVCache], state: LMOutput.State?
    ) -> LMOutput {
        let input = LMInput.Text(tokens: MLXArray(tokens).expandedDimensions(axis: 0))
        let output = model(input, cache: caches, state: state)
        eval([output.logits] + caches.flatMap(\.state))
        return output
    }

    @Test(arguments: Hybrid.allCases)
    func aStepToACheckpointAndBackChangesNoBit(hybrid: Hybrid) throws {
        let model = try hybrid.make()
        let straight = try Self.run(model, droppingFromTheCheckpoint: nil)

        let returned = try Self.run(model, droppingFromTheCheckpoint: Self.droppedTokens)

        #expect(returned.caches.map(\.offset) == straight.caches.map(\.offset))
        #expect(returned.caches.map(\.metaState) == straight.caches.map(\.metaState))
        let (left, right) = (returned.caches.flatMap(\.state), straight.caches.flatMap(\.state))
        try #require(left.count == right.count)
        for (index, (left, right)) in zip(left, right).enumerated() {
            #expect(arrayEqual(left, right).item(Bool.self), "array \(index) of the caches")
        }
        #expect(arrayEqual(returned.logits, straight.logits).item(Bool.self))
    }
}
