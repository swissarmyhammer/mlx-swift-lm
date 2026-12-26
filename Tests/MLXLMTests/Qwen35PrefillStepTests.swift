// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXLMTestSupport
import MLXScriptedLM
import Testing

@testable import MLXLLM
@testable import MLXVLM

/// The prefill step of Qwen 3.5 when the caller sets none, on tiny random-weight models: the
/// generic step for a dense model, and the 2048-token chunk of mlx-vlm and mlx-lm for a mixture
/// of experts.
struct Qwen35PrefillStepTests {
    /// The class that runs the checkpoint.
    enum Family: CaseIterable {
        case text
        /// The text-only model that wraps the text model.
        case wrappedText
        case visionLanguage
    }

    /// Two steps of a mixture of experts and eight of a dense model.
    private static let promptTokens = 4096

    /// A model of one linear layer and one full-attention layer.
    ///
    /// Its heads are 256 numbers wide, as those of the published checkpoints, which MLX reads in
    /// a kernel of its own for 1024 queries or more.
    private static func model(_ family: Family, experts: Int) throws -> any LanguageModel {
        func decode<Configuration: Decodable>(_ json: String) throws -> Configuration {
            try JSONDecoder().decode(Configuration.self, from: Data(json.utf8))
        }
        let text = Qwen35FixtureJSON.text(
            mtpLayers: 0, numExperts: experts, hiddenLayers: 2, fullAttentionInterval: 2,
            headDimension: 256)
        return switch family {
        case .text: Qwen35TextModel(try decode(text))
        case .wrappedText:
            Qwen35Model(
                try decode(
                    Qwen35FixtureJSON.wrappedText(modelType: "qwen3_5", textConfigJSON: text)))
        case .visionLanguage:
            MLXVLM.Qwen35(try decode(Qwen35FixtureJSON.visionLanguage(textConfigJSON: text)))
        }
    }

    @Test(
        "a prompt and a checkpoint feed go through in steps of the size of the model",
        arguments: Family.allCases, [(experts: 0, step: 512), (experts: 4, step: 2048)])
    func stepOfTheModel(family: Family, kind: (experts: Int, step: Int)) throws {
        let model = try Self.model(family, experts: kind.experts)
        let steps = Array(stride(from: kind.step, through: Self.promptTokens, by: kind.step))
        #expect(model.defaultPrefillStepSize == kind.step)

        let log = PrefillProgressLog()
        let vocabularySize = Int32(Qwen35FixtureJSON.defaultVocabularySize)
        _ = try model.prepare(
            LMInput(tokens: MLXArray((0 ... Int32(Self.promptTokens)).map { $0 % vocabularySize })),
            cache: try model.newCache(parameters: nil), state: nil, prefill: log.recordingPrefill())
        // The vision-language model reads the last token too, and the others leave it.
        #expect(log.processed.prefix(steps.count) == steps[...])

        #expect(
            try PrefillProgressLog.progressOfCheckpointFeed(model, tokenCount: Self.promptTokens)
                == steps)
    }

    @Test("a checkpoint feed keeps the step a caller sets")
    func stepOfTheCaller() throws {
        #expect(
            try PrefillProgressLog.progressOfCheckpointFeed(
                try Self.model(.text, experts: 0), tokenCount: 512, stepSize: 256) == [256, 512])
    }

    @Test("a model that forwards to another takes its step")
    func stepOfAForwardingModel() throws {
        let model = ForwardingLanguageModel(wrapping: try Self.model(.text, experts: 4))
        #expect(model.defaultPrefillStepSize == 2048)
    }
}
