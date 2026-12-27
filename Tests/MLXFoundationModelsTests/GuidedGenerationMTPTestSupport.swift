// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLX
import MLXLMCommon
import MLXLMTestSupport
import Testing

@testable import MLXFoundationModels
@testable import MLXGuidedGeneration

/// The schemas of the guided generation integration tests, which the loop tests decode on the
/// fixture: one activity, three activities, a day plan, and unbounded strings.
enum GuidedFixtureSchema: String, CaseIterable, Sendable {
    case activity
    case threeActivities
    case dayPlan
    case unbounded

    /// The activity object the first three schemas share.
    private static let activityDefinition = """
        "Activity": {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["sightseeing", "foodAndDining", "shopping", "hotelAndLodging"]
                },
                "title": { "type": "string", "maxLength": 40 },
                "description": { "type": "string", "maxLength": 40 }
            },
            "required": ["type", "title", "description"],
            "additionalProperties": false
        }
        """

    /// The JSON schema.
    var json: String {
        switch self {
        case .activity:
            return """
                { "$defs": { \(Self.activityDefinition) }, "$ref": "#/$defs/Activity" }
                """
        case .threeActivities:
            return """
                {
                    "$defs": { \(Self.activityDefinition) },
                    "type": "array",
                    "items": { "$ref": "#/$defs/Activity" },
                    "minItems": 3,
                    "maxItems": 3
                }
                """
        case .dayPlan:
            return """
                {
                    "$defs": {
                        \(Self.activityDefinition),
                        "DayPlan": {
                            "type": "object",
                            "properties": {
                                "title": { "type": "string", "maxLength": 60 },
                                "destination": { "type": "string", "maxLength": 60 },
                                "activities": {
                                    "type": "array",
                                    "items": { "$ref": "#/$defs/Activity" },
                                    "minItems": 3,
                                    "maxItems": 3
                                }
                            },
                            "required": ["title", "destination", "activities"],
                            "additionalProperties": false
                        }
                    },
                    "$ref": "#/$defs/DayPlan"
                }
                """
        case .unbounded:
            return """
                {
                    "type": "object",
                    "properties": {
                        "title": { "type": "string" },
                        "summary": { "type": "string" },
                        "conclusion": { "type": "string" }
                    },
                    "required": ["title", "summary", "conclusion"],
                    "additionalProperties": false
                }
                """
        }
    }
}

/// The grammar of one schema over ``ToolCallAlphabetTokenizer``, with the rules of a guided
/// generation, for the tests that drive a draft chain without a model.
struct GuidedFixtureGrammar {

    /// The token budget of the rules.
    private static let maxTokens = 64

    /// The tokenizer the grammar reads.
    let tokenizer = ToolCallAlphabetTokenizer()

    /// The rules of a generation under the grammar.
    let rules: GuidedDecisionRules

    /// Compiles `schema`.
    ///
    /// - Parameter schema: A JSON schema.
    /// - Throws: The error of the grammar compiler.
    init(schema: String) throws {
        let parts = try GuidedFixtureRun.Grammar(schema: schema, tokenizer: tokenizer)
        rules = GuidedDecisionRules(
            constraint: parts.constraint, maxTokens: Self.maxTokens,
            vocabSize: parts.vocabSize, logitDim: Qwen35MTPFixture.vocabularySize,
            stopTokenIDs: parts.stopTokenIDs,
            unknownTokenID: tokenizer.unknownTokenId,
            completionReserve: 0, hardReserve: 0, closingBias: nil, whitespaceBias: nil,
            whitespaceTokenIDs: [], stringTokens: .empty)
    }

    /// Drafts each character of `characters` into `chain`, as a drafter's processor sees each
    /// step: the logits of the step favor the character, then the chain learns of it.
    ///
    /// - Parameters:
    ///   - characters: Characters of the tokenizer's alphabet.
    ///   - chain: The chain the drafts go into.
    /// - Throws: The error the chain met.
    func draft(_ characters: [Character], into chain: GuidedDraftChain) throws {
        var processor = chain.processor
        for character in characters {
            let token = try #require(ToolCallAlphabetTokenizer.alphabet.firstIndex(of: character))
            var logits = [Float](repeating: 0, count: Qwen35MTPFixture.vocabularySize)
            logits[token] = 1
            _ = processor.process(logits: MLXArray(logits)[.newAxis])
            processor.didSample(token: MLXArray([Int32(token)]))
        }
        if let failure = chain.failure {
            throw failure
        }
    }
}

/// What one guided generation on the fixture's target wrote.
struct GuidedFixtureRun {

    /// The token budget of each generation.
    static let maxTokens = 96

    /// The part of the budget whose closing bias nudges the generation to close.
    static let completionReserve = 48

    /// The part of the budget whose bias forces closing tokens.
    static let hardReserve = 16

    /// The text the generation emitted.
    let text: String

    /// The tokens the generation counted, or `nil` when it ran out of budget.
    let tokenCount: Int?

    /// Whether the generation ran out of budget before the grammar closed.
    let incomplete: Bool

    /// What the generation recorded.
    let sink: GuidedGenerationDiagnosticSink

    /// The tokens the generation counted and the caches of its target, as it handed them over
    /// when its decoding ended, or `nil` when it threw before.
    let generated: GuidedGeneratedCache?

    /// The grammar, the tokenizer vocabulary and the biases of one schema over a tokenizer.
    struct Grammar {
        let constraint: GrammarConstraint
        let vocabSize: Int
        let closingBias: MLXArray
        let whitespaceBias: MLXArray
        let whitespaceTokenIDs: Set<Int>
        let stringTokens: JSONStringTokens
        let stopTokenIDs: Set<Int>

        /// Compiles `schema` for a model of `tokenizer` and `configuration`, with fast-forward on.
        init(
            schema: String, tokenizer: any Tokenizer,
            configuration: ModelConfiguration = ModelConfiguration(id: "fixture")
        ) throws {
            let grammarTokenizer = try GrammarTokenizer(
                tokenizer: tokenizer, configuration: configuration)
            stopTokenIDs = configuration.stopTokenIDs(for: tokenizer)
            constraint = try GrammarConstraint(
                tokenizer: grammarTokenizer, jsonSchema: schema, fastForward: true,
                hostTokenizer: tokenizer)
            vocabSize = Int(grammarTokenizer.vocabSize)
            closingBias = ClosingTokenBias.compute(
                tokenizer: tokenizer, stopTokenIDs: stopTokenIDs)
            (whitespaceBias, whitespaceTokenIDs) = WhitespaceTokenBias.compute(tokenizer: tokenizer)
            stringTokens = JSONStringTokens.compute(tokenizer: tokenizer)
        }
    }

    /// Runs one guided generation of `schema` after `prompt` on the fixture's target.
    ///
    /// - Parameters:
    ///   - schema: The JSON schema.
    ///   - prompt: The prompt tokens.
    ///   - fixture: The fixture whose target decodes, and whose drafter drafts.
    ///   - blockSize: The tokens of each MTP round, or `nil` to decode plainly.
    ///   - drafter: The drafter of the MTP rounds, or `nil` for the fixture's own.
    ///   - target: The model that decodes in place of the fixture's target, or `nil` for the
    ///     fixture's target.
    ///   - tokenBudget: The token budget of the generation.
    ///   - kvCache: The KV-cache configuration of the generation, or `nil` for full precision.
    ///   - sink: The sink the generation records on.
    ///   - bufferPoolClearing: The cadence that clears the MLX pool as tokens are emitted.
    ///   - prefill: The prompt prefill parameters.
    ///   - image: The image the prompt marks, or `nil`.
    ///   - tokenizer: The tokenizer of the model.
    ///   - eosTokenIds: The stop tokens the model configuration states.
    ///   - carried: The caches the generation writes into, or `nil` for new ones.
    ///   - sampling: The parameters whose processor and sampler decide each token, or `nil` for
    ///     the argmax.
    /// - Returns: What the generation wrote.
    /// - Throws: An error of the generation other than running out of budget.
    static func generate(
        schema: String, prompt: [Int], fixture: Qwen35MTPFixture, blockSize: Int?,
        drafter: (any MTPDrafterModel)? = nil, target: (any MLXLMCommon.LanguageModel)? = nil,
        tokenBudget: Int = maxTokens, kvCache: KVCacheConfiguration? = nil,
        sink: GuidedGenerationDiagnosticSink = GuidedGenerationDiagnosticSink(),
        bufferPoolClearing: GenerationBufferPoolClearing = GenerationBufferPoolClearing(),
        prefill: PrefillParameters = .init(),
        image: LMInput.ProcessedImage? = nil,
        tokenizer: ToolCallAlphabetTokenizer = ToolCallAlphabetTokenizer(),
        eosTokenIds: Set<Int> = [], carried: GuidedCarriedCache? = nil,
        sampling: GenerateParameters? = nil
    ) throws -> GuidedFixtureRun {
        var context = fixture.makeModelContext(eosTokenIds: eosTokenIds)
        context.tokenizer = tokenizer
        if let target {
            context.model = target
        }
        let grammar = try Grammar(
            schema: schema, tokenizer: tokenizer, configuration: context.configuration)
        let promptTokens = MLXArray(prompt.map(Int32.init))
        let speculation = blockSize.map {
            MTPSpeculation(
                drafter: drafter ?? fixture.drafter, blockSize: $0, minimumDraftProbability: 0)
        }
        var text = ""
        var tokenCount: Int?
        var incomplete = false
        var generated: GuidedGeneratedCache?
        do {
            tokenCount = try GuidedGenerationDiagnosticSink.$current.withValue(sink) {
                try GuidedGenerationLoop.run(
                    input: LMInput(
                        text: .init(tokens: image == nil ? promptTokens : promptTokens[.newAxis]),
                        image: image),
                    context: context, constraint: grammar.constraint, maxTokens: tokenBudget,
                    vocabSize: grammar.vocabSize, kvCache: kvCache,
                    completionReserve: completionReserve,
                    hardReserve: hardReserve, closingBias: grammar.closingBias,
                    whitespaceBias: grammar.whitespaceBias,
                    whitespaceTokenIDs: grammar.whitespaceTokenIDs,
                    stringTokens: grammar.stringTokens,
                    logitProcessor: sampling?.makeProcessor(),
                    logitSampler: sampling?.makeSampler(), prefill: prefill,
                    speculation: speculation, bufferPoolClearing: bufferPoolClearing,
                    carried: carried,
                    handOff: GuidedCacheHandOff(generationDidEnd: { generated = $0 })
                ) { delta in
                    text += delta
                    return true
                }
            }
        } catch GuidedGenerationError.incompleteOutput {
            incomplete = true
        }
        return GuidedFixtureRun(
            text: text, tokenCount: tokenCount, incomplete: incomplete, sink: sink,
            generated: generated)
    }
}

/// One guided generation without speculation and one with it, of one prompt on one target.
struct GuidedFixtureComparison {
    let plain: GuidedFixtureRun
    let speculative: GuidedFixtureRun

    /// Runs `schema` after `prompt` on `target`, plainly and with `drafter` in rounds of
    /// `blockSize` tokens.
    init(
        schema: String, prompt: [Int], blockSize: Int,
        target: any MLXLMCommon.LanguageModel, drafter: any MTPDrafterModel,
        prefill: PrefillParameters = .init(), image: LMInput.ProcessedImage? = nil,
        sampling: GenerateParameters? = nil
    ) throws {
        let fixture = try Qwen35MTPFixture()
        func run(blockSize: Int?) throws -> GuidedFixtureRun {
            try GuidedFixtureRun.generate(
                schema: schema, prompt: prompt, fixture: fixture, blockSize: blockSize,
                drafter: drafter, target: target, prefill: prefill, image: image,
                sampling: sampling)
        }
        plain = try run(blockSize: nil)
        speculative = try run(blockSize: blockSize)
    }

    /// The comparison on the target and the drafter of `vision`.
    init(
        schema: String, prompt: [Int], blockSize: Int, vision: Qwen35VLMMTPFixture,
        prefill: PrefillParameters = .init(), image: LMInput.ProcessedImage? = nil
    ) throws {
        try self.init(
            schema: schema, prompt: prompt, blockSize: blockSize, target: vision.target,
            drafter: vision.drafter, prefill: prefill, image: image)
    }

    /// Whether the speculative generation drafted, wrote the plain output and fell back from
    /// nothing.
    var speculatedToThePlainOutput: Bool {
        !plain.text.isEmpty && speculative.text == plain.text
            && speculative.tokenCount == plain.tokenCount
            && speculative.incomplete == plain.incomplete
            && speculative.sink.draftedTokenCount > 0
            && speculative.sink.speculationFallbacks.isEmpty
    }
}

/// The fixture's target as two FoundationModels models over ``ToolCallAlphabetTokenizer``: one
/// that decodes plainly, and one with the fixture's MTP drafter.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
struct GuidedExecutorModels {

    /// The tokens each turn may generate.
    static let responseTokenBudget = 64

    /// The greedy options of a schema turn.
    static let greedy = GenerationOptions(
        samplingMode: .greedy, maximumResponseTokens: responseTokenBudget)

    /// The tokenizer of both models.
    let tokenizer = ToolCallAlphabetTokenizer()

    /// The model that decodes plainly.
    let plain: MLXLanguageModel

    /// The model that speculates.
    let speculative: MLXLanguageModel

    /// What one model's turn streamed, and what its guided pass recorded.
    struct Turn {
        let turn: MTPTurn
        let sink: GuidedGenerationDiagnosticSink
    }

    /// Makes both models over the fixture's target.
    ///
    /// - Parameters:
    ///   - weights: The directory that makes the models available.
    ///   - capabilities: The capabilities both models declare.
    ///   - resolver: The resolver that patches the configuration of each call of both models.
    ///   - speculativeDecoding: The MTP drafter of the speculative model, or `nil` for the
    ///     fixture's own.
    /// - Throws: The error of the fixture or of the speculative decoding.
    init(
        weights: URL, capabilities: [LanguageModelCapabilities.Capability],
        resolver: any ModelConfigurationResolver = DefaultConfigurationResolver(),
        speculativeDecoding: MLXSpeculativeDecoding? = nil
    ) throws {
        let fixture = try Qwen35MTPFixture()
        plain = fixture.makeLanguageModel(
            weights: weights, capabilities: capabilities, resolver: resolver, tokenizer: tokenizer)
        speculative = fixture.makeLanguageModel(
            weights: weights, capabilities: capabilities, resolver: resolver, tokenizer: tokenizer,
            speculativeDecoding: try speculativeDecoding
                ?? Qwen35MTPFixture.makeSpeculativeDecoding())
    }

    /// A transcript of one prompt of `prompt` tokens.
    func transcript(prompt: [Int]) -> Transcript {
        Transcript(entries: [
            .prompt(
                Transcript.Prompt(
                    segments: [
                        .text(
                            Transcript.TextSegment(
                                content: tokenizer.decode(
                                    tokenIds: prompt, skipSpecialTokens: false)))
                    ],
                    responseFormat: nil))
        ])
    }

    /// Runs `request` on the plain model, then on the speculative model.
    ///
    /// - Parameter request: The request of both passes.
    /// - Returns: What each pass streamed and recorded.
    /// - Throws: The error of an executor's initializer.
    func respond(
        to request: LanguageModelExecutorGenerationRequest
    ) async throws -> (plain: Turn, speculative: Turn) {
        (
            try await Self.respond(to: request, model: plain),
            try await Self.respond(to: request, model: speculative)
        )
    }

    /// Runs `request` on the speculative model, and cancels the pass at the first event
    /// `cancels` accepts.
    ///
    /// - Parameters:
    ///   - request: The request of the pass.
    ///   - cancels: Whether the pass is cancelled at an event it streamed.
    /// - Returns: What the pass streamed and recorded.
    /// - Throws: The error of the executor's initializer.
    func respondSpeculatively(
        to request: LanguageModelExecutorGenerationRequest,
        cancellingAt cancels: @escaping MTPExecutorTurns.Cancellation
    ) async throws -> Turn {
        try await Self.respond(to: request, model: speculative, cancellingAt: cancels)
    }

    /// Runs `request` on `model` with a diagnostic sink bound, and cancels the pass at the
    /// first event `cancels` accepts.
    private static func respond(
        to request: LanguageModelExecutorGenerationRequest, model: MLXLanguageModel,
        cancellingAt cancels: @escaping MTPExecutorTurns.Cancellation = { _ in false }
    ) async throws -> Turn {
        let sink = GuidedGenerationDiagnosticSink()
        let turn = try await GuidedGenerationDiagnosticSink.$current.withValue(sink) {
            try await MTPExecutorTurns.respond(to: request, model: model, cancellingAt: cancels)
        }
        return Turn(turn: turn, sink: sink)
    }
}

#endif
