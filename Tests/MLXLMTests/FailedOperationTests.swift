// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLX
@testable import MLXDecisions
@testable import MLXEmbedders
@testable import MLXLMCommon
@testable import MLXVLM

/// An operation that fails in a model is an error of the call.
///
/// The code of the model goes on after the operation, so it must reach its end with an array that
/// has no contents. A trap there, or a call without a scope, stops this whole test bundle.
@Suite("An operation that fails in a model is an error of the call", .serialized)
struct FailedOperationTests {

    /// The weights whose shape a model checks before it runs an operation on them. A load refuses a
    /// checkpoint with other shapes, so no operation failed when such a check stops the process.
    private static let checkedWeights = ["signs"]

    /// Calls `body` one time for each parameter of `model`, in one layer of each kind. The parameter
    /// is then the result of an operation that failed: the forward pass meets it at each point where
    /// it reads a weight.
    ///
    /// - Returns: The parameters with which `body` threw an MLX error.
    private static func parametersThatFail(
        in model: Module, _ body: () async throws -> Void
    ) async -> [String] {
        var failedResult = MLXArray(0)
        #expect(throws: MLXError.self) {
            try withError { failedResult = MLXArray.ones([2]) + MLXArray.ones([3]) }
        }
        var failed = [String]()
        var seen = Set<String>()
        for (name, parameter) in model.parameters().flattened()
        where !checkedWeights.contains(where: name.hasSuffix)
            && seen.insert(name.filter { !$0.isNumber }).inserted
        {
            // MLX assigns no array without contents, so the handle is what changes.
            let contents = parameter.ctx
            parameter.ctx = failedResult.ctx
            defer { parameter.ctx = contents }
            do {
                try await body()
            } catch {
                #expect(error is MLXError, "\(name): \(error)")
                failed.append(name)
            }
        }
        return failed
    }

    /// What drafts for a tiny target.
    enum Drafter {
        case head(any MTPDrafterModel)
        case model(any LanguageModel)

        var module: Module {
            switch self {
            case .head(let head): head
            case .model(let model): model
            }
        }
    }

    /// Runs a reply of `model` to its end, and throws its error.
    private static func reply(
        of model: any LanguageModel, drafter: Drafter? = nil, parameters: GenerateParameters
    ) async throws {
        let processor = TestInputProcessor()
        let context = ModelContext(
            configuration: processor.configuration, model: model, processor: processor,
            tokenizer: processor.tokenizer)
        let input = LMInput(tokens: MLXArray(TinyShardCheckpoint.prompt.map(Int32.init)))
        let stream =
            switch drafter {
            case .head(let head):
                try generateTokens(
                    input: input, parameters: parameters, context: context, mtpDrafter: head,
                    blockSize: 3)
            case .model(let model):
                try generateTokens(
                    input: input, parameters: parameters, context: context, draftModel: model)
            case nil:
                try generateTokens(input: input, parameters: parameters, context: context)
            }
        if let failure = try await Qwen35MTPFixture.collect(stream).info.failure { throw failure }
    }

    @Test("a reply", arguments: RemoteModelExecutor.shardableModelFamilies.sorted())
    func aReplyThrows(family: String) async throws {
        let model = try await TinyShardCheckpoint.makeModel(of: family)

        let failed = await Self.parametersThatFail(in: model) {
            try await Self.reply(
                of: model, parameters: GenerateParameters(maxTokens: 2, temperature: 0))
        }

        #expect(!failed.isEmpty)
    }

    /// The kinds of drafting of ``Drafter``, each with a tiny target.
    enum Drafting: CaseIterable {
        case multiTokenHead, dflash2, draftModel

        func pair() async throws -> (target: any LanguageModel, drafter: Drafter) {
            switch self {
            case .multiTokenHead:
                let fixture = try Qwen35MTPFixture()
                return (fixture.target, .head(fixture.drafter))
            case .dflash2:
                let json = TinyDFlash2Draft.json(
                    hiddenSize: try Qwen4ExpTinyFixture.configuration().textConfiguration
                        .hiddenSize,
                    targetLayers: nil, taps: Qwen4ExpDFlash2Tests.taps, isCausal: true)
                return (
                    try await Qwen4ExpTinyFixture.loadModel(),
                    .head(try TinyDFlash2Draft.model(json))
                )
            case .draftModel:
                // A cache of attention alone, which can drop a rejected draft.
                return (
                    ScopedModel.makeModel().model, .model(ScopedModel.makeModel().model)
                )
            }
        }
    }

    /// How a round decides which drafts it keeps.
    enum Check: CaseIterable {
        case greedy, match, rejection, rejectionWithFiltersAndPenalty

        var parameters: GenerateParameters {
            var parameters = GenerateParameters(maxTokens: 8, temperature: self == .greedy ? 0 : 1)
            switch self {
            case .greedy, .match: break
            case .rejection: parameters.mtpSampledVerification = .rejectionSampling
            case .rejectionWithFiltersAndPenalty:
                parameters.mtpSampledVerification = .rejectionSampling
                parameters.topP = 0.9
                parameters.topK = 4
                parameters.repetitionPenalty = 1.1
            }
            return parameters
        }
    }

    @Test(
        "a drafted reply, for a weight of the target and of the drafter",
        arguments: Drafting.allCases, Check.allCases)
    func aDraftedReplyThrows(drafting: Drafting, check: Check) async throws {
        let (target, drafter) = try await drafting.pair()

        for model in [target, drafter.module] {
            let failed = await Self.parametersThatFail(in: model) {
                try await Self.reply(
                    of: target, drafter: drafter, parameters: check.parameters)
            }
            #expect(!failed.isEmpty)
        }
    }

    /// A tiny text encoder.
    private static func encoder() throws -> EmbedderModelContext {
        let configuration = try JSONDecoder().decode(
            BertConfiguration.self,
            from: Data(
                #"""
                {"model_type": "bert", "vocab_size": 128, "hidden_size": 8, "num_attention_heads": 2,
                 "intermediate_size": 16, "num_hidden_layers": 2, "type_vocab_size": 1,
                 "max_position_embeddings": 32, "pad_token_id": 0}
                """#.utf8))
        return EmbedderModelContext(
            configuration: ModelConfiguration(id: "test/encoder"), model: BertModel(configuration),
            tokenizer: TestInputProcessor().tokenizer, pooling: Pooling(strategy: .mean))
    }

    /// The embedding of a short text in `container`.
    private static func embed(in container: EmbedderModelContainer) async throws -> [Float] {
        try await container.perform { context in
            let output = context.model(
                MLXArray([1, 2, 3] as [Int32], [1, 3]), positionIds: nil, tokenTypeIds: nil,
                attentionMask: MLXArray.ones([1, 3]))
            return context.pooling(output, normalize: true).asArray(Float.self)
        }
    }

    @Test("an embedding, and the reranker over it")
    func anEmbeddingAndARerankThrow() async throws {
        let context = try Self.encoder()
        let model = context.model
        let container = EmbedderModelContainer(context: context)
        let reranker = RerankerContainer(modelID: "test", scoreKind: .logit) { _, documents, _, _ in
            let vector = try await Self.embed(in: container)
            return documents.map { _ in Double(vector[0]) }
        }

        let failed = await Self.parametersThatFail(in: model) {
            _ = try await Self.embed(in: container)
        }
        let unranked = await Self.parametersThatFail(in: model) {
            _ = try await reranker.rerank(query: "a", documents: ["b"])
        }

        #expect(!failed.isEmpty)
        #expect(unranked == failed)
    }

    /// The result of an operation on arrays whose shapes do not fit.
    private static func failingValue() -> Double {
        Double((MLXArray.ones([2]) + MLXArray.ones([3])).asArray(Float.self)[0])
    }

    @Test("a rerank, a decision and the preparation of an input, when the operation itself fails")
    func theOtherContainersThrow() async throws {
        let reranker = RerankerContainer(modelID: "test", scoreKind: .logit) { _, _, _, _ in
            [Self.failingValue()]
        }
        await #expect(throws: MLXError.self) {
            try await reranker.rerank(query: "a", documents: ["b"])
        }
        let decider = DecisionContainer(
            modelID: "test", capabilities: .init(questionKinds: [.bool], media: [])
        ) { _, _ in
            DecisionProbabilities(probabilities: [[Self.failingValue(), 1]], inputTokens: 1)
        }
        await #expect(throws: MLXError.self) {
            try await decider.predict(state: "a", questions: ["b": .bool("c")])
        }
        var context = ScopedModel.makeModel()
        context.processor = FailingProcessor()
        let container = ModelContainer(context: context)
        await #expect(throws: MLXError.self) {
            _ = try await container.prepare(input: UserInput(prompt: "a"))
        }
        await #expect(throws: MLXError.self) {
            try await container.perform { _ in Self.failingValue() }
        }
    }

    private enum ScopedModel: ChatSessionFixtures {}

    /// A processor whose arrays do not fit, such as those of a broken image.
    private struct FailingProcessor: UserInputProcessor {
        func prepare(input: UserInput) async throws -> LMInput {
            LMInput(tokens: MLXArray.ones([2]) + MLXArray.ones([3]))
        }
    }
}
