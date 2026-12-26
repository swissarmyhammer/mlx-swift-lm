// Copyright © 2026 Apple Inc.
//
// Qwen4-35B-A3B-affine8-mtp and the MTP head in its own checkpoint, as the FoundationModels MTP
// suites load them.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import HuggingFace
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Testing
import Tokenizers

@testable import MLXFoundationModels

/// Qwen4-35B-A3B-affine8-mtp as a FoundationModels language model, with its MTP head or without
/// it.
enum Qwen4MTPModel {

    /// The checkpoint, which holds the target and the MTP head that drafts for it.
    static let checkpoint = qwen4MoEAffine8MTP

    /// Whether the checkpoint and its tokenizer are local; the suites download nothing.
    static let isLocal = checkpoint.isLocal

    /// The two best logits of one row.
    private static let topCandidateCount = 2

    /// Where MTP first parts from plain decode, as ``divergence(mtp:plain:context:)`` finds it.
    typealias Divergence = MTPDivergence

    /// Where `mtp` first parts from `plain`.
    ///
    /// - Parameters:
    ///   - mtp: The tokens MTP wrote after `context`.
    ///   - plain: The tokens plain decode wrote after `context`.
    ///   - context: The tokens both decodes followed.
    /// - Returns: The divergence, or `nil` when the two are the same.
    /// - Throws: The error of the model load.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    static func divergence(mtp: [Int], plain: [Int], context: [Int]) async throws -> Divergence? {
        try await MTPDivergence.find(mtp: mtp, plain: plain, context: context) { tokens in
            let container = try await make(speculates: false).loadContainer()
            return await container.perform { modelContext in
                MTPDivergence.topCandidates(
                    of: modelContext.model(
                        LMInput.Text(tokens: MLXArray(tokens.map(Int32.init))[.newAxis, 0...]),
                        cache: nil, state: nil
                    ).logits[0, -1])
            }
        }
    }

    /// The two best tokens of one row of logits, best first, with their log probabilities: the
    /// gap of two log probabilities of one row is the gap of their logits.
    ///
    /// - Parameter logits: The logits of one row, over the vocabulary.
    /// - Returns: The two candidates.
    static func topCandidates(of logits: MLXArray) -> [GenerateTokenLogProbability] {
        let row = logits.asType(.float32)
        let logProbabilities = row - logSumExp(row)
        let order = argSort(-logProbabilities)[..<topCandidateCount]
        return zip(order.asArray(Int.self), logProbabilities[order].asArray(Float.self))
            .map { GenerateTokenLogProbability(token: $0, logProbability: $1) }
    }

    /// Drops the reasoning protocol, so that the executor renders the plain prompt a suite can
    /// render again to read the logits of plain decode.
    struct PlainPromptResolver: ModelConfigurationResolver {
        func resolve(
            _ configuration: ModelConfiguration, for descriptor: ModelDescriptor
        ) -> ModelConfiguration {
            var resolved = configuration
            resolved.reasoningConfig = nil
            return resolved
        }
    }

    /// The target, with the MTP head or without it. Every model of the target shares the one
    /// loaded container.
    ///
    /// A model that reasons keeps the reasoning protocol of the target and declares `.reasoning`,
    /// thus each turn writes its reasoning apart from its response, and a later turn renders that
    /// reasoning inside the think block of its turn. A model that does not reason drops the
    /// protocol: the executor renders the plain prompt, and the model writes its reasoning as its
    /// response.
    ///
    /// - Parameters:
    ///   - speculates: Whether the model drafts with the MTP head.
    ///   - reasons: Whether the model keeps the reasoning protocol of the target.
    ///   - guides: Whether the model declares `.guidedGeneration`, so a schema turn decodes under
    ///     its grammar.
    ///   - callsTools: Whether the model declares `.toolCalling`.
    /// - Returns: The model.
    /// - Throws: The error of the speculative decoding configuration.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    static func make(
        speculates: Bool, reasons: Bool = false, guides: Bool = false, callsTools: Bool = false
    ) throws -> MLXLanguageModel {
        let resolver: any ModelConfigurationResolver =
            reasons ? DefaultConfigurationResolver() : PlainPromptResolver()
        return MLXLanguageModel(
            configuration: checkpoint,
            capabilities: (reasons ? [.reasoning] : []) + (guides ? [.guidedGeneration] : [])
                + (callsTools ? [.toolCalling] : []),
            configurationResolver: resolver,
            speculativeDecoding: speculates
                ? try MLXSpeculativeDecoding(
                    drafterConfiguration: checkpoint, from: #hubDownloader(),
                    using: #huggingFaceTokenizerLoader(), registration: .qwen4Exp)
                : nil,
            weightsLocation: {
                testWeightsLocation(modelID: $0, revision: checkpoint.pinnedRevision)
            },
            load: testLoad())
    }

    /// The target with its MTP head, loaded as the FoundationModels executor
    /// loads them, for a benchmark that drives the target and the drafter itself.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    struct LoadedWithDrafter {

        /// The model, which a benchmark evicts when it is done.
        let model: MLXLanguageModel

        /// The speculative decoding of the model: its block size and its confidence floor.
        let speculation: MLXSpeculativeDecoding

        /// The container of the target.
        let container: ModelContainer

        /// The container of the MTP head of the target.
        let drafter: MTPDrafterContainer

        /// Runs `body` on the target and its MTP head: inside the drafter's `perform`, then
        /// inside the target's, so the drafter model never leaves its container's isolation.
        ///
        /// - Parameter body: The work on the target's context and the drafter model.
        /// - Returns: The result of `body`.
        /// - Throws: The error of `body`.
        func perform<Value: Sendable>(
            _ body: @Sendable (ModelContext, any MTPDrafterModel) async throws -> Value
        ) async throws -> Value {
            let container = container
            return try await drafter.perform { drafterContext in
                try await container.perform(nonSendable: drafterContext.model) {
                    context, drafterModel in
                    try await body(context, drafterModel)
                }
            }
        }
    }

    /// Loads the target that reasons, and the MTP head that drafts for it.
    ///
    /// - Returns: The model, its container and its drafter.
    /// - Throws: The error of the speculative decoding configuration or of a load.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    static func loadWithDrafter() async throws -> LoadedWithDrafter {
        let model = try make(speculates: true, reasons: true)
        let speculation = try #require(model.speculativeDecoding)
        let container = try await model.loadContainer()
        let loadDrafter = await container.perform { speculation.drafterLoader(for: $0.model) }
        let drafter = try await loadDrafter(speculation.drafterConfiguration)
        return LoadedWithDrafter(
            model: model, speculation: speculation, container: container, drafter: drafter)
    }
}

extension MTPDivergence {

    /// Whether MTP wrote the second best token, within
    /// ``Qwen4MoEMTPCheckpoint/defaultNearTieLogitGap`` of the best: the divergence reads its
    /// logits from an uncached forward pass, as the measurement of that gap did.
    var mtpWroteANearTie: Bool {
        wroteSecondBest(within: Qwen4MoEMTPCheckpoint.defaultNearTieLogitGap)
    }

    /// Whether MTP wrote the best token of the uncached forward pass, thus plain decode's cached
    /// forward passes rounded the other way.
    var mtpWroteTheArgmax: Bool { wroteTheArgmax }
}

#endif
