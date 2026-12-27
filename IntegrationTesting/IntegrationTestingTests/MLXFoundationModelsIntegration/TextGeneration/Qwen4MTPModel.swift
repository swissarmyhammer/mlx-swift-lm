// Copyright © 2026 Apple Inc.
//
// Qwen4-35B-A3B-oQ4e-mtp and the MTP head in its own checkpoint, as the FoundationModels MTP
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

/// Qwen4-35B-A3B-oQ4e-mtp as a FoundationModels language model, with its MTP head or without
/// it.
enum Qwen4MTPModel {

    /// The checkpoint, which holds the target and the MTP head that drafts for it.
    static let checkpoint = qwen4MoEOQ4eMTP

    /// Whether the checkpoint and its tokenizer are local; the suites download nothing.
    static let isLocal = checkpoint.isLocal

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
    ///   - blockSize: The tokens of a round, or `nil` for the default block of the head.
    /// - Returns: The model.
    /// - Throws: The error of the speculative decoding configuration.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    static func make(
        speculates: Bool, reasons: Bool = false, guides: Bool = false, callsTools: Bool = false,
        blockSize: Int? = nil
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
                    using: #huggingFaceTokenizerLoader(), registration: .qwen4Exp,
                    blockSize: blockSize)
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
        let loadDrafter = try await container.perform { speculation.drafterLoader(for: $0.model) }
        let drafter = try await loadDrafter(speculation.drafterConfiguration)
        return LoadedWithDrafter(
            model: model, speculation: speculation, container: container, drafter: drafter)
    }
}

#endif
