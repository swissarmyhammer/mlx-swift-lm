// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMCommon
import Testing

@testable import MLXFoundationModels

/// Each `respond` call reports the seconds of its prefill, and the seconds of its grammar setup
/// when it has a grammar, in the metadata of its response entry.
///
/// These calls run the executor over a scripted model. No weights are needed. The keys are
/// spelled here as the consumers of the metadata read them.
@Suite("A call reports its prefill time and its grammar setup time")
struct RespondStepTimesMetadataTests {

    /// The issue a test records on a system that has no executor.
    private static let unsupportedSystem: Comment =
        "The executor needs iOS 27, macOS 27 or visionOS 27."

    /// The metadata key of the prefill time, in seconds.
    private static let prefillDurationKey = "prefillDuration"

    /// The metadata key of the grammar setup time, in seconds.
    private static let grammarSetupDurationKey = "grammarSetupDuration"

    /// The metadata key of the model identifier, which the call sends before it generates.
    private static let modelIDKey = "modelID"

    /// A JSON string, which a string schema accepts: the text of a schema call.
    private static let jsonString = "\"A\""

    @Test("a plain call reports its prefill time")
    func aPlainCallReportsItsPrefillTime() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            let metadata = try await Self.metadata(ofCallWithSchema: nil)

            #expect(metadata[Self.prefillDurationKey] is Double)
        } else {
            Issue.record(Self.unsupportedSystem)
        }
    }

    @Test("a plain call reports no grammar setup time")
    func aPlainCallReportsNoGrammarSetupTime() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            let metadata = try await Self.metadata(ofCallWithSchema: nil)

            #expect(metadata[Self.grammarSetupDurationKey] == nil)
        } else {
            Issue.record(Self.unsupportedSystem)
        }
    }

    @Test("a schema call reports its grammar setup time")
    func aSchemaCallReportsItsGrammarSetupTime() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            let metadata = try await Self.metadata(ofCallWithSchema: String.generationSchema)

            #expect(metadata[Self.grammarSetupDurationKey] is Double)
        } else {
            Issue.record(Self.unsupportedSystem)
        }
    }

    @Test("a schema call reports its prefill time")
    func aSchemaCallReportsItsPrefillTime() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            let metadata = try await Self.metadata(ofCallWithSchema: String.generationSchema)

            #expect(metadata[Self.prefillDurationKey] is Double)
        } else {
            Issue.record(Self.unsupportedSystem)
        }
    }

    @Test("the response entry of a session turn carries the prefill time")
    func theResponseEntryCarriesThePrefillTime() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            let metadata = try await Self.responseEntryMetadataOfOneTurn()

            #expect(metadata[Self.prefillDurationKey] != nil)
        } else {
            Issue.record(Self.unsupportedSystem)
        }
    }

    /// The SDK replaces the metadata of a response entry with each metadata event, thus the
    /// event of the step times carries the keys the call sent before it.
    @Test("the response entry of a session turn keeps the model identifier beside the prefill time")
    func theResponseEntryKeepsTheModelIdentifier() async throws {
        if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
            let metadata = try await Self.responseEntryMetadataOfOneTurn()

            #expect(metadata[Self.modelIDKey] != nil)
        } else {
            Issue.record(Self.unsupportedSystem)
        }
    }

    /// Runs one turn of a new session over a new scripted model, and gives the metadata of the
    /// response entry of its transcript.
    ///
    /// - Returns: The metadata of the response entry.
    /// - Throws: The error of the turn, or of a transcript with no response entry.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func responseEntryMetadataOfOneTurn() async throws -> [String: GeneratedContent]
    {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let session = LanguageModelSession(
            model: ScriptedSessionModel.make(
                weights: weights, scripts: [ScriptedSessionModel.scriptedResponse]))
        let store = PromptCacheTestStore.withoutWrites(folderNamed: "\(Self.self)")
        _ = try await ExecutorPromptCacheStore.$current.withValue(store) {
            try await session.respond(to: "first turn")
        }
        let response = session.transcript.compactMap { entry -> Transcript.Response? in
            guard case .response(let response) = entry else { return nil }
            return response
        }.last
        return try #require(response).metadata
    }

    /// Runs one call of a new scripted model, and gives the response metadata it sent.
    ///
    /// - Parameter schema: The schema of a schema call, or nil for a plain call.
    /// - Returns: The metadata of the call.
    /// - Throws: The error of the executor.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func metadata(
        ofCallWithSchema schema: GenerationSchema?
    ) async throws -> [String: any Sendable] {
        let weights = try makeScriptedWeightsDirectory()
        defer { try? FileManager.default.removeItem(at: weights) }
        let model = ScriptedSessionModel.make(
            weights: weights,
            scripts: [schema == nil ? ScriptedSessionModel.scriptedResponse : jsonString])
        let request = makeExecutorRequest(
            transcript: ScriptedSessionModel.transcript(firstEntryID: UUID().uuidString),
            schema: schema)
        let store = PromptCacheTestStore.withoutWrites(folderNamed: "\(Self.self)")
        return try await ScriptedExecutorPass.respond(to: request, model: model, inside: store)
            .metadata
    }
}

#endif  // FoundationModelsIntegration
