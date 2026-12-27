// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLX
import MLXLMCommon
import Testing

@testable import MLXFoundationModels

/// A reply for which the GPU has no memory or no more buffers frees the caches of the other
/// sessions and runs once more.
@Suite("A reply that finds no GPU memory frees the prompt cache and tries again")
struct OutOfMemoryReplyTests: PromptCacheSpoolFixtures {

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private typealias Fixture = CheckedInNothingSession

    private static let other = "another-session"

    /// Keeps the cache of another session in the store of `session`.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func keepAnotherSession(beside session: Fixture) async -> ExecutorPromptCacheKey {
        let key = PromptCacheTestKey.make(
            modelID: session.key.modelID, sessionID: .init(Self.other))
        await session.store.checkIn(key, Self.entry())
        return key
    }

    @Test("a reply that sent nothing yet is made on the second try, in the same entry")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func aReplyThatSentNothingIsMadeOnTheSecondTry() async throws {
        let session = try await Fixture.make(
            laterScripts: [
                ScriptedLanguageModel.outOfMemoryCharacter, ScriptedSessionModel.scriptedResponse,
            ],
            budget: Fixture.memoryBudgetBytes)
        defer { session.remove() }
        let other = await keepAnotherSession(beside: session)

        let reply = try await session.respond(turns: Fixture.laterTurnCount)

        #expect(reply.responseText == ScriptedSessionModel.scriptedResponse)
        #expect(reply.responseEntryIDs.count == 1)
        #expect(reply.reusedTokenCount == 0)
        #expect(await session.store.peek(other) == nil)
        #expect(await session.store.diskByteCount == 0, "A write needs memory too.")
        #expect(await session.store.peek(session.key) != nil)
    }

    @Test("a reply that sent text throws the error, and the next reply is made")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func aReplyThatSentTextThrows() async throws {
        let session = try await Fixture.make(
            laterScripts: [
                "AB" + ScriptedLanguageModel.outOfMemoryCharacter,
                ScriptedSessionModel.scriptedResponse,
            ],
            budget: Fixture.memoryBudgetBytes)
        defer { session.remove() }
        let other = await keepAnotherSession(beside: session)

        await #expect(throws: MLXError.self) {
            try await session.respond(turns: Fixture.laterTurnCount)
        }
        #expect(await session.store.peek(other) == nil)

        let next = try await session.respond(turns: Fixture.nextTurnCount)
        #expect(next.responseText == ScriptedSessionModel.scriptedResponse)
    }

    @Test("a second try that finds no memory either throws the error")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func aSecondTryIsTheLast() async throws {
        let session = try await Fixture.make(
            laterScripts: [
                ScriptedLanguageModel.outOfMemoryCharacter,
                ScriptedLanguageModel.outOfMemoryCharacter, ScriptedSessionModel.scriptedResponse,
            ],
            budget: Fixture.memoryBudgetBytes)
        defer { session.remove() }

        await #expect(throws: MLXError.self) {
            try await session.respond(turns: Fixture.laterTurnCount)
        }
    }

    @Test("another MLX error is no reason to free the caches or to try again")
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func anotherErrorFreesNothing() async throws {
        let session = try await Fixture.make(
            laterScripts: [
                ScriptedLanguageModel.faultCharacter, ScriptedSessionModel.scriptedResponse,
            ],
            budget: Fixture.memoryBudgetBytes)
        defer { session.remove() }
        let other = await keepAnotherSession(beside: session)

        await #expect(throws: MLXError.self) {
            try await session.respond(turns: Fixture.laterTurnCount)
        }
        #expect(await session.store.peek(other) != nil)
    }
}

#endif
