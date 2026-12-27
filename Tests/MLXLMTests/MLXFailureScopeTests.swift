// Copyright © 2026 Apple Inc.

import MLX
import MLXLMTestSupport
import Testing

@testable import MLXLMCommon

/// An MLX error during a generation is an error of that reply, and does not end the process.
///
/// Without a scope MLX ends the process, thus a missing scope stops this whole test bundle.
@Suite("An MLX error is an error of the reply")
struct MLXFailureScopeTests: ChatSessionFixtures {

    /// An error that a body throws after an MLX error.
    private struct LaterError: Error {}

    /// A model whose forward pass `failingPass` fails.
    private static func faultyModel(failingPass: Int) -> ModelContext {
        var context = makeModel()
        context.model = FaultyLanguageModel(
            wrapping: context.model, failingPass: failingPass)
        return context
    }

    @Test(
        "a scope throws the first MLX error in place of a later error")
    func aScopeThrowsTheFirstMLXError() async {
        #expect(throws: MLXError.self) {
            try MLXFailureScope.run {
                // The operation itself fails.
                _ = MLXArray(0 as Float).reshaped([2])
                throw LaterError()
            }
        }
        await #expect(throws: MLXError.self) {
            try await MLXFailureScope.run {
                await Task { eval(MLXFault.failingEvaluation(of: MLXArray(0 as Float))) }.value
                throw LaterError()
            }
        }
        #expect(MLXFailureScope.failure == nil)
    }

    @Test("a scope without an MLX error keeps the outcome of its body")
    func aScopeKeepsTheOutcome() throws {
        #expect(try MLXFailureScope.run { 1 } == 1)
        #expect(throws: LaterError.self) { try MLXFailureScope.run { throw LaterError() } }
    }

    /// The decode paths of the public streams.
    enum Decoding: CaseIterable {
        case plain, drafted
    }

    /// Decodes with a target whose forward pass `failingPass` fails.
    ///
    /// - Returns: The completion information of the stream.
    /// - Throws: The error of the prefill.
    private static func completion(
        _ decoding: Decoding, failingPass: Int
    ) async throws -> GenerateCompletionInfo? {
        let context = faultyModel(failingPass: failingPass)
        let input = LMInput(tokens: MLXArray([1, 2, 3] as [Int32]))
        let parameters = GenerateParameters(maxTokens: 20, temperature: 0)
        let stream =
            switch decoding {
            case .plain:
                try generate(input: input, parameters: parameters, context: context)
            case .drafted:
                try generate(
                    input: input, parameters: parameters, context: context,
                    draftModel: makeModel().model, numDraftTokens: 2)
            }
        var info: GenerateCompletionInfo?
        for await event in stream { info = event.info ?? info }
        return info
    }

    @Test("an MLX error in the prefill is thrown before the stream starts")
    func aPrefillErrorIsThrown() async {
        await #expect(throws: MLXError.self) {
            try await Self.completion(.plain, failingPass: 0)
        }
    }

    @Test(
        "an MLX error in decode ends the stream and is in its completion info",
        arguments: Decoding.allCases)
    func aDecodeErrorEndsTheStream(decoding: Decoding) async throws {
        let info = try #require(try await Self.completion(decoding, failingPass: 3))

        #expect(info.stopReason == .failed)
        #expect(info.failure != nil)
    }

    @Test(
        "a chat session throws an MLX error, and its next reply starts from the transcript")
    func aChatSessionRecoversFromAnMLXError() async throws {
        let parameters = GenerateParameters(maxTokens: 6, temperature: 0)
        // The first reply needs no more than one pass for each token and one for the prompt.
        let session = ChatSession(
            Self.faultyModel(failingPass: 9), generateParameters: parameters)
        _ = try await session.respond(to: "first")

        await #expect(throws: MLXError.self) { try await session.respond(to: "second") }

        var info: GenerateCompletionInfo?
        for try await event in session.streamDetails(to: "third") { info = event.info ?? info }
        #expect(info?.failure == nil)
        #expect(info?.cachedPromptTokenCount == 0)
    }
}
