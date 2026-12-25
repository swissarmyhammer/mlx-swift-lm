// Copyright © 2026 Apple Inc.

import MLX
import MLXLMTestSupport
import Testing

@testable import MLXLMCommon

/// When an MTP round gives its draft to the GPU: before the verify pass is built, or, when the
/// target shares K/V, together with it.
@Suite(.serialized)
struct MTPEarlyDraftTests {

    private static let prompt: [Int32] = [1, 2, 3]

    /// The tokens of the target: two unread rows of the prompt, then its answer.
    private static let targetTokens: [Int32] = [0, 0, 7, 7, 7, 7, 9]

    /// An iterator over mocks whose target emits shared K/V or not. The drafter reads none.
    private static func iterator(
        sharesKV: Bool, parameters: GenerateParameters
    ) throws -> (iterator: MTPSpeculativeTokenIterator, target: MockMainModel, drafter: MockDrafter)
    {
        let target = MockMainModel(nextLogitTokens: targetTokens)
        target.emitEmptySharedKVState = !sharesKV
        let drafter = MockDrafter(requiresSharedTargetKV: false)
        let iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt)), mainModel: target, drafter: drafter,
            mainCache: nil, parameters: parameters, blockSize: 4)
        return (iterator, target, drafter)
    }

    @Test(
        "The GPU has the draft when the verify starts, unless the target shares K/V",
        arguments: [false, true])
    func draftIsSubmittedBeforeTheVerify(sharesKV: Bool) throws {
        var (iterator, target, drafter) = try Self.iterator(
            sharesKV: sharesKV, parameters: GenerateParameters(maxTokens: 5, temperature: 0))
        var submitted: Bool?
        target.onForward = {
            guard let draft = drafter.lastDraft else { return }
            // This waits for the submitted work and submits none, so only a submitted draft is
            // available after it.
            Stream.defaultStream.synchronize()
            submitted = draft.isAvailable
        }

        var tokens = [Int]()
        while let token = iterator.next() { tokens.append(token) }

        #expect(tokens == [7, 7, 7, 7, 9])
        #expect(submitted == !sharesKV)
    }

    @Test("A seeded sampled decode draws the same tokens whenever its draft is submitted")
    func submissionKeepsTheSampledTokens() throws {
        // A temperature at which each token of the vocabulary has a fair chance.
        let parameters = GenerateParameters(
            maxTokens: 24, temperature: SyntheticMTPValues.selectedLogit, seed: 7)
        let streams = try [false, true].map { sharesKV in
            var iterator = try Self.iterator(sharesKV: sharesKV, parameters: parameters).iterator
            var tokens = [Int]()
            while let token = iterator.next() { tokens.append(token) }
            #expect(iterator.proposedCount > 0)
            return tokens
        }
        #expect(streams[0] == streams[1])
        #expect(Set(streams[0]).count > 2)
    }
}
