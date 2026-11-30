// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// MTP generation of the tiny `qwen4_exp` model of ``Qwen4ExpTinyFixture`` with a drafter of
/// its configuration.
@Suite("qwen4_exp MTP generation", .serialized)
struct Qwen4ExpMTPGenerationTests {
    /// The tokens each generation decodes.
    private static let generatedTokenCount = 16

    /// The tokens of a verify round: three drafts and the bonus.
    private static let blockSize = 4

    /// The prompt: more tokens than the indexer budget of the tiny model, so the target's
    /// full-attention layers and the drafter take the sparse path.
    private static let prompt: [Int32] = [1, 7, 3, 9, 2, 11, 5, 13, 4, 8, 7, 7]

    /// Greedy decoding of ``generatedTokenCount`` tokens.
    private static let parameters = GenerateParameters(
        maxTokens: generatedTokenCount, temperature: 0)

    /// Greedy decoding long enough for every count of rejected drafts of the largest block: a
    /// cycle of its rounds takes `1 + 2 + ... + mostTokens` tokens.
    private static let scriptedTokenCount = 32

    /// Greedy decoding of ``scriptedTokenCount`` tokens.
    private static let scriptedParameters = GenerateParameters(
        maxTokens: scriptedTokenCount, temperature: 0)

    /// A drafter of the tiny configuration, with random weights.
    private static func drafter() throws -> Qwen4ExpMTPDraftModel {
        Qwen4ExpMTPDraftModel(try Qwen4ExpTinyFixture.configuration())
    }

    @Test("Greedy MTP decodes the tokens of plain greedy decoding")
    func greedyMatchesPlainGreedy() async throws {
        let target = try await Qwen4ExpTinyFixture.loadModel()
        let input = LMInput(tokens: MLXArray(Self.prompt))
        var baseline = try TokenIterator(input: input, model: target, parameters: Self.parameters)
        var iterator = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: try Self.drafter(),
            parameters: Self.parameters, blockSize: Self.blockSize)

        var expected: [Int] = []
        while let token = baseline.next() { expected.append(token) }
        var output: [Int] = []
        while let token = iterator.next() { output.append(token) }

        #expect(output == expected)
    }

    @Test(
        "Greedy MTP with each count of rejected drafts decodes the tokens of plain greedy decoding",
        arguments: [2, 4, GatedDeltaDecodeKernel.mostTokens])
    func everyRejectedDraftCountMatchesPlainGreedy(blockSize: Int) async throws {
        let target = try await Qwen4ExpTinyFixture.loadModel()
        let input = LMInput(tokens: MLXArray(Self.prompt))
        var baseline = try TokenIterator(
            input: input, model: target, parameters: Self.scriptedParameters)
        var expected: [Int] = []
        while let token = baseline.next() { expected.append(token) }
        let drafter = ScriptedRejectionDrafter(
            plan: ScriptedDraftPlan(
                script: Self.prompt.map(Int.init) + expected, promptLength: Self.prompt.count,
                blockSize: blockSize, vocabularySize: target.vocabularySize))
        var iterator = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: drafter, parameters: Self.scriptedParameters,
            blockSize: blockSize)

        var output: [Int] = []
        var rejectedDraftCounts: Set<Int> = []
        var proposed = 0
        var accepted = 0
        while let token = iterator.next() {
            output.append(token)
            if iterator.proposedCount > proposed {
                rejectedDraftCounts.insert(
                    iterator.proposedCount - proposed - (iterator.acceptedCount - accepted))
            }
            proposed = iterator.proposedCount
            accepted = iterator.acceptedCount
        }

        #expect(output == expected)
        #expect(iterator.passthroughReason == nil)
        #expect(rejectedDraftCounts == Set(0 ..< blockSize))
    }

    @Test("Greedy MTP on the tiny model speculates rather than decoding plainly")
    func speculates() async throws {
        let target = try await Qwen4ExpTinyFixture.loadModel()
        var iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(Self.prompt)), mainModel: target,
            drafter: try Self.drafter(), parameters: Self.parameters, blockSize: Self.blockSize)
        while iterator.next() != nil {}

        #expect(iterator.passthroughReason == nil)
        #expect(iterator.proposedCount > 0)
        print(
            "qwen4_exp tiny MTP acceptance: \(iterator.acceptedCount)/\(iterator.proposedCount)"
                + " drafts, block \(Self.blockSize)")
    }
}
