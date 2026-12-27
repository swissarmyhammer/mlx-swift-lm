// Copyright © 2026 Apple Inc.

import MLX
import MLXLMTestSupport
import XCTest

@testable import MLXLMCommon

// XCTest, not Swift Testing: the check reads the process-wide peak, and XCTest runs its tests one
// after the other.
final class Qwen35MTPPrefillMemoryTests: XCTestCase {

    /// The prompt tokens: enough that the prefill in one forward needs far more memory.
    private let promptLength = 4096

    /// The seed of the prompt tokens.
    private let promptSeed: UInt64 = 7

    func testAChunkedPrefillOfALongPromptPeaksLowerThanOneForward() throws {
        let fixture = try Qwen35MTPFixture()
        let prompt = seededTokens(
            promptLength, vocabularySize: Qwen35MTPFixture.vocabularySize, seed: promptSeed)

        let unchunked = try peakMemory(
            fixture, prompt: prompt, prefill: .init(chunking: .unchunked))
        let chunked = try peakMemory(fixture, prompt: prompt, prefill: .init(stepSize: 512))

        XCTAssertLessThan(chunked, unchunked)
    }

    /// The peak memory of an MTP prefill of `prompt`, with the drafter state it builds.
    private func peakMemory(
        _ fixture: Qwen35MTPFixture, prompt: MLXArray, prefill: PrefillParameters
    ) throws -> Int {
        var parameters = GenerateParameters(maxTokens: 1, temperature: 0)
        parameters.prefill = prefill
        Memory.clearCache()
        Memory.peakMemory = 0
        let iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: prompt), mainModel: fixture.target, drafter: fixture.drafter,
            parameters: parameters, blockSize: Qwen35MTPFixture.blockSize)
        eval(try XCTUnwrap(iterator.drafterState).cache.flatMap(\.state))
        return Memory.peakMemory
    }
}
