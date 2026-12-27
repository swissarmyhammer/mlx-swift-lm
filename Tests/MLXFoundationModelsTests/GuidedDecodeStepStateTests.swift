// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import MLX
import MLXLMTestSupport
import Testing

@testable import MLXFoundationModels
@testable import MLXGuidedGeneration
@testable import MLXLMCommon

/// A decode under a grammar evaluates the state that the caches of its target keep with each step,
/// as a decode of text does, and a session never keeps an open graph.
///
/// Without it the state holds the arrays of each forward of the answer, and the prompt cache keeps
/// them for each session: after about 90 short sessions of Qwen4 Metal had no more buffers for the
/// process.
@Suite(.serialized)
struct GuidedDecodeStepStateTests {

    private static let prompt = [3, 14, 15, 9, 2, 6, 5, 35]

    /// Plain decoding, one draft, and chains of three drafts.
    private static let blockSizes: [Int?] = [nil, 2, 4]

    /// The most tokens one decision feeds: a decided token, then the longest text that the schema
    /// forces. Plain decoding feeds them one forward each, and evaluates after the last.
    private static let longestFeed = 1 + #","conclusion":""#.count

    @Test(arguments: blockSizes)
    func eachStepEvaluatesTheStateThatNoTokenReads(blockSize: Int?) throws {
        let fixture = try Qwen35MTPFixture(drafter: .independent)
        let unread = UnreadStateCache()
        let caches = try fixture.target.newCache(parameters: nil).map { cache in
            cache is KVCacheSimple ? unread : cache
        }

        let run = try GuidedFixtureRun.generate(
            schema: GuidedFixtureSchema.unbounded.json, prompt: Self.prompt, fixture: fixture,
            blockSize: blockSize,
            carried: GuidedCarriedCache(cache: caches, state: nil, drafterContinuation: nil))

        let counted = try #require(run.generated).countedTokens.count
        #expect(counted > 2 * Self.longestFeed)
        #expect(unread.offset > Self.prompt.count)
        #expect(unread.unread.longestOpenChain <= Self.longestFeed)
        #expect(unread.unread.isSettled)
    }
}

#endif
