// Copyright © 2026 Apple Inc.

import MLXLMTestSupport

@testable import MLXLMCommon

extension PromptCacheState {

    /// A cache whose timeline agrees with its ledger: it processed every cached token, and its
    /// main cache is aligned.
    ///
    /// Shared by the rule suites `CommittedTurnThinkBlockTests`, `CommittedTurnEditTests` and
    /// `InklingCommittedTurnRuleTests`.
    ///
    /// - Parameters:
    ///   - cached: the tokens of the ledger.
    ///   - previousRender: the render of the turn that wrote the ledger.
    ///   - writtenTurn: what the model said in that turn.
    /// - Returns: the state of the cache.
    static func aligned(
        _ cached: [Int], previousRender: [Int], writtenTurn: CommittedTurn? = .unchanged
    ) -> PromptCacheState {
        PromptCacheState(
            cachedTokens: cached, previousRenderTokens: previousRender,
            writtenTurn: writtenTurn,
            processedTokenCount: cached.count, mainCacheIsAligned: true)
    }
}
