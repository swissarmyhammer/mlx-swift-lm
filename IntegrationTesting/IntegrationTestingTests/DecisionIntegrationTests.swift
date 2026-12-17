// Copyright © 2026 Apple Inc.

import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLXHuggingFace
import MLXLMCommon
import Testing
import Tokenizers

/// Downloads d1-3B (6 GB) on its first run. Upstream gates it on
/// `MLX_RUN_DECISION_INTEGRATION`; here it runs in each run of the `IntegrationTesting` scheme.
@Suite(
    .serialized,
    .timeLimit(.minutes(20)))
struct DecisionModelIntegrationTests {
    private let downloader = #hubDownloader()
    private let tokenizerLoader = #huggingFaceTokenizerLoader()

    @Test func d1ReadmeExamples() async throws {
        try await DecisionIntegrationTests.d1(
            downloader: downloader, tokenizerLoader: tokenizerLoader)
    }

    @Test func d1StillChats() async throws {
        try await DecisionIntegrationTests.d1Chat(
            downloader: downloader, tokenizerLoader: tokenizerLoader)
    }
}
