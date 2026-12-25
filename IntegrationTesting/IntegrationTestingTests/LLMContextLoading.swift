// Copyright © 2026 Apple Inc.

import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

/// The text model of `configuration`, which the suites of one test run share.
func loadLLMContext(_ configuration: ModelConfiguration) async throws -> ModelContext {
    try await TestModelManager.shared.load(
        TestModelManager.key("llm-context", configuration)
    ) {
        try await LLMModelFactory.shared.load(
            from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
            configuration: configuration)
    }
}
