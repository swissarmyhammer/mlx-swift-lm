// Copyright © 2026 Apple Inc.

import IntegrationTestHelpers
import Testing

extension ModelLoadingSuite {
    @Suite(.serialized) struct QwenReasoningTemplateIntegrationTests {}
}

extension ModelLoadingSuite.QwenReasoningTemplateIntegrationTests {
    // Qwen4 needs reasoning_content; Qwen 3.6 also extracts reasoning from content.
    // Check the fix against both pinned templates to preserve Qwen 3.6's rendered tokens.
    @Test(arguments: [QwenTemplate.qwen36, .qwen4])
    func importedHistoryUsesTheProductionTemplate(template: QwenTemplate) async throws {
        try await QwenReasoningTemplateTests.importedHistory(
            tokenizer: template.tokenizer(), format: template.format,
            supportsInlineReasoning: template == .qwen36)
    }

    // The levels that the template of Qwen4 accepts. The other two templates read no level.
    @Test(
        arguments: [
            (QwenTemplate.qwen35, nil), (.qwen36, nil), (.qwen4, nil), (.qwen4, "xhigh"),
            (.qwen4, "high"), (.qwen4, "low"),
        ] as [(QwenTemplate, String?)])
    func thinkingOffChangesOnlyTheEndOfThePrompt(
        template: QwenTemplate, effort: String?
    ) async throws {
        try await QwenReasoningTemplateTests.thinkingOffChangesOnlyTheEnd(
            tokenizer: template.tokenizer(), format: template.format, effort: effort)
    }

    @Test(arguments: QwenReasoningTemplateTests.Continuation.allCases)
    func liveHybridSessionUsesOnlyMatchingTokens(
        variant: QwenReasoningTemplateTests.Continuation
    ) async throws {
        try await QwenReasoningTemplateTests.liveContinuation(
            tokenizer: QwenTemplate.qwen4.tokenizer(), format: QwenTemplate.qwen4.format,
            variant: variant)
    }
}
