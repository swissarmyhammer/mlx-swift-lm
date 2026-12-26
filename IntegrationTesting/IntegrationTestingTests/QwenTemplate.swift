// Copyright © 2026 Apple Inc.
//
// The chat templates of the Qwen generations, as the template suites render them: a pinned
// tokenizer, the template the model of that generation renders with, and no weights.

import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLXHuggingFace
import MLXLMCommon
import Testing
import Tokenizers

@testable import MLXLLM

/// A Qwen generation whose real chat template a suite renders.
enum QwenTemplate: Sendable, CaseIterable {
    case qwen35, qwen36, qwen4

    /// The files of a tokenizer and its chat template.
    private static let filePatterns = ["*.json", "*.jinja", "*.txt"]

    /// The checkpoint that ships the tokenizer.
    var checkpoint: ModelConfiguration {
        switch self {
        case .qwen35: qwen35NineBillionFourBit
        case .qwen36:
            ModelConfiguration(
                id: "mlx-community/Qwen3.6-27B-4bit",
                revision: "c000ac2c2057d94be3fa931000c31723aac53282")
        case .qwen4: qwen4MoEFourBit
        }
    }

    /// How the template writes a think block.
    var format: QwenThinkFormat {
        switch self {
        case .qwen35, .qwen36: .qwen35
        case .qwen4: .qwen4
        }
    }

    /// The tokenizer of the checkpoint, with the chat template its model renders with: Qwen4
    /// renders with ``Qwen4ChatTemplate``, and the others with the template they ship.
    func tokenizer() async throws -> any MLXLMCommon.Tokenizer {
        let downloader: any Downloader = #hubDownloader()
        let loader: any TokenizerLoader = #huggingFaceTokenizerLoader()
        let shipped = try await loader.load(
            from: downloader.download(
                id: checkpoint.name, revision: checkpoint.pinnedRevision,
                matching: Self.filePatterns, useLatest: false, progressHandler: { _ in }))
        return self == .qwen4
            ? ChatTemplateOverrideTokenizer(
                wrapping: shipped, chatTemplate: Qwen4ChatTemplate.source)
            : shipped
    }
}
