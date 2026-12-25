// Copyright © 2026 Apple Inc.

import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Testing
import Tokenizers

/// The NemoChonk checkpoint of our suites, and a named prompt for its speed.
struct NemoChonkWorkload: Sendable, CustomTestStringConvertible {
    /// The kind of text the prompt asks for.
    let name: String
    /// The user message.
    let text: String

    var testDescription: String { name }

    /// NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano Preview), oQ4e with its MTP head, pinned.
    static let checkpoint = ModelConfiguration(
        id: "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        revision: "764746fac552478b10594a3bd6989e3b6e26b608")

    /// The Mistral 5 prompt of `benchmarks/compare.py` in inferrax
    /// (github.com/erfanzar/inferrax).
    static let code = NemoChonkWorkload(
        name: "code",
        text: "Write a fast, clean Python implementation of Dijkstra shortest path using heapq, "
            + "explain its time and space complexity, and include a concise example.")

    static let chat = NemoChonkWorkload(name: "chat", text: Qwen4Workload.chat.text)

    static let all = [code, chat]

    /// `<s>` and `[INST]`, as inferrax opens the prompt.
    private static let promptPrefix = [1, 3]

    /// `[/INST]`.
    private static let promptSuffix = [4]

    /// The token ids inferrax gives its engine for this workload.
    func promptTokens(_ tokenizer: any MLXLMCommon.Tokenizer) -> [Int] {
        Self.promptPrefix + tokenizer.encode(text: text, addSpecialTokens: false)
            + Self.promptSuffix
    }

    /// The model of ``checkpoint`` and the drafter from its MTP head, loaded together: the model
    /// manager keeps one value in memory, and a second copy of the 55 GiB model does not fit.
    static func loadWithDrafter() async throws -> (target: ModelContext, drafter: MTPDrafterContext)
    {
        try await TestModelManager.shared.load(
            TestModelManager.key("llm-context", checkpoint) + "+mtp"
        ) {
            await MistralLarge5MTPRegistration.register()
            let target = try await LLMModelFactory.shared.load(
                from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
                configuration: checkpoint)
            let drafter = try await MTPDrafterModelFactory.shared.load(
                from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
                configuration: checkpoint)
            return (target, drafter)
        }
    }
}
