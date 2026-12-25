// Copyright © 2026 Apple Inc.

import MLXLMCommon
import Testing

/// A named prompt of the `qwen4_dflash2` example of inferrax (github.com/erfanzar/inferrax).
struct Qwen4Workload: Sendable, CustomTestStringConvertible {
    /// The kind of text the prompt asks for.
    let name: String
    /// The user message.
    let text: String

    var testDescription: String { name }

    /// The checkpoint our suites load, and the one to give the inferrax example.
    static let checkpoint = ModelConfiguration(
        id: "lmstudio-community/Qwen4-35B-A3B-MLX-4bit",
        revision: "6a3a6ed7b4200b658fb10b690d869272e93cb598")

    static let code = Qwen4Workload(
        name: "code",
        text: "Write a Python function that merges two sorted lists and explain its time "
            + "complexity.\n\n```python\n")

    static let chat = Qwen4Workload(
        name: "chat",
        text: "I keep putting off difficult tasks until the last minute. How can I change "
            + "this habit without planning every hour of my day? Give an example for "
            + "tomorrow morning.")

    static let all = [code, chat]

    /// The system turn and the start of the user turn, as the inferrax example writes them.
    private static let promptPrefix = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198,
    ]

    /// The end of the user turn and an assistant turn that opens its reasoning.
    private static let promptSuffix = [248046, 198, 248045, 74455, 198, 248068]

    /// The token ids the inferrax example gives its engine for this workload.
    func promptTokens(_ tokenizer: any Tokenizer) -> [Int] {
        Self.promptPrefix + tokenizer.encode(text: text, addSpecialTokens: false)
            + Self.promptSuffix
    }
}
