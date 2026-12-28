// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import Testing

/// A named prompt of the `qwen4_dflash2` example of inferrax (github.com/erfanzar/inferrax).
struct Qwen4Workload: Sendable, CustomTestStringConvertible {
    /// The kind of text the prompt asks for.
    let name: String
    /// The user message.
    let text: String

    var testDescription: String { name }

    /// The checkpoint to give the inferrax example, which reads none with an MTP head. Our other
    /// suites load ``qwen4MoEOQ4eMTP``.
    static let inferraxCheckpoint = qwen4MoEFourBit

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

    /// Two prompts for code and two for chat which no draft setting was chosen on.
    static let heldOut = [
        Qwen4Workload(
            name: "code cache",
            text: "Write a Swift actor that caches values by key, drops the least recently used "
                + "one above a size limit, and never loads one key twice at the same time. Add "
                + "tests."),
        Qwen4Workload(
            name: "code query",
            text: "A table orders(id, customer_id, placed_at, total) has 50 million rows. Write "
                + "the PostgreSQL query for the ten customers whose spending grew most from one "
                + "month to the next, then the indexes that make it fast."),
        Qwen4Workload(
            name: "chat move",
            text: "My sister just moved to a new city for work and sounds lonely on the phone. "
                + "What can I do for her from far away, without making her feel watched?"),
        Qwen4Workload(
            name: "chat garden",
            text: "We have a small balcony that gets sun until noon. Which herbs and vegetables "
                + "should a beginner grow there, and what do people usually do wrong?"),
    ]

    /// The characters of source code before the question of ``longCode``: about 8,000 tokens.
    private static let longCodeCharacters = 30_000

    /// A question about a long text, as an agent turn has it.
    static let longCode: Qwen4Workload = {
        guard let sources = try? sources() else {
            preconditionFailure("the sources of this folder are where they were compiled from")
        }
        return Qwen4Workload(
            name: "long code",
            text: sources.prefix(longCodeCharacters)
                + "\n\nExplain what each of these Swift files measures, then write a shorter "
                + "version of the first function.")
    }()

    /// The sources of this folder, one text of code and prose, in name order.
    static func sources() throws -> String {
        let folder = URL(filePath: #filePath).deletingLastPathComponent()
        return try FileManager.default.contentsOfDirectory(
            at: folder, includingPropertiesForKeys: nil
        )
        .filter { $0.pathExtension == "swift" }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
        .map { try String(contentsOf: $0, encoding: .utf8) }
        .joined(separator: "\n")
    }

    /// The prompts of the accuracy suite: ``all``, and other kinds of text, for a mean that one
    /// text does not set.
    static let accuracy =
        all + [
            Qwen4Workload(
                name: "story",
                text: "Write a short story about a lighthouse keeper who finds a letter in a "
                    + "bottle that is addressed to them."),
            Qwen4Workload(
                name: "math",
                text: "A tank fills in 6 hours through one pipe and in 4 hours through another, "
                    + "and a drain empties it in 12 hours. How long does it take to fill with all "
                    + "three open? Then prove the general formula."),
            Qwen4Workload(
                name: "history",
                text: "Explain the causes of the fall of the Western Roman Empire, and what "
                    + "historians disagree about."),
            Qwen4Workload(
                name: "french",
                text: "Écris une lettre à un ami pour lui raconter un voyage en train à travers "
                    + "les Alpes."),
            Qwen4Workload(
                name: "table",
                text: "Give a JSON array of ten countries with the fields name, capital, "
                    + "population and area, then the same data as a Markdown table."),
            Qwen4Workload(
                name: "biology",
                text: "How does a cell copy its DNA before it divides, and how does it repair the "
                    + "errors it makes?"),
        ]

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
