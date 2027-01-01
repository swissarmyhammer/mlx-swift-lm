// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

/// How the chat template of a Qwen generation writes a think block, and the protocol that reads it.
public struct QwenThinkFormat: Sendable {
    /// The text that opens a think block, which also ends a generation prompt with thinking on.
    public let open: String
    /// The text between the reasoning and the answer, which the model writes too.
    public let close: String
    /// The protocol the models of the generation declare.
    public let reasoningProtocol: ReasoningConfig

    /// The closed, empty block that ends a generation prompt with thinking off.
    public var closedBlock: String { open + close }

    /// A think block that holds `reasoning`.
    public func block(_ reasoning: String) -> String { open + reasoning + close }

    /// Qwen 3.5 to 3.8: each tag stands on its own line.
    public static let qwen35 = QwenThinkFormat(
        open: "<think>\n", close: "\n</think>\n\n", reasoningProtocol: QwenReasoningProtocol.qwen35)

    /// Qwen4: no text stands between the tags, the reasoning and the answer.
    public static let qwen4 = QwenThinkFormat(
        open: "<think>", close: "</think>", reasoningProtocol: QwenReasoningProtocol.qwen4)
}

/// Exercises Qwen's real templates with scripted tokens and no model weights.
public enum QwenReasoningTemplateTests {
    public enum Continuation: Sendable, CaseIterable {
        case canonical, reorderedParameters, noncanonicalWhitespace, implicitEnd, incomplete
    }

    private static let reasoning = "Read the requested line."
    private static let result = "Qwen structured continuation fixture."
    private static let context: [String: any Sendable] = [
        "enable_thinking": true, "preserve_thinking": true, "reasoning_effort": "low",
    ]
    private static let call = ToolCall(
        function: .init(
            name: "read_file", arguments: ["path": "README.md", "offset": 1, "limit": 1]),
        id: "read_fixture")
    private static let tools: [ToolSpec] = [
        [
            "type": "function",
            "function": [
                "name": "read_file",
                "parameters": [
                    "type": "object",
                    "properties": [
                        "path": ["type": "string"], "offset": ["type": "integer"],
                        "limit": ["type": "integer"],
                    ],
                    "required": ["path", "offset", "limit"],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
    ]

    private static func wireCall(reordered: Bool = false) -> String {
        let arguments =
            reordered
            ? [("path", "README.md"), ("offset", "1"), ("limit", "1")]
            : [("limit", "1"), ("offset", "1"), ("path", "README.md")]
        return "<tool_call>\n<function=read_file>\n"
            + arguments.map { "<parameter=\($0.0)>\n\($0.1)\n</parameter>\n" }.joined()
            + "</function>\n</tool_call>"
    }

    private static func check(_ condition: Bool, _ message: String) throws {
        guard condition else { throw IntegrationTestFailure(message) }
    }

    public static func importedHistory(
        tokenizer: any Tokenizer, format: QwenThinkFormat, supportsInlineReasoning: Bool
    ) throws {
        let generator = Qwen3VLMessageGenerator()
        let assistant = Chat.Message.assistant(
            "<think>\n\(reasoning)\n</think>\n\n", toolCalls: [call])
        let history: [Chat.Message] = [
            .user("Read README.md."), assistant, .tool(result, id: "read_fixture"),
        ]
        let normalized = generator.generate(messages: history)
        let tokens = try tokenizer.applyChatTemplate(
            messages: normalized, tools: tools, additionalContext: context)
        let text = tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
        try check(
            text.contains(format.block(reasoning) + wireCall()),
            "The real Qwen template did not reconstruct completed reasoning and all arguments")

        let inlineTokens = try tokenizer.applyChatTemplate(
            messages: DefaultMessageGenerator().generate(messages: history),
            tools: tools, additionalContext: context)
        if supportsInlineReasoning {
            try check(
                tokens == inlineTokens, "Normalization changed Qwen 3.6's rendered token sequence")
        } else {
            try check(
                tokens != inlineTokens,
                "The Qwen4 fixture no longer reproduces inline reasoning loss")
        }

        let userOnly = try tokenizer.applyChatTemplate(
            messages: generator.generate(messages: [.user("Read README.md.")]),
            tools: tools, additionalContext: context)
        let generated = tokenizer.encode(
            text: reasoning + format.close + wireCall() + "<|im_end|>",
            addSpecialTokens: false)
        try check(
            tokens.starts(with: userOnly + generated),
            "The canonical generated prefix, including the complete tool call, changed")
        if !supportsInlineReasoning {
            try check(
                !inlineTokens.starts(with: userOnly + generated),
                "The inline Qwen4 assistant mapping unexpectedly preserved the cached prefix")
        }

        // ChatSession records a turn of a prompt-primed generation with its
        // reasoning apart from the content, thus every message generator writes
        // the reasoning as `reasoning_content`.
        let recorded = Chat.Message.assistant(
            "\n\n", toolCalls: [call], reasoning: "\n\(reasoning)\n")
        let recordedHistory: [Chat.Message] = [
            .user("Read README.md."), recorded, .tool(result, id: "read_fixture"),
        ]
        let recordedTokens = try tokenizer.applyChatTemplate(
            messages: generator.generate(messages: recordedHistory), tools: tools,
            additionalContext: context)
        let defaultRecordedTokens = try tokenizer.applyChatTemplate(
            messages: DefaultMessageGenerator().generate(messages: recordedHistory),
            tools: tools, additionalContext: context)
        try check(
            recordedTokens == tokens, "Recorded and explicit reasoning rendered differently")
        try check(
            defaultRecordedTokens == recordedTokens,
            "The default message generator rendered recorded reasoning differently")

        let unproven = Chat.Message.assistant(reasoning + "\n</think>\n\nAnswer")
        try check(
            generator.generate(message: unproven)["reasoning_content"] == nil,
            "Imported text without an opening tag acquired invented reasoning provenance")

        let empty = try tokenizer.applyChatTemplate(
            messages: generator.generate(messages: [
                .user("First"), .assistant("<think>\n\n</think>\n\nAnswer"), .user("Second"),
            ]), tools: nil, additionalContext: context)
        try check(
            tokenizer.decode(tokenIds: empty, skipSpecialTokens: false)
                .contains(format.closedBlock + "Answer<|im_end|>"),
            "An empty completed reasoning block changed the template's history")

        let completed: [Chat.Message] = [
            .user("First"), .assistant("<think>\nPrivate thought.\n</think>\n\nAnswer"),
            .user("Second"),
        ]
        var dropContext = context
        dropContext["preserve_thinking"] = false
        let dropped = try tokenizer.applyChatTemplate(
            messages: generator.generate(messages: completed), tools: nil,
            additionalContext: dropContext)
        try check(
            !tokenizer.decode(tokenIds: dropped, skipSpecialTokens: false).contains(
                "Private thought."),
            "preserve_thinking=false no longer drops earlier reasoning")

        var disabledContext = context
        disabledContext["enable_thinking"] = false
        // Qwen4 refuses a named level beside thinking off.
        disabledContext["reasoning_effort"] = nil
        let disabled = try tokenizer.applyChatTemplate(
            messages: generator.generate(messages: [.user("First")]), tools: nil,
            additionalContext: disabledContext)
        try check(
            tokenizer.decode(tokenIds: disabled, skipSpecialTokens: false)
                .hasSuffix(format.closedBlock),
            "enable_thinking=false changed the model's generation prompt")
    }

    /// Checks that a turn with thinking off has the prompt of a turn with thinking on, token for
    /// token, up to the think block at its end. Only then is the prompt cache of a session of
    /// use for a turn that turns thinking off.
    ///
    /// - Parameters:
    ///   - tokenizer: the tokenizer with the real template.
    ///   - format: the think block of the template, and the protocol of its models.
    ///   - effort: the effort level of both turns, or nil for none.
    public static func thinkingOffChangesOnlyTheEnd(
        tokenizer: any Tokenizer, format: QwenThinkFormat, effort: String?
    ) async throws {
        let history: [Chat.Message] = [
            .system("Be terse."), .user("Read README.md."),
            .assistant("\n\n", toolCalls: [call], reasoning: "\n\(reasoning)\n"),
            .tool(result, id: "read_fixture"), .assistant("Done."), .user("Sum it up."),
        ]
        func prompt(thinking: Bool) async throws -> [Int] {
            let render = try ThinkingRender(
                config: format.reasoningProtocol, thinkingEnabled: thinking, effort: effort)
            return try await render.prepare(
                UserInput(chat: history, tools: tools),
                processor: RecordingProcessor(tokenizer: tokenizer), tokenizer: tokenizer
            ).text.tokens.asArray(Int.self)
        }
        let open = tokenizer.encode(text: format.open, addSpecialTokens: false)
        let closed = tokenizer.encode(text: format.closedBlock, addSpecialTokens: false)
        let on = try await prompt(thinking: true)
        let off = try await prompt(thinking: false)
        let level = effort ?? "no level"
        try check(
            Array(on.suffix(open.count)) == open,
            "The prompt with thinking on does not end with an open think block (\(level))")
        try check(
            off == on.dropLast(open.count) + closed,
            "Thinking off changed more than the think block at the end (\(level))")
        if let effort {
            try check(
                tokenizer.decode(tokenIds: off, skipSpecialTokens: false)
                    .contains("Reasoning effort is set to \(effort)."),
                "The prompt with thinking off does not name the level \(effort)")
        }
    }

    public static func liveContinuation(
        tokenizer: any Tokenizer, format: QwenThinkFormat, variant: Continuation
    ) async throws {
        guard let eos = tokenizer.convertTokenToId("<|im_end|>") else {
            throw IntegrationTestFailure("Missing Qwen end-of-message token")
        }
        let firstOutput: String
        switch variant {
        case .canonical, .reorderedParameters:
            firstOutput =
                reasoning + format.close
                + wireCall(reordered: variant == .reorderedParameters)
        case .noncanonicalWhitespace:
            firstOutput = reasoning + "  " + format.close + wireCall()
        case .implicitEnd:
            firstOutput = reasoning + "\n" + wireCall()
        case .incomplete:
            firstOutput = "Unfinished reasoning"
        }
        let scriptedText = [
            firstOutput, firstOutput, "Done." + format.close + result,
            "Done." + format.close + "Second answer.",
        ]
        let scripts = scriptedText.map {
            tokenizer.encode(text: $0, addSpecialTokens: false) + [eos]
        }
        let vocabularySize = (scripts.flatMap { $0 }.max() ?? eos) + 1
        let model = ScriptedModel(scripts: scripts, vocabularySize: vocabularySize, eos: eos)
        let processor = RecordingProcessor(tokenizer: tokenizer)
        let configuration = ModelConfiguration(
            id: "qwen-reasoning-template-test", eosTokenIds: [eos], toolCallFormat: .qwen35,
            // The protocol that the model declares: ChatSession records the
            // reasoning of each turn apart from its content.
            reasoningConfig: format.reasoningProtocol)
        let session = ChatSession(
            ModelContext(
                configuration: configuration, model: model, processor: processor,
                tokenizer: tokenizer),
            generateParameters: .init(maxTokens: 256, temperature: 0),
            additionalContext: context, tools: tools)

        let first = try await collect(session.streamDetails(to: "Read README.md."))
        try check(first.info?.cachedPromptTokenCount == 0, "The first prompt was unexpectedly warm")
        if variant != .incomplete {
            try check(first.calls.count == 1, "The scripted read_file call was not parsed once")
            try check(
                first.calls.first?.function.arguments == call.function.arguments,
                "The real tokenizer/parser changed read_file arguments")
        }
        let firstCachedCount = model.lastOffset
        let firstPrompt = processor.prompts[0]
        let appended: [Chat.Message] =
            variant == .incomplete
            ? [.user("Continue.")] : [.tool(result, id: first.calls.first?.id)]
        let second = try await collect(session.streamDetails(to: appended))
        let secondPrompt = processor.prompts[1]
        try check(firstCachedCount >= firstPrompt.count, "The first prompt was not fully processed")
        let representedTokens =
            firstPrompt + Array(scripts[0].prefix(firstCachedCount - firstPrompt.count))
        try check(
            secondPrompt.starts(with: representedTokens) == (variant == .canonical),
            "The actual rendered continuation has an unexpected token-prefix relationship")
        if variant == .canonical {
            try check(
                second.info?.cachedPromptTokenCount == firstCachedCount,
                "The live session did not reuse the complete canonical cached prefix")
            try check(
                second.info?.promptTokenCount == secondPrompt.count - firstCachedCount,
                "The model received more than the actual continuation suffix")
            let secondCachedCount = model.lastOffset
            let third = try await collect(
                session.streamDetails(to: [.tool(result, id: second.calls.first?.id)]))
            try check(
                third.info?.cachedPromptTokenCount == secondCachedCount,
                "A second tool continuation lost exact cache reuse")
            let thirdCachedCount = model.lastOffset
            let fourth = try await collect(session.streamDetails(to: "Another question."))
            try check(
                fourth.info?.cachedPromptTokenCount == thirdCachedCount,
                "A second user turn lost preserved-reasoning cache reuse")
        } else if variant == .reorderedParameters || variant == .noncanonicalWhitespace {
            // The model closed its reasoning and wrote a complete tool call,
            // thus the committed-turn rule of the Qwen protocol keeps the tokens
            // that the model wrote for its turn. The render writes the same
            // call in its own form, and the session feeds only the render after
            // the end of that turn.
            let endOfTurn = secondPrompt.indices.dropFirst(firstPrompt.count)
                .first { secondPrompt[$0] == eos }
            let renderedTail = endOfTurn.map { Array(secondPrompt[($0 + 1)...]) } ?? []
            // The second turn writes the tokens of the first again, thus the
            // caches end at the kept turn, the tail and those tokens. The
            // render can be shorter than the kept turn, because it trims the
            // whitespace of the reasoning, so its counts cannot show this.
            let written = firstCachedCount - firstPrompt.count
            try check(
                model.lastOffset == firstCachedCount + renderedTail.count + written,
                """
                The session did not keep the tokens of the committed turn: the caches end at \
                \(model.lastOffset), after \(firstCachedCount) kept, \(renderedTail.count) fed and \
                \(written) written
                """)
            try check(
                !renderedTail.isEmpty && second.info?.promptTokenCount == renderedTail.count,
                "The model did not receive only the render after the committed turn")
        } else {
            // The model did not close its reasoning, thus the committed-turn
            // rule declines. The recurrent cache of a hybrid model cannot
            // rewind, thus the session goes back to a checkpoint that it kept
            // at the end of the last message or of the prompt. It must use only
            // the tokens that the new render starts with, and prefill the rest.
            let matchingCount = zip(representedTokens, secondPrompt).prefix { $0 == $1 }.count
            let cachedCount = second.info?.cachedPromptTokenCount ?? -1
            try check(
                cachedCount > 0 && cachedCount <= matchingCount,
                """
                A mismatching hybrid prompt reused tokens that the new render does not start \
                with: reused \(cachedCount), matching \(matchingCount), first prompt \
                \(firstPrompt.count), cached after turn one \(firstCachedCount), prefilled \
                \(second.info?.promptTokenCount ?? -1)
                """)
            try check(
                second.info?.promptTokenCount == secondPrompt.count - cachedCount,
                "The model did not receive the prompt after the reused checkpoint")
        }
    }

    /// Tells whether `input` is a probe render of the session, which finds the
    /// end of the last message with one more user message.
    private static func isBoundaryProbe(_ input: UserInput) -> Bool {
        guard case .chat(let messages) = input.prompt, let last = messages.last else {
            return false
        }
        return last.role == .user && last.content == PromptCacheCheckpoint.boundaryProbeText
    }

    private struct Collected {
        var calls: [ToolCall] = []
        var info: GenerateCompletionInfo?
    }

    private static func collect(_ stream: AsyncThrowingStream<Generation, Error>) async throws
        -> Collected
    {
        var collected = Collected()
        for try await event in stream {
            if let call = event.toolCall { collected.calls.append(call) }
            if let info = event.info { collected.info = info }
        }
        return collected
    }

    private final class RecordingProcessor: UserInputProcessor, @unchecked Sendable {
        let tokenizer: any Tokenizer
        private(set) var prompts: [[Int]] = []

        init(tokenizer: any Tokenizer) { self.tokenizer = tokenizer }

        func prepare(input: UserInput) throws -> LMInput {
            let tokens = try tokenizer.applyChatTemplate(
                messages: Qwen3VLMessageGenerator().generate(from: input),
                tools: input.tools, additionalContext: input.additionalContext)
            // A probe render is not a prompt of a turn.
            if !QwenReasoningTemplateTests.isBoundaryProbe(input) {
                prompts.append(tokens)
            }
            return LMInput(tokens: MLXArray(tokens))
        }
    }

    private final class ScriptedModel: Module, LanguageModel, @unchecked Sendable {
        let vocabularySize: Int
        private let scripts: [[Int]]
        private let eos: Int
        private var pass = -1
        private var cursor = 0
        private(set) var lastOffset = 0

        init(scripts: [[Int]], vocabularySize: Int, eos: Int) {
            self.scripts = scripts
            self.vocabularySize = vocabularySize
            self.eos = eos
            super.init()
        }

        func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
            [KVCacheSimple(), MambaCache()]
        }

        func prepare(
            _ input: LMInput, cache: [any KVCache], state: LMOutput.State?,
            prefill: PrefillParameters
        ) throws -> PrepareResult {
            pass += 1
            cursor = 0
            return .tokens(input.text)
        }

        func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
            let count = inputs.dim(-1)
            let entry = MLXArray.zeros([1, 1, count, 1])
            _ = cache?.first?.update(keys: entry, values: entry)
            if let recurrent = cache?.last as? MambaCache { recurrent.offset += count }
            lastOffset = cache?.first?.offset ?? 0
            // The session feeds a hybrid prompt up to its checkpoint before the
            // first `prepare(_:cache:state:prefill:)`, thus `pass` can be -1.
            let script = scripts[max(0, min(pass, scripts.count - 1))]
            let token = cursor < script.count ? script[cursor] : eos
            cursor += 1
            var logits = [Float](repeating: -30, count: vocabularySize)
            logits[token] = 30
            return MLXArray(logits, [1, 1, vocabularySize])
        }
    }
}
