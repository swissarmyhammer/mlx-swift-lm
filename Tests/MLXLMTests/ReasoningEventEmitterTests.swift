// Copyright © 2025 Apple Inc.

import Testing

@testable import MLXLMCommon

@Suite
struct ReasoningEventEmitterTests {

    // MARK: - Fixtures & helpers

    private static let thinkConfig = ReasoningConfig(
        startDelimiter: "<think>", endDelimiter: "</think>", promptStrategy: .alwaysOn)

    private static let thinkThenToolConfig = ReasoningConfig(
        startDelimiter: "<think>", endDelimiter: "</think>",
        promptStrategy: .alwaysOn,
        implicitEndDelimiters: ["<tool_call>"])

    private typealias Segment = ReasoningEventEmitter.Segment

    /// Feeds all chunks through the emitter and appends `finalize()`.
    private func run(
        config: ReasoningConfig = thinkConfig, primedInside: Bool = false, _ chunks: [String]
    ) -> [Segment] {
        var emitter = ReasoningEventEmitter(config: config, primedInside: primedInside)
        var segments: [Segment] = []
        for chunk in chunks { segments += emitter.process(chunk) }
        segments += emitter.finalize()
        return segments
    }

    private func reasoningText(_ segments: [Segment]) -> String {
        segments.compactMap { if case .reasoning(let s) = $0 { return s } else { return nil } }
            .joined()
    }

    private func responseText(_ segments: [Segment]) -> String {
        segments.compactMap { if case .response(let s) = $0 { return s } else { return nil } }
            .joined()
    }

    private func leaksMarker(_ segments: [Segment]) -> Bool {
        segments.contains {
            let text: String
            switch $0 {
            case .reasoning(let s), .response(let s): text = s
            }
            return text.contains("<think>") || text.contains("</think>")
        }
    }

    // MARK: - Core routing

    @Test func cleanBlock() {
        let segments = run(["<think>abc</think>xyz"])
        #expect(segments == [.reasoning("abc"), .response("xyz")])
    }

    @Test func noDelimitersIsAllResponse() {
        let segments = run(["just a plain answer"])
        #expect(segments == [.response("just a plain answer")])
    }

    @Test func emptyBlockProducesNoReasoning() {
        let segments = run(["<think></think>hi"])
        #expect(segments == [.response("hi")])
    }

    @Test func multipleBlocksEachRoute() {
        let segments = run(["<think>a</think>mid<think>b</think>end"])
        #expect(
            segments == [
                .reasoning("a"), .response("mid"), .reasoning("b"), .response("end"),
            ])
    }

    @Test func implicitEndRemainsInResponseForToolParsing() {
        let segments = run(
            config: Self.thinkThenToolConfig,
            [#"<think>check data<tool_call>{"name":"search"}</tool_call>"#])
        #expect(reasoningText(segments) == "check data")
        #expect(
            responseText(segments)
                == #"<tool_call>{"name":"search"}</tool_call>"#)
    }

    @Test func implicitEndCanSpanChunks() {
        let segments = run(
            config: Self.thinkThenToolConfig,
            ["<think>check<tool_", "call>{}</tool_call>"])
        #expect(reasoningText(segments) == "check")
        #expect(responseText(segments) == "<tool_call>{}</tool_call>")
    }

    // MARK: - A mention of the call tag in a thought

    /// What a stream of the Qwen protocol routes to each side.
    struct MentionCase: Sendable, CustomTestStringConvertible {
        let testDescription: String
        let text: String
        let reasoning: String
        let response: String
    }

    static let mentionCases = [
        MentionCase(
            testDescription: "a mention, the close, then a call",
            text: "use <tool_call> tags</think>\n\n<tool_call>\n{\"name\":\"f\"}\n</tool_call>",
            reasoning: "use <tool_call> tags",
            response: "<tool_call>\n{\"name\":\"f\"}\n</tool_call>"),
        MentionCase(
            testDescription: "a mention right before the close",
            text: "I write <tool_call> \n</think>Done", reasoning: "I write <tool_call>",
            response: "Done"),
        MentionCase(
            testDescription: "a mention at the end of the output",
            text: "I write <tool_call>\n", reasoning: "I write <tool_call>", response: ""),
        MentionCase(
            testDescription: "a mention, then a JSON call from the thought",
            text: "the <tool_call> tag \n<tool_call>\n{\"name\":\"f\"}",
            reasoning: "the <tool_call> tag", response: "<tool_call>\n{\"name\":\"f\"}"),
        MentionCase(
            testDescription: "two tags, then an XML call from the thought",
            text: "<tool_call><tool_call>\n<function=f></function>",
            reasoning: "<tool_call>", response: "<tool_call>\n<function=f></function>"),
        MentionCase(
            testDescription: "a tag before another function text",
            text: "<tool_call><functions> are it</think>Done",
            reasoning: "<tool_call><functions> are it", response: "Done"),
    ]

    @Test(arguments: mentionCases, [1, 2, 3, 7, 1000])
    func onlyACallEndsAQwenThought(mention: MentionCase, chunkLength: Int) {
        let characters = Array(mention.text)
        let chunks = stride(from: 0, to: characters.count, by: chunkLength).map {
            String(characters[$0 ..< min($0 + chunkLength, characters.count)])
        }
        let segments = run(config: QwenReasoningProtocol.tagged, primedInside: true, chunks)
        #expect(reasoningText(segments) == mention.reasoning)
        #expect(responseText(segments) == mention.response)
    }

    @Test func aHeldTagKeepsTheThoughtOpen() {
        var emitter = ReasoningEventEmitter(
            config: QwenReasoningProtocol.tagged, primedInside: true)
        #expect(emitter.process("plan <tool_call>\n<func") == [.reasoning("plan")])
        #expect(emitter.isInsideReasoning)
        #expect(!emitter.canEndForSteering)
        #expect(emitter.process("tion") == [])
        #expect(emitter.process("=f>") == [.response("<tool_call>\n<function=f>")])
        #expect(emitter.hasClosedReasoning)
    }

    // MARK: - Primed state

    @Test func primedClosesAndRoutesAnswer() {
        let segments = run(primedInside: true, ["reasoning</think>answer"])
        #expect(segments == [.reasoning("reasoning"), .response("answer")])
        #expect(!leaksMarker(segments))
    }

    @Test func primedNeverClosesFlushesAsReasoning() {
        let segments = run(primedInside: true, ["thinking forever, no close in sight"])
        #expect(segments == [.reasoning("thinking forever, no close in sight")])
        #expect(responseText(segments).isEmpty)
    }

    @Test func primedCloseSplitAcrossChunks() {
        let segments = run(primedInside: true, ["think</thi", "nk>ans"])
        #expect(reasoningText(segments) == "think")
        #expect(responseText(segments) == "ans")
        #expect(!leaksMarker(segments))
    }

    // MARK: - Split delimiters / chunk-boundary robustness

    @Test func openDelimiterSplitAcrossChunks() {
        let segments = run(["resp<thi", "nk>think</think>more"])
        #expect(reasoningText(segments) == "think")
        #expect(responseText(segments) == "respmore")
        #expect(!leaksMarker(segments))
    }

    @Test func bareLessThanSplit() {
        let segments = run(["ab", "<", "think>x</think>y"])
        #expect(reasoningText(segments) == "x")
        #expect(responseText(segments) == "aby")
        #expect(!leaksMarker(segments))
    }

    @Test func singleCharStress() {
        let chunks = "<think>hi</think>".map { String($0) }
        let segments = run(chunks)
        #expect(reasoningText(segments) == "hi")
        #expect(responseText(segments).isEmpty)
        #expect(!leaksMarker(segments))
    }

    @Test func almostMatchDoesNotTransition() {
        let segments = run(["<thinkers> unite"])
        #expect(segments == [.response("<thinkers> unite")])
    }

    // MARK: - Adversarial / locked behaviors

    @Test func nestedInnerThinkIsLiteralReasoning() {
        let segments = run(["<think>a<think>b</think>c"])
        #expect(segments == [.reasoning("a<think>b"), .response("c")])
    }

    @Test func nestedInnerThinkNeverClosedFlushesAsReasoning() {
        let segments = run(["<think>a<think>b"])
        #expect(segments == [.reasoning("a<think>b")])
    }

    @Test func strayCloseWhenNeverOpenedIsLiteralResponse() {
        let segments = run(["answer </think> more"])
        #expect(segments == [.response("answer </think> more")])
    }

    /// Documented v1 limitation: a literal `<think>` in answer text misroutes to
    /// reasoning. The deferred token-ID detection is the real fix.
    @Test func thinkInAnswerTextIsMisrouted_documentedLimitation() {
        let segments = run(["Use the <think> tag in HTML"])
        #expect(reasoningText(segments) == "tag in HTML")
        #expect(responseText(segments) == "Use the")
    }

    // MARK: - Whitespace trimming (mirrors unwrapToolCallMarkers)

    @Test func trimsTemplateWhitespaceAroundMarkers() {
        let segments = run(["<think>\nthought\n</think>\n\nAnswer"])
        #expect(segments == [.reasoning("thought"), .response("Answer")])
    }

    @Test func trimsResponseLeadingWhitespaceAcrossChunks() {
        let segments = run(["<think>t</think>", "\n\nAnswer"])
        #expect(reasoningText(segments) == "t")
        #expect(responseText(segments) == "Answer")
    }

    @Test func trimsThoughtTrailingWhitespaceAcrossChunks() {
        let closed = run(primedInside: true, ["a", "  ", "b", " \n", "\n</think>answer"])
        #expect(closed == [.reasoning("a"), .reasoning("  b"), .response("answer")])
        let unclosed = run(primedInside: true, ["thought", " \n"])
        #expect(unclosed == [.reasoning("thought")])
    }

    @Test func heldThoughtWhitespaceIsTrimmedAtAnImplicitEnd() {
        let segments = run(
            config: Self.thinkThenToolConfig, primedInside: true,
            ["thought", " \n", "<tool_call>{}"])
        #expect(segments == [.reasoning("thought"), .response("<tool_call>{}")])
    }

    /// Whitespace held before a partial delimiter is still the thought's text when
    /// the stream ends: only the trailing run is dropped.
    @Test func heldThoughtWhitespaceFlushesBeforeAPartialDelimiter() {
        let segments = run(primedInside: true, ["thought", " <"])
        #expect(segments == [.reasoning("thought"), .reasoning(" <")])
    }

    /// Held whitespace must not be rescanned on every chunk, or a model stuck emitting
    /// newlines makes each chunk cost more than the last.
    @Test func longWhitespaceRunInThoughtStaysLinear() {
        var emitter = ReasoningEventEmitter(
            config: Self.thinkThenToolConfig, primedInside: true)
        let start = ContinuousClock.now
        var segments = emitter.process("thought")
        for _ in 0 ..< 20_000 { segments += emitter.process("\n") }
        segments += emitter.process("</think>answer")
        #expect(ContinuousClock.now - start < .seconds(10))
        #expect(segments == [.reasoning("thought"), .response("answer")])
    }

    // MARK: - Custom delimiters (registry-extensible families)

    @Test func customDelimitersRouteIndependently() {
        let kimiStyle = ReasoningConfig(
            startDelimiter: "◁think▷", endDelimiter: "◁/think▷", promptStrategy: .alwaysOn)
        let segments = run(config: kimiStyle, ["◁think▷pondering◁/think▷done"])
        #expect(segments == [.reasoning("pondering"), .response("done")])
        // A standard <think> is inert text for this config.
        let segments2 = run(config: kimiStyle, ["<think>not reasoning</think>"])
        #expect(segments2 == [.response("<think>not reasoning</think>")])
    }

    // MARK: - Reasoning emission gating

    @Test func emitsReasoningOnlyWhenDelimited() {
        let withReasoning = run(["<think>x</think>y"])
        #expect(withReasoning.contains(.reasoning("x")))

        let without = run(["plain answer"])
        let hasReasoning = without.contains {
            if case .reasoning = $0 { return true } else { return false }
        }
        #expect(!hasReasoning)
    }

    // MARK: - promptEndsInsideReasoning (prefill seeding)

    /// The killer case: Qwen3/R1 templates append `<think>\n` — a strict
    /// `hasSuffix("<think>")` returns false here and misroutes 100% of reasoning.
    @Test func prefillWithTrailingNewlineIsDetected() {
        let tail = "<|im_start|>assistant\n<think>\n"
        #expect(
            ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: tail, config: Self.thinkConfig))
    }

    @Test func prefillWithoutTrailingWhitespaceIsDetected() {
        #expect(
            ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: "assistant\n<think>", config: Self.thinkConfig))
    }

    @Test func noPrefillIsNotDetected() {
        #expect(
            !ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: "<|im_start|>assistant\n", config: Self.thinkConfig))
    }

    @Test func emptyStartDelimiterDoesNotPrimeReasoning() {
        let invalid = ReasoningConfig(
            startDelimiter: "", endDelimiter: "</think>", promptStrategy: .alwaysOn)
        #expect(
            !ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: "assistant", config: invalid))
    }

    @Test func closedBlockInPromptIsNotInside() {
        #expect(
            !ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: "<think>cached</think>\nanswer", config: Self.thinkConfig))
    }

    @Test func implicitEndInPromptIsNotInside() {
        #expect(
            !ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: "<think>cached<tool_call>{}",
                config: Self.thinkThenToolConfig))
    }

    @Test func prefillWithMultipleTrailingNewlinesAndSpaces() {
        #expect(
            ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: "<think>\n\n  ", config: Self.thinkConfig))
    }

    /// Qwen3-8B's real thinking-on prompt for a user who typed `<think>`. The typed
    /// text tokenizes to the template's own `<think>` id, so token ids cannot tell them apart.
    @Test func openerInUserTurnIsNotDetected() {
        let tail =
            "<|im_start|>user\nWhat does <think> mean in a chat template?<|im_end|>\n"
            + "<|im_start|>assistant\n"
        #expect(
            !ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: tail, config: Self.thinkConfig))
    }

    @Test func prefillAfterOpenerInUserTurnIsDetected() {
        let tail =
            "<|im_start|>user\nWhat does <think> mean in a chat template?<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n"
        #expect(
            ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: tail, config: Self.thinkConfig))
    }

    /// Qwen3-8B's real thinking-off prompt for the same user turn.
    @Test func closedPrefillAfterOpenerInUserTurnIsNotDetected() {
        let tail =
            "<|im_start|>user\nWhat does <think> mean in a chat template?<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        #expect(
            !ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: tail, config: Self.thinkConfig))
    }

    @Test func customDelimiterPrefillDetected() {
        let kimi = ReasoningConfig(
            startDelimiter: "◁think▷", endDelimiter: "◁/think▷", promptStrategy: .alwaysOn)
        #expect(
            ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: "assistant\n◁think▷\n", config: kimi))
        #expect(
            !ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: "assistant\n", config: kimi))
    }

    // MARK: - hasClosedReasoning (latching close signal for token collectors)

    @Test func hasClosedReasoningLatchesOnClose() {
        var e = ReasoningEventEmitter(config: Self.thinkConfig, primedInside: false)
        #expect(!e.hasClosedReasoning)
        _ = e.process("<think>abc")
        #expect(!e.hasClosedReasoning)  // opened but not yet closed
        _ = e.process("</think>xyz")
        #expect(e.hasClosedReasoning)
    }

    /// The case ``isInsideReasoning`` cannot report: an empty block opens and
    /// closes within one `process` call, so `inside` reads false before and after.
    @Test func hasClosedReasoningDetectsEmptyBlockInOneChunk() {
        var e = ReasoningEventEmitter(config: Self.thinkConfig, primedInside: false)
        _ = e.process("<think></think>hi")
        #expect(e.hasClosedReasoning)
        #expect(!e.isInsideReasoning)
    }

    @Test func hasClosedReasoningFiresForPrimedClose() {
        var e = ReasoningEventEmitter(config: Self.thinkConfig, primedInside: true)
        #expect(!e.hasClosedReasoning)
        _ = e.process("thinking</think>answer")
        #expect(e.hasClosedReasoning)
    }

    @Test func hasClosedReasoningFiresForImplicitEnd() {
        var e = ReasoningEventEmitter(config: Self.thinkThenToolConfig, primedInside: true)
        let segments = e.process("thinking<tool_call>{}")
        #expect(e.hasClosedReasoning)
        #expect(!e.isInsideReasoning)
        #expect(segments == [.reasoning("thinking"), .response("<tool_call>{}")])
    }

    // MARK: - promptEndsInsideReasoning over prompt tokens

    /// One rendered prompt and whether it ends inside an open reasoning block.
    struct PromptTailCase: Sendable, CustomTestStringConvertible {
        /// The name of the case in the test report.
        let name: String
        /// The text of the rendered prompt.
        let prompt: String
        /// Whether the prompt ends inside an open reasoning block.
        let endsInside: Bool

        var testDescription: String { name }
    }

    /// Text that fills more than the tail the probe decodes, one token for each
    /// character of ``QwenHistoryTokenizer``.
    private static let longerThanTheProbe = String(
        repeating: "a", count: ReasoningEventEmitter.promptTailTokenCount)

    /// The prompts, one row for each way a prompt can end.
    static let promptTailCases: [PromptTailCase] = [
        PromptTailCase(
            name: "an open block", prompt: "<|im_start|>assistant\n<think>\n", endsInside: true),
        PromptTailCase(
            name: "a closed, empty block",
            prompt: "<|im_start|>assistant\n<think>\n\n</think>\n\n", endsInside: false),
        PromptTailCase(
            name: "an open block before the tail the probe decodes",
            prompt: "<think>\n" + longerThanTheProbe, endsInside: false),
    ]

    @Test(arguments: promptTailCases)
    func theTokensOfAPromptTellWhetherItEndsInsideReasoning(_ row: PromptTailCase) {
        let tokenizer = QwenHistoryTokenizer()
        let tokens = tokenizer.encode(text: row.prompt, addSpecialTokens: false)

        #expect(
            ReasoningEventEmitter.promptEndsInsideReasoning(
                promptTokens: tokens, config: Self.thinkConfig, tokenizer: tokenizer)
                == row.endsInside)
    }
}
