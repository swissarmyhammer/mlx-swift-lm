// Copyright © 2026 Apple Inc.

// Muse Glimmer 1.5 (`model_type` `muse_glimmer`), 4-bit affine, through the `muse_glimmer`
// vision-language model. The text model is the same as in Muse Glimmer 1.0. The chat template
// is new: it selects the reasoning budget with `reasoning_effort` and adds the `commentary`
// recipient.

import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXVLM
import Testing
import Tokenizers

/// The revision of `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` the tests pin.
private let museGlimmer15Revision = "1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607"

/// `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`, pinned, with no overrides: the model and the
/// checkpoint supply the chat conventions.
private let museGlimmer15 = ModelConfiguration(
    id: VLMRegistry.museGlimmer1_5_30B4bit.name, revision: museGlimmer15Revision)

/// The most tokens of a generation. The model reasons before it answers.
private let museGlimmer15MaxTokens = 160

/// The template values of the reference prompts: the lowest reasoning budget and a fixed date,
/// so that the rendered prompt does not change from day to day.
private let museGlimmer15Context: [String: any Sendable] = [
    "reasoning_effort": "low", "current_date": "2026-12-19",
]

/// The golden values of the Python reference, mlx-vlm 0.8.5 with the patch of the checkpoint,
/// over the same checkpoint. The prompts are rendered by `transformers` from the chat template
/// of the checkpoint.
private enum MuseGlimmer15Reference {
    /// The token ids of "What is the capital of France? Answer in one word." in the chat
    /// template, with ``museGlimmer15Context``.
    static let prompt: [Int] = [
        200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618,
        24227, 101712, 17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574,
        8048, 4282, 38, 220, 837, 34, 25, 738, 25, 656, 1574, 34956, 300, 9762, 38, 220, 36, 1574,
        7533, 290, 10116, 41712, 393, 1789, 3623, 4568, 25, 392, 2540, 1217, 1566, 35538, 341, 7935,
        14479, 335, 25, 392, 13929, 811, 1217, 1941, 130639, 26001, 18870, 2467, 290, 43910, 917,
        6639, 6050, 24, 4414, 12485, 4298, 328, 290, 1941, 3020, 537, 1867, 7935, 13915, 335, 25,
        392, 1556, 1217, 12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486, 262, 13544, 3495, 537,
        113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702, 1161, 393, 853, 55985,
        18870, 537, 10453, 20276, 1574, 15, 14757, 73965, 38, 392, 2540, 706, 392, 13929, 811, 706,
        392, 1556, 4205, 200008, 200022, 1556, 200023, 3668, 373, 290, 7963, 323, 11698, 43, 10505,
        310, 1085, 2918, 26, 200008, 200022, 140680,
    ]

    /// The greedy continuation of ``prompt``, to the end of the turn:
    /// ` to=self<|message|>What is capital of France? Answer in one word.\n\nWe need respond one
    /// word: Paris<|eom|><|start|>assistant to=user<|message|>Paris<|eot|>`.
    static let greedy: [Int] = [
        328, 19669, 200023, 3668, 373, 7963, 323, 11698, 43, 10505, 310, 1085, 2918, 1574, 2991,
        1657, 12017, 1085, 2918, 38, 13796, 200007, 200022, 140680, 328, 76976, 200023, 65811,
        200008,
    ]

    /// ` to=user<|message|>`, the end of the header of the answer in ``greedy``.
    static let answerHeader: [Int] = [328, 76976, 200023]

    /// "What do you see?" after one image of an 8 x 12 patch grid (24 merged tokens) in the chat
    /// template, with ``museGlimmer15Context``, then the reasoning header ` to=self<|message|>`.
    /// The system text is the same as in ``prompt``.
    static let imagePrompt: [Int] =
        Array(prompt.prefix(149)) + [200_080] + Array(repeating: 200_092, count: 24)
        + [200_081, 3668, 641, 650, 2556, 43, 200_008, 200_022, 140_680, 328, 19669, 200_023]

    /// The patch grid of the image of ``imagePrompt``. The grid is not square. On these logits
    /// the order of the position table (`use_ij_pos_encoding`) changes each value by 0.125 or
    /// less, thus this test checks the image path from end to end, and the unit tests check
    /// the order.
    static let imageGrid = THW(1, 8, 12)

    /// The best five tokens after ``imagePrompt`` and their logits, with a vertical ramp from -1
    /// to 1 as the patch values of each row.
    static let imageTop: [Int] = [3281, 3668, 2991, 2152, 180_574]
    static let imageTopLogits: [Float] = [17.625, 17.0, 15.25, 13.4375, 12.0]

    /// "What is the weather in Paris?" with one `get_weather` tool, in the chat template, with
    /// ``museGlimmer15Context``.
    ///
    /// One difference from the Python text is necessary: a Swift tool schema is a dictionary,
    /// which has no key order, thus `tojson` writes the keys of the schema in sorted order
    /// (`properties`, `required`, `type`). Python keeps the order of the caller (`type`
    /// first). The template then appends `additionalProperties` in the two renderers.
    static let toolPrompt = #"""
        <|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

        Knowledge cutoff: 2026-02-28.

        Current date: 2026-12-19.

        In this environment you have access to a set of tools you can use to answer the user's question.

        You can invoke a function by writing a "<atem:function_calls>" block like the following:
        <atem:function_calls>
        <atem:invoke name="$FUNCTION_NAME">
        <atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
        ...
        </atem:invoke>
        </atem:function_calls>

        String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
        Here are the functions available in JSONSchema format:
        // Tool metadata
        {"name": "", "description": ""}
        // Function schemas
        {"name": "get_weather", "description": "The weather of a city.", "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object", "additionalProperties": false}}

        Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
        (If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

        to=example_tool_name_1.example_function_name_1

        <atem:function_calls>
        <atem:invoke name="example_tool_name_1.example_function_name_1">
        <atem:parameter name="example_parameter_1">value_1</atem:parameter>
        </atem:invoke>
        </atem:function_calls>

        to=example_tool_name_2.example_function_name_2

        <atem:function_calls>
        <atem:invoke name="example_tool_name_2.example_function_name_2">
        <atem:parameter name="example_parameter_2">This is the value for the second parameter
        that can span
        "multiple" lines
        </atem:parameter>
        <atem:parameter name="example_parameter_3">value_3</atem:parameter>
        </atem:invoke>
        </atem:function_calls>

        Tool Use Constraints:
        You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.

        Reasoning strength: 8.

        Use the appropriate recipient for each message:

        - "self": private reasoning and tool planning.
        - "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
        - "tool" or "[tool name]": the name of the tool to call.
        - "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

        # Valid recipients: "self", "commentary", "[func_name] (e.g., get_weather)", "user".<|eot|><|start|>user<|message|>What is the weather in Paris?<|eot|><|start|>assistant
        """#
}

extension ModelLoadingSuite {
    @Suite(.serialized) struct MuseGlimmer15CheckpointIntegrationTests {
        private let downloader = #hubDownloader()
        private let tokenizerLoader = #huggingFaceTokenizerLoader()
    }
}

extension ModelLoadingSuite.MuseGlimmer15CheckpointIntegrationTests {
    /// The checkpoint, loaded as the `muse_glimmer` vision-language model.
    private func loadContext() async throws -> ModelContext {
        try await TestModelManager.shared.load(
            TestModelManager.key("vlm-context", museGlimmer15)
        ) {
            try await VLMModelFactory.shared.load(
                from: downloader, using: tokenizerLoader, configuration: museGlimmer15)
        }
    }

    /// The weather tool of the tool-call tests.
    private static let tools: [[String: any Sendable]] = [
        [
            "type": "function",
            "function": [
                "name": "get_weather",
                "description": "The weather of a city.",
                "parameters": [
                    "type": "object",
                    "properties": ["city": ["type": "string"]],
                    "required": ["city"],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
    ]

    @Test("The chat template renders the prompts of the Python reference")
    func templateMatchesTheReference() async throws {
        let context = try await loadContext()
        let input = try await context.processor.prepare(
            input: UserInput(
                chat: [.user("What is the capital of France? Answer in one word.")],
                additionalContext: museGlimmer15Context))
        let prompt = input.text.tokens.reshaped(-1).asArray(Int.self)
        #expect(
            prompt == MuseGlimmer15Reference.prompt,
            "\(context.tokenizer.decode(tokenIds: prompt, skipSpecialTokens: false))")

        let opened = OnyxReasoningProtocol.glimmer.openingAnswer(
            after: prompt, tokenizer: context.tokenizer)
        #expect(Array(opened.dropFirst(prompt.count)) == MuseGlimmer15Reference.answerHeader)

        let toolInput = try await context.processor.prepare(
            input: UserInput(
                chat: [.user("What is the weather in Paris?")], tools: Self.tools,
                additionalContext: museGlimmer15Context))
        let toolText = context.tokenizer.decode(
            tokenIds: toolInput.text.tokens.reshaped(-1).asArray(Int.self),
            skipSpecialTokens: false)
        #expect(toolText == MuseGlimmer15Reference.toolPrompt, "\(toolText)")
    }

    @Test("The greedy continuation matches the Python reference")
    func greedyMatchesTheReference() async throws {
        let context = try await loadContext()
        #expect(context.model is MuseGlimmer)
        let model = context.model
        let cache = try model.newCache(parameters: nil)
        var logits = model(
            MLXArray(MuseGlimmer15Reference.prompt.map(Int32.init))[.newAxis], cache: cache)
        var greedy: [Int] = []
        for _ in MuseGlimmer15Reference.greedy {
            let token = logits[0, -1].argMax().item(Int.self)
            greedy.append(token)
            logits = model(MLXArray([Int32(token)])[.newAxis], cache: cache)
        }
        print(
            "Muse Glimmer 1.5 greedy: \(greedy) "
                + context.tokenizer.decode(tokenIds: greedy, skipSpecialTokens: false)
                .debugDescription)
        #expect(greedy == MuseGlimmer15Reference.greedy)
    }

    @Test("An image prefill gives the logits of the Python reference")
    func imagePrefillMatchesTheReference() async throws {
        let context = try await loadContext()
        let grid = MuseGlimmer15Reference.imageGrid
        let patchDimensions = 2 * 3 * 14 * 14
        let rows = (0 ..< grid.product).map { Float($0 / grid.w) / Float(grid.h - 1) * 2 - 1 }
        let pixels = MLXArray(
            rows.flatMap { Array(repeating: $0, count: patchDimensions) },
            [grid.product, patchDimensions])
        let tokens = MLXArray(MuseGlimmer15Reference.imagePrompt.map(Int32.init))[.newAxis]
        let result = try context.model.prepare(
            LMInput(
                text: .init(tokens: tokens, mask: ones(like: tokens).asType(.int8)),
                image: .init(pixels: pixels, frames: [grid])),
            cache: try context.model.newCache(parameters: nil), state: nil,
            prefill: PrefillParameters())
        guard case .logits(let output) = result else {
            Issue.record("expected logits")
            return
        }
        let logits = output.logits[0, -1].asType(.float32)
        let top = argSort(-logits).asArray(Int.self).prefix(5)
        let values = top.map { logits[$0].item(Float.self) }
        print("Muse Glimmer 1.5 image prefill: top \(Array(top)), logits \(values)")
        #expect(Array(top.prefix(3)) == Array(MuseGlimmer15Reference.imageTop.prefix(3)))
        for (token, expected) in zip(
            MuseGlimmer15Reference.imageTop, MuseGlimmer15Reference.imageTopLogits)
        {
            let value = logits[token].item(Float.self)
            #expect(abs(value - expected) < 0.25, "token \(token): \(value), not \(expected)")
        }
    }

    @Test("The checkpoint answers greedily, with the reasoning kept out of the answer")
    func answersGreedily() async throws {
        let context = try await loadContext()
        let input = try await context.processor.prepare(
            input: UserInput(
                chat: [.user("What is the capital of France? Answer in one word.")],
                additionalContext: museGlimmer15Context))
        var answer = ""
        var reasoning = ""
        var info: GenerateCompletionInfo?
        for await event in try generate(
            input: input,
            parameters: GenerateParameters(maxTokens: museGlimmer15MaxTokens, temperature: 0),
            context: context)
        {
            switch event {
            case .chunk(let text): answer += text
            case .reasoning(let text): reasoning += text
            case .info(let completion): info = completion
            default: break
            }
        }
        let completion = try #require(info)
        print(
            "Muse Glimmer 1.5 4-bit: prompt \(completion.promptTokensPerSecond) tok/s, "
                + "decode \(completion.tokensPerSecond) tok/s, "
                + "\(completion.generationTokenCount) tokens: "
                + "reasoning \(reasoning.debugDescription), answer \(answer.debugDescription)")
        #expect(answer.contains("Paris"))
        #expect(!reasoning.isEmpty)
        #expect(!answer.contains("<|") && !reasoning.contains("<|"))
        #expect(!answer.contains("to=") && !reasoning.contains("to=self"))
    }

    @Test("The checkpoint calls the offered tool in the ATEM format")
    func callsTheTool() async throws {
        let context = try await loadContext()
        #expect(context.configuration.toolCallFormat == .atem)
        #expect(context.configuration.reasoningConfig == OnyxReasoningProtocol.glimmer)
        let input = try await context.processor.prepare(
            input: UserInput(
                chat: [.user("What is the weather in Paris?")], tools: Self.tools,
                additionalContext: museGlimmer15Context))
        var answer = ""
        var calls: [ToolCall] = []
        var rejected: [RejectedToolCall] = []
        for await event in try generate(
            input: input,
            parameters: GenerateParameters(maxTokens: museGlimmer15MaxTokens, temperature: 0),
            context: context, tools: Self.tools)
        {
            switch event {
            case .chunk(let text): answer += text
            case .toolCall(let call): calls.append(call)
            case .rejectedToolCall(let rejection): rejected.append(rejection)
            default: break
            }
        }
        print(
            "Muse Glimmer 1.5 tool calls: \(calls), rejected \(rejected), "
                + "text \(answer.debugDescription)")
        // The model can write a `commentary` frame before the call. It is visible text, not
        // a call to a tool named `commentary`.
        #expect(rejected.isEmpty)
        #expect(calls.map(\.function.name) == ["get_weather"])
        #expect(calls.first?.function.arguments["city"] == .string("Paris"))
        #expect(!answer.contains("atem:"))
    }

    @Test("The production tokenizer and chat template satisfy Onyx ATEM")
    func productionTokenizerContract() async throws {
        let directory = try await downloader.download(
            id: VLMRegistry.museGlimmer1_5_30B4bit.name,
            revision: museGlimmer15Revision,
            matching: ["*.json", "*.jinja"],
            useLatest: false,
            progressHandler: { _ in })
        let tokenizer = try await tokenizerLoader.load(from: directory)
        try MuseGlimmerProtocolTests.realTokenizerContract(tokenizer: tokenizer)
    }
}
