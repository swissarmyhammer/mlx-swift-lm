// Copyright © 2025 Apple Inc.

import CoreGraphics
import Foundation
import FoundationModels
import ImageIO
import MLXLMCommon
import Testing
import UniformTypeIdentifiers

@testable import MLXFoundationModels

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct StructuredWeatherToolResult {
    var temperature: Int
    var condition: String
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct SchemaPromptItem {
    @Guide(description: "The label shown to shoppers on the price tag")
    var tagLabel: String
}

@Suite
struct TranscriptConverterTests {

    @Test
    func testInliningSchemaWithoutSchemaLeavesMessagesUnchanged() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let input: [Chat.Message] = [.system("Be brief."), .user("Hi")]
        let output = TranscriptConverter.messages(input, inliningSchemaJSON: nil)

        #expect(output.map(\.role) == input.map(\.role))
        #expect(output.map(\.content) == input.map(\.content))
    }

    @Test
    func testInliningSchemaAppendsToLeadingSystemMessage() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let input: [Chat.Message] = [.system("Be brief."), .user("Hi")]
        let output = TranscriptConverter.messages(
            input, inliningSchemaJSON: "{\"type\":\"object\"}")

        #expect(output.count == 2)
        #expect(output.filter { $0.role == .system }.count == 1)
        #expect(output[0].content.hasPrefix("Be brief.\n\n"))
        #expect(output[0].content.contains("{\"type\":\"object\"}"))
        #expect(output[1].role == .user)
        #expect(output[1].content == "Hi")
    }

    @Test
    func testInliningSchemaInsertsSystemMessageWhenNoneExists() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let input: [Chat.Message] = [.user("Hi")]
        let output = TranscriptConverter.messages(
            input, inliningSchemaJSON: "{\"type\":\"object\"}")

        #expect(output.count == 2)
        #expect(output[0].role == .system)
        #expect(output[0].content.contains("{\"type\":\"object\"}"))
        #expect(output[1].role == .user)
        #expect(output[1].content == "Hi")
    }

    @Test
    func testInlinedSchemaCarriesGuideDescriptions() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let json = try SchemaConverter.encodeToJSON(SchemaPromptItem.generationSchema)
        let output = TranscriptConverter.messages([.user("Hi")], inliningSchemaJSON: json)

        #expect(output[0].role == .system)
        #expect(output[0].content.contains("The label shown to shoppers on the price tag"))
    }

    @Test(arguments: [(nil as Bool?, true), (true as Bool?, true), (false as Bool?, false)])
    func testSchemaJSONForPromptHonorsIncludeFlag(flag: Bool?, included: Bool) {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let result = TranscriptConverter.schemaJSONForPrompt("{}", includeSchemaInPrompt: flag)
        #expect((result != nil) == included)
        #expect(TranscriptConverter.schemaJSONForPrompt(nil, includeSchemaInPrompt: flag) == nil)
    }

    @Test
    func testPromptMessagesAddSchemaOnlyForGuidedGeneration() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let collected: [Chat.Message] = [.system("Be brief."), .user("Hi")]
        let prompts = TranscriptConverter.promptMessages(
            collected, schemaJSON: "{\"type\":\"object\"}", includeSchemaInPrompt: nil)

        #expect(prompts.withoutSchema.map(\.content) == collected.map(\.content))
        #expect(prompts.withSchema[0].content.contains("{\"type\":\"object\"}"))
    }

    @Test
    func testPromptMessagesWithSchemaOptOutMatchCollected() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let collected: [Chat.Message] = [.user("Hi")]
        let prompts = TranscriptConverter.promptMessages(
            collected, schemaJSON: "{}", includeSchemaInPrompt: false)

        #expect(prompts.withSchema.map(\.content) == collected.map(\.content))
        #expect(prompts.withoutSchema.map(\.content) == collected.map(\.content))
    }

    @Test
    func testPromptMessagesWithoutSchemaMatchCollected() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let collected: [Chat.Message] = [.user("Hi")]
        let prompts = TranscriptConverter.promptMessages(
            collected, schemaJSON: nil, includeSchemaInPrompt: nil)

        #expect(prompts.withSchema.map(\.content) == collected.map(\.content))
        #expect(prompts.withoutSchema.map(\.content) == collected.map(\.content))
    }

    @Test
    func testConvertInstructionsToSystemMessage() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let instructions = Transcript.Instructions(
            segments: [
                .text(Transcript.TextSegment(content: "You are a helpful assistant."))
            ],
            toolDefinitions: []
        )

        let entries: [Transcript.Entry] = [.instructions(instructions)]
        let messages = try TranscriptConverter.mlxMessages(for: entries)

        #expect(messages.count == 1)
        let message = messages.first!
        #expect(message.role == .system)
        #expect(message.content == "You are a helpful assistant.")
    }

    @Test
    func testConvertPromptToUserMessage() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let prompt = Transcript.Prompt(
            segments: [
                .text(Transcript.TextSegment(content: "Hello!"))
            ],
            responseFormat: nil
        )

        let entries: [Transcript.Entry] = [.prompt(prompt)]
        let messages = try TranscriptConverter.mlxMessages(for: entries)

        #expect(messages.count == 1)
        let message = messages.first!
        #expect(message.role == .user)
        #expect(message.content == "Hello!")
    }

    @Test
    func testConvertResponseToAssistantMessage() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let response = Transcript.Response(
            assetIDs: [],
            segments: [
                .text(Transcript.TextSegment(content: "Hi there!"))
            ]
        )

        let entries: [Transcript.Entry] = [.response(response)]
        let messages = try TranscriptConverter.mlxMessages(for: entries)

        #expect(messages.count == 1)
        let message = messages.first!
        #expect(message.role == .assistant)
        #expect(message.content == "Hi there!")
    }

    @Test
    func testMultipleSegmentsAreConcatenated() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let prompt = Transcript.Prompt(
            segments: [
                .text(Transcript.TextSegment(content: "Hello")),
                .text(Transcript.TextSegment(content: "world")),
            ],
            responseFormat: nil
        )

        let entries: [Transcript.Entry] = [.prompt(prompt)]
        let messages = try TranscriptConverter.mlxMessages(for: entries)

        #expect(messages.count == 1)
        let message = messages.first!
        #expect(message.role == .user)
        #expect(message.content == "Hello\nworld")
    }

    @Test
    func testMultiTurnConversation() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let entries: [Transcript.Entry] = [
            .instructions(
                Transcript.Instructions(
                    segments: [.text(Transcript.TextSegment(content: "Be helpful"))],
                    toolDefinitions: []
                )),
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: "Hi"))],
                    responseFormat: nil
                )),
            .response(
                Transcript.Response(
                    assetIDs: [],
                    segments: [.text(Transcript.TextSegment(content: "Hello"))]
                )),
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: "How are you?"))],
                    responseFormat: nil
                )),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries)

        #expect(messages.count == 4)
        #expect(messages[0].role == .system)
        #expect(messages[1].role == .user)
        #expect(messages[2].role == .assistant)
        #expect(messages[3].role == .user)
    }

    @Test
    func testEmptyTranscriptReturnsEmptyArray() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let entries: [Transcript.Entry] = []
        let messages = try TranscriptConverter.mlxMessages(for: entries)

        #expect(messages.isEmpty)
    }

    @Test
    func testUnsupportedEntryTypesAreSkipped() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        // Only supported types here. toolCalls/toolOutput are now mapped (see
        // the tool-calling tests below); genuinely unknown future entry types
        // still hit the `@unknown default` warning and are skipped.
        let entries: [Transcript.Entry] = [
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: "Test"))],
                    responseFormat: nil
                ))
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries)
        #expect(messages.count == 1)
    }

    @Test
    func testToolCallsBecomeAssistantMessageWithCalls() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let toolCall = Transcript.ToolCall(
            id: "call_1",
            toolName: "get_weather",
            arguments: try GeneratedContent(json: #"{"location":"Paris"}"#))
        let entries: [Transcript.Entry] = [
            .toolCalls(Transcript.ToolCalls(id: "tc_1", [toolCall]))
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries)

        #expect(messages.count == 1)
        #expect(messages[0].role == .assistant)

        // The structured calls are fileprivate on Chat.Message.Tool; assert via
        // the observable serialization the chat template consumes.
        let raw = DefaultMessageGenerator().generate(message: messages[0])
        let calls = try #require(raw["tool_calls"] as? [[String: any Sendable]])
        #expect(calls.count == 1)
        #expect(calls[0]["id"] as? String == "call_1")
        let function = try #require(calls[0]["function"] as? [String: any Sendable])
        #expect(function["name"] as? String == "get_weather")
        let arguments = try #require(function["arguments"] as? [String: any Sendable])
        #expect(arguments["location"] as? String == "Paris")
    }

    @Test
    func testToolOutputBecomesToolMessageCorrelatedByID() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let output = Transcript.ToolOutput(
            id: "call_1",
            toolName: "get_weather",
            segments: [.text(Transcript.TextSegment(content: "18C and sunny"))])
        let entries: [Transcript.Entry] = [.toolOutput(output)]

        let messages = try TranscriptConverter.mlxMessages(for: entries)

        #expect(messages.count == 1)
        #expect(messages[0].role == .tool)
        #expect(messages[0].content == "18C and sunny")

        // ToolOutput.id is the originating call id, so the emitted tool message
        // carries a tool_call_id that the template correlates to the call.
        let raw = DefaultMessageGenerator().generate(message: messages[0])
        #expect(raw["tool_call_id"] as? String == "call_1")
    }

    @Test
    func testStructuredToolOutputPreservesEveryGeneratedContentJSONShape() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let cases: [(id: String, content: GeneratedContent)] = [
            (
                id: "generable",
                content: StructuredWeatherToolResult(
                    temperature: 18,
                    condition: "sunny"
                ).generatedContent
            ),
            (id: "array", content: try GeneratedContent(json: #"["Paris","Tokyo"]"#)),
            (id: "scalar", content: try GeneratedContent(json: #"18"#)),
        ]

        for testCase in cases {
            let output = Transcript.ToolOutput(
                id: "call_\(testCase.id)",
                toolName: "get_weather",
                segments: [
                    .structure(
                        Transcript.StructuredSegment(
                            schemaName: "WeatherResult",
                            content: testCase.content))
                ])

            let messages = try TranscriptConverter.mlxMessages(for: [.toolOutput(output)])

            #expect(messages.count == 1)
            let message = try #require(messages.first)
            #expect(message.role == .tool)
            #expect(message.content == testCase.content.jsonString)

            let raw = DefaultMessageGenerator().generate(message: message)
            #expect(raw["tool_call_id"] as? String == "call_\(testCase.id)")
        }
    }

    @Test
    func testTypedAnswerStaysInTheHistoryAsJSON() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let content = try GeneratedContent(json: #"{"passed":true}"#)
        let response = Transcript.Response(
            assetIDs: [],
            segments: [
                .structure(Transcript.StructuredSegment(schemaName: "Verdict", content: content))
            ])

        let messages = try TranscriptConverter.mlxMessages(for: [.response(response)])

        #expect(messages.map(\.role) == [.assistant])
        #expect(messages.first?.content == content.jsonString)
    }

    @Test
    func testMixedTextAndStructuredToolOutputPreservesSegmentOrder() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let content = try GeneratedContent(
            json: #"{"temperature":18,"condition":"sunny"}"#)
        let output = Transcript.ToolOutput(
            id: "call_mixed",
            toolName: "get_weather",
            segments: [
                .text(Transcript.TextSegment(content: "Weather result:")),
                .structure(
                    Transcript.StructuredSegment(
                        schemaName: "WeatherResult",
                        content: content)),
                .text(Transcript.TextSegment(content: "Use this current reading.")),
            ])

        let messages = try TranscriptConverter.mlxMessages(for: [.toolOutput(output)])

        let message = try #require(messages.first)
        #expect(
            message.content
                == [
                    "Weather result:",
                    content.jsonString,
                    "Use this current reading.",
                ].joined(separator: "\n"))

        let raw = DefaultMessageGenerator().generate(message: message)
        #expect(raw["tool_call_id"] as? String == "call_mixed")
    }

    @Test
    func testToolCallAndOutputFormCorrelatedContinuation() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let toolCall = Transcript.ToolCall(
            id: "call_1",
            toolName: "get_weather",
            arguments: try GeneratedContent(json: #"{"location":"Paris"}"#))
        let output = Transcript.ToolOutput(
            id: "call_1",
            toolName: "get_weather",
            segments: [.text(Transcript.TextSegment(content: "18C and sunny"))])
        let entries: [Transcript.Entry] = [
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: "Weather in Paris?"))],
                    responseFormat: nil)),
            .toolCalls(Transcript.ToolCalls(id: "tc_1", [toolCall])),
            .toolOutput(output),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries)

        #expect(messages.map(\.role) == [.user, .assistant, .tool])

        let raw = DefaultMessageGenerator().generate(messages: messages)
        let calls = try #require(raw[1]["tool_calls"] as? [[String: any Sendable]])
        #expect(calls[0]["id"] as? String == "call_1")
        #expect(raw[2]["tool_call_id"] as? String == "call_1")
    }

    @Test
    func testTwoToolRoundsProduceCorrelatedMessages() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let callA = Transcript.ToolCall(
            id: "call_a",
            toolName: "get_location",
            arguments: try GeneratedContent(json: #"{}"#))
        let outputA = Transcript.ToolOutput(
            id: "call_a",
            toolName: "get_location",
            segments: [.text(Transcript.TextSegment(content: "Paris"))])
        let callB = Transcript.ToolCall(
            id: "call_b",
            toolName: "get_weather",
            arguments: try GeneratedContent(json: #"{"location":"Paris"}"#))
        let outputB = Transcript.ToolOutput(
            id: "call_b",
            toolName: "get_weather",
            segments: [.text(Transcript.TextSegment(content: "18C and sunny"))])
        let entries: [Transcript.Entry] = [
            .prompt(
                Transcript.Prompt(
                    segments: [
                        .text(Transcript.TextSegment(content: "What should I wear in Paris?"))
                    ],
                    responseFormat: nil)),
            .toolCalls(Transcript.ToolCalls(id: "tc_a", [callA])),
            .toolOutput(outputA),
            .toolCalls(Transcript.ToolCalls(id: "tc_b", [callB])),
            .toolOutput(outputB),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries)

        // Both rounds replay in order: each assistant tool-call message is
        // immediately followed by its correlated tool result, so a third-round
        // invocation sees the full history.
        #expect(messages.map(\.role) == [.user, .assistant, .tool, .assistant, .tool])

        let raw = DefaultMessageGenerator().generate(messages: messages)
        let callsA = try #require(raw[1]["tool_calls"] as? [[String: any Sendable]])
        #expect(callsA[0]["id"] as? String == "call_a")
        #expect(raw[2]["tool_call_id"] as? String == "call_a")
        #expect(messages[2].content == "Paris")

        let callsB = try #require(raw[3]["tool_calls"] as? [[String: any Sendable]])
        #expect(callsB[0]["id"] as? String == "call_b")
        #expect(raw[4]["tool_call_id"] as? String == "call_b")
        #expect(messages[4].content == "18C and sunny")
    }

    @Test
    func testReasoningEntryIsDropped() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        // A prior turn that contains reasoning between the prompt and response.
        // The reasoning must not be replayed into the chat history.
        let entries: [Transcript.Entry] = [
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: "What is 2+2?"))],
                    responseFormat: nil
                )),
            .reasoning(
                Transcript.Reasoning(
                    segments: [
                        .text(Transcript.TextSegment(content: "Let me add: 2 plus 2 is 4."))
                    ]
                )),
            .response(
                Transcript.Response(
                    assetIDs: [],
                    segments: [.text(Transcript.TextSegment(content: "4"))]
                )),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries)

        #expect(messages.count == 2)
        #expect(messages[0].role == .user)
        #expect(messages[0].content == "What is 2+2?")
        #expect(messages[1].role == .assistant)
        #expect(messages[1].content == "4")
    }

    @Test
    func replayedReasoningRidesOnTheResponseThatFollowsIt() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        // A reasoning model whose template keeps the `<think>` block of a past
        // turn gets the chain-of-thought back as `reasoning_content`, thus the
        // history render of the turn holds what the model read.
        let entries: [Transcript.Entry] = [
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: "What is 2+2?"))],
                    responseFormat: nil
                )),
            .reasoning(
                Transcript.Reasoning(
                    segments: [
                        .text(Transcript.TextSegment(content: "Let me add: 2 plus 2 is 4."))
                    ]
                )),
            .response(
                Transcript.Response(
                    assetIDs: [],
                    segments: [.text(Transcript.TextSegment(content: "4"))]
                )),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries, reasoning: .everyTurn)

        #expect(messages.map(\.role) == [.user, .assistant])
        #expect(messages[1].content == "4")
        #expect(messages[1].reasoning == "Let me add: 2 plus 2 is 4.")
        let raw = DefaultMessageGenerator().generate(message: messages[1])
        #expect(raw["reasoning_content"] as? String == "Let me add: 2 plus 2 is 4.")
    }

    @Test
    func textBeforeToolCallsIsOneMessageWithThem() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        // The model answers and calls a tool in one turn. The history must render one turn too,
        // or the next prompt parts from the tokens the prompt cache holds.
        func text(_ content: String) -> Transcript.Segment {
            .text(Transcript.TextSegment(content: content))
        }
        let toolCall = Transcript.ToolCall(
            id: "call_1", toolName: "get_weather",
            arguments: try GeneratedContent(json: #"{"location":"Paris"}"#))
        let entries: [Transcript.Entry] = [
            .prompt(Transcript.Prompt(segments: [text("Weather in Paris?")], responseFormat: nil)),
            .reasoning(Transcript.Reasoning(segments: [text("I need the tool.")])),
            .response(Transcript.Response(assetIDs: [], segments: [text("I look that up.")])),
            .toolCalls(Transcript.ToolCalls(id: "tc_1", [toolCall])),
            .toolOutput(
                Transcript.ToolOutput(
                    id: "call_1", toolName: "get_weather", segments: [text("18C")])),
            .response(Transcript.Response(assetIDs: [], segments: [text("It is 18C.")])),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries, reasoning: .everyTurn)

        #expect(messages.map(\.role) == [.user, .assistant, .tool, .assistant])
        #expect(messages[1].content == "I look that up.")
        #expect(messages[1].reasoning == "I need the tool.")
        #expect(messages[1].tool?.calls?.map(\.function.name) == ["get_weather"])
        #expect(messages[3].content == "It is 18C.")
    }

    @Test
    func replayedReasoningRidesOnTheToolCallsThatFollowIt() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        // A think-then-call round: the model reasons, then calls a tool. The
        // history render of that turn writes the reasoning in front of the call.
        let toolCall = Transcript.ToolCall(
            id: "call_1",
            toolName: "get_weather",
            arguments: try GeneratedContent(json: #"{"location":"Paris"}"#))
        let entries: [Transcript.Entry] = [
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: "Weather in Paris?"))],
                    responseFormat: nil
                )),
            .reasoning(
                Transcript.Reasoning(
                    segments: [.text(Transcript.TextSegment(content: "I need the tool."))]
                )),
            .toolCalls(Transcript.ToolCalls(id: "tc_1", [toolCall])),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries, reasoning: .everyTurn)

        #expect(messages.map(\.role) == [.user, .assistant])
        #expect(messages[1].reasoning == "I need the tool.")
        #expect(messages[1].tool?.calls?.map(\.function.name) == ["get_weather"])
        let raw = DefaultMessageGenerator().generate(message: messages[1])
        #expect(raw["reasoning_content"] as? String == "I need the tool.")
    }

    @Test
    func toolCallArgumentsThatAreNotAnObjectReplayEmpty() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        // `Transcript.ToolCall` is public, and its arguments hold any
        // `GeneratedContent`, thus a host-built transcript can reach this.
        let toolCall = Transcript.ToolCall(
            id: "call_1", toolName: "echo", arguments: GeneratedContent("plain text"))

        let messages = try TranscriptConverter.mlxMessages(
            for: [.toolCalls(Transcript.ToolCalls(id: "tc_1", [toolCall]))])

        #expect(messages[0].tool?.calls?.first?.function.arguments.isEmpty == true)
    }

    @Test
    func replayedReasoningBelongsToTheNextAssistantEntryAlone() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        // Reasoning that a prompt follows belongs to no later turn, and two
        // consecutive reasoning entries join.
        let entries: [Transcript.Entry] = [
            .reasoning(
                Transcript.Reasoning(
                    segments: [.text(Transcript.TextSegment(content: "stray thought"))]
                )),
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: "Hi"))],
                    responseFormat: nil
                )),
            .reasoning(
                Transcript.Reasoning(
                    segments: [.text(Transcript.TextSegment(content: "first thought"))]
                )),
            .reasoning(
                Transcript.Reasoning(
                    segments: [.text(Transcript.TextSegment(content: "second thought"))]
                )),
            .response(
                Transcript.Response(
                    assetIDs: [],
                    segments: [.text(Transcript.TextSegment(content: "Hello"))]
                )),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries, reasoning: .everyTurn)

        #expect(messages.map(\.role) == [.user, .assistant])
        #expect(messages[0].reasoning == nil)
        #expect(messages[1].reasoning == "first thought\nsecond thought")
    }

    @Test
    func replayedReasoningThatFollowsItsResponseRidesOnThatResponse() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        // The framework appends a turn's `.reasoning` entry AFTER its
        // `.response` entry: the response entry opens with the turn, and the
        // reasoning entry opens when the first reasoning fragment arrives.
        // Measured on macOS 27 with `LanguageModelSession` (card ^xx5g893):
        // `instructions prompt response reasoning`.
        let entries: [Transcript.Entry] = [
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: "What is 2+2?"))],
                    responseFormat: nil
                )),
            .response(
                Transcript.Response(
                    assetIDs: [],
                    segments: [.text(Transcript.TextSegment(content: "4"))]
                )),
            .reasoning(
                Transcript.Reasoning(
                    segments: [
                        .text(Transcript.TextSegment(content: "Let me add: 2 plus 2 is 4."))
                    ]
                )),
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: "And 3+3?"))],
                    responseFormat: nil
                )),
            .response(
                Transcript.Response(
                    assetIDs: [],
                    segments: [.text(Transcript.TextSegment(content: "6"))]
                )),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries, reasoning: .everyTurn)

        #expect(messages.map(\.role) == [.user, .assistant, .user, .assistant])
        #expect(messages[1].reasoning == "Let me add: 2 plus 2 is 4.")
        #expect(messages[3].reasoning == nil)
    }

    @Test
    func replayedReasoningAroundOneResponseJoinsOnThatResponse() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        // Reasoning before the response and reasoning after it both belong to
        // that one turn, thus the render keeps both, in order.
        let entries: [Transcript.Entry] = [
            .reasoning(
                Transcript.Reasoning(
                    segments: [.text(Transcript.TextSegment(content: "before"))]
                )),
            .response(
                Transcript.Response(
                    assetIDs: [],
                    segments: [.text(Transcript.TextSegment(content: "Hello"))]
                )),
            .reasoning(
                Transcript.Reasoning(
                    segments: [.text(Transcript.TextSegment(content: "after"))]
                )),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries, reasoning: .everyTurn)

        #expect(messages.count == 1)
        #expect(messages[0].reasoning == "before\nafter")
    }

    @Test
    func reasoningStaysOutOfHistoryWhenNotReplayed() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let entries: [Transcript.Entry] = [
            .reasoning(
                Transcript.Reasoning(
                    segments: [.text(Transcript.TextSegment(content: "a thought"))]
                )),
            .response(
                Transcript.Response(
                    assetIDs: [],
                    segments: [.text(Transcript.TextSegment(content: "Hello"))]
                )),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries, reasoning: .dropped)

        #expect(messages.count == 1)
        #expect(messages[0].reasoning == nil)
    }

    @Test
    func testMultipleReasoningEntriesAllDropped() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let entries: [Transcript.Entry] = [
            .reasoning(
                Transcript.Reasoning(
                    segments: [.text(Transcript.TextSegment(content: "first thought"))]
                )),
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: "Hi"))],
                    responseFormat: nil
                )),
            .reasoning(
                Transcript.Reasoning(
                    segments: [.text(Transcript.TextSegment(content: "second thought"))]
                )),
        ]

        let messages = try TranscriptConverter.mlxMessages(for: entries)

        #expect(messages.count == 1)
        #expect(messages[0].role == .user)
        #expect(messages[0].content == "Hi")
    }

    @Test
    func testLabeledImageAttachmentBecomesUserMessageImage() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let attachment = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(makeSolidCGImage())),
            label: "photo")
        let prompt = Transcript.Prompt(
            segments: [
                .text(Transcript.TextSegment(content: "Describe this")),
                .attachment(attachment),
            ],
            responseFormat: nil
        )

        let messages = try TranscriptConverter.mlxMessages(for: [.prompt(prompt)])

        #expect(messages.count == 1)
        #expect(messages[0].role == .user)
        #expect(messages[0].content == "Describe this")
        #expect(messages[0].images.count == 1)
        #expect(messages[0].images.first?.label == "photo")
    }

    @Test
    func testImageOnlyPromptStillProducesMessageWithImage() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let attachment = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(makeSolidCGImage())),
            label: "photo")
        let prompt = Transcript.Prompt(
            segments: [.attachment(attachment)],
            responseFormat: nil
        )

        let messages = try TranscriptConverter.mlxMessages(for: [.prompt(prompt)])

        #expect(messages.count == 1)
        #expect(messages[0].role == .user)
        #expect(messages[0].content == "")
        #expect(messages[0].images.count == 1)
        #expect(messages[0].images.first?.label == "photo")
    }

    @Test
    func testInstructionsImageAttachmentIsDropped() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let attachment = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(makeSolidCGImage())),
            label: "reference")
        let instructions = Transcript.Instructions(
            segments: [
                .text(Transcript.TextSegment(content: "Use this reference:")),
                .attachment(attachment),
            ],
            toolDefinitions: []
        )

        let messages = try TranscriptConverter.mlxMessages(for: [.instructions(instructions)])

        #expect(messages.count == 1)
        #expect(messages[0].role == .system)
        #expect(messages[0].content == "Use this reference:")
        #expect(messages[0].images.isEmpty)
    }

    @Test
    func testInstructionsWithOnlyAnImageProducesNoMessage() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let attachment = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(makeSolidCGImage())),
            label: "reference")
        let instructions = Transcript.Instructions(
            segments: [.attachment(attachment)], toolDefinitions: [])

        let messages = try TranscriptConverter.mlxMessages(for: [.instructions(instructions)])

        #expect(messages.isEmpty)
    }

    @Test
    func testUrlBackedImageAttachmentYieldsDecodedCIImage() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let url = try makeSolidImageFileURL()
        defer { try? FileManager.default.removeItem(at: url) }

        let attachment = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(imageURL: url)),
            label: "photo")
        let prompt = Transcript.Prompt(
            segments: [.attachment(attachment)],
            responseFormat: nil
        )

        let messages = try TranscriptConverter.mlxMessages(for: [.prompt(prompt)])

        #expect(messages.count == 1)
        #expect(messages[0].images.count == 1)
        // The SDK eagerly decodes a URL-backed attachment at construction, so
        // the converter hands over the in-memory CIImage rather than the URL —
        // passing the URL would force a redundant, failure-prone re-decode.
        guard let image = messages[0].images.first else {
            Issue.record("Expected one image input")
            return
        }
        guard case .ciImage = image.source else {
            Issue.record("URL-backed attachment should yield .ciImage, not .url")
            return
        }
    }

    @Test
    func testMultipleImageAttachmentsPreserveCountAndOrder() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        // Two distinguishable images (different dimensions) so order is checkable.
        let first = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(makeSolidCGImage(width: 2, height: 2))),
            label: "first")
        let second = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(makeSolidCGImage(width: 4, height: 4))),
            label: "second")
        let prompt = Transcript.Prompt(
            segments: [
                .text(Transcript.TextSegment(content: "Compare these")),
                .attachment(first),
                .attachment(second),
            ],
            responseFormat: nil
        )

        let messages = try TranscriptConverter.mlxMessages(for: [.prompt(prompt)])

        #expect(messages.count == 1)
        #expect(messages[0].images.count == 2)
        // Segment order is preserved: the 2x2 image precedes the 4x4 image.
        let widths = messages[0].images.compactMap { image -> CGFloat? in
            guard case .ciImage(let ciImage) = image.source else { return nil }
            return ciImage.extent.width
        }
        #expect(widths == [2, 4])
    }

    @Test
    func testImageBeforeTextStillConcatenatesText() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        // Attachment position must not perturb text concatenation.
        let attachment = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(makeSolidCGImage())),
            label: "photo")
        let prompt = Transcript.Prompt(
            segments: [
                .attachment(attachment),
                .text(Transcript.TextSegment(content: "line one")),
                .text(Transcript.TextSegment(content: "line two")),
            ],
            responseFormat: nil
        )

        let messages = try TranscriptConverter.mlxMessages(for: [.prompt(prompt)])

        #expect(messages.count == 1)
        #expect(
            messages[0].content == """
                line one
                line two
                """)
        #expect(messages[0].images.count == 1)
        #expect(messages[0].images.first?.label == "photo")
    }

    @Test
    func testLabelsRideOnTheImagesTheyName() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let first = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(makeSolidCGImage())),
            label: "Photo_A1B2C3")
        let second = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(makeSolidCGImage())),
            label: "Photo_D4E5F6")
        let prompt = Transcript.Prompt(
            segments: [
                .text(Transcript.TextSegment(content: "Compare these two images:")),
                .attachment(first),
                .attachment(second),
            ],
            responseFormat: nil
        )

        let messages = try TranscriptConverter.mlxMessages(for: [.prompt(prompt)])

        #expect(messages.count == 1)
        #expect(messages[0].content == "Compare these two images:")
        #expect(messages[0].images.map(\.label) == ["Photo_A1B2C3", "Photo_D4E5F6"])
    }

    @Test
    func testUnlabeledAttachmentLeavesTheImageUnnamed() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let attachment = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(makeSolidCGImage())),
            label: nil)
        let prompt = Transcript.Prompt(
            segments: [
                .text(Transcript.TextSegment(content: "Describe this")),
                .attachment(attachment),
            ],
            responseFormat: nil
        )

        let messages = try TranscriptConverter.mlxMessages(for: [.prompt(prompt)])

        #expect(messages[0].content == "Describe this")
        #expect(messages[0].images.count == 1)
        #expect(messages[0].images.first?.label == nil)
    }

    @Test
    func testOrientationIsAppliedToTheImageHandedToTheModel() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let wide = makeSolidCGImage(width: 8, height: 2)
        let attachment = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(wide, orientation: .right)),
            label: "rotated")
        let prompt = Transcript.Prompt(
            segments: [.attachment(attachment)], responseFormat: nil)

        let messages = try TranscriptConverter.mlxMessages(for: [.prompt(prompt)])

        guard case .ciImage(let image) = messages[0].images.first?.source else {
            Issue.record("Expected one CIImage input")
            return
        }
        #expect(image.extent.width == 2)
        #expect(image.extent.height == 8)
    }

    @Test
    func testNaturalOrientationLeavesTheImageUnchanged() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let wide = makeSolidCGImage(width: 8, height: 2)
        let attachment = Transcript.AttachmentSegment(
            content: .image(Transcript.ImageAttachment(wide, orientation: nil)),
            label: "natural")
        let prompt = Transcript.Prompt(
            segments: [.attachment(attachment)], responseFormat: nil)

        let messages = try TranscriptConverter.mlxMessages(for: [.prompt(prompt)])

        guard case .ciImage(let image) = messages[0].images.first?.source else {
            Issue.record("Expected one CIImage input")
            return
        }
        #expect(image.extent.width == 8)
        #expect(image.extent.height == 2)
    }

    @Test
    func testAttachmentLabelsAreCollectedInFirstSeenOrderWithoutDuplicates() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        func promptEntry(_ labels: [String?]) -> Transcript.Entry {
            .prompt(
                Transcript.Prompt(
                    segments: labels.map { label in
                        .attachment(
                            Transcript.AttachmentSegment(
                                content: .image(
                                    Transcript.ImageAttachment(makeSolidCGImage())),
                                label: label))
                    },
                    responseFormat: nil))
        }

        let entries = [
            promptEntry(["Photo_A1B2C3", nil]),
            promptEntry(["Photo_D4E5F6", "Photo_A1B2C3"]),
        ]

        #expect(
            TranscriptConverter.labeledAttachments(in: entries).map(\.label)
                == ["Photo_A1B2C3", "Photo_D4E5F6"])
    }

    #if canImport(FoundationModels, _version: 2.1.14)

    /// Reads the `.unsupportedTranscriptContent` payload out of a thrown error.
    ///
    /// - Parameter error: the error to read.
    /// - Returns: the payload, or `nil` for any other error.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func unsupportedContent(
        of error: any Error
    ) -> LanguageModelError.UnsupportedTranscriptContent? {
        if case LanguageModelError.unsupportedTranscriptContent(let content) = error {
            return content
        }
        return nil
    }

    // Runs on every OS: the seam takes a `UTType`, so no `Transcript.DataAttachment` is built.
    @Test
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func testUnsupportedDataAttachmentErrorNamesContentType() throws {
        let entry = Transcript.Entry.prompt(
            Transcript.Prompt(
                segments: [.text(Transcript.TextSegment(content: "Read this"))],
                responseFormat: nil))

        let error = TranscriptConverter.unsupportedDataAttachment(
            contentType: .json, in: entry)

        let content = try #require(Self.unsupportedContent(of: error))
        #expect(content.debugDescription.contains(UTType.json.identifier))
    }

    // `@available` makes Swift Testing report a skip on an older OS, because the
    // `Transcript.DataAttachment` symbols do not exist there.
    @Test
    @available(iOS 27.2, macOS 27.2, visionOS 27.2, *)
    func testPromptDataAttachmentThrowsUnsupportedTranscriptContent() throws {
        let attachment = Transcript.AttachmentSegment(
            content: .data(
                Transcript.DataAttachment(contentType: .json, content: Data("{}".utf8))),
            label: "payload")
        let prompt = Transcript.Prompt(
            segments: [
                .text(Transcript.TextSegment(content: "Read this")),
                .attachment(attachment),
            ],
            responseFormat: nil)

        let error = #expect(throws: LanguageModelError.self) {
            try TranscriptConverter.mlxMessages(for: [.prompt(prompt)])
        }

        let content = try #require(error.flatMap { Self.unsupportedContent(of: $0) })
        #expect(content.debugDescription.contains(UTType.json.identifier))
    }

    // Runs on every OS: the seam takes a `UTType`, so no `Transcript.DataEntry` is built.
    @Test
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    func testUnsupportedDataEntryErrorNamesContentType() throws {
        let entry = Transcript.Entry.prompt(
            Transcript.Prompt(
                segments: [.text(Transcript.TextSegment(content: "Read this"))],
                responseFormat: nil))

        let error = TranscriptConverter.unsupportedDataEntry(contentType: .json, in: entry)

        let content = try #require(Self.unsupportedContent(of: error))
        #expect(content.debugDescription.contains(UTType.json.identifier))
    }

    // `@available` makes Swift Testing report a skip on an older OS, because the
    // `Transcript.DataEntry` symbols do not exist there. Both modes run, because
    // `mlxMessages` takes a different path to `convert` when it replays reasoning.
    @Test(arguments: [TranscriptConverter.HistoryReasoning.dropped, .everyTurn])
    @available(iOS 27.2, macOS 27.2, visionOS 27.2, *)
    func testDataEntryThrowsUnsupportedTranscriptContent(
        reasoning: TranscriptConverter.HistoryReasoning
    ) throws {
        let dataEntry = Transcript.DataEntry(contentType: .json, content: Data("{}".utf8))

        let error = #expect(throws: LanguageModelError.self) {
            try TranscriptConverter.mlxMessages(for: [.data(dataEntry)], reasoning: reasoning)
        }

        let content = try #require(error.flatMap { Self.unsupportedContent(of: $0) })
        #expect(content.debugDescription.contains(UTType.json.identifier))
    }

    #endif  // canImport(FoundationModels, _version: 2.1.14)

}

#endif  // FoundationModelsIntegration && canImport(FoundationModels)
