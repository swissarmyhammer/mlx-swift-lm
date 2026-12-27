// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import CoreImage
import Foundation
import FoundationModels
import MLX
import MLXLMCommon
import UniformTypeIdentifiers

/// Converts FoundationModels transcript entries to MLX chat message format.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
struct TranscriptConverter {

    private static let logger = MLXLogger(label: "TranscriptConverter")

    /// How the history keeps the reasoning of a past turn, as the reasoning
    /// protocol of the model states it.
    enum HistoryReasoning: Equatable, Sendable {
        /// Every reasoning entry is dropped: the answer carries forward, the
        /// chain-of-thought does not.
        case dropped

        /// The reasoning of every turn rides on the assistant message of its
        /// turn (``ReasoningConfig/replaysReasoningIntoHistory``, Qwen).
        case everyTurn

        /// Only the reasoning of a turn whose response is empty rides on the
        /// assistant message of its turn
        /// (``ReasoningConfig/replaysUnclosedReasoningIntoHistory``,
        /// DeepSeek-V4). Such a turn stopped inside the block its prompt
        /// opened, thus `ChatSession` records its whole text as the reasoning
        /// and an empty content, and the render closes the block after the
        /// text the model wrote. The reasoning of every other turn is dropped,
        /// as `ChatSession` keeps the whole text of such a turn as the content.
        case reasoningOnlyTurns

        /// How the history keeps reasoning for a model whose reasoning
        /// protocol is `config`. A protocol that replays every turn wins over
        /// the unclosed-only flag, as it does in `ChatSession`.
        ///
        /// - Parameter config: the reasoning protocol of the model, or `nil`
        ///   for a model with none.
        init(for config: ReasoningConfig?) {
            if config?.replaysReasoningIntoHistory == true {
                self = .everyTurn
            } else if config?.replaysUnclosedReasoningIntoHistory == true {
                self = .reasoningOnlyTurns
            } else {
                self = .dropped
            }
        }

        /// `message` with the reasoning this mode keeps: under
        /// ``reasoningOnlyTurns`` an assistant message with a content or tool
        /// calls loses its reasoning; every other message stays as it is.
        ///
        /// - Parameter message: a converted message.
        /// - Returns: the message the history keeps.
        func kept(_ message: Chat.Message) -> Chat.Message {
            guard self == .reasoningOnlyTurns, !message.content.isEmpty || message.tool != nil
            else {
                return message
            }
            var answered = message
            answered.reasoning = nil
            return answered
        }
    }

    /// The MLX `Chat.Message` array for a collection of transcript entries.
    ///
    /// - Parameters:
    ///   - entries: Transcript entries from FoundationModels
    ///   - reasoning: which turns keep the text of their `.reasoning` entry
    ///     on the assistant message of the turn, as ``Chat/Message/reasoning``.
    ///     The framework appends a turn's reasoning entry AFTER the response
    ///     entry of that turn -- the response entry opens with the turn, the
    ///     reasoning entry opens when the first reasoning fragment arrives --
    ///     and a think-then-call turn puts it BEFORE the tool-calls entry.
    ///     Thus a reasoning entry attaches to the assistant message that
    ///     follows it before any other entry, or, when none follows, to the
    ///     assistant message right before it. Consecutive reasoning entries
    ///     join with newlines, the way the segments of one entry do; a
    ///     reasoning entry with no assistant message on either side is
    ///     dropped. ``HistoryReasoning/dropped`` (the default) drops every
    ///     reasoning entry, and ``HistoryReasoning/reasoningOnlyTurns`` drops
    ///     the reasoning of every turn but one whose response is empty.
    ///     ``HistoryReasoning/init(for:)`` decides which model family replays.
    ///
    ///     A turn that stopped on its token budget inside its reasoning leaves
    ///     a response entry with no text beside its reasoning entry. Under
    ///     replay that turn comes back as an assistant message with an empty
    ///     content and the reasoning, as `ChatSession` records it, thus the
    ///     history render writes the reasoning the model wrote inside the think
    ///     block of the turn, and the render of the next turn extends the
    ///     tokens the prompt cache holds. A response entry with no text and no
    ///     reasoning still gives no message.
    /// - Returns: Array of MLX Chat.Message objects
    /// - Throws: `LanguageModelError.unsupportedTranscriptContent` if an
    ///   attachment is not an image, or `entries` holds a data entry.
    static func mlxMessages(
        for entries: some Collection<Transcript.Entry>, reasoning: HistoryReasoning = .dropped
    ) throws -> [Chat.Message] {
        let replays = reasoning != .dropped
        var messages: [Chat.Message] = []
        var replay = ReasoningReplay()
        for entry in entries {
            if replays, case .reasoning(let entryReasoning) = entry {
                replay.hold(extractText(from: entryReasoning.segments))
                continue
            }
            let placeholder = replays ? reasoningOnlyTurn(of: entry) : nil
            guard var message = try placeholder ?? convert(entry: entry) else { continue }
            replay.settle(before: &message, in: &messages)
            if case .toolCalls = entry, let answer = messages.last, answer.role == .assistant,
                answer.tool == nil
            {
                // The text a model writes before its calls stands in the response entry of the
                // same turn. The model wrote one turn, thus the history renders one.
                messages.removeLast()
                message.content = answer.content
                message.reasoning = ReasoningReplay.joined(answer.reasoning, message.reasoning)
            }
            messages.append(message)
            if message.role == .assistant {
                replay.anchor = messages.count - 1
            }
        }
        replay.settle(in: &messages)
        return messages.filter { !holdsNothing($0) }.map(reasoning.kept)
    }

    /// What each message of `entries` says, with the reasoning of every turn, or nil for a
    /// message that is no assistant turn.
    ///
    /// The prompt of a model may leave the reasoning out. The prompt cache holds it all the
    /// same, thus the comparison with the cache reads it.
    ///
    /// - Parameter entries: Transcript entries from FoundationModels.
    /// - Returns: One element for each message of ``mlxMessages(for:reasoning:)``, in order.
    /// - Throws: The error of ``mlxMessages(for:reasoning:)``.
    static func turns(of entries: some Collection<Transcript.Entry>) throws -> [CommittedTurn?] {
        try mlxMessages(for: entries, reasoning: .everyTurn).map(CommittedTurn.init)
    }

    /// The assistant message that holds the place of `entry` when it is a
    /// response entry with no text, for the reasoning of its turn to ride on.
    ///
    /// - Parameter entry: the entry to convert.
    /// - Returns: an assistant message with an empty content, or `nil` when
    ///   `entry` is not a response entry with no text.
    private static func reasoningOnlyTurn(of entry: Transcript.Entry) -> Chat.Message? {
        guard case .response(let response) = entry, extractAnswer(from: response.segments) == nil
        else {
            return nil
        }
        return .assistant("")
    }

    /// Whether `message` is the place of a response entry with no text that no
    /// reasoning took: an assistant message with no content, no reasoning and
    /// no tool calls. No other entry converts to such a message.
    ///
    /// - Parameter message: a converted message.
    /// - Returns: `true` when the history keeps nothing of `message`.
    private static func holdsNothing(_ message: Chat.Message) -> Bool {
        message.role == .assistant && message.content.isEmpty && message.reasoning == nil
            && message.tool == nil
    }

    /// The reasoning text between two assistant messages, and the assistant
    /// message it falls back to.
    private struct ReasoningReplay {
        /// Reasoning text held until an assistant message takes it.
        var pending: String?

        /// The index in the messages of the assistant message that stands
        /// right before the pending text, or nil when another entry stands
        /// between.
        var anchor: Int?

        /// Holds `text` for the next assistant message.
        mutating func hold(_ text: String?) {
            guard let text else { return }
            pending = Self.joined(pending, text)
        }

        /// Joins consecutive reasoning text with a newline.
        ///
        /// - Parameters:
        ///   - earlier: The text so far, or `nil` when there is none.
        ///   - later: The text that follows it, or `nil` when there is none.
        /// - Returns: The joined text, or `nil` when there is none.
        static func joined(_ earlier: String?, _ later: String?) -> String? {
            guard let earlier, let later else { return earlier ?? later }
            return earlier + "\n" + later
        }

        /// Hands the pending text to `message` when it is an assistant
        /// message, and otherwise to the anchored one. Either way, `message`
        /// then stands between the anchor and any later reasoning.
        mutating func settle(before message: inout Chat.Message, in messages: inout [Chat.Message])
        {
            if message.role == .assistant {
                message.reasoning = Self.joined(message.reasoning, pending)
                pending = nil
            } else {
                settle(in: &messages)
            }
            anchor = nil
        }

        /// Hands the pending text to the anchored assistant message, and drops
        /// it when no assistant message stands right before it.
        mutating func settle(in messages: inout [Chat.Message]) {
            if let anchor {
                messages[anchor].reasoning = Self.joined(messages[anchor].reasoning, pending)
            }
            pending = nil
        }
    }

    /// Converts a single transcript entry to its chat message — the per-entry
    /// body of ``mlxMessages(for:reasoning:)``, which owns the
    /// cross-entry reasoning state around it.
    ///
    /// - Parameter entry: the entry to convert.
    /// - Returns: the message, or `nil` for an entry that produces none.
    /// - Throws: `LanguageModelError.unsupportedTranscriptContent` if an
    ///   attachment is not an image, or `entry` is a data entry.
    private static func convert(entry: Transcript.Entry) throws -> Chat.Message? {
        switch entry {
        case .instructions(let instructions):
            // Drop instruction attachments, as FoundationModels does.
            // Some chat templates, such as Qwen3-VL's, write no image placeholder for a
            // system message. The processor would then get pixels without a placeholder.
            let text = extractText(from: instructions.segments)
            let dropped = try extractImages(from: instructions.segments, in: entry)
            if !dropped.isEmpty {
                logger.warning(
                    "Dropping \(dropped.count) image attachment(s) in an instructions entry; attach images to a prompt instead so the model receives them"
                )
            }
            guard let text else {
                logger.warning("Skipping instructions entry with no text content")
                return nil
            }
            return Chat.Message.system(text)

        case .prompt(let prompt):
            // User message for prompts. Labeled image attachments
            // (public `.attachment` segments) ride along as message
            // images; text is still concatenated as before.
            let text = extractText(from: prompt.segments)
            let images = try extractImages(from: prompt.segments, in: entry)
            let content = text ?? ""
            guard !content.isEmpty || !images.isEmpty else {
                logger.warning("Skipping prompt entry with no text or image content")
                return nil
            }
            return Chat.Message.user(content, images: images)

        case .response(let response):
            // Assistant message for previous responses.
            guard let text = extractAnswer(from: response.segments) else {
                logger.warning("Skipping response entry with no text content")
                return nil
            }
            return Chat.Message.assistant(text)

        case .reasoning:
            // Prior-turn reasoning is NOT replayed into the model's chat
            // history (per SKILL.md) unless the caller asks for replay, in
            // which case `mlxMessages` consumes the entry BEFORE dispatching
            // here. Dropped explicitly so a future SDK change is reviewed here
            // rather than absorbed by the `@unknown default` below.
            logger.debug("Skipping reasoning entry (not replayed into chat history)")
            return nil

        case .toolCalls(let toolCalls):
            // Replay prior tool calls as an assistant message carrying the
            // structured calls. The model's tool-aware chat template renders
            // these into its native tool-call channel; DefaultMessageGenerator
            // serializes each id/name/arguments (see ToolCallIdTests). Without
            // this, a continuation round would re-issue the same call.
            let calls = toolCalls.map { call -> MLXLMCommon.ToolCall in
                let argumentsData = Data(call.arguments.jsonString.utf8)
                let arguments: [String: JSONValue]
                if let decoded = try? JSONDecoder().decode(
                    [String: JSONValue].self, from: argumentsData)
                {
                    arguments = decoded
                } else {
                    logger.warning(
                        "Failed to decode arguments for tool: \(call.toolName)"
                    )
                    arguments = [:]
                }
                return MLXLMCommon.ToolCall(
                    function: .init(name: call.toolName, arguments: arguments),
                    id: call.id)
            }
            guard !calls.isEmpty else {
                logger.warning("Skipping toolCalls entry with no calls")
                return nil
            }
            return Chat.Message.assistant("", toolCalls: calls)

        case .toolOutput(let output):
            // Replay the tool result as a `tool` message correlated to its
            // originating call by id. Text remains verbatim; structured
            // GeneratedContent is serialized as JSON so the native chat
            // template can expose it to the continuation model turn.
            let content = extractToolOutputContent(from: output.segments)
            return Chat.Message.tool(content, id: output.id)

        #if canImport(FoundationModels, _version: 2.1.14)
        case .data(let dataEntry):
            throw unsupportedDataEntry(contentType: dataEntry.contentType, in: entry)
        #endif

        @unknown default:
            // Each case this SDK declares is named above, so only an entry type
            // newer than this adapter reaches here. Skipping it keeps it out of
            // the wrong role, and the warning reports it for review.
            logger.warning("Skipping a transcript entry of a kind this SDK adapter predates")
            return nil
        }
    }

    /// Extracts the answer of a response in transcript segment order.
    ///
    /// The framework stores a typed answer as a `.structure` segment. The model wrote it as
    /// JSON, thus the history holds it as JSON.
    ///
    /// - Parameter segments: The segments of a response entry.
    /// - Returns: The answer, or nil when the segments hold none.
    private static func extractAnswer(from segments: [Transcript.Segment]) -> String? {
        extractText(from: segments, structure: { $0.content.jsonString })
    }

    /// Extracts supported tool-output content in transcript segment order.
    ///
    /// Foundation Models lowers `String` outputs to `.text` and
    /// `GeneratedContent`/`@Generable` outputs to `.structure`. MLX chat
    /// templates accept tool results as strings, so structured values retain
    /// their JSON representation. Attachments and custom segments are deferred
    /// until their media and prompt-representation contracts are implemented.
    private static func extractToolOutputContent(
        from segments: [Transcript.Segment]
    ) -> String {
        extractText(
            from: segments,
            structure: { $0.content.jsonString },
            attachment: { attachment in
                logger.warning(
                    "Dropping an attachment in tool output. Tool-output images are not yet forwarded to the model",
                    metadata: ["label": attachment.label ?? "none"])
            }) ?? ""
    }

    /// Extracts text content from transcript segments.
    ///
    /// Concatenates all text segments with newlines. By default it skips images,
    /// structured content, and other non-text segments.
    ///
    /// - Parameters:
    ///   - segments: Array of transcript segments
    ///   - structure: The text of a structured segment, or nil to skip it
    ///   - attachment: Observes an attachment, which the text leaves out
    /// - Returns: Concatenated text, or nil if no text content found
    private static func extractText(
        from segments: [Transcript.Segment],
        structure: (Transcript.StructuredSegment) -> String? = { _ in
            logger.debug("Skipping non-text segment in extractText")
            return nil
        },
        attachment: (Transcript.AttachmentSegment) -> Void = { _ in
            logger.debug("Skipping non-text segment in extractText")
        }
    ) -> String? {
        let texts = segments.compactMap { segment -> String? in
            switch segment {
            case .text(let textSegment):
                return textSegment.content

            case .structure(let structuredSegment):
                return structure(structuredSegment)

            case .attachment(let attachmentSegment):
                attachment(attachmentSegment)
                return nil

            @unknown default:
                assertionFailure("segment of an unknown kind reached extractText")
                logger.warning("Skipping a segment of a kind this SDK adapter predates")
                return nil
            }
        }

        let combined = texts.joined(separator: "\n")
        return combined.isEmpty ? nil : combined
    }

    /// Extracts image inputs from image attachment segments.
    ///
    /// `Transcript.ImageAttachment.ciImage` does not apply `orientation`, so this function
    /// must apply it.
    ///
    /// - Parameter segments: Array of transcript segments
    /// - Returns: The image inputs found, in segment order
    /// - Throws: `LanguageModelError.unsupportedTranscriptContent` if an attachment is
    ///   not an image.
    private static func extractImages(
        from segments: [Transcript.Segment],
        in entry: Transcript.Entry
    ) throws -> [UserInput.Image] {
        try segments.compactMap { segment -> UserInput.Image? in
            guard case .attachment(let attachment) = segment else { return nil }
            switch attachment.content {
            case .image(let imageAttachment):
                return .ciImage(
                    imageAttachment.ciImage.oriented(imageAttachment.orientation),
                    label: attachment.label)
            #if canImport(FoundationModels, _version: 2.1.14)
            case .data(let dataAttachment):
                throw unsupportedDataAttachment(
                    contentType: dataAttachment.contentType, in: entry)
            #endif
            @unknown default:
                throw unsupportedContent(
                    described:
                        "This attachment carries content the MLX adapter cannot render. Only image attachments are supported.",
                    in: entry)
            }
        }
    }

    /// The error for transcript content that the adapter cannot render.
    ///
    /// - Parameters:
    ///   - description: the debug description of the failure.
    ///   - entry: the transcript entry that is or holds the content.
    /// - Returns: a `LanguageModelError.unsupportedTranscriptContent` that names `entry`.
    private static func unsupportedContent(
        described description: String, in entry: Transcript.Entry
    ) -> LanguageModelError {
        LanguageModelError.unsupportedTranscriptContent(
            LanguageModelError.UnsupportedTranscriptContent(
                unsupportedContent: [entry],
                debugDescription: description))
    }

    // 2.1.14 is the module version of the 27.2 SDK, the first SDK checked to declare the
    // `.data` cases. Each `.data` case in this file carries this guard, and an SDK without
    // the case compiles its switch through `@unknown default`.
    #if canImport(FoundationModels, _version: 2.1.14)
    /// The error for data the adapter has no renderer for. ``MLXLanguageModel`` opts into
    /// no data type, whatever `contentType` says.
    ///
    /// This takes the content type rather than a transcript data type, so a test can call
    /// it on an OS older than the 27.2 that those types require.
    ///
    /// - Parameters:
    ///   - kind: what holds the bytes, as the description names it.
    ///   - contentType: the type of the bytes.
    ///   - supported: what the adapter supports instead, as the description states it.
    ///   - entry: the transcript entry that is or holds the data.
    /// - Returns: a `LanguageModelError.unsupportedTranscriptContent` that names `entry`
    ///   and `contentType`.
    private static func unsupportedData(
        _ kind: String, contentType: UTType, supported: String, in entry: Transcript.Entry
    ) -> LanguageModelError {
        unsupportedContent(
            described:
                "This \(kind) of type \(contentType.identifier) carries content the MLX adapter cannot render. \(supported)",
            in: entry)
    }

    /// The error for a data attachment.
    ///
    /// - Parameters:
    ///   - contentType: the type of the attachment's bytes.
    ///   - entry: the transcript entry that holds the attachment.
    /// - Returns: the error of ``unsupportedData(_:contentType:supported:in:)``.
    static func unsupportedDataAttachment(
        contentType: UTType, in entry: Transcript.Entry
    ) -> LanguageModelError {
        unsupportedData(
            "data attachment", contentType: contentType,
            supported: "Only image attachments are supported.", in: entry)
    }

    /// The error for a data entry, the one Foundation Models documents for a data entry
    /// that a model rejects.
    ///
    /// - Parameters:
    ///   - contentType: the type of the entry's bytes.
    ///   - entry: the transcript entry.
    /// - Returns: the error of ``unsupportedData(_:contentType:supported:in:)``.
    static func unsupportedDataEntry(
        contentType: UTType, in entry: Transcript.Entry
    ) -> LanguageModelError {
        unsupportedData(
            "data entry", contentType: contentType,
            supported: "No data entry type is supported.", in: entry)
    }
    #endif

    struct LabeledAttachment: Sendable {
        let label: String
        let entry: Transcript.Entry
    }

    /// The schema JSON to add to the system prompt: nil only when `includeSchemaInPrompt` is `false`.
    static func schemaJSONForPrompt(_ schemaJSON: String?, includeSchemaInPrompt: Bool?) -> String?
    {
        includeSchemaInPrompt == false ? nil : schemaJSON
    }

    /// Adds the response schema to the system message, as the FoundationModels
    /// provider contract asks when `includeSchemaInPrompt` is not `false`.
    /// Appends to the leading system message, or inserts one when there is none.
    static func messages(
        _ messages: [Chat.Message], inliningSchemaJSON schemaJSON: String?
    ) -> [Chat.Message] {
        guard let schemaJSON else { return messages }
        let text = "Respond with JSON that conforms to this JSON Schema:\n" + schemaJSON
        var result = messages
        if result.first?.role == .system {
            result[0].content += "\n\n" + text
        } else {
            result.insert(.system(text), at: 0)
        }
        return result
    }

    /// The chat messages with and without the response schema. Only guided
    /// generation uses `withSchema`; tool-aware and unconstrained prompts use
    /// `withoutSchema`.
    struct PromptMessages {
        let withSchema: [Chat.Message]
        let withoutSchema: [Chat.Message]
    }

    static func promptMessages(
        _ collected: [Chat.Message], schemaJSON: String?, includeSchemaInPrompt: Bool?
    ) -> PromptMessages {
        PromptMessages(
            withSchema: messages(
                collected,
                inliningSchemaJSON: schemaJSONForPrompt(
                    schemaJSON, includeSchemaInPrompt: includeSchemaInPrompt)),
            withoutSchema: collected)
    }

    /// Reads only prompt entries, because the adapter drops the attachments of every other entry.
    static func labeledAttachments(in entries: some Collection<Transcript.Entry>)
        -> [LabeledAttachment]
    {
        let labeled = entries.flatMap { entry -> [LabeledAttachment] in
            guard case .prompt(let prompt) = entry else { return [] }
            return prompt.segments.compactMap { segment in
                guard case .attachment(let attachment) = segment, let label = attachment.label
                else { return nil }
                return LabeledAttachment(label: label, entry: entry)
            }
        }
        var seen: Set<String> = []
        return labeled.filter { seen.insert($0.label).inserted }
    }

}

#endif  // canImport(FoundationModels)
#endif  // FoundationModelsIntegration
