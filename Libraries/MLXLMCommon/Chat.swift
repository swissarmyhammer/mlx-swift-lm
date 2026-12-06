// Copyright © 2025 Apple Inc.

import Foundation
import MLX

private let messageContentLogger = MLXLogger(label: "MessageContent")

package enum MessageContentLayout: Sendable {
    case imagesThenVideosThenText
    case imagesThenText
    case textThenImages
}

/// Namespace for structured chat message types used to represent
/// conversations independent of any specific model's raw message format.
///
/// See ``Chat/Message`` for the structured message type and
/// ``MessageGenerator`` for how these are converted into a model-specific
/// raw representation.
public enum Chat: Sendable {
    /// A single structured chat message: a role, text content, optional
    /// media attachments, and optional tool-call metadata.
    ///
    /// Use the ``system(_:images:videos:)``,
    /// ``assistant(_:images:videos:toolCalls:reasoning:)``,
    /// ``user(_:images:videos:audios:)``, and ``tool(_:id:name:)`` factory
    /// methods to construct role-specific messages, or the memberwise
    /// ``init(role:content:images:videos:audios:tool:reasoning:)`` directly.
    public struct Message: Sendable {
        // Records an opening reasoning delimiter supplied by the generation prompt.
        package var prefilledReasoningStartDelimiter: String? = nil

        /// The role of the message sender.
        public var role: Role

        /// The content of the message.
        public var content: String

        /// Array of image data associated with the message.
        ///
        /// Note: media attachments are intentionally not included in the raw
        /// dictionary produced by ``MessageGenerator/generate(message:)`` --
        /// see that method's documentation for how media reaches model input
        /// via a separate, role-agnostic channel.
        public var images: [UserInput.Image]

        /// Array of video data associated with the message.
        ///
        /// See ``images`` for how media attachments are handled relative to
        /// ``MessageGenerator/generate(message:)``.
        public var videos: [UserInput.Video]

        /// Array of audio data associated with the message.
        ///
        /// See ``images`` for how media attachments are handled relative to
        /// ``MessageGenerator/generate(message:)``.
        public var audios: [UserInput.Audio]

        /// Tool-call metadata associated with this message.
        public var tool: Tool?

        /// The chain-of-thought a past assistant turn produced, replayed into
        /// history re-renders as the raw dictionary's `reasoning_content` key.
        ///
        /// Only meaningful on ``Role/assistant`` messages, and only consumed
        /// by chat templates that support preserved thinking (e.g. Qwen3.6's
        /// `preserve_thinking`); templates without the variable ignore the
        /// key. `nil` (the default) omits the key entirely, keeping every
        /// other family's raw dictionaries byte-identical to before.
        public var reasoning: String?

        /// Tool-call metadata attached to a message: either the tool calls
        /// emitted by an assistant message, or the id of the tool call that
        /// a tool-result message is answering.
        public struct Tool: Sendable {
            fileprivate enum Storage: Sendable {
                case calls([ToolCall])
                case result(id: String?, name: String?)
            }

            fileprivate let storage: Storage

            fileprivate init(storage: Storage) {
                self.storage = storage
            }

            /// Tool calls emitted by an assistant message.
            public static func calls(_ calls: [ToolCall]) -> Self {
                Self(storage: .calls(calls))
            }

            /// Identifies the assistant tool call answered by a tool message.
            ///
            /// Some chat templates correlate results by `tool_call_id`, while
            /// others (including Onyx) render the function `name` directly.
            public static func result(id: String, name: String? = nil) -> Self {
                Self(storage: .result(id: id, name: name))
            }

            package var calls: [ToolCall]? {
                guard case .calls(let calls) = storage else { return nil }
                return calls
            }
        }

        /// Creates a structured chat message.
        ///
        /// - Parameters:
        ///   - role: The role of the message sender.
        ///   - content: The text content of the message.
        ///   - images: Image attachments associated with the message.
        ///   - videos: Video attachments associated with the message.
        ///   - audios: Audio attachments associated with the message.
        ///   - tool: Tool-call metadata associated with the message, if any.
        ///   - reasoning: The chain-of-thought a past assistant turn
        ///     produced, if it should be replayed into history re-renders
        ///     (see ``reasoning``).
        public init(
            role: Role, content: String,
            images: [UserInput.Image] = [],
            videos: [UserInput.Video] = [],
            audios: [UserInput.Audio] = [],
            tool: Tool? = nil,
            reasoning: String? = nil
        ) {
            self.role = role
            self.content = content
            self.images = images
            self.videos = videos
            self.audios = audios
            self.tool = tool
            self.reasoning = reasoning
        }

        /// Shared factory helper backing the role-specific factory methods
        /// (``system(_:images:videos:)``,
        /// ``assistant(_:images:videos:toolCalls:reasoning:)``,
        /// ``user(_:images:videos:audios:)``, ``tool(_:id:name:)``). Each
        /// public factory delegates here, passing only the parameters
        /// relevant to its own external signature.
        private static func create(
            role: Role, content: String,
            images: [UserInput.Image] = [],
            videos: [UserInput.Video] = [],
            audios: [UserInput.Audio] = [],
            tool: Tool? = nil,
            reasoning: String? = nil
        ) -> Self {
            Self(
                role: role, content: content, images: images, videos: videos, audios: audios,
                tool: tool, reasoning: reasoning)
        }

        /// Creates a system message that provides instructions or context to the model.
        ///
        /// - Parameters:
        ///   - content: The system instruction text.
        ///   - images: Image attachments associated with the message.
        ///   - videos: Video attachments associated with the message.
        /// - Returns: A new ``Message`` with the ``Role/system`` role.
        public static func system(
            _ content: String, images: [UserInput.Image] = [], videos: [UserInput.Video] = []
        ) -> Self {
            create(role: .system, content: content, images: images, videos: videos)
        }

        /// Creates an assistant message, optionally carrying tool calls the model requested.
        ///
        /// - Parameters:
        ///   - content: The assistant's response text.
        ///   - images: Image attachments associated with the message.
        ///   - videos: Video attachments associated with the message.
        ///   - toolCalls: Tool calls emitted by the assistant, if any.
        ///   - reasoning: The chain-of-thought this turn produced, if it
        ///     should be replayed into history re-renders (see ``reasoning``).
        /// - Returns: A new ``Message`` with the ``Role/assistant`` role.
        public static func assistant(
            _ content: String,
            images: [UserInput.Image] = [],
            videos: [UserInput.Video] = [],
            toolCalls: [ToolCall]? = nil,
            reasoning: String? = nil
        ) -> Self {
            create(
                role: .assistant, content: content, images: images, videos: videos,
                tool: toolCalls.map { .calls($0) }, reasoning: reasoning)
        }

        /// Creates a user message.
        ///
        /// - Parameters:
        ///   - content: The user's text content.
        ///   - images: Image attachments associated with the message.
        ///   - videos: Video attachments associated with the message.
        ///   - audios: Audio attachments associated with the message.
        /// - Returns: A new ``Message`` with the ``Role/user`` role.
        public static func user(
            _ content: String,
            images: [UserInput.Image] = [],
            videos: [UserInput.Video] = [],
            audios: [UserInput.Audio] = []
        ) -> Self {
            create(role: .user, content: content, images: images, videos: videos, audios: audios)
        }

        /// Creates a tool-result message, which answers one tool call of an
        /// earlier assistant message.
        ///
        /// - Parameters:
        ///   - content: The text the tool gave back.
        ///   - id: The identifier of the tool call this message answers. A
        ///     conversation that carries no identifier gives `nil`.
        ///   - name: The function name of the tool call this message answers.
        /// - Returns: A new ``Message`` with the ``Role/tool`` role, which
        ///   carries the identifier and the name as its tool metadata.
        public static func tool(
            _ content: String, id: String? = nil, name: String? = nil
        ) -> Self {
            let metadata: Tool? =
                if id != nil || name != nil {
                    Tool(storage: .result(id: id, name: name))
                } else {
                    nil
                }
            return Self(role: .tool, content: content, tool: metadata)
        }

        /// The role of a message's sender within a chat conversation.
        public enum Role: String, Sendable {
            /// A message from the end user.
            case user

            /// A message from the assistant (model).
            case assistant

            /// A system prompt or instruction message.
            case system

            /// A message containing the result of an executed tool call.
            case tool
        }
    }
}

/// Protocol for something that can convert structured
/// ``Chat/Message`` into model specific ``Message``
/// (raw dictionary) format.
///
/// Typically this is owned and used by a ``UserInputProcessor``:
///
/// ```swift
/// public func prepare(input: UserInput) async throws -> LMInput {
///     let messages = Qwen2VLMessageGenerator().generate(from: input)
///     ...
/// ```
public protocol MessageGenerator: Sendable {

    /// Generates messages from the input.
    ///
    /// - Parameter input: The input to convert into raw messages.
    /// - Returns: Raw messages, aka ``Message``.
    func generate(from input: UserInput) -> [Message]

    /// Returns array of `[String: any Sendable]` aka ``Message``
    ///
    /// - Parameter messages: The structured chat messages to convert.
    /// - Returns: Array of `[String: any Sendable]` aka ``Message``
    func generate(messages: [Chat.Message]) -> [Message]

    /// Returns `[String: any Sendable]`, aka ``Message``.
    ///
    /// - Parameter message: The structured chat message to convert.
    /// - Returns: `[String: any Sendable]`, aka ``Message``.
    func generate(message: Chat.Message) -> Message
}

extension MessageGenerator {

    /// Default implementation that produces a raw dictionary containing
    /// `role` and `content`, plus `tool_calls`/`tool_call_id` when tool
    /// metadata is present (see ``addToolMetadata(to:for:)``) and
    /// `reasoning_content` when ``Chat/Message/reasoning`` is set.
    ///
    /// Note: media attachments (``Chat/Message/images``, ``Chat/Message/videos``,
    /// ``Chat/Message/audios``) are intentionally *not* included in this
    /// dictionary for any role. Media is instead extracted role-agnostically
    /// directly from the `Chat.Message` array by `UserInput.init(chat:processing:tools:additionalContext:)`,
    /// bypassing this dictionary entirely, so chat-template rendering here
    /// stays text/tool-call-only by design.
    ///
    /// - Parameter message: The structured chat message to convert.
    /// - Returns: `[String: any Sendable]`, aka ``Message``.
    public func generate(message: Chat.Message) -> Message {
        var dictionary: Message = [
            "role": message.role.rawValue,
            "content": message.content,
        ]

        addToolMetadata(to: &dictionary, for: message)
        addReasoningMetadata(to: &dictionary, for: message)

        return dictionary
    }

    /// Adds replayed chain-of-thought metadata (`reasoning_content`) from a
    /// structured message to a raw message dictionary, for
    /// history-preserving chat templates (see ``Chat/Message/reasoning``).
    /// Omitted when `reasoning` is nil so every other family's dictionaries
    /// stay byte-identical to before. Custom `generate(message:)`
    /// implementations that can serve history-preserving families (e.g.
    /// `Qwen3VLMessageGenerator`) must call this alongside
    /// ``addToolMetadata(to:for:)``.
    public func addReasoningMetadata(to dictionary: inout Message, for message: Chat.Message) {
        if let reasoning = message.reasoning {
            dictionary["reasoning_content"] = reasoning
        }
    }

    /// Adds tool-call metadata from a structured message to a raw message dictionary.
    ///
    /// The `arguments` member of each call is a Swift `Dictionary`, thus it
    /// keeps no order. A call that also carries
    /// ``ToolCall/Function/argumentsJSON`` — the arguments as the model itself
    /// wrote them — gets that text beside the dictionary, under
    /// ``ToolCall/Function/argumentsJSONKey``, so a template that renders the
    /// call again can write the arguments in the order of the model.
    public func addToolMetadata(to dictionary: inout Message, for message: Chat.Message) {
        switch message.tool?.storage {
        case .calls(let calls):
            dictionary["tool_calls"] = calls.map { toolCall -> [String: any Sendable] in
                var function: [String: any Sendable] = [
                    "name": toolCall.function.name,
                    "arguments": toolCall.function.argumentsObject,
                ]
                if let argumentsJSON = toolCall.function.argumentsJSON {
                    function[ToolCall.Function.argumentsJSONKey] = argumentsJSON
                }
                var entry: [String: any Sendable] = [
                    "type": "function",
                    "function": function,
                ]
                if let id = toolCall.id {
                    entry["id"] = id
                }
                return entry
            }
        case .result(let id, let name):
            if let id { dictionary["tool_call_id"] = id }
            if let name { dictionary["name"] = name }
        case nil:
            break
        }
    }

    /// Avoid truthy empty text parts on assistant tool calls.
    /// Keep empty text parts elsewhere for templates that require nonempty lists.
    package func contentParts(
        for message: Chat.Message, layout: MessageContentLayout
    ) -> [[String: String]] {
        var parts: [[String: String]] = []

        func appendText(_ text: String) {
            if text.isEmpty, message.role == .assistant, let calls = message.tool?.calls,
                !calls.isEmpty
            {
                return
            }
            parts.append(["type": "text", "text": text])
        }

        func appendImages() {
            for image in message.images {
                if let marker = image.labelMarkerCharacter {
                    messageContentLogger.warning(
                        "Leaving an image name out of the prompt: it holds `\(marker)`, which vision models build their image placeholders from"
                    )
                } else if let label = image.label {
                    appendText(UserInput.Image.promptText(forLabel: label))
                }
                parts.append(["type": "image"])
            }
        }

        switch layout {
        case .imagesThenVideosThenText:
            appendImages()
            parts.append(contentsOf: message.videos.map { _ in ["type": "video"] })
            appendText(message.content)
        case .imagesThenText:
            appendImages()
            appendText(message.content)
        case .textThenImages:
            appendText(message.content)
            appendImages()
        }

        return parts
    }

    /// Default implementation that converts each structured chat message to
    /// its raw dictionary form via ``generate(message:)``.
    ///
    /// - Parameter messages: The structured chat messages to convert.
    /// - Returns: Array of `[String: any Sendable]` aka ``Message``
    public func generate(messages: [Chat.Message]) -> [Message] {
        var rawMessages: [Message] = []

        for message in messages {
            let raw = generate(message: message)
            rawMessages.append(raw)
        }

        return rawMessages
    }

    /// Default implementation that dispatches on the input's prompt kind:
    /// plain text becomes a single generated user message, `.messages` are
    /// passed through unchanged (already in raw form), and `.chat` messages
    /// are converted via ``generate(messages:)``.
    ///
    /// - Parameter input: The input to convert into raw messages.
    /// - Returns: Raw messages, aka ``Message``.
    public func generate(from input: UserInput) -> [Message] {
        switch input.prompt {
        case .text(let text):
            generate(messages: [.user(text)])
        case .messages(let messages):
            messages
        case .chat(let messages):
            generate(messages: messages)
        }
    }
}

// MARK: - DeepSeek-V4 message mapping

extension DeepSeekV4ChatEncoder.Message {

    /// Builds the encoder messages for one render of the DeepSeek-V4 prompt
    /// path.
    ///
    /// The input is the raw dictionary form that ``MessageGenerator`` writes:
    /// the `role`/`content` pair plus the `tool_calls`, `tool_call_id` and
    /// `reasoning_content` keys of ``MessageGenerator/addToolMetadata(to:for:)``
    /// and ``MessageGenerator/addReasoningMetadata(to:for:)``. This mapping
    /// lives beside those writers so the two key sets cannot drift apart.
    ///
    /// Tool specifications attach to the first system or developer turn,
    /// because the reference renders its `## Tools` section there. A
    /// conversation that carries tools and has no such turn gets one empty
    /// system turn to hold them.
    ///
    /// - Parameters:
    ///   - rawMessages: the conversation, one dictionary per turn.
    ///   - tools: the OpenAI tool specifications offered to the model.
    /// - Returns: the messages for ``DeepSeekV4ChatEncoder``.
    public static func messages(
        from rawMessages: [Message], tools: [ToolSpec]? = nil
    ) -> [DeepSeekV4ChatEncoder.Message] {
        var messages = rawMessages.map(message(from:))
        let encoderTools = (tools ?? []).compactMap(tool(from:))
        guard !encoderTools.isEmpty else { return messages }
        if let index = messages.firstIndex(where: { $0.role == .system || $0.role == .developer }) {
            messages[index].tools = encoderTools
        } else {
            messages.insert(.system(content: "", tools: encoderTools), at: 0)
        }
        return messages
    }

    /// Maps one raw message dictionary onto one encoder message.
    private static func message(from raw: Message) -> DeepSeekV4ChatEncoder.Message {
        let content = raw["content"] as? String ?? ""
        switch raw["role"] as? String {
        case "system":
            return .system(content: content)
        case "developer":
            return .developer(content: content)
        case "assistant":
            return .assistant(
                content: content,
                reasoning: raw["reasoning_content"] as? String,
                toolCalls: toolCalls(from: raw))
        case "tool":
            return .toolResult(
                content: content, toolCallID: raw["tool_call_id"] as? String ?? "")
        default:
            // "user", and every role this mapping does not know. The encoder
            // merges consecutive user turns, thus an unknown role degrades
            // to readable user text instead of a silent drop.
            return .user(content: content)
        }
    }

    /// Maps the `tool_calls` entries of one assistant dictionary.
    private static func toolCalls(from raw: Message) -> [DeepSeekV4ChatEncoder.ToolCall] {
        guard let entries = raw["tool_calls"] as? [[String: any Sendable]] else { return [] }
        return entries.compactMap { entry in
            guard let function = entry["function"] as? [String: any Sendable],
                let name = function["name"] as? String
            else { return nil }
            return DeepSeekV4ChatEncoder.ToolCall(
                id: entry["id"] as? String ?? "",
                name: name,
                argumentsJSON: argumentsJSON(of: function))
        }
    }

    /// The arguments of one call, as JSON text for the encoder.
    ///
    /// ``MessageGenerator/addToolMetadata(to:for:)`` writes the arguments of
    /// the model under ``ToolCall/Function/argumentsJSONKey``, and that text
    /// comes first because it alone keeps the order the model wrote. It writes
    /// the arguments as an object beside that text; a raw `.messages` caller
    /// may write JSON text instead, and that text passes through as it is.
    private static func argumentsJSON(of function: [String: any Sendable]) -> String {
        if let text = function[ToolCall.Function.argumentsJSONKey] as? String {
            return text
        }
        if let text = function["arguments"] as? String {
            return text
        }
        return jsonText(of: function["arguments"] ?? [String: any Sendable]())
    }

    /// Maps one OpenAI tool specification onto one encoder tool.
    private static func tool(from spec: ToolSpec) -> DeepSeekV4ChatEncoder.Tool? {
        guard let function = spec["function"] else { return nil }
        return DeepSeekV4ChatEncoder.Tool(functionSchemaJSON: jsonText(of: function))
    }

    /// Writes one JSON value as text for the encoder to render again.
    ///
    /// The write goes through ``PythonStyleJSON``, which puts the members of
    /// each object in the order the published DeepSeek-V4 reference writes
    /// them. `JSONSerialization` writes a Swift `Dictionary` in its hash order
    /// instead, which differs in each process, thus it renders the same tool
    /// schema differently on each run and the `## Tools` section stops matching
    /// the shape the model saw during training.
    ///
    /// - Parameter value: the JSON object or array to write.
    /// - Returns: the one-line JSON text, or `{}` for a value that is neither.
    private static func jsonText(of value: any Sendable) -> String {
        guard value is [String: any Sendable] || value is [any Sendable] else { return "{}" }
        return PythonStyleJSON(sendable: value).pythonStyleText
    }
}

/// Default implementation of ``MessageGenerator`` that produces `role` and
/// `content`, plus `name`, `tool_call_id`, `tool_calls`, and `reasoning_content`
/// when present.
///
/// ```swift
/// [
///     "role": message.role.rawValue,
///     "content": message.content,
/// ]
/// ```
public struct DefaultMessageGenerator: MessageGenerator {
    /// Creates a default message generator.
    public init() {}
}

/// Implementation of ``MessageGenerator`` that produces a
/// `role` and `content` but omits `system` roles.
///
/// ```swift
/// [
///     "role": message.role.rawValue,
///     "content": message.content,
/// ]
/// ```
public struct NoSystemMessageGenerator: MessageGenerator {
    /// Creates a message generator that omits `system` role messages.
    public init() {}

    /// Converts structured chat messages into raw dictionaries, filtering
    /// out any message with the ``Chat/Message/Role/system`` role before
    /// converting via ``MessageGenerator/generate(message:)``.
    ///
    /// - Parameter messages: The structured chat messages to convert.
    /// - Returns: Array of `[String: any Sendable]` aka ``Message``, excluding system messages.
    public func generate(messages: [Chat.Message]) -> [Message] {
        messages
            .filter { $0.role != .system }
            .map { generate(message: $0) }
    }
}

extension UserInput {

    /// Returns the input unchanged if its prompt is not `.chat`. Call this method before a
    /// message generator turns the prompt into `.messages`.
    package func removingSpecialTokenLabels(using tokenizer: any Tokenizer) -> UserInput {
        guard case .chat(let messages) = prompt else { return self }
        var screened = self
        screened.prompt = .chat(
            messages.map { message in
                var message = message
                message.images = message.images.map { image in
                    guard let label = image.label,
                        let names = tokenizer.specialTokenNames(inImageLabel: label)
                    else { return image }
                    let named = names.isEmpty ? "a special token" : names.joined(separator: ", ")
                    messageContentLogger.warning(
                        "Leaving an image name out of the prompt, because this model's tokenizer reads it as \(named)"
                    )
                    var image = image
                    image.label = nil
                    return image
                }
                return message
            })
        return screened
    }
}
