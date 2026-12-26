// Copyright © 2024 Apple Inc.

import Foundation

/// A protocol for tokenizing text into token IDs and decoding token IDs into text.
public protocol Tokenizer: Sendable {

    /// Encodes text into token IDs.
    ///
    /// - Parameters:
    ///   - text: the text to tokenize
    ///   - addSpecialTokens: whether to add the tokenizer's special tokens
    ///     (e.g. a beginning-of-sequence marker) to the result
    /// - Returns: the token IDs representing the text
    func encode(text: String, addSpecialTokens: Bool) -> [Int]

    /// Decodes token IDs back into text.
    ///
    /// - Parameters:
    ///   - tokenIds: the token IDs to decode
    ///   - skipSpecialTokens: whether to omit special tokens (e.g. end-of-sequence
    ///     markers) from the decoded text
    /// - Returns: the decoded text
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String

    /// Converts a single token string to its token ID.
    ///
    /// - Parameter token: the token text, e.g. `"<|im_end|>"`
    /// - Returns: the token's ID, or `nil` when the token is not in the vocabulary
    func convertTokenToId(_ token: String) -> Int?

    /// Converts a single token ID to its token string.
    ///
    /// - Parameter id: the token ID
    /// - Returns: the token text, or `nil` when the ID is not in the vocabulary
    func convertIdToToken(_ id: Int) -> String?

    /// Creates independent decoding state for one generated sequence.
    /// Override to supply a tokenizer-specific incremental implementation.
    ///
    /// - Returns: a new detokenizer that holds no token yet
    func makeStreamingDetokenizer() -> any StreamingDetokenizer

    /// The beginning-of-sequence token, or `nil` when the tokenizer does not
    /// define one.
    var bosToken: String? { get }

    /// The end-of-sequence token, or `nil` when the tokenizer does not
    /// define one.
    var eosToken: String? { get }

    /// The token substituted for out-of-vocabulary input, or `nil` when the
    /// tokenizer does not define one.
    var unknownToken: String? { get }

    /// Renders the chat template over the given conversation and encodes the
    /// result, priming the model for generation (e.g. with ChatML's trailing
    /// `<|im_start|>assistant\n` header).
    ///
    /// - Parameters:
    ///   - messages: array of message dictionaries representing the conversation
    ///   - tools: optional array of tool specifications available to the model
    ///   - additionalContext: optional extra template variables
    /// - Returns: token IDs for the rendered conversation
    /// - Throws: `TokenizerError.missingChatTemplate` if no chat template is
    ///   configured
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int]

    /// Renders the chat template with explicit control over the template's
    /// generation-priming region (e.g. ChatML's trailing
    /// `<|im_start|>assistant\n` header).
    ///
    /// This is an optional capability. The default implementation returns
    /// `nil`, meaning the renderer cannot control the generation prompt;
    /// callers must treat `nil` as "no stable boundary computable" and skip
    /// any behavior that depends on it.
    ///
    /// Passing `addGenerationPrompt: false` renders the messages as past
    /// turns — the exact form they re-render as once later turns are appended
    /// — which lets callers compute the prefix of a prompt that stays stable
    /// across rounds.
    ///
    /// - Parameters:
    ///   - messages: array of message dictionaries representing the conversation
    ///   - tools: optional array of tool specifications available to the model
    ///   - additionalContext: optional extra template variables
    ///   - addGenerationPrompt: whether to append the generation-priming region
    /// - Returns: token ids for the rendered conversation, or `nil` when the
    ///   tokenizer does not support controlling the generation prompt
    /// - Throws: `TokenizerError.missingChatTemplate` if no chat template is
    ///   configured
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?,
        addGenerationPrompt: Bool
    ) throws -> [Int]?
}

extension Tokenizer {

    /// The default streaming detokenizer: a ``NaiveStreamingDetokenizer`` over
    /// this tokenizer.
    ///
    /// - Returns: a new detokenizer that holds no token yet
    public func makeStreamingDetokenizer() -> any StreamingDetokenizer {
        NaiveStreamingDetokenizer(tokenizer: self)
    }

    /// Encodes text into token IDs, adding the tokenizer's special tokens.
    ///
    /// Convenience for ``encode(text:addSpecialTokens:)`` with
    /// `addSpecialTokens: true`.
    ///
    /// - Parameter text: the text to tokenize
    /// - Returns: the token IDs representing the text
    public func encode(text: String) -> [Int] {
        encode(text: text, addSpecialTokens: true)
    }

    /// Decodes token IDs back into text, keeping special tokens.
    ///
    /// Convenience for ``decode(tokenIds:skipSpecialTokens:)`` with
    /// `skipSpecialTokens: false`.
    ///
    /// - Parameter tokenIds: the token IDs to decode
    /// - Returns: the decoded text
    public func decode(tokenIds: [Int]) -> String {
        decode(tokenIds: tokenIds, skipSpecialTokens: false)
    }

    /// Looks up the ID of an optional special token via ``convertTokenToId(_:)``.
    ///
    /// Shared implementation behind ``bosTokenId``, ``eosTokenId`` and
    /// ``unknownTokenId``.
    ///
    /// - Parameter token: the token text, or `nil` when the tokenizer does not
    ///   define the token
    /// - Returns: the token's ID, or `nil` when the token is undefined or not
    ///   in the vocabulary
    private func tokenId(of token: String?) -> Int? {
        guard let token else { return nil }
        return convertTokenToId(token)
    }

    /// The ID of ``bosToken``, or `nil` when the token is undefined or not in
    /// the vocabulary.
    public var bosTokenId: Int? {
        tokenId(of: bosToken)
    }

    /// The ID of ``eosToken``, or `nil` when the token is undefined or not in
    /// the vocabulary.
    public var eosTokenId: Int? {
        tokenId(of: eosToken)
    }

    /// The ID of ``unknownToken``, or `nil` when the token is undefined or not
    /// in the vocabulary.
    public var unknownTokenId: Int? {
        tokenId(of: unknownToken)
    }

    /// Renders the chat template over the conversation, priming the model for
    /// generation.
    ///
    /// Convenience for ``applyChatTemplate(messages:tools:additionalContext:)``
    /// with `tools: nil, additionalContext: nil`.
    ///
    /// - Parameter messages: array of message dictionaries representing the
    ///   conversation
    /// - Returns: token IDs for the rendered conversation
    /// - Throws: `TokenizerError.missingChatTemplate` if no chat template is
    ///   configured
    public func applyChatTemplate(
        messages: [[String: any Sendable]]
    ) throws -> [Int] {
        try applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
    }

    /// Renders the chat template over the conversation with tools, priming the
    /// model for generation.
    ///
    /// Convenience for ``applyChatTemplate(messages:tools:additionalContext:)``
    /// with `additionalContext: nil`.
    ///
    /// - Parameters:
    ///   - messages: array of message dictionaries representing the conversation
    ///   - tools: optional array of tool specifications available to the model
    /// - Returns: token IDs for the rendered conversation
    /// - Throws: `TokenizerError.missingChatTemplate` if no chat template is
    ///   configured
    public func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?
    ) throws -> [Int] {
        try applyChatTemplate(messages: messages, tools: tools, additionalContext: nil)
    }

    /// Renders the chat template with explicit control over the
    /// generation-priming region.
    ///
    /// Convenience for
    /// ``applyChatTemplate(messages:tools:additionalContext:addGenerationPrompt:)``
    /// with `tools: nil, additionalContext: nil`.
    ///
    /// - Parameters:
    ///   - messages: array of message dictionaries representing the conversation
    ///   - addGenerationPrompt: whether to append the generation-priming region
    /// - Returns: token IDs for the rendered conversation, or `nil` when the
    ///   tokenizer does not support controlling the generation prompt
    /// - Throws: `TokenizerError.missingChatTemplate` if no chat template is
    ///   configured
    public func applyChatTemplate(
        messages: [[String: any Sendable]],
        addGenerationPrompt: Bool
    ) throws -> [Int]? {
        try applyChatTemplate(
            messages: messages, tools: nil, additionalContext: nil,
            addGenerationPrompt: addGenerationPrompt)
    }

    /// Renders the chat template with tools and explicit control over the
    /// generation-priming region.
    ///
    /// Convenience for
    /// ``applyChatTemplate(messages:tools:additionalContext:addGenerationPrompt:)``
    /// with `additionalContext: nil`.
    ///
    /// - Parameters:
    ///   - messages: array of message dictionaries representing the conversation
    ///   - tools: optional array of tool specifications available to the model
    ///   - addGenerationPrompt: whether to append the generation-priming region
    /// - Returns: token IDs for the rendered conversation, or `nil` when the
    ///   tokenizer does not support controlling the generation prompt
    /// - Throws: `TokenizerError.missingChatTemplate` if no chat template is
    ///   configured
    public func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        addGenerationPrompt: Bool
    ) throws -> [Int]? {
        try applyChatTemplate(
            messages: messages, tools: tools, additionalContext: nil,
            addGenerationPrompt: addGenerationPrompt)
    }

    /// Default implementation of the optional generation-prompt-controlled
    /// render: this tokenizer cannot control the generation prompt, so it
    /// opts out by returning `nil` and callers skip the dependent behavior.
    public func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?,
        addGenerationPrompt: Bool
    ) throws -> [Int]? {
        nil
    }
}

extension Tokenizer {
    /// The id of `text` when it is exactly one known token, or `nil`.
    package func singleTokenID(for text: String) -> Int? {
        if let id = convertTokenToId(text) {
            guard id != unknownTokenId else { return nil }
            return id
        }
        let encoded = encode(text: text, addSpecialTokens: false)
        guard encoded.count == 1, encoded[0] != unknownTokenId else { return nil }
        return encoded[0]
    }
}

/// A tokenizer that builds DeepSeek-V4 prompts with ``DeepSeekV4ChatEncoder``.
///
/// DeepSeek-V4 ships no chat template, thus the wrapped tokenizer cannot
/// render a conversation: its `applyChatTemplate` throws
/// ``TokenizerError/missingChatTemplate``, and the plain-text fallback makes
/// a wrong prompt. This wrapper renders the conversation with the encoder
/// instead, and reads the rendered text with ``DeepSeekV4Tokenization``, which
/// runs the published `tokenizer.json` rules over the vocabulary of the
/// wrapped tokenizer. Every other operation forwards to the wrapped tokenizer
/// unchanged.
///
/// `LLMModel.promptTokenizer(wrapping:)` installs the wrapper at load time
/// for a checkpoint that the type registry identifies as `deepseek_v4`, thus
/// every consumer of the loaded context — the prompt processor, `ChatSession`
/// and direct `applyChatTemplate` callers — reaches the encoder through it.
public struct DeepSeekV4EncodingTokenizer: Tokenizer {

    /// The `additionalContext` key that selects between the two DeepSeek-V4
    /// generation modes. ``reasoningConfig`` injects this key.
    private static let thinkingKey = "thinking"

    /// The generation mode when `additionalContext` holds no ``thinkingKey``:
    /// `true` selects the thinking mode. ``reasoningConfig`` states the same
    /// default.
    private static let thinksByDefault = true

    /// The reasoning protocol of DeepSeek-V4.
    ///
    /// The prompt strategy is the `thinkingKey` template flag, with the
    /// default of `thinksByDefault`. Thus the thinking switch of
    /// ``ChatSession`` and of the `MLXFoundationModels` executor selects the
    /// generation mode of this tokenizer. The delimiters are the reasoning
    /// markers of ``DeepSeekV4ChatEncoder``.
    ///
    /// The protocol does not replay reasoning into history. ``ChatSession``
    /// thus keeps the whole generated text of a turn that closes its
    /// reasoning as its content, and the encoder renders that text as the
    /// model wrote it.
    ///
    /// The protocol replays a turn that stopped inside its reasoning
    /// (``ReasoningConfig/replaysUnclosedReasoningIntoHistory``). The encoder
    /// writes the reasoning of a past turn and then `</think>`, thus the
    /// session records that text as the reasoning, and the render is the text
    /// the model wrote with the block closed (card `^mf1mwaw`).
    public static let reasoningConfig = ReasoningConfig(
        startDelimiter: DeepSeekV4ChatEncoder.SpecialToken.thinkStart,
        endDelimiter: DeepSeekV4ChatEncoder.SpecialToken.thinkEnd,
        promptStrategy: .templateFlag(key: thinkingKey, defaultOn: thinksByDefault),
        replaysUnclosedReasoningIntoHistory: true)

    /// The tokenizer that holds the vocabulary of the checkpoint.
    private let base: any Tokenizer

    /// The tokenization that the published `tokenizer.json` states.
    private let tokenization: DeepSeekV4Tokenization

    /// Creates the wrapper.
    /// - Parameter base: the loaded tokenizer of the model.
    public init(wrapping base: any Tokenizer) {
        self.base = base
        self.tokenization = DeepSeekV4Tokenization(vocabulary: base)
    }

    /// Reads the text as ``DeepSeekV4Tokenization`` reads it.
    ///
    /// The wrapped tokenizer cannot do this work itself: `swift-transformers`
    /// 1.3.3 runs the `Split` pre-tokenizer through a Foundation search that
    /// cannot match a carriage return or a newline inside a character class,
    /// thus it writes one token for each newline where the published tokenizer
    /// writes one token for a whole run.
    ///
    /// - Parameters:
    ///   - text: the text to tokenize.
    ///   - addSpecialTokens: whether to add the tokenizer's special tokens.
    ///     The published `post_processor` of this checkpoint is `ByteLevel`,
    ///     which adds no token, thus this flag changes nothing here.
    /// - Returns: the token IDs representing the text.
    public func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        tokenization.identifiers(of: text)
    }

    /// Forwards to the wrapped tokenizer.
    /// - Parameters:
    ///   - tokenIds: the token IDs to decode.
    ///   - skipSpecialTokens: whether to omit special tokens.
    /// - Returns: the decoded text.
    public func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        base.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    /// Forwards to the wrapped tokenizer.
    /// - Parameter token: the token text.
    /// - Returns: the token's ID, or `nil` when the token is unknown.
    public func convertTokenToId(_ token: String) -> Int? {
        base.convertTokenToId(token)
    }

    /// Forwards to the wrapped tokenizer.
    /// - Parameter id: the token ID.
    /// - Returns: the token text, or `nil` when the ID is unknown.
    public func convertIdToToken(_ id: Int) -> String? {
        base.convertIdToToken(id)
    }

    /// Forwards to the wrapped tokenizer, which also decodes for this wrapper.
    /// - Returns: a new detokenizer of the wrapped tokenizer.
    public func makeStreamingDetokenizer() -> any StreamingDetokenizer {
        base.makeStreamingDetokenizer()
    }

    /// The beginning-of-sequence token of the wrapped tokenizer.
    public var bosToken: String? { base.bosToken }

    /// The end-of-sequence token of the wrapped tokenizer.
    public var eosToken: String? { base.eosToken }

    /// The unknown token of the wrapped tokenizer.
    public var unknownToken: String? { base.unknownToken }

    /// Renders the conversation with ``DeepSeekV4ChatEncoder`` and encodes
    /// the rendered text.
    ///
    /// The rendered text already opens with the begin-of-sentence marker,
    /// thus the encode step adds no special tokens of its own: the marker is
    /// in the text, and the tokenizer maps it to its single token id.
    ///
    /// The render keeps the reasoning of every earlier assistant turn
    /// (`dropsEarlierReasoning: false`). A live conversation feeds the tokens
    /// the model wrote, its reasoning included, and the next render must
    /// extend those tokens, or a prompt cache cannot carry across the turn.
    /// With the reasoning dropped, the render of the next turn writes
    /// `</think>` where the live turn primed `<think>`, and the whole turn
    /// prefills again (card ^6ytd2tg). This render is the text that the
    /// published reference `encoding_dsv4.py` writes for
    /// `drop_thinking=False`, which is also the mode the reference selects
    /// for every conversation that offers tools. The encoder keeps the
    /// reference default for a caller that renders with it directly.
    ///
    /// - Parameters:
    ///   - messages: array of message dictionaries representing the conversation.
    ///   - tools: optional array of tool specifications available to the model.
    ///   - additionalContext: optional extra template variables. The
    ///     `thinking` boolean selects the generation mode.
    /// - Returns: token IDs for the rendered conversation.
    public func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        let thinking = additionalContext?[Self.thinkingKey] as? Bool ?? Self.thinksByDefault
        let prompt = DeepSeekV4ChatEncoder().encode(
            messages: DeepSeekV4ChatEncoder.Message.messages(from: messages, tools: tools),
            thinkingMode: thinking ? .thinking : .chat,
            dropsEarlierReasoning: false)
        return tokenization.identifiers(of: prompt)
    }
}

/// Errors thrown by ``Tokenizer`` chat-template rendering.
public enum TokenizerError: LocalizedError {
    /// The tokenizer has no chat template configured, so a conversation
    /// cannot be rendered.
    case missingChatTemplate

    /// A human-readable description of the error.
    public var errorDescription: String? {
        switch self {
        case .missingChatTemplate:
            "This tokenizer does not have a chat template."
        }
    }
}

/// An incremental detokenizer for one generated sequence: tokens are appended
/// one at a time and `IteratorProtocol/next()` yields the newly decoded text,
/// or `nil` until more tokens arrive. Preserve special tokens for downstream
/// protocol parsing. Custom implementations should emit stable text, holding
/// incomplete bytes or context-dependent suffixes as needed.
public protocol StreamingDetokenizer: IteratorProtocol<String> {

    /// Appends a token to the stream to be decoded.
    ///
    /// - Parameter token: the token ID to append
    mutating func append(token: Int)

    /// Ends the sequence and returns all remaining text, including any unread output.
    /// Call after the last token and before finishing downstream parsers. Repeated calls
    /// return nil. Create a new decoder before appending another sequence.
    mutating func finish() -> String?
}

extension StreamingDetokenizer {
    /// Preserves the legacy behavior for decoders without a final flush operation.
    public mutating func finish() -> String? { nil }
}

/// A ``StreamingDetokenizer`` that decodes by re-running the tokenizer's
/// `decode` over the current segment of tokens and emitting the suffix that
/// changed, starting a new segment at each newline.
public struct NaiveStreamingDetokenizer: StreamingDetokenizer {
    let tokenizer: any Tokenizer

    var segmentTokens = [Int]()
    var segment = ""

    /// Creates a streaming detokenizer.
    ///
    /// - Parameter tokenizer: the tokenizer used to decode the streamed tokens
    public init(tokenizer: any Tokenizer) {
        self.tokenizer = tokenizer
    }

    /// Appends a token to the stream to be decoded.
    ///
    /// - Parameter token: the token ID to append
    public mutating func append(token: Int) {
        segmentTokens.append(token)
    }

    mutating func startNewSegment() {
        let lastToken = segmentTokens.last
        segmentTokens.removeAll()
        if let lastToken {
            segmentTokens.append(lastToken)
            segment = tokenizer.decode(tokenIds: segmentTokens)
        } else {
            segment = ""
        }
    }

    /// Returns the text newly decoded since the last call.
    ///
    /// - Returns: the new text, or `nil` when the appended tokens do not yet
    ///   decode to a complete unicode character
    public mutating func next() -> String? {
        next(isFinal: false)
    }

    /// Flushes remaining text, including replacement characters for incomplete bytes.
    /// Repeated calls return nil. Create a new detokenizer for the next sequence.
    public mutating func finish() -> String? {
        guard !segmentTokens.isEmpty else { return nil }
        defer {
            segmentTokens.removeAll()
            segment = ""
        }
        guard let text = next(isFinal: true), !text.isEmpty else { return nil }
        return text
    }

    private mutating func next(isFinal: Bool) -> String? {
        let newSegment = tokenizer.decode(tokenIds: segmentTokens)

        // Emit the part of `newSegment` beyond its common prefix with the text
        // already emitted for this segment. A character-count suffix
        // (`newSegment.suffix(newSegment.count - segment.count)`) assumes
        // `decode` is append-only, but SentencePiece decoding is not: appending
        // a token can rewrite earlier whitespace. For example, with Gemma's
        // tokenizer `decode([\n, "  "]) == "\n  "` while
        // `decode([\n, "  ", ","]) == "\n ,"` — a space collapses. The
        // count-based suffix then computes `suffix(0)` and silently drops the
        // newly decoded character, including structural JSON commas, which
        // corrupts guided-generation output into unparseable JSON.
        //
        // This recovers correctly as long as the already-emitted prefix is
        // stable — i.e. the rewrite happens at or after the divergence point.
        // Real SentencePiece decoding only collapses whitespace at the append
        // boundary, so that holds; a decode that rewrote an already-emitted
        // interior character would re-emit the tail (no worse than the old
        // behavior, and not observed in practice).
        //
        // The prefix is measured in Unicode scalars, not `Character`s. A
        // `Character` is a grapheme cluster, and a token routinely appends a
        // combining scalar to the cluster the previous token ended: a
        // variation selector (`🏳` then U+FE0F), a zero-width joiner, a
        // combining accent (`e` then U+0301). Compared as `Character`s the
        // old text's last cluster no longer equals the merged cluster, so a
        // `Character`-level prefix (`commonPrefix(with:)`) stops one cluster
        // early and the whole merged cluster is emitted a second time — the
        // consumer receives `🏳🏳️`, `''️`, `eé`. Scalars compare exactly (no
        // canonical equivalence), and the emitted tail is precisely the
        // scalars the new token added.
        let common = zip(newSegment.unicodeScalars, segment.unicodeScalars)
            .prefix { $0 == $1 }.count
        let new = String(newSegment.unicodeScalars.dropFirst(common))

        // Hold incomplete UTF-8 ending in U+FFFD. Check the last scalar, not Character:
        // a Prepend scalar merges with a following U+FFFD into one grapheme cluster.
        if !isFinal, new.unicodeScalars.last == "\u{fffd}" {
            return nil
        }

        if new.hasSuffix("\n") {
            startNewSegment()
        } else {
            self.segment = newSegment
        }

        return new
    }
}

/// Whether the checkpoint in `directory` names the class of its tokenizer, which a loader then
/// must know.
///
/// Without a `tokenizer_config.json` a loader can only guess a name from the model type. Then
/// `tokenizer.json` alone describes the tokenizer.
public func namesTokenizerClass(in directory: URL) -> Bool {
    FileManager.default.fileExists(
        atPath: directory.appending(component: "tokenizer_config.json").path)
}
