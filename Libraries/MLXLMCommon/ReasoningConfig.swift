// Copyright © 2025 Apple Inc.

import Foundation

// MARK: - ReasoningError

/// Errors raised while resolving or applying a model's reasoning configuration.
public enum ReasoningError: Error, Equatable {
    /// The caller asked to disable reasoning on a model whose reasoning cannot
    /// be turned off (e.g. DeepSeek-R1).
    ///
    /// This is a package-internal error. The `MLXFoundationModels` layer
    /// translates it into the framework's `LanguageModelError.unsupportedCapability`
    /// so app developers see a first-party error type.
    case cannotDisableReasoning
}

// MARK: - ThinkingOffRender

/// How a ``ReasoningPromptStrategy/templateFlag(key:defaultOn:thinkingOff:)``
/// model renders a turn with thinking off.
public enum ThinkingOffRender: Sendable, Equatable {
    /// The render passes the template flag as `false`.
    case templateFlagOff

    /// The render keeps the template flag on, and the prompt ends with this
    /// closed, empty reasoning block in place of the open block that the
    /// template primes after its generation prompt.
    ///
    /// A template that writes other text before the generation prompt when the
    /// flag is `false` changes the start of the prompt. A model that cannot
    /// rewind its caches (a hybrid recurrent model) must then fill its caches
    /// again from the start, one time when thinking goes off and one time when
    /// it comes back on. A render that keeps the flag on keeps that text, thus
    /// the prompt cache extends or splices. The Qwen 3.5 template is such a
    /// template: the flag adds the reasoning instructions to its system block.
    ///
    /// The value is the exact text that the template writes after its
    /// generation prompt when the flag is `false`.
    case closedBlock(String)

    /// The render passes this value under the template key when thinking is
    /// off, and passes no value when thinking is on.
    ///
    /// A template whose key takes a level and not a Boolean cannot read
    /// `true` or `false`. The Inkling 2 template reads `reasoning_effort` as
    /// a level name or a number in `[0, 0.99]`: `none` turns thinking off,
    /// and `true` fails its range check. With thinking on, the render states
    /// no value, thus the template keeps its own default level, or the level
    /// the caller set in its own template variables.
    case templateValue(String)
}

// MARK: - ReasoningPromptStrategy

/// How a model's "thinking on / off" preference is expressed to its chat template.
///
/// `MLXLMCommon` deliberately does not depend on `FoundationModels`, so this
/// takes a plain `Bool?` (think on / off / unspecified) rather than a
/// `FoundationModels` reasoning level. The level → `Bool?` mapping lives in the
/// `MLXFoundationModels` layer, mirroring how ``ToolCallFormat`` carries no
/// `FoundationModels`-typed mirror.
public enum ReasoningPromptStrategy: Sendable, Equatable {
    /// Toggleable via a chat-template keyword argument (e.g. Qwen3's
    /// `enable_thinking`). The `key` is the kwarg name; `defaultOn` is the
    /// value used when the caller expresses no preference, matching the
    /// model's own template default. `thinkingOff` tells how a turn with
    /// thinking off renders.
    case templateFlag(
        key: String, defaultOn: Bool, thinkingOff: ThinkingOffRender = .templateFlagOff)

    /// The model always reasons and cannot be turned off (e.g. DeepSeek-R1).
    case alwaysOn

    /// The model has no prompt-level thinking control.
    case none

    /// Maps a "thinking enabled" preference to the chat-template
    /// `additionalContext` it implies.
    ///
    /// - Parameter thinkingEnabled: `true` / `false` to force thinking on / off,
    ///   `nil` when the caller expressed no preference.
    /// - Returns: the `additionalContext` to merge into the rendered prompt, or
    ///   `nil` when no context needs to be injected.
    /// - Throws: ``ReasoningError/cannotDisableReasoning`` when `false` is
    ///   requested on a non-suppressible strategy (``alwaysOn`` or ``none``).
    public func additionalContext(
        forThinkingEnabled thinkingEnabled: Bool?
    ) throws -> [String: any Sendable]? {
        switch self {
        case .templateFlag(let key, let defaultOn, let thinkingOff):
            let enabled = thinkingEnabled ?? defaultOn
            if case .templateValue(let offValue) = thinkingOff {
                return enabled ? nil : [key: offValue]
            }
            if case .closedBlock = thinkingOff, !enabled {
                return [key: true]
            }
            return [key: enabled]
        case .alwaysOn:
            if thinkingEnabled == false {
                throw ReasoningError.cannotDisableReasoning
            }
            return nil
        case .none:
            // .none is non-suppressible: there is no prompt-level knob to
            // turn thinking off. Asking to disable it is identical in
            // outcome to asking .alwaysOn to disable, so it raises the
            // same typed error. The capability gate at MLXLanguageModel
            // routes this to LanguageModelError.unsupportedCapability.
            if thinkingEnabled == false {
                throw ReasoningError.cannotDisableReasoning
            }
            return nil
        }
    }

    /// The closed, empty reasoning block that ends a prompt for a "thinking
    /// enabled" preference.
    ///
    /// - Parameter thinkingEnabled: `true` / `false` to force thinking on / off,
    ///   `nil` when the caller expressed no preference.
    /// - Returns: the block of ``ThinkingOffRender/closedBlock(_:)`` when the
    ///   preference turns thinking off, else `nil`.
    public func closedBlock(forThinkingEnabled thinkingEnabled: Bool?) -> String? {
        guard case .templateFlag(_, _, .closedBlock(let block)) = self,
            turnsThinkingOff(forThinkingEnabled: thinkingEnabled)
        else {
            return nil
        }
        return block
    }

    /// Whether a "thinking enabled" preference turns thinking off.
    ///
    /// - Parameter thinkingEnabled: `true` / `false` to force thinking on / off,
    ///   `nil` when the caller expressed no preference.
    /// - Returns: `true` when the prompt asks the model not to think.
    func turnsThinkingOff(forThinkingEnabled thinkingEnabled: Bool?) -> Bool {
        guard case .templateFlag(_, let defaultOn, _) = self else { return false }
        return !(thinkingEnabled ?? defaultOn)
    }
}

// MARK: - ReasoningChannel

/// The labeled-channel shape of a reasoning protocol: the start delimiter opens a
/// *channel* whose role is named by a short label that follows it, and one shared
/// end delimiter closes every channel whatever its role.
///
/// Gemma 4 is the family that needs this. Its delimiters are real special tokens
/// (`soc_token` id 100 `<|channel>`, `eoc_token` id 101 `<channel|>`) and the
/// reasoning span is named by the label:
///
/// ```
/// <|channel>thought\n ... <channel|>the answer
/// ```
///
/// A plain ``ReasoningConfig`` (start/end delimiter pair) cannot express that.
/// A pair anchored on `<|channel>` emits `thought` as the first word of the
/// thinking; a pair anchored on `<|channel>thought\n` stops matching the moment
/// the label is anything else, leaking the raw opener into the answer.
public struct ReasoningChannel: Sendable, Equatable {

    /// Ends the role label that follows the start delimiter (Gemma 4: a newline).
    public var labelTerminator: String

    /// Labels whose channel carries the answer rather than reasoning.
    ///
    /// Every other label routes to reasoning, which is the safe direction: the text
    /// is still delivered, and no scratchpad or raw marker can reach the answer.
    public var responseLabels: Set<String>

    /// How far past the start delimiter a label may run before the opener counts as
    /// malformed and its text is shown as reasoning instead of consumed as metadata.
    ///
    /// Without a bound, a label that never terminates either buffers the whole
    /// generation or swallows everything up to a distant end delimiter.
    public var maxLabelLength: Int

    public init(
        labelTerminator: String = "\n",
        responseLabels: Set<String>,
        maxLabelLength: Int = 32
    ) {
        self.labelTerminator = labelTerminator
        self.responseLabels = responseLabels
        self.maxLabelLength = maxLabelLength
    }

    /// Gemma 4: `<|channel>thought\n ... <channel|>` carries reasoning.
    ///
    /// No shipped template wraps the answer in a channel, so `content` is listed
    /// defensively: it costs nothing and keeps such an answer out of the thought
    /// stream if one ever appears.
    public static let gemma4 = ReasoningChannel(responseLabels: ["content"])
}

// MARK: - ReasoningBeforeAnswer

/// How a model thinks before an answer that a grammar constrains: the text that opens its
/// reasoning, and the text between the end of its reasoning and its answer.
///
/// The pass writes both texts for the model. The model writes the reasoning between them with no
/// grammar, and the grammar starts after the second text.
public struct ReasoningBeforeAnswer: Sendable, Equatable {

    /// The text the model writes right after the prompt of its template to open its reasoning.
    public var opening: String

    /// The text the model writes after ``ReasoningConfig/endDelimiter`` to open its answer.
    public var answerOpening: String

    /// Creates the declaration.
    ///
    /// - Parameters:
    ///   - opening: the text that opens the reasoning after the prompt.
    ///   - answerOpening: the text that opens the answer after the reasoning.
    public init(opening: String, answerOpening: String) {
        self.opening = opening
        self.answerOpening = answerOpening
    }
}

// MARK: - ReasoningConfig

/// Describes a model's reasoning (chain-of-thought) protocol: the delimiters
/// that bracket its thinking in the decoded generation stream, and how thinking
/// is toggled at prompt time.
///
/// Rides on ``ModelConfiguration`` (and therefore ``ResolvedModelConfiguration``)
/// so it reaches generation-time code via `ModelContext.configuration`, exactly
/// like ``ToolCallFormat``.
public struct ReasoningConfig: Sendable, Equatable {

    /// The marker that opens a reasoning span (e.g. `<think>`).
    public var startDelimiter: String

    /// The marker that closes a reasoning span (e.g. `</think>`).
    public var endDelimiter: String

    /// How a thinking on / off preference is expressed to the chat template.
    public var promptStrategy: ReasoningPromptStrategy

    /// Markers that implicitly leave reasoning without emitting ``endDelimiter``.
    ///
    /// These markers remain part of the generated stream. They are boundaries,
    /// not replacements for the canonical closing delimiter. For example,
    /// Qwen3.5 may begin `<tool_call>` directly from its thinking block.
    public var implicitEndDelimiters: [String]

    /// Whether an implicit end delimiter leaves reasoning only when the payload
    /// of a `<tool_call>` frame follows it: white space, then `{` of a JSON
    /// call or `<function=` of an XML call.
    ///
    /// A model can name the tag while it thinks about its tools. Such a
    /// mention starts no call, thus it stays reasoning. The text after the tag
    /// is held back until it decides. A mention before a line that only looks
    /// like a payload, such as `{the call}`, still leaves the reasoning, and the
    /// rest of the thought is the text of a broken call. With `false`, the
    /// default, the delimiter alone leaves the reasoning; a protocol whose
    /// calls start with another text, for example GLM's bare function name,
    /// keeps the default.
    public var implicitEndNeedsPayload: Bool

    /// How this model safely transitions to its answer when a reasoning budget
    /// is exhausted, or `nil` when hard budget enforcement is unsupported.
    public var budgetTransition: ReasoningBudgetTransition?

    /// The most tokens the model can think in one turn that asked for no
    /// thinking, or `nil` when its template keeps thinking off.
    ///
    /// Some templates state "off" only as a hint: the prompt names an effort,
    /// and the model can still open a reasoning span and not leave it. Declare
    /// the limit for such a model, together with a ``budgetTransition``. A turn
    /// with thinking off then closes its reasoning when the limit is reached
    /// (``ThinkingRender/limitingThinking(tokenizer:)``). The limit covers all
    /// the reasoning spans of the turn together. The default `nil` leaves the
    /// generation of every other protocol unchanged.
    public var thinkingOffTokenLimit: Int?

    /// Diagnostic only: whether ``startDelimiter`` is a registered special token
    /// for this model's tokenizer. Budget enforcement compiles every boundary
    /// with the active tokenizer and does not rely on this hint.
    public var isSpecialToken: Bool

    /// Whether the reasoning of a past assistant turn goes back into the
    /// history render of that turn, as the `reasoning_content` of its message.
    ///
    /// A chat template that keeps the `<think>` block of a past turn writes
    /// that key inside the block. The history render then holds what the model
    /// read while it wrote, thus the render of a later round extends the tokens
    /// the model wrote and a prompt cache carries across the round. A template
    /// that drops the block of a past turn gains nothing from the key, and the
    /// default `false` keeps its renders unchanged.
    public var replaysReasoningIntoHistory: Bool

    /// Whether a past turn that stopped inside the reasoning block its prompt
    /// opened goes back into the history render with its whole text as the
    /// `reasoning_content` of its message, and an empty content.
    ///
    /// A generation that stops on its token budget before the end delimiter
    /// leaves the open block and the partial reasoning in the caches. A chat
    /// template that writes the `reasoning_content` of a past turn inside the
    /// block, and then the end delimiter, renders that turn as the model wrote
    /// it, and then closes the block. A record of the same text as the content
    /// renders it after an empty, closed block, which is not the text the
    /// model wrote. Card `^mf1mwaw` measured that on DeepSeek-V4.
    ///
    /// The flag changes only a turn that does not close its reasoning. A
    /// protocol that also sets ``replaysReasoningIntoHistory`` already
    /// records the reasoning of every turn apart from the content. The default
    /// `false` keeps the renders of every other template unchanged.
    public var replaysUnclosedReasoningIntoHistory: Bool

    /// When non-nil, ``startDelimiter`` opens a *labeled channel* rather than a
    /// reasoning span directly: a role label follows it and decides whether the
    /// span is reasoning or the answer. `nil` (the default) is the plain
    /// delimiter-pair protocol, e.g. `<think>` ... `</think>`.
    public var channel: ReasoningChannel?

    /// Whether generation masks ``endDelimiter`` once a reasoning block has
    /// closed in the pass (``ClosedReasoningEndProcessor``).
    ///
    /// Set it only for a model whose template writes one reasoning block for
    /// each assistant message, and whose end delimiter is one plain token that
    /// the model can sample by mistake after its answer. Flint is such a
    /// model. The default `false` leaves every other protocol unchanged.
    public var masksEndDelimiterAfterClose = false

    /// The text the model writes right after the prompt to open its answer when it does not
    /// think first, or `nil` when the prompt of the template already ends where the answer starts.
    ///
    /// A pass that constrains the answer with a grammar appends this text to its prompt
    /// (``openingAnswer(after:tokenizer:)``), thus the grammar starts where the answer starts
    /// and not where the model writes the header of its message. Set it only for a template
    /// that ends the prompt before that header. Inkling 2 opens its own `<|message_model|>`
    /// frame, and then `<|content_text|>`, after the prompt. Muse Glimmer ends the header that
    /// its template began. A grammar that started at the end of that prompt would forbid the
    /// header the model was trained to write, and the model then fills every string of the
    /// schema with the JSON punctuation it can still choose, or repeats itself. The default
    /// `nil` leaves the prompt of every other protocol unchanged.
    ///
    /// The opening of a model that always thinks closes the block that its template opened
    /// (``answerOpeningClosesReasoning``). A prompt that ends outside such a block stays as it is.
    public var answerOpening: String?

    /// How the model thinks before an answer that a grammar constrains, or `nil` when the grammar
    /// starts right after the prompt.
    ///
    /// Set it only for a model that was measured to answer better so: the reasoning takes time
    /// before the first character of the answer. A request turns the reasoning off with its
    /// reasoning level, and the pass then starts at ``answerOpening``. The default `nil` leaves
    /// such a pass of every other protocol unchanged.
    public var reasoningBeforeAnswer: ReasoningBeforeAnswer?

    /// The template variable that takes a named reasoning effort level, or `nil` when the
    /// template of the model reads no such level.
    ///
    /// A render with thinking on and a named level states the level under this key
    /// (``ThinkingRender/init(config:thinkingEnabled:effort:)``). A render with no level
    /// states nothing under it, thus the template keeps its own default level. A render with
    /// thinking off states a level only when it keeps the template flag on and closes the
    /// block (``ThinkingOffRender/closedBlock(_:)``). The key can be the key of the thinking
    /// flag: the Inkling 2 template reads its level and its off value from `reasoning_effort`.
    public var effortKey: String?

    /// Creates a reasoning protocol.
    ///
    /// - Parameters:
    ///   - startDelimiter: the marker that opens a reasoning span.
    ///   - endDelimiter: the marker that closes a reasoning span.
    ///   - promptStrategy: how thinking on or off reaches the chat template.
    ///   - isSpecialToken: whether `startDelimiter` is one special token.
    ///   - implicitEndDelimiters: markers that leave reasoning without
    ///     `endDelimiter`.
    ///   - implicitEndNeedsPayload: whether such a marker leaves reasoning only
    ///     when the payload of a call follows it.
    ///   - budgetTransition: how the model leaves an exhausted reasoning
    ///     budget, or `nil` when no safe transition is known.
    ///   - replaysReasoningIntoHistory: whether a past turn's reasoning goes
    ///     back into its history render.
    ///   - replaysUnclosedReasoningIntoHistory: whether a past turn that
    ///     stopped inside its reasoning goes back into its history render as
    ///     reasoning.
    ///   - channel: the labeled-channel shape of the protocol, or `nil` for a
    ///     plain delimiter pair.
    public init(
        startDelimiter: String,
        endDelimiter: String,
        promptStrategy: ReasoningPromptStrategy,
        isSpecialToken: Bool = false,
        implicitEndDelimiters: [String] = [],
        implicitEndNeedsPayload: Bool = false,
        budgetTransition: ReasoningBudgetTransition? = nil,
        replaysReasoningIntoHistory: Bool = false,
        replaysUnclosedReasoningIntoHistory: Bool = false,
        channel: ReasoningChannel? = nil
    ) {
        self.startDelimiter = startDelimiter
        self.endDelimiter = endDelimiter
        self.promptStrategy = promptStrategy
        self.isSpecialToken = isSpecialToken
        self.implicitEndDelimiters = implicitEndDelimiters
        self.implicitEndNeedsPayload = implicitEndNeedsPayload
        self.budgetTransition = budgetTransition
        self.replaysReasoningIntoHistory = replaysReasoningIntoHistory
        self.replaysUnclosedReasoningIntoHistory = replaysUnclosedReasoningIntoHistory
        self.channel = channel
    }

    /// A copy of this protocol that declares `transition` as validated for a
    /// hard reasoning budget.
    ///
    /// Families share wire syntax far more often than they share training, so
    /// a validated transition is expressed as a delta on the protocol instead
    /// of a second copy of it: the delimiters keep one definition, and the
    /// only thing a family adapter restates is what it measured.
    public func declaringBudgetTransition(
        _ transition: ReasoningBudgetTransition
    ) -> ReasoningConfig {
        var copy = self
        copy.budgetTransition = transition
        return copy
    }

    // MARK: - Presets

    /// Generic `<think>`/`</think>` protocol toggled by the `enable_thinking`
    /// chat-template flag (default on).
    ///
    /// This deliberately declares no budget transition. Sharing delimiters and
    /// a template flag does not imply that two model families were trained to
    /// respond to the same forced early-stop sequence.
    public static let thinkTagsWithEnableThinking = ReasoningConfig(
        startDelimiter: "<think>", endDelimiter: "</think>",
        promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: true),
        isSpecialToken: true)

    /// Always-on `<think>`/`</think>` with no prompt-level off switch
    /// (DeepSeek-R1 and its distills). The protocol does not claim a known-safe
    /// hard-budget transition; applications may opt into one explicitly after
    /// validating it for their exact model and tokenizer.
    ///
    /// The templates of DeepSeek-R1 and LFM2.5-2.6B open the block, thus an answer that a grammar
    /// constrains closes it first.
    public static let alwaysOnThinking: ReasoningConfig = {
        var config = ReasoningConfig(
            startDelimiter: "<think>", endDelimiter: "</think>",
            promptStrategy: .alwaysOn)
        config.answerOpening = "\n</think>\n\n"
        return config
    }()

    /// Gemma 4's protocol: labeled channels (see ``ReasoningChannel/gemma4``), toggled
    /// via `enable_thinking`, whose template default is thinking off.
    ///
    /// Shared here rather than spelled per model because four types (text, unified,
    /// and the LLM and VLM entry points) declare the same protocol.
    ///
    /// Gemma 4's templates differ in how much they prefill, and the 31B template
    /// suppresses the generation prompt entirely after a tool call or tool response.
    /// The model then opens the channel itself, so without this config its delimiters
    /// reach the caller as literal text.
    ///
    /// A tool call opened inside a thought channel ends it, since the model does not
    /// always close the channel first.
    public static let gemma4 = ReasoningConfig(
        startDelimiter: "<|channel>", endDelimiter: "<channel|>",
        promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: false),
        isSpecialToken: true,
        implicitEndDelimiters: ["<|tool_call>"],
        channel: .gemma4)
}

// MARK: - Opening the answer after a prompt

extension ReasoningConfig {

    /// Whether ``answerOpening`` closes the reasoning block that the template opened. Such a
    /// model starts its answer outside its thinking although its template cannot turn it off.
    public var answerOpeningClosesReasoning: Bool {
        answerOpening?.contains(endDelimiter) == true
    }

    /// The tokens of a rendered prompt that ends with ``answerOpening``, one time, whether the
    /// template already wrote it or not.
    ///
    /// - Parameters:
    ///   - promptTokens: the tokens of a render with thinking off.
    ///   - tokenizer: the tokenizer of the model.
    /// - Returns: the tokens of the prompt that ends where the answer starts: `promptTokens`
    ///   unchanged when the protocol declares no ``answerOpening``, or when the opening closes a
    ///   reasoning block that the prompt does not end in.
    public func openingAnswer(after promptTokens: [Int], tokenizer: any Tokenizer) -> [Int] {
        let prompt = endingBeforeAnswer(promptTokens, tokenizer: tokenizer)
        if answerOpeningClosesReasoning, openBlockStart(in: prompt, tokenizer: tokenizer) == nil {
            return promptTokens
        }
        return prompt + openingTokens(tokenizer)
    }

    /// The tokens of a rendered prompt without the ``answerOpening`` the template ended it with.
    ///
    /// The opening is the header of a text frame. A model that calls a tool writes a frame of
    /// another kind, which cannot start inside that one: a call written there is text. Thus the
    /// prompt of a turn with tools ends before the header, and the model opens the frame it
    /// wants.
    ///
    /// - Parameters:
    ///   - promptTokens: the tokens of a render.
    ///   - tokenizer: the tokenizer of the model.
    /// - Returns: the tokens of the prompt before the opening: `promptTokens` unchanged when they
    ///   do not end with it, or when the protocol declares no ``answerOpening``.
    func endingBeforeAnswer(_ promptTokens: [Int], tokenizer: any Tokenizer) -> [Int] {
        let opening = openingTokens(tokenizer)
        guard promptTokens.suffix(opening.count).elementsEqual(opening) else { return promptTokens }
        return promptTokens.dropLast(opening.count)
    }

    /// The tokens of ``answerOpening``, none when the protocol declares none.
    private func openingTokens(_ tokenizer: any Tokenizer) -> [Int] {
        answerOpening.map { tokenizer.encode(text: $0, addSpecialTokens: false) } ?? []
    }
}

// MARK: - Closing the reasoning of a prompt

extension ReasoningConfig {

    /// The tokens of a rendered prompt, with `closedBlock` in place of the
    /// open reasoning block at its end.
    ///
    /// A template that primes reasoning ends its generation prompt with
    /// ``startDelimiter`` and whitespace. The result cuts the prompt at the
    /// token where that open block starts, and appends the tokens of the text
    /// before the delimiter in that token and of `closedBlock`. A prompt with no
    /// open block at its end keeps all its tokens, and `closedBlock` follows
    /// them.
    ///
    /// The result encodes the closed block whole. A tokenizer can merge the
    /// whitespace inside the block (two newlines can be one token), thus the
    /// result holds the tokens that a render with the block in its text holds,
    /// and a later render of the turn extends them.
    ///
    /// - Parameters:
    ///   - promptTokens: the tokens of a render with thinking on.
    ///   - closedBlock: the closed, empty reasoning block that ends the prompt.
    ///   - tokenizer: the tokenizer of the model.
    /// - Returns: the tokens of the prompt that ends with `closedBlock`.
    public func closingReasoning(
        in promptTokens: [Int], with closedBlock: String, tokenizer: any Tokenizer
    ) -> [Int] {
        let cut = openBlockStart(in: promptTokens, tokenizer: tokenizer)
        let keptCount = cut?.tokenIndex ?? promptTokens.count
        let text = (cut?.leadingText ?? "") + closedBlock
        return Array(promptTokens.prefix(keptCount))
            + tokenizer.encode(text: text, addSpecialTokens: false)
    }

    /// Where the open reasoning block at the end of `promptTokens` starts.
    ///
    /// The search decodes ever longer suffixes of the prompt. It stops at the
    /// first suffix whose text, without its trailing whitespace, ends with
    /// ``startDelimiter``. It gives up at the first suffix whose text is not
    /// whitespace after a part of the delimiter, because the prompt then ends
    /// outside a reasoning block.
    ///
    /// - Parameters:
    ///   - promptTokens: the tokens of the prompt.
    ///   - tokenizer: the tokenizer of the model.
    /// - Returns: the index of the token where the block starts and the text of
    ///   that token before the delimiter, or `nil` when the prompt does not end
    ///   in an open block.
    private func openBlockStart(
        in promptTokens: [Int], tokenizer: any Tokenizer
    ) -> (tokenIndex: Int, leadingText: String)? {
        guard !startDelimiter.isEmpty else { return nil }
        for tokenIndex in promptTokens.indices.reversed() {
            let suffix = tokenizer.decode(tokenIds: Array(promptTokens[tokenIndex...]))
            let core = suffix.droppingTrailingWhitespace()
            if core.hasSuffix(startDelimiter) {
                return (tokenIndex, String(core.dropLast(startDelimiter.count)))
            }
            guard startDelimiter.hasSuffix(core) else { return nil }
        }
        return nil
    }
}

extension StringProtocol {

    /// The text without the whitespace at its end.
    fileprivate func droppingTrailingWhitespace() -> SubSequence {
        var end = endIndex
        while end > startIndex, self[index(before: end)].isWhitespace {
            end = index(before: end)
        }
        return self[startIndex ..< end]
    }
}

/// A reasoning block a chat template prefilled at the end of a prompt.
struct PrefilledReasoningBlock: Equatable {
    /// Tokens the block spans at the end of the prompt.
    let tokenCount: Int
    /// Whether the block is still open, so the reply continues inside it. A closed, empty
    /// block turns reasoning off.
    let isOpen: Bool
}

extension ReasoningConfig {
    /// The shortest token tail covering an empty or open reasoning block at the prompt's end.
    func prefilledBlock(endingPrompt promptTokens: [Int], tokenizer: any Tokenizer)
        -> PrefilledReasoningBlock?
    {
        guard !startDelimiter.isEmpty, !promptTokens.isEmpty else { return nil }
        func decode(_ count: Int) -> String {
            tokenizer.decode(
                tokenIds: Array(promptTokens.suffix(count)), skipSpecialTokens: false
            ).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let longestBlock = startDelimiter.count + endDelimiter.count
        var count = 1
        var lower = 1
        while true {
            let tail = decode(count)
            if let start = tail.range(of: startDelimiter, options: .backwards) {
                let body = tail[start.upperBound...]
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                guard body.isEmpty || body == endDelimiter else { return nil }
                var upper = count
                while lower < upper {
                    let middle = lower + (upper - lower) / 2
                    if decode(middle).contains(startDelimiter) {
                        upper = middle
                    } else {
                        lower = middle + 1
                    }
                }
                return PrefilledReasoningBlock(tokenCount: lower, isOpen: body.isEmpty)
            }
            if count == promptTokens.count || tail.count(where: { !$0.isWhitespace }) > longestBlock
            {
                return nil
            }
            lower = count + 1
            count += min(count, promptTokens.count - count)
        }
    }
}
