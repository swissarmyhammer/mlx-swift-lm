// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// The thinking state that one render of a prompt carries into the chat
/// template.
///
/// A ``ReasoningPromptStrategy`` tells how a thinking on or off preference
/// reaches the template. A strategy that renders thinking off as a flag passes
/// the flag through the template variables. A strategy that renders thinking
/// off as a closed block (``ThinkingOffRender/closedBlock(_:)``, Qwen 3.5) keeps
/// the flag on, and ``prepare(_:processor:tokenizer:)`` puts the closed block in
/// place of the open block at the end of the render. The start of the prompt is
/// then the same with thinking on and off, and a prompt cache carries across
/// the turns.
///
/// A template can also end the prompt inside a text frame of the model when
/// thinking is off. A tool call is a frame of its own and cannot start there,
/// so ``prepare(_:processor:tokenizer:)`` ends the prompt of a turn with tools
/// before that frame.
///
/// ``ChatSession`` and the executor of `MLXFoundationModels` render each prompt
/// through this type. A caller that prepares a prompt itself can also use it.
public struct ThinkingRender: Sendable {

    /// The template variables that state the thinking flag, or nil when the
    /// render states none.
    public let additionalContext: [String: any Sendable]?

    /// The reasoning protocol of the model, or nil when the caller names none.
    private let config: ReasoningConfig?

    /// Whether the render asks the model not to think.
    private let turnsThinkingOff: Bool

    /// The closed block that ends the prompt, or nil when the render closes
    /// none.
    private let closedBlock: String?

    /// A render that states no thinking flag, closes no block and keeps the
    /// prompt as the template writes it.
    public init() {
        self.init(unstatedUnder: nil)
    }

    /// A render that states no thinking flag and closes no block.
    ///
    /// - Parameter config: the reasoning protocol of the model, or nil when
    ///   the model declares none.
    private init(unstatedUnder config: ReasoningConfig?) {
        additionalContext = nil
        closedBlock = nil
        turnsThinkingOff = false
        self.config = config
    }

    /// The render of a "thinking enabled" preference under `config`.
    ///
    /// - Parameters:
    ///   - config: the reasoning protocol of the model.
    ///   - thinkingEnabled: `true` / `false` to force thinking on / off,
    ///     `nil` when the caller expressed no preference. With `nil`, the
    ///     render states the default of the strategy.
    ///   - effort: the named reasoning effort level, for example `low`, or `nil` to keep
    ///     the default level of the template. The render states it under the
    ///     ``ReasoningConfig/effortKey`` of `config` when the template renders thinking on.
    ///     That includes thinking off as a closed block: the template writes the level at the
    ///     start of the prompt, thus the render of thinking off must name the level of the
    ///     turns with thinking on, or the prompt cache holds no part of it. A protocol with no
    ///     effort key ignores it.
    /// - Throws: ``ReasoningError/cannotDisableReasoning`` when `false` is
    ///   requested on a strategy that cannot turn thinking off.
    public init(config: ReasoningConfig, thinkingEnabled: Bool?, effort: String? = nil) throws {
        let strategy = config.promptStrategy
        var context = try strategy.additionalContext(forThinkingEnabled: thinkingEnabled)
        let closedBlock = strategy.closedBlock(forThinkingEnabled: thinkingEnabled)
        let turnsThinkingOff = strategy.turnsThinkingOff(forThinkingEnabled: thinkingEnabled)
        if let effort, let effortKey = config.effortKey, case .templateFlag = strategy,
            !turnsThinkingOff || closedBlock != nil
        {
            context = (context ?? [:]).merging([effortKey: effort]) { _, level in level }
        }
        additionalContext = context
        self.closedBlock = closedBlock
        self.turnsThinkingOff = turnsThinkingOff
        self.config = config
    }

    /// The components that hold a generation from this render to the
    /// ``ReasoningConfig/thinkingOffTokenLimit`` of the model.
    ///
    /// The limit is an upper bound for a model that thinks although the render
    /// asked it not to. It reserves no room in `maxTokens`: a generation with a
    /// smaller token limit ends there.
    ///
    /// - Parameter tokenizer: the tokenizer of the model.
    /// - Returns: the components with the thinking budget, or empty components
    ///   when thinking is on or the model declares no limit.
    /// - Throws: ``ThinkingBudgetError`` when the protocol of the model cannot
    ///   close its reasoning.
    public func limitingThinking(tokenizer: any Tokenizer) throws -> GenerationComponents {
        guard turnsThinkingOff, let config, let limit = config.thinkingOffTokenLimit else {
            return GenerationComponents()
        }
        let plan = try ThinkingBudgetPlan(
            configuration: ThinkingBudgetConfiguration(
                maximumTokenCount: limit, coversLaterSpans: true),
            reasoning: config, tokenizer: tokenizer)
        return GenerationComponents(logitProcessorFactory: { ThinkingBudgetProcessor(plan: plan) })
    }

    /// The render of a thinking switch that a caller can leave unset.
    ///
    /// The switch applies only when the model declares a reasoning protocol.
    /// With an unset switch, or a model with no reasoning protocol, the template
    /// gets the variables of the caller unchanged.
    ///
    /// - Parameters:
    ///   - thinkingSwitch: `true` / `false` to turn thinking on / off, or nil
    ///     to keep the default of the template.
    ///   - config: the reasoning protocol of the model, or nil when the model
    ///     declares none.
    /// - Throws: ``ReasoningError/cannotDisableReasoning`` when `false` is
    ///   requested on a strategy that cannot turn thinking off.
    public init(thinkingSwitch: Bool?, config: ReasoningConfig?) throws {
        guard let thinkingSwitch, let config else {
            self.init(unstatedUnder: config)
            return
        }
        try self.init(config: config, thinkingEnabled: thinkingSwitch)
    }

    /// The template variables of a render: `base`, with the variables of this
    /// render in place of the same keys.
    ///
    /// - Parameter base: the template variables of the caller, or nil.
    /// - Returns: the merged variables, or `base` when this render states none.
    public func templateContext(over base: [String: any Sendable]?) -> [String: any Sendable]? {
        guard let additionalContext else { return base }
        return (base ?? [:]).merging(additionalContext) { _, stated in stated }
    }

    /// Renders `input` through `processor` with the template variables of
    /// this render, and closes the reasoning block at the end of the render
    /// when the strategy asks for it. The prompt of an input with tools ends
    /// before the ``ReasoningConfig/answerOpening`` that the template wrote,
    /// thus the model can open a tool frame.
    ///
    /// - Parameters:
    ///   - input: the input to render. The template variables of this render
    ///     replace the same keys of its `additionalContext`.
    ///   - processor: the processor of the model, which renders the prompt.
    ///   - tokenizer: the tokenizer of the model.
    /// - Returns: the prepared prompt.
    /// - Throws: the error of the processor.
    public func prepare(
        _ input: UserInput, processor: any UserInputProcessor, tokenizer: any Tokenizer
    ) async throws -> LMInput {
        var input = input
        input.additionalContext = templateContext(over: input.additionalContext)
        let prepared = try await processor.prepare(input: input)
        guard let config else { return prepared }
        if let closedBlock {
            return Self.closingReasoning(
                of: prepared, config: config, block: closedBlock, tokenizer: tokenizer)
        }
        guard config.answerOpening != nil, input.tools?.isEmpty == false else { return prepared }
        return Self.replacingTokens(of: prepared) {
            config.endingBeforeAnswer($0, tokenizer: tokenizer)
        }
    }

    /// `input` with `block` in place of the open reasoning block at its end,
    /// in the rank and the mask presence of `input`, thus the model sees the
    /// shape its processor makes.
    ///
    /// - Parameters:
    ///   - input: the prepared prompt with thinking on.
    ///   - config: the reasoning protocol whose start delimiter opens the
    ///     block.
    ///   - block: the closed, empty reasoning block that ends the prompt.
    ///   - tokenizer: the tokenizer of the model.
    /// - Returns: the prompt that ends with `block`.
    private static func closingReasoning(
        of input: LMInput, config: ReasoningConfig, block: String, tokenizer: any Tokenizer
    ) -> LMInput {
        replacingTokens(of: input) {
            config.closingReasoning(in: $0, with: block, tokenizer: tokenizer)
        }
    }

    /// `input` with the ``ReasoningConfig/answerOpening`` of `config` at its end, one time, in the
    /// rank and the mask presence of `input`, thus a pass that constrains the answer starts its
    /// grammar where the answer starts.
    ///
    /// - Parameters:
    ///   - input: the prepared prompt with thinking off.
    ///   - config: the reasoning protocol whose answer opening ends the prompt.
    ///   - tokenizer: the tokenizer of the model.
    /// - Returns: the prompt that ends with the answer opening, or `input` unchanged when
    ///   `config` declares none.
    public static func openingAnswer(
        of input: LMInput, config: ReasoningConfig, tokenizer: any Tokenizer
    ) -> LMInput {
        guard config.answerOpening != nil else { return input }
        return replacingTokens(of: input) {
            config.openingAnswer(after: $0, tokenizer: tokenizer)
        }
    }

    /// `input` with the tokens `transform` makes from its tokens, in the rank and the mask
    /// presence of `input`, thus the model sees the shape its processor makes.
    ///
    /// - Parameters:
    ///   - input: the prepared prompt.
    ///   - transform: makes the new tokens of the prompt from its tokens.
    /// - Returns: the prompt with the new tokens and the media of `input`.
    private static func replacingTokens(
        of input: LMInput, with transform: ([Int]) -> [Int]
    ) -> LMInput {
        let promptTokens = input.text.tokens
        let replaced = transform(promptTokens.asArray(Int.self))
        var replacedTokens = MLXArray(replaced.map { Int32($0) }).asType(promptTokens.dtype)
        if promptTokens.ndim == LMInput.Text.batchedTokenRank {
            replacedTokens = replacedTokens[.newAxis, 0...]
        }
        let replacedMask = input.text.mask.map { ones(like: replacedTokens).asType($0.dtype) }
        return LMInput(
            text: .init(tokens: replacedTokens, mask: replacedMask),
            image: input.image, video: input.video, audio: input.audio)
    }
}

extension LMInput.Text {

    /// The rank of a batched token tensor (`[1, N]`) from a VLM processor.
    /// LLM processors make rank-1 tokens (`[N]`).
    package static let batchedTokenRank = 2
}
