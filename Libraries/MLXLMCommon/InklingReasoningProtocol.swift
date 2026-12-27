// Copyright © 2026 Apple Inc.

/// Inkling-family reasoning protocol declarations.
///
/// Inkling models reason inside a `<|content_thinking|>` message frame and
/// leave it at `<|end_message|>`, the boundary that ends every frame. As in
/// ``OnyxReasoningProtocol``, the frame syntax is declared once and each family
/// adds only the transition it was measured with.
///
/// The template reads the thinking effort from `reasoning_effort`, a level name
/// or a number and not a Boolean. Thinking off is the level `none`; thinking on
/// keeps the default level of the template, or the level the caller set. The
/// template writes the reasoning of every past assistant message in its own
/// thinking frame, thus the history replays it. The template writes no
/// generation prompt: the model opens its answer frame itself, and a guided
/// pass appends that header (``answerOpening``) before its grammar starts. The
/// template of another model of the family can write that header itself when
/// thinking is off: a pass with no tools then keeps it, and a turn with tools
/// drops it, because a tool call cannot start inside a text frame.
public enum InklingReasoningProtocol {
    /// The template variable that sets the thinking effort.
    public static let effortKey = "reasoning_effort"

    /// The effort level that turns thinking off.
    public static let thinkingOffEffort = "none"

    /// The header of the frame of the answer: the model frame, then the text payload. The
    /// template writes no generation prompt, thus the model writes this header itself after
    /// the prompt.
    public static let answerOpening = "<|message_model|><|content_text|>"

    /// The thinking frame and the header of the answer frame, without claiming that a
    /// hard-budget transition is safe for the model.
    public static let frames: ReasoningConfig = {
        var config = ReasoningConfig(
            startDelimiter: "<|content_thinking|>", endDelimiter: "<|end_message|>",
            promptStrategy: .templateFlag(
                key: effortKey, defaultOn: true, thinkingOff: .templateValue(thinkingOffEffort)),
            isSpecialToken: true,
            replaysReasoningIntoHistory: true)
        config.answerOpening = answerOpening
        config.effortKey = effortKey
        return config
    }()

    /// Inkling 2, which answers from a frame that was only closed.
    ///
    /// `<|end_message|>` ends the frame without ending the turn, so the model
    /// opens its own `<|content_text|>` frame next and closing the frame is the
    /// whole transition. Measured on `Inkling-2-Mini-4bit`: over 20 forced cuts
    /// the model always answered the user and never resumed reasoning.
    ///
    /// The effort `none` is only a hint: in a turn with tools a model of the
    /// family can still open a thinking frame, and then repeat itself up to the
    /// token limit. The model thus declares the limit of such a turn.
    public static let inkling2: ReasoningConfig = {
        var config = frames.declaringBudgetTransition(.immediate)
        config.thinkingOffTokenLimit = 1024
        return config
    }()
}
