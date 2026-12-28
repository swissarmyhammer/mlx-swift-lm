// Copyright © 2026 Apple Inc.

/// The reasoning protocol of OpenAI Harmony, which GPT-OSS writes.
///
/// The model reasons in a frame on the `analysis` channel and answers in one on the `final`
/// channel. ``HarmonyStreamAdapter`` reads both from the tokens, thus GPT-OSS declares no
/// ``ModelConfiguration/reasoningConfig``, and a host need not declare that it reasons. A pass
/// that constrains the answer takes the protocol from the response format
/// (``ToolCallFormat/framedReasoning``).
public enum HarmonyReasoningProtocol {
    private typealias Tag = HarmonyFrameParser.Tag

    /// The rest of the header of the answer frame. The template ends its generation prompt with
    /// `<|start|>assistant`, and the model writes the channel and the start of the message.
    public static let answerOpening = "\(Tag.channel)final\(Tag.message)"

    /// The reasoning frame and the header of the answer frame.
    public static let frames: ReasoningConfig = {
        var config = ReasoningConfig(
            startDelimiter: "\(Tag.channel)analysis\(Tag.message)", endDelimiter: Tag.end,
            promptStrategy: .none,
            isSpecialToken: true)
        config.answerOpening = answerOpening
        return config
    }()
}

extension ToolCallFormat {
    /// The reasoning protocol that the format itself fixes, for a model that declares none.
    package var framedReasoning: ReasoningConfig? {
        self == .gptOSS ? HarmonyReasoningProtocol.frames : nil
    }
}
