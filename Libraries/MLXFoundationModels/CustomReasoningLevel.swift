// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels

/// What the text of a `.custom` reasoning level asks for: thinking on or off, and the effort
/// level that the template writes.
///
/// The text is the name of an effort level, for example `low`, or ``thinkingOffName``, or
/// ``thinkingOffName`` and the name of the level that stays, for example `no_think low`. White
/// space at the ends and the case of the letters do not matter.
struct CustomReasoningLevel: Equatable {

    /// The word that turns thinking off.
    private static let thinkingOffName = "no_think"

    /// Whether the model thinks.
    let thinkingEnabled: Bool

    /// The name of the effort level, or nil to keep the default level of the template.
    let effort: String?

    /// Thinking off, in a prompt that keeps the level `effort`.
    init(thinkingOffKeeping effort: String?) {
        thinkingEnabled = false
        self.effort = effort
    }

    /// Reads the text of a `.custom` level.
    init(_ text: String) {
        let words = text.lowercased().split(whereSeparator: \.isWhitespace).map(String.init)
        thinkingEnabled = words.first != Self.thinkingOffName
        let effort = words.dropFirst(thinkingEnabled ? 0 : 1).joined(separator: " ")
        self.effort = effort.isEmpty ? nil : effort
    }

    /// The text of the level.
    var text: String {
        [thinkingEnabled ? nil : Self.thinkingOffName, effort].compactMap(\.self)
            .joined(separator: " ")
    }
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
extension ContextOptions.ReasoningLevel {

    /// The level that turns thinking off for one turn of a session whose other turns have
    /// `level`.
    ///
    /// Some templates write the effort level at the start of the prompt (Qwen 3.8, Qwen4). A
    /// turn that turns thinking off and drops the level changes that start, thus the prompt
    /// cache of the session is of no use and the model reads the whole conversation again. This
    /// level keeps the name of `level` in the prompt, and only the end of the prompt changes.
    ///
    /// - Parameter level: the level of the other turns, or nil for none.
    /// - Returns: `.custom("no_think")`, with the effort name of `level` after it when `level`
    ///   has one.
    public static func thinkingOff(keepingEffortOf level: Self?) -> Self {
        let effort = MLXLanguageModel.Executor.reasoningEffort(for: level)
        return .custom(CustomReasoningLevel(thinkingOffKeeping: effort).text)
    }
}

#endif  // canImport(FoundationModels, _version: 2)
#endif  // FoundationModelsIntegration
