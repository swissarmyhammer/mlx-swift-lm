// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// Utility that identifies JSON-closing tokens in a tokenizer's vocabulary
/// and produces a logit bias array.
public enum ClosingTokenBias {

    // MARK: - Constants

    /// The bias of every stop token.
    static let tier1Bias: Float = 200.0
    /// The bias of every tier-2 closing token: `"`, `}`, `]` and the digits.
    static let tier2Bias: Float = 100.0

    private static let tier2Characters: Set<String> = [
        "\"", "}", "]",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    ]

    // MARK: - Public API

    /// Returns an MLXArray of shape [vocabSize]. Closing tokens get a large
    /// positive value (tiered by priority), all others get 0.0.
    ///
    /// Tier 1 (+200): the stop tokens
    /// Tier 2 (+100): `"`, `}`, `]`, single digits `0`-`9`
    ///
    /// - Parameters:
    ///   - tokenizer: The tokenizer whose vocabulary the array covers.
    ///   - stopTokenIDs: The tokens that end a generation; one outside the vocabulary is left out.
    public static func compute(tokenizer: any Tokenizer, stopTokenIDs: Set<Int>) -> MLXArray {
        let tokens = TokenizerVocabulary.tokens(of: tokenizer)
        let vocabSize = tokens.count

        var biases = [Float](repeating: 0.0, count: vocabSize)

        for (id, token) in tokens.enumerated() where tier2Characters.contains(token) {
            biases[id] = tier2Bias
        }

        // Tier 1 comes last, so it overrides tier 2 on a stop token of both.
        for id in stopTokenIDs where biases.indices.contains(id) {
            biases[id] = tier1Bias
        }

        return MLXArray(biases)
    }
}
