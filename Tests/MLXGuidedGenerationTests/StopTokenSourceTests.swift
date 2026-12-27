// Copyright © 2026 Apple Inc.

import MLXLMCommon
import Testing

@testable import MLXGuidedGeneration

/// Model-free tests of the one stop set of a model: `ModelConfiguration.stopTokenIDs(for:)`
/// joins `extraEOSTokens` (string → id via the tokenizer), `eosTokenIds` (inserted directly)
/// and the tokenizer's primary EOS, and a grammar needs at least one of them.
@Suite
struct StopTokenSourceTests {

    /// Configurable tokenizer: token at index `i` has id `i`; `eosID` (if set)
    /// is surfaced as the tokenizer's primary EOS. Mirrors the existing
    /// `SmallTokenizer`/`ByteTokenizer` stubs in this target.
    private struct ListTokenizer: MLXLMCommon.Tokenizer {
        let tokens: [String]
        let eosID: Int?

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { tokens.firstIndex(of: token) }
        func convertIdToToken(_ id: Int) -> String? {
            guard id >= 0, id < tokens.count else { return nil }
            return tokens[id]
        }
        var bosToken: String? { nil }
        var eosToken: String? { eosID.flatMap { convertIdToToken($0) } }
        var unknownToken: String? { nil }
        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [] }
    }

    @Test("extraEOSTokens in the configuration are mapped to ids and included")
    func extraEOSTokensFromConfigurationAreIncluded() {
        let tokenizer = ListTokenizer(tokens: ["a", "<end_of_turn>", "b"], eosID: nil)
        let config = ModelConfiguration(id: "test", extraEOSTokens: ["<end_of_turn>"])

        let stop = config.stopTokenIDs(for: tokenizer)

        #expect(stop == [1])  // only the configured extra token; ids 0 ("a") and 2 ("b") excluded
    }

    @Test("eosTokenIds in the configuration are included directly")
    func eosTokenIdsFromConfigurationAreIncluded() {
        let tokenizer = ListTokenizer(tokens: ["a", "b"], eosID: nil)
        var config = ModelConfiguration(id: "test")
        config.eosTokenIds = [99, 100]

        let stop = config.stopTokenIDs(for: tokenizer)

        #expect(stop.contains(99))
        #expect(stop.contains(100))
    }

    @Test("the tokenizer's primary EOS is included")
    func tokenizerPrimaryEOSIsIncluded() {
        let tokenizer = ListTokenizer(tokens: ["a", "</s>"], eosID: 1)
        let config = ModelConfiguration(id: "test")

        let stop = config.stopTokenIDs(for: tokenizer)

        #expect(stop == [1])  // empty config ⇒ tokenizer EOS is the only stop id
    }

    @Test("all three configuration-borne sources union together")
    func allSourcesUnion() {
        let tokenizer = ListTokenizer(
            tokens: ["a", "<end_of_turn>", "</s>"], eosID: 2)
        var config = ModelConfiguration(id: "test", extraEOSTokens: ["<end_of_turn>"])
        config.eosTokenIds = [99]

        let stop = config.stopTokenIDs(for: tokenizer)

        #expect(stop.contains(1))  // extraEOSTokens → "<end_of_turn>"
        #expect(stop.contains(2))  // tokenizer EOS → "</s>"
        #expect(stop.contains(99))  // eosTokenIds direct
    }

    @Test("a model without a stop token in its vocabulary gets no grammar", arguments: [[], [99]])
    func missingStopTokenThrows(eosTokenIds: Set<Int>) throws {
        let tokenizer = ListTokenizer(tokens: ["{", "}"], eosID: nil)
        let config = ModelConfiguration(id: "org/endless", eosTokenIds: eosTokenIds)

        let error = #expect(throws: GrammarError.self) {
            try GrammarTokenizer(tokenizer: tokenizer, configuration: config)
        }
        let message = try #require(error?.errorDescription)
        #expect(message.contains("org/endless"))
        #expect(message.contains("eos_token_id"))
    }
}
