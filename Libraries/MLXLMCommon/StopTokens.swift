// Copyright © 2026 Apple Inc.

extension ModelConfiguration {

    /// The tokens that end a generation of the model: the one stop set of plain generation,
    /// drafting and every grammar.
    ///
    /// It joins three sources, and a chat model may need any of them to stop:
    ///
    /// 1. ``eosTokenIds``, which `config.json` and `generation_config.json` state. Gemma 3, for
    ///    example, states `[1, 106]` for `<eos>` and `<end_of_turn>`, and a checkpoint without a
    ///    `tokenizer_config.json` states its stop tokens nowhere else.
    /// 2. The end-of-sequence token of `tokenizer`, if it names one.
    /// 3. ``extraEOSTokens``, which a registry entry states as text. A caller that needs another
    ///    stop token adds it there.
    ///
    /// - Parameter tokenizer: The tokenizer of the model.
    /// - Returns: The token IDs, or an empty set when no source states one.
    public func stopTokenIDs(for tokenizer: any Tokenizer) -> Set<Int> {
        eosTokenIds
            .union(extraEOSTokens.compactMap(tokenizer.convertTokenToId))
            .union([tokenizer.eosTokenId].compactMap(\.self))
    }
}

extension ModelContext {

    /// The tokens that end a generation of the model. See ``ModelConfiguration/stopTokenIDs(for:)``.
    public var stopTokenIDs: Set<Int> {
        configuration.stopTokenIDs(for: tokenizer)
    }
}
