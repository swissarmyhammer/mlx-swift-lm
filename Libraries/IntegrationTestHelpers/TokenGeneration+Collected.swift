// Copyright © 2026 Apple Inc.

import MLXLMCommon

extension AsyncStream<TokenGeneration> {

    /// The tokens of a generation and its completion info, once it ends.
    public func collected() async -> (tokens: [Int], info: GenerateCompletionInfo?) {
        var tokens = [Int]()
        var info: GenerateCompletionInfo?
        for await event in self {
            switch event {
            case .token(let token): tokens.append(token)
            case .info(let completion): info = completion
            }
        }
        return (tokens, info)
    }
}
