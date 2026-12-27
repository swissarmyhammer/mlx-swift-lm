// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXVLM

/// ``PromptEmbeddings`` embeds a prompt of text one chunk at a time.
struct PromptEmbeddingsTests {

    /// The tokens 0 to 9 as a prompt, embedded two wide: token `t` gives `[t, -t]`.
    private static var tokens: MLXArray { MLXArray(0 ..< Int32(10)).reshaped(1, 10) }

    private static func embed(_ tokens: MLXArray) -> MLXArray {
        stacked([tokens, -tokens], axis: -1)
    }

    @Test func aPromptOfTextEmbedsOnlyTheChunk() {
        var embedded: [[Int32]] = []
        let embeddings = PromptEmbeddings(spliced: nil, tokens: Self.tokens) {
            embedded.append($0.asArray(Int32.self))
            return Self.embed($0)
        }
        #expect(embeddings.count == 10)
        #expect(embeddings[2 ..< 5].asArray(Int32.self) == [2, -2, 3, -3, 4, -4])
        #expect(embeddings[8...].asArray(Int32.self) == [8, -8, 9, -9])
        #expect(embedded == [[2, 3, 4], [8, 9]])
    }

    /// An image can have more positions than tokens.
    @Test func aPromptWithAnImageCutsItsSplicedEmbeddings() {
        let spliced = Self.embed(MLXArray(100 ..< Int32(112)).reshaped(1, 12))
        let embeddings = PromptEmbeddings(spliced: spliced, tokens: Self.tokens) { _ in
            Issue.record("A spliced prompt is embedded")
            return spliced
        }
        #expect(embeddings.count == 12)
        #expect(embeddings[0 ..< 1].asArray(Int32.self) == [100, -100])
        #expect(embeddings[11...].asArray(Int32.self) == [111, -111])
    }
}
