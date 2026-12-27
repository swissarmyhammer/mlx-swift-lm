// Copyright © 2026 Apple Inc.

import MLX

/// The input embeddings of a prompt, for a prefill that feeds it one chunk at a time.
///
/// Image features go into the embeddings of the whole prompt, thus a prompt with an image holds
/// them all. A prompt of text embeds each chunk when the chunk is fed: 32K tokens of a model
/// 6,656 wide would hold 436 MB of `float16` for the length of the prefill.
struct PromptEmbeddings {

    /// The embeddings of the whole prompt with image features in them, `[1, count, hidden]`, or
    /// `nil` for a prompt of text.
    let spliced: MLXArray?

    /// The tokens of the prompt, `[1, length]`.
    let tokens: MLXArray

    /// The token embeddings of the model: `[1, n]` to `[1, n, hidden]`.
    let embed: (MLXArray) -> MLXArray

    /// The positions of the prompt.
    var count: Int { (spliced ?? tokens).dim(1) }

    /// The embeddings of the positions in `range`, `[1, range.count, hidden]`.
    subscript(range: Range<Int>) -> MLXArray {
        spliced?[0..., range, 0...] ?? embed(tokens[0..., range])
    }

    /// The embeddings of the positions from `range.lowerBound` to the end of the prompt.
    subscript(range: PartialRangeFrom<Int>) -> MLXArray { self[range.lowerBound ..< count] }
}
