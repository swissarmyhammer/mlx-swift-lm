// Copyright © 2026 Apple Inc.

import Foundation

@testable import MLXLLM

/// Reference masks and outputs of the qwen4_exp QSA attention on a tiny configuration.
///
/// The values live in the resource `Qwen4ExpAttentionReference.json`, which the mlx-lm
/// reference (bf0446b, mlx_lm/models/qwen4_exp/layers.py) wrote under MLX 0.32.5, in float32,
/// with `MLX_ENABLE_TF32=0`. Do not edit the values by hand.
struct Qwen4ExpAttentionReferenceValues: Decodable, Sendable {
    /// One call of the attention: its token count, the indexer mask as one string of `0`/`1`
    /// per (batch, query) row, `nil` on the dense path, and the attention output, flattened.
    struct Step: Decodable, Sendable {
        let tokens: Int
        let mask: [String]?
        let output: [Float]
    }

    /// The constants of the integer hash that gives the weights and the inputs.
    struct Hash: Decodable, Sendable {
        let hashMultiplier: UInt64
        let seedMultiplier: UInt64
        let mantissaShift: UInt64
        let mantissaScale: Double
        let weightScale: Float
        let normScale: Float
        let inputScale: Float
        let inputSeed: UInt64
        let paddedInputSeed: UInt64
    }

    /// The fields of ``Qwen4ExpAttentionConfiguration``, as the resource names them.
    private struct Configuration: Decodable {
        let hiddenSize: Int
        let attentionHeads: Int
        let kvHeads: Int
        let headDim: Int
        let rmsNormEps: Float
        let ropeTheta: Float
        let partialRotaryFactor: Float
        let indexerHeads: Int
        let indexerKVHeads: Int
        let indexerHeadDim: Int
        let indexerBudget: Int
        let indexerCompressRatio: Int

        var attention: Qwen4ExpAttentionConfiguration {
            Qwen4ExpAttentionConfiguration(
                hiddenSize: hiddenSize, attentionHeads: attentionHeads, kvHeads: kvHeads,
                headDim: headDim, rmsNormEps: rmsNormEps, ropeTheta: ropeTheta,
                partialRotaryFactor: partialRotaryFactor, indexerHeads: indexerHeads,
                indexerKVHeads: indexerKVHeads, indexerHeadDim: indexerHeadDim,
                indexerBudget: indexerBudget, indexerCompressRatio: indexerCompressRatio)
        }
    }

    private enum CodingKeys: String, CodingKey {
        case parameterNames, configuration, hash, tokens, paddedTokens, leftPadding
        case chunked, oneShot, padded
    }

    /// The name of the resource that holds the values.
    private static let resourceName = "Qwen4ExpAttentionReference"

    /// The parameter names of the reference module, sorted; the weights come from the hash of
    /// each name's place in this list.
    let parameterNames: [String]

    /// The configuration of the reference run.
    let configuration: Qwen4ExpAttentionConfiguration

    /// The hash constants of the weights and inputs.
    let hash: Hash

    /// The tokens of the reference prompt.
    let tokens: Int

    /// The tokens of each left-padded row, padding included.
    let paddedTokens: Int

    /// The left padding of each left-padded row.
    let leftPadding: [Int32]

    /// The chunked prefill plus decode of one row.
    let chunked: [Step]

    /// The one-shot prefill of the same row.
    let oneShot: [Step]

    /// Two left-padded rows, on the sparse path from the first call.
    let padded: [Step]

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        parameterNames = try container.decode([String].self, forKey: .parameterNames)
        configuration = try container.decode(Configuration.self, forKey: .configuration)
            .attention
        hash = try container.decode(Hash.self, forKey: .hash)
        tokens = try container.decode(Int.self, forKey: .tokens)
        paddedTokens = try container.decode(Int.self, forKey: .paddedTokens)
        leftPadding = try container.decode([Int32].self, forKey: .leftPadding)
        chunked = try container.decode([Step].self, forKey: .chunked)
        oneShot = try container.decode([Step].self, forKey: .oneShot)
        padded = try container.decode([Step].self, forKey: .padded)
    }

    /// The values of the resource, decoded once.
    private static let decoded = Result<Qwen4ExpAttentionReferenceValues, any Error> {
        guard let url = Bundle.module.url(forResource: resourceName, withExtension: "json")
        else {
            throw CocoaError(.fileNoSuchFile)
        }
        return try JSONDecoder().decode(
            Qwen4ExpAttentionReferenceValues.self, from: Data(contentsOf: url))
    }

    /// The values of the resource.
    ///
    /// - Throws: when the resource is missing or does not decode.
    static func load() throws -> Self {
        try decoded.get()
    }
}
