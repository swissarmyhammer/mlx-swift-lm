// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

@testable import MLXLLM
@testable import MLXLMCommon

/// The tiny drafter and target of ``Qwen4ExpMTPReferenceValues``, rebuilt from the integer hash
/// of the reference generator.
enum Qwen4ExpMTPFixtures {
    private typealias Reference = Qwen4ExpMTPReferenceValues

    /// The center of the hash range, which the reference subtracts to give [-0.5, 0.5).
    private static let hashCenter = 0.5

    /// The checkpoint namespace of the drafter's tensors.
    static let namespace = "mtp."

    /// Floats in [-0.5, 0.5) from the integer hash of the reference generator, bit for bit.
    static func hashed(seed: UInt64, count: Int) -> [Float] {
        (0 ..< count).map { index in
            let hash =
                (UInt64(index) &* Reference.hashMultiplier &+ seed &* Reference.seedMultiplier)
                & UInt64(UInt32.max)
            return Float(
                Double(hash >> Reference.mantissaShift) / Reference.mantissaScale - hashCenter)
        }
    }

    /// A float32 array of `shape` from the hash of `seed`, times `scale`.
    static func hashedArray(seed: UInt64, shape: [Int], scale: Float) -> MLXArray {
        MLXArray(hashed(seed: seed, count: shape.reduce(1, *)), shape) * scale
    }

    /// The configuration of the reference run.
    static func configuration() throws -> Qwen4ExpConfiguration {
        try JSONDecoder().decode(
            Qwen4ExpConfiguration.self, from: Data(Reference.configJSON.utf8))
    }

    /// The drafter weights of the reference run, in the checkpoint layout: `mtp.` names,
    /// centered norms, and the block inject apart from the mix down.
    static func checkpointWeights() -> [String: MLXArray] {
        Dictionary(
            uniqueKeysWithValues: Reference.parameters.enumerated().map { index, parameter in
                let isNorm = parameter.name.hasSuffix("norm.weight")
                let scale = isNorm ? Reference.normScale : Reference.weightScale
                return (
                    namespace + parameter.name,
                    hashedArray(seed: UInt64(index + 1), shape: parameter.shape, scale: scale)
                )
            })
    }

    /// The drafter of the reference run, loaded through its own sanitize.
    static func drafter() throws -> Qwen4ExpMTPDraftModel {
        let drafter = Qwen4ExpMTPDraftModel(try configuration())
        let weights = try drafter.sanitize(weights: checkpointWeights())
        try drafter.update(
            parameters: ModuleParameters.unflattened(weights), verify: [.all])
        return drafter
    }

    /// The tiny target of the reference run: its embedding and LM head.
    static func target() throws -> Qwen4ExpMTPFixtureTarget {
        let text = try configuration().textConfiguration
        let shape = [text.vocabularySize, text.hiddenSize]
        return Qwen4ExpMTPFixtureTarget(
            embedding: hashedArray(
                seed: Reference.embedSeed, shape: shape, scale: Reference.inputScale),
            head: hashedArray(seed: Reference.headSeed, shape: shape, scale: Reference.headScale),
            streams: Qwen4ExpHyperStreamShape(
                hiddenSize: text.hiddenSize, streamCount: text.hyperConnectionCount,
                vocabularySize: text.vocabularySize))
    }

    /// The prompt of the reference run, shape `[1, prompt]`.
    static var prompt: MLXArray { MLXArray(Reference.prompt).reshaped(1, -1) }

    /// The bonus token after the prompt, shape `[1]`.
    static var bonus: MLXArray { MLXArray([Reference.bonusToken]) }

    /// The target hidden rows of the prompt, shape `[1, prompt, streams * hidden]`.
    static func targetHidden() throws -> MLXArray {
        let text = try configuration().textConfiguration
        return hashedArray(
            seed: Reference.hiddenSeed,
            shape: [1, Reference.prompt.count, text.hyperConnectionCount * text.hiddenSize],
            scale: Reference.inputScale)
    }
}

/// A `qwen4_exp` target of an embedding and an LM head alone: what the drafter reads from its
/// target. Its forward is the LM head over the embedding, which no drafter test calls.
final class Qwen4ExpMTPFixtureTarget: Module, Qwen4ExpMTPTarget, KVCacheDimensionProvider {
    var kvCacheStart: KVCacheStart { .deferred }
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    let mtpHyperStreams: Qwen4ExpHyperStreamShape
    let kvHeads: [Int] = []

    init(embedding: MLXArray, head: MLXArray, streams: Qwen4ExpHyperStreamShape) {
        _embedTokens.wrappedValue = Embedding(weight: embedding)
        _lmHead.wrappedValue = Linear(weight: head)
        mtpHyperStreams = streams
    }

    var mtpTokenEmbedding: Embedding { embedTokens }
    var mtpLMHead: Linear? { lmHead }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        lmHead(embedTokens(inputs))
    }
}

/// A language model that is no `qwen4_exp` target.
final class Qwen4ExpMTPOtherTarget: Module, LanguageModel, KVCacheDimensionProvider {
    var kvCacheStart: KVCacheStart { .deferred }
    let kvHeads: [Int] = []

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        inputs
    }
}
