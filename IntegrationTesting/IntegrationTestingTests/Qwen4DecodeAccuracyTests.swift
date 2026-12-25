// Copyright © 2026 Apple Inc.
//
// How near the compiled decode of Qwen4-35B-A3B is to the same checkpoint with float32
// activations. Two decoders of this model write different greedy tokens after a few steps, so
// equal tokens cannot tell a rounding difference from a wrong kernel. This suite compares the
// whole next-token distribution of each decode step with that of an uncached float32 forward
// pass over the same tokens.
//
// The divergence depends on the text far more than on the decode: the same decode measured 0.001
// to 0.12 nats on different texts. So no fixed limit works. The suite scores the compiled decode
// and the general path on the same tokens, and holds the ratio of the two.
//
// Each line starts with `QWEN4 ACCURACY:`. Build for Release and run the suite by itself, as
// `Qwen4EngineComparisonTests` says.

import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXNN
import Testing
import Tokenizers

@testable import MLXLLM

/// The agreement of next-token logits with reference logits, row by row.
struct LogitAgreement: CustomStringConvertible {
    /// The KL divergence of each row from its reference row, in nats.
    let divergences: [Float]
    /// The share of the rows whose best token is the best token of the reference.
    let topTokenAgreement: Double

    var meanDivergence: Float { divergences.reduce(0, +) / Float(divergences.count) }
    var largestDivergence: Float { divergences.max() ?? 0 }

    /// Compares `logits` with `reference`, both `[rows, vocabulary]`.
    init(of logits: MLXArray, reference: MLXArray) {
        let expected = logSoftmax(reference.asType(.float32), axis: -1)
        let actual = logSoftmax(logits.asType(.float32), axis: -1)
        divergences = (exp(expected) * (expected - actual)).sum(axis: -1).asArray(Float.self)
        topTokenAgreement = Double(
            (argMax(expected, axis: -1) .== argMax(actual, axis: -1))
                .asType(.float32).mean().item(Float.self))
    }

    var description: String {
        "mean KL \(meanDivergence), largest KL \(largestDivergence), same best token "
            + "\(topTokenAgreement)"
    }
}

extension ModelLoadingSuite {
    @Suite(.serialized)
    struct Qwen4DecodeAccuracyTests {

        /// The decode steps each text compares.
        private static let scoredSteps = 128

        /// The tokens before the scored ones of a long text, which take its context past the 2048
        /// keys where the sparse attention starts to select blocks.
        private static let longLeadIn = 2200

        /// The prompt token the damaged decode leaves out. It stands for a cache whose positions are
        /// off by one.
        private static let omittedToken = 20

        /// The mean divergence of a decode, over that of the general path on the same tokens, that
        /// the compiled decode stays below and the damaged one goes above.
        private static let divergenceRatioLimit: Float = 1.5

        /// The decodes the suite compares.
        private enum Path: CaseIterable {
            /// The step of the model without its compiled schedule: the baseline.
            case general
            /// The step a generation runs.
            case compiled
            /// The compiled step over a context without ``omittedToken``.
            case damaged
        }

        /// A text the decodes read: a prompt, and what the model wrote after it.
        private struct Text {
            let name: String
            let tokens: [Int]

            /// The tokens before the first scored step.
            var context: ArraySlice<Int> { tokens.dropLast(scoredSteps) }
            /// The tokens the scored steps read.
            var scored: ArraySlice<Int> { tokens.suffix(scoredSteps) }
        }

        @Test("The compiled decode is as near the float32 forward pass as the general path")
        func compiledDecodeIsAccurate() async throws {
            let (texts, decodes) = try await Self.decodes()
            Memory.clearCache()
            let references = try await Self.referenceLogits(of: texts)

            var means = [Path: Float]()
            for path in Path.allCases {
                let agreements = zip(decodes[path] ?? [], references).map {
                    LogitAgreement(of: $0, reference: $1)
                }
                for (text, agreement) in zip(texts, agreements) {
                    print(
                        "QWEN4 ACCURACY: \(path), \(text.name), \(text.tokens.count) tokens: "
                            + "\(agreement)")
                }
                means[path] =
                    agreements.map(\.meanDivergence).reduce(0, +) / Float(agreements.count)
            }
            let general = try #require(means[.general])
            let compiled = try #require(means[.compiled]) / general
            let damaged = try #require(means[.damaged]) / general
            print(
                "QWEN4 ACCURACY: divergence over the general path: compiled \(compiled), "
                    + "damaged \(damaged)")
            #expect(compiled < Self.divergenceRatioLimit)
            #expect(
                damaged > Self.divergenceRatioLimit, "the limit is too loose to see a missing token"
            )
        }

        /// Writes the texts with the compiled decode, and reads each one again along every path.
        private static func decodes() async throws -> (texts: [Text], logits: [Path: [MLXArray]]) {
            let context = try await loadLLMContext(Qwen4Workload.checkpoint)
            let model = try #require(context.model as? Qwen4ExpModel)
            let texts = try [0, longLeadIn].flatMap { leadIn in
                try Qwen4Workload.all.map { workload in
                    Text(
                        name: leadIn == 0 ? workload.name : "long \(workload.name)",
                        tokens: try write(
                            after: workload.promptTokens(context.tokenizer),
                            count: leadIn + scoredSteps, model: model))
                }
            }
            var logits = [Path: [MLXArray]]()
            for path in Path.allCases {
                logits[path] = try texts.map { try read($0, along: path, model: model) }
            }
            return (texts, logits)
        }

        /// The prompt and the `count` tokens the model writes greedily after it.
        private static func write(after prompt: [Int], count: Int, model: Qwen4ExpModel) throws
            -> [Int]
        {
            let cache = try model.newCache(parameters: nil)
            var tokens = prompt
            var unread = prompt
            for _ in 0 ..< count {
                let token = argMax(model(batch(unread), cache: cache)[0, -1]).item(Int.self)
                tokens.append(token)
                unread = [token]
            }
            return tokens
        }

        /// The logits before each scored token of `text`: its context in one prefill, then one
        /// token at a time through the cache.
        private static func read(_ text: Text, along path: Path, model: Qwen4ExpModel) throws
            -> MLXArray
        {
            let cache = try model.newCache(parameters: nil)
            func row(after tokens: [Int]) -> MLXArray {
                let output = model.model.forward(
                    batch(tokens), cache: cache, compiledDecode: path != .general)
                let merged = output.merged ?? model.model.hyperConnectionMixer.mixed(output.streams)
                let row =
                    (model.lmHead.map { $0(merged) } ?? model.model.embedTokens.asLinear(merged))[
                        0, -1]
                eval(row)
                return row
            }
            var context = Array(text.context)
            if path == .damaged { context.remove(at: omittedToken) }
            var rows = [row(after: context)]
            for token in text.scored.dropLast() { rows.append(row(after: [token])) }
            let logits = stacked(rows)
            eval(logits)
            return logits
        }

        /// The logits before each scored token of an uncached forward pass with float32 activations.
        /// The quantized weights stay as they are; the scales, biases and norms that set the
        /// precision of the activations become float32, and TF32 is off while the pass runs.
        private static func referenceLogits(of texts: [Text]) async throws -> [MLXArray] {
            // Not the shared model: this one changes its weights.
            let model = try await LLMModelFactory.shared.load(
                from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
                configuration: Qwen4Workload.checkpoint
            ).model
            model.update(
                parameters: model.mapParameters { $0.dtype == .bfloat16 ? $0.asType(.float32) : $0 }
            )
            eval(model)
            try MLXSetting.tf32.set(false)
            defer { try? MLXSetting.tf32.set(true) }
            return texts.map { text in
                let last = text.tokens.count - 1
                let logits = model(batch(text.tokens), cache: nil)[0, (last - scoredSteps) ..< last]
                precondition(logits.dtype == .float32, "the reference runs in float32")
                eval(logits)
                return logits
            }
        }

        private static func batch(_ tokens: [Int]) -> MLXArray {
            MLXArray(tokens.map(Int32.init))[.newAxis, 0...]
        }
    }
}
