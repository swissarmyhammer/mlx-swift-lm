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
// and the MLX operations it replaces on the same tokens, and takes the ratio of the two.
//
// The ratio of one text says little: two decodes that were equally near over eight texts had
// ratios of 0.7 to 1.6 on single ones, and a missing token gave 1.2 on one text and 2.2 on
// another. The suite holds the geometric mean over its texts, where each text counts the same.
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

        /// The tokens at the end of each text that the decodes read one by one, all but the last:
        /// no token after it is there to predict.
        private static let scoredSteps = 128

        /// The tokens before the scored ones of a long text, which take its context past the 2048
        /// keys where the sparse attention starts to select blocks.
        private static let longLeadIn = 2200

        /// The place, from the end of its context, of the token the damaged decode leaves out. It is
        /// near the scored steps, so that they miss it after a long context too.
        private static let omittedTokenFromEnd = 10

        /// The divergence of a decode over that of the operations on the same tokens, as the
        /// geometric mean over the texts, that the compiled decode stays below and the damaged one
        /// goes above.
        private static let divergenceRatioLimit: Float = 1.5

        /// The decodes the suite compares.
        private enum Path: CaseIterable {
            /// The baseline: the step of the model in training mode, which takes no compiled
            /// schedule, and MLX operations in place of the kernels that have no gradient (the
            /// gated delta net and the hyper connections).
            case operations
            /// The step a generation runs.
            case compiled
            /// The compiled step over a context without one token, ``omittedTokenFromEnd``.
            case damaged
        }

        /// A text the decodes read: a prompt, and what the model wrote after it.
        private struct Text {
            let name: String
            let tokens: [Int]

            /// The tokens before the first scored step.
            var context: ArraySlice<Int> { tokens.dropLast(scoredSteps) }
            /// The tokens at the end, which the scored steps read but for the last.
            var scored: ArraySlice<Int> { tokens.suffix(scoredSteps) }
        }

        @Test("The compiled decode is as near the float32 forward pass as the operations")
        func compiledDecodeIsAccurate() async throws {
            let (texts, decodes) = try await Self.decodes()
            Memory.clearCache()
            let references = try await Self.referenceLogits(of: texts)

            var logRatios = [Path: Float]()
            for (index, text) in texts.enumerated() {
                let divergences = decodes.mapValues { logits in
                    LogitAgreement(of: logits[index], reference: references[index])
                }
                for path in Path.allCases {
                    let agreement = try #require(divergences[path])
                    print(
                        "QWEN4 ACCURACY: \(path), \(text.name), \(text.tokens.count) tokens: "
                            + "\(agreement)")
                }
                let baseline = try #require(divergences[.operations]).meanDivergence
                for (path, agreement) in divergences {
                    logRatios[path, default: 0] += log(agreement.meanDivergence / baseline)
                }
            }
            let ratios = logRatios.mapValues { exp($0 / Float(texts.count)) }
            let compiled = try #require(ratios[.compiled])
            let damaged = try #require(ratios[.damaged])
            print(
                "QWEN4 ACCURACY: divergence over the operations: compiled \(compiled), damaged "
                    + "\(damaged)")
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

        /// The logits after each scored token of `text` but the last, one decode step each, over a
        /// cache that one prefill filled with its context.
        private static func read(_ text: Text, along path: Path, model: Qwen4ExpModel) throws
            -> MLXArray
        {
            model.train(path == .operations)
            defer { model.train(false) }
            let cache = try model.newCache(parameters: nil)
            func row(after token: Int) throws -> MLXArray {
                let output = model.model.forward(
                    batch([token]), cache: cache, compiledDecode: true)
                // Only the compiled schedule gives the mix. Without this check a step that falls back
                // to the operations would score as well as they do.
                #expect(
                    (output.merged != nil) == (path != .operations),
                    "\(text.name): a \(path) step took another path")
                let merged = output.merged ?? model.model.hyperConnectionMixer.mixed(output.streams)
                let row =
                    (model.lmHead.map { $0(merged) } ?? model.model.embedTokens.asLinear(merged))[
                        0, -1]
                eval(row)
                return row
            }
            var context = Array(text.context)
            if path == .damaged { context.remove(at: context.count - omittedTokenFromEnd) }
            eval(model(batch(context), cache: cache))
            let logits = stacked(try text.scored.dropLast().map(row(after:)))
            eval(logits)
            return logits
        }

        /// The logits after each scored token but the last, of an uncached forward pass with float32 activations.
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
                let logits = model(batch(text.tokens), cache: nil)[
                    0, (last - scoredSteps + 1) ..< last]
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
