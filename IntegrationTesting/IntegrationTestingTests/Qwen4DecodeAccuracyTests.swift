// Copyright © 2026 Apple Inc.
//
// How near the compiled decode of Qwen4-35B-A3B is to the same checkpoint with float32
// activations. Two decoders of this model write different greedy tokens after a few steps, so
// equal tokens cannot tell a rounding difference from a wrong kernel. This suite compares the
// whole next-token distribution of each decode step with that of an uncached float32 forward
// pass over the same tokens.
//
// The divergence depends on the text far more than on the decode: the same decode measured 0.001
// to 0.12 nats on different texts. So no fixed limit works. The suite scores two decodes on the
// same tokens and takes the ratio of the two: the compiled decode over the MLX operations it
// replaces, and the speculative verify over the compiled decode of one token at a time. A verify
// is scored with every draft kept, and with every draft wrong and rolled back.
//
// This is the place that says whether MTP is as accurate as plain decode. A suite that sees one
// split between the two holds only that both tokens were among the best of plain decode
// (`MTPChatTokenMatch`): how far apart two near tokens lie is a property of the text.
//
// The ratio of one text says little, so the suite holds the geometric mean over 16 texts, where
// each text counts the same, for two measures of a text:
//
//  - the typical divergence, the geometric mean over its steps. A few steps between two near
//    tokens do not set it, so it is the sharp one: over 16 texts, the logarithms of the ratios of
//    single texts had a standard deviation of 0.09 to 0.18, up to 0.045 for the mean over the set.
//  - the mean divergence, which a few wrong steps do set. There the deviation was 0.23 to 0.40,
//    up to 0.10 for the mean over the set.
//
// Each limit is three of the largest deviations of a mean above 1, the ratio of two equally near
// decodes. The ratios measured on the three checkpoints were 0.98 to 1.01 and 0.91 to 1.00; those
// of a decode that misses one token of its context were 2.8 to 3.1 and 2.9 to 4.3.
//
// Each line starts with `QWEN4 ACCURACY:`. Build for Release and run the suite by itself, as
// `Qwen4EngineComparisonTests` says.

import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXNN
import Testing
import Tokenizers

@testable import MLXLLM
@testable import MLXLMCommon

/// The agreement of next-token logits with reference logits, row by row.
struct LogitAgreement: CustomStringConvertible {
    /// The KL divergence of each row from its reference row, in nats.
    let divergences: [Float]
    /// The share of the rows whose best token is the best token of the reference.
    let topTokenAgreement: Double

    var meanDivergence: Float { divergences.reduce(0, +) / Float(divergences.count) }
    /// The geometric mean of the divergences. A smaller one than the floor is rounding of the
    /// float32 comparison itself.
    var typicalDivergence: Float {
        exp(divergences.map { log(max($0, 1e-6)) }.reduce(0, +) / Float(divergences.count))
    }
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
        "typical KL \(typicalDivergence), mean KL \(meanDivergence), largest KL "
            + "\(largestDivergence), same best token \(topTokenAgreement)"
    }
}

extension ModelLoadingSuite {
    @Suite(.serialized)
    struct Qwen4DecodeAccuracyTests {

        /// The tokens of a pass of ``Path/verify``: the longest speculative verify.
        private static let verifyTokens = CompiledVerifyShape.tokenRange.upperBound

        /// The amounts that change each draft into another token of the vocabulary.
        private static let draftShifts = [1, 977, 50_021]

        /// The tokens at the end of each text that the decodes read, all but the last: no token
        /// after it is there to predict. The others fill whole verifies.
        private static let scoredSteps = 22 * verifyTokens + 1

        /// The tokens before the scored ones of a long text, which take its context past the 2048
        /// keys where the sparse attention starts to select blocks.
        private static let longLeadIn = 2200

        /// The place, from the end of its context, of the token the damaged decode leaves out. It is
        /// near the scored steps, so that they miss it after a long context too.
        private static let omittedTokenFromEnd = 10

        /// A measure of the divergence of a text, and the most a decode may have of it over the
        /// decode it is held to, on the same tokens, as the geometric mean over the texts. The
        /// compiled paths stay below the limit over the operations, and the damaged one goes
        /// above it over the compiled decode.
        private struct Measure {
            let name: String
            let value: (LogitAgreement) -> Float
            let limit: Float
        }

        private static let measures = [
            Measure(name: "typical", value: \.typicalDivergence, limit: 1.14),
            Measure(name: "mean", value: \.meanDivergence, limit: 1.35),
        ]

        /// The decodes the suite compares.
        private enum Path: CaseIterable {
            /// The baseline: the step of the model in training mode, which takes no compiled
            /// schedule, and MLX operations in place of the kernels that have no gradient (the
            /// gated delta net, the hyper connections and the MoE block).
            case operations
            /// The step a generation runs.
            case compiled
            /// The compiled speculative verify, ``verifyTokens`` at a time, with every token kept.
            case verify
            /// The compiled speculative verify of one token of the text and wrong drafts after it,
            /// ``verifyTokens`` in all, then the rollback of every draft.
            case rejectingVerify
            /// The compiled step over a context without one token, ``omittedTokenFromEnd``.
            case damaged

            /// The tokens of the text that one step reads.
            var stepTokens: Int { self == .verify ? verifyTokens : 1 }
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

        /// Without this a block that falls back to the operations scores as well as they do.
        @Test("Every decoder layer of the checkpoint (dense router) runs in the kernels")
        func everyLayerRunsInTheKernels() async throws {
            let model = try await Self.model(Qwen4Workload.checkpoint).model.model
            Self.expectKernels(in: model.layers, mixer: model.hyperConnectionMixer)
        }

        /// The router of the 8-bit checkpoint is packed, that of oQ4e is dense beside experts and a
        /// shared expert of other bits.
        @Test(
            "Every decoder layer of a checkpoint and of its drafter runs in the kernels",
            arguments: [Qwen4MoEMTPCheckpoint.oQ4e, .affine8])
        func everyLayerOfTheDrafterRunsInTheKernels(checkpoint: Qwen4MoEMTPCheckpoint) async throws
        {
            let (target, drafter) = try await checkpoint.load()
            let model = try #require(target.model as? Qwen4ExpModel).model
            let head = try #require(drafter.model as? Qwen4ExpMTPDraftModel).mtp
            Self.expectKernels(in: model.layers, mixer: model.hyperConnectionMixer)
            Self.expectKernels(in: head.layers, mixer: head.hyperConnectionMixer)
        }

        /// Expects the kernels to read the MoE block and both hyper connections of each of
        /// `layers`, and the final `mixer`, all from weights they need not copy.
        private static func expectKernels(
            in layers: [Qwen4ExpDecoderLayer], mixer: Qwen4ExpGatedResidual
        ) {
            func expectKernel(of connection: Qwen4ExpGatedResidual, _ place: String) {
                let streams = MLXArray.zeros(
                    [1, 1, connection.hiddenSize * connection.streamCount], dtype: .bfloat16)
                #expect(connection.fusedMix(streams) != nil, "hyper connection, \(place)")
                #expect(connection.parametersNotRowContiguous.isEmpty, "\(place)")
            }
            #expect(!layers.isEmpty)
            for (index, layer) in layers.enumerated() {
                #expect(layer.mlp.kernel(for: .bfloat16) != nil, "MoE block, layer \(index)")
                #expect(layer.mlp.parametersNotRowContiguous.isEmpty, "MoE block, layer \(index)")
                expectKernel(of: layer.attnHyperConnection, "attention, layer \(index)")
                expectKernel(of: layer.mlpHyperConnection, "MoE block, layer \(index)")
            }
            expectKernel(of: mixer, "final mixer")
        }

        @Test(
            "The compiled decode is as near the float32 forward pass as the operations, and the verify as near as the decode",
            arguments: [Qwen4Workload.checkpoint, Qwen4MoEMTPCheckpoint.affine8.configuration])
        func compiledDecodeIsAccurate(checkpoint: ModelConfiguration) async throws {
            try await Self.expectAccurateDecode(of: checkpoint)
        }

        @Test("The compiled decode and verify of oQ4e are as near the float32 forward pass")
        func oQ4eDecodeIsAccurate() async throws {
            try await Self.expectAccurateDecode(of: Qwen4MoEMTPCheckpoint.oQ4e.configuration)
        }

        private static func expectAccurateDecode(of checkpoint: ModelConfiguration) async throws {
            let (texts, decodes) = try await decodes(checkpoint)
            // Two copies of the 8-bit checkpoint do not fit.
            await TestModelManager.shared.unload()
            let references = try await referenceLogits(of: texts, checkpoint)

            var agreements = [Path: [LogitAgreement]]()
            for (index, text) in texts.enumerated() {
                for path in Path.allCases {
                    let logits = try #require(decodes[path])
                    let agreement = LogitAgreement(of: logits[index], reference: references[index])
                    print(
                        "QWEN4 ACCURACY: \(path), \(text.name), \(text.tokens.count) tokens: "
                            + "\(agreement)")
                    agreements[path, default: []].append(agreement)
                }
            }
            /// The ratio of the divergences of two paths, as the geometric mean over the texts.
            func ratio(_ measure: Measure, of path: Path, over baseline: Path) throws -> Float {
                let pairs = zip(try #require(agreements[path]), try #require(agreements[baseline]))
                let logs = pairs.map { log(measure.value($0) / measure.value($1)) }
                let count = Float(logs.count)
                let mean = logs.reduce(0, +) / count
                let deviation = sqrt(
                    logs.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / (count - 1))
                print(
                    "QWEN4 ACCURACY: \(measure.name) divergence of \(path) over \(baseline): "
                        + "\(exp(mean)), deviation of the logarithm between texts \(deviation)")
                return exp(mean)
            }
            for measure in measures {
                #expect(try ratio(measure, of: .compiled, over: .operations) < measure.limit)
                #expect(try ratio(measure, of: .verify, over: .compiled) < measure.limit)
                #expect(try ratio(measure, of: .rejectingVerify, over: .compiled) < measure.limit)
                #expect(
                    try ratio(measure, of: .damaged, over: .compiled) > measure.limit,
                    "the limit is too loose to see a missing token")
            }
        }

        /// Past the budget of the indexer too, where a verify selects blocks of keys.
        @Test("A verify reads no later draft, and its rollback leaves nothing of one")
        func aVerifyReadsNoLaterDraft() async throws {
            let (model, tokenizer) = try await Self.model(qwen4MoEOQ4eMTP)
            for leadIn in [0, Self.longLeadIn] {
                let prompt = Qwen4Workload.code.promptTokens(tokenizer)
                let text = try Self.write(
                    after: prompt, count: leadIn + Self.verifyTokens, model: model)
                let dependences = try laterDraftDependences(
                    of: model, after: text.dropLast(Self.verifyTokens),
                    verifying: text.suffix(Self.verifyTokens), shifts: Self.draftShifts,
                    vocabularySize: model.configuration.textConfiguration.vocabularySize)
                #expect(dependences.isEmpty)
            }
        }

        /// The model of `checkpoint`, in inference mode.
        private static func model(_ checkpoint: ModelConfiguration) async throws -> (
            model: Qwen4ExpModel, tokenizer: any MLXLMCommon.Tokenizer
        ) {
            let context = try await TestModelManager.shared.load("llm-context", checkpoint) {
                try await load(checkpoint)
            }
            return (try #require(context.model as? Qwen4ExpModel), context.tokenizer)
        }

        private static func load(_ checkpoint: ModelConfiguration) async throws -> ModelContext {
            try await LLMModelFactory.shared.load(
                from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
                configuration: checkpoint)
        }

        /// Writes the texts with the compiled decode, and reads each one again along every path.
        private static func decodes(_ checkpoint: ModelConfiguration) async throws -> (
            texts: [Text], logits: [Path: [MLXArray]]
        ) {
            let (model, tokenizer) = try await model(checkpoint)
            let texts = try [0, longLeadIn].flatMap { leadIn in
                try Qwen4Workload.accuracy.map { workload in
                    Text(
                        name: leadIn == 0 ? workload.name : "long \(workload.name)",
                        tokens: try write(
                            after: workload.promptTokens(tokenizer),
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

        /// The logits after each scored token of `text` but the last, in the steps of `path`, over
        /// a cache that one prefill filled with its context.
        private static func read(_ text: Text, along path: Path, model: Qwen4ExpModel) throws
            -> MLXArray
        {
            model.train(path == .operations)
            defer { model.train(false) }
            let cache = try model.newCache(parameters: nil)
            let vocabularySize = model.configuration.textConfiguration.vocabularySize
            func rows(after tokens: ArraySlice<Int>) -> MLXArray {
                let drafts = (0 ..< (path == .rejectingVerify ? verifyTokens - 1 : 0)).map {
                    (tokens[tokens.startIndex] + draftShifts[0] + $0) % vocabularySize
                }
                let read = tokens + drafts
                let output = model.model.forward(
                    batch(Array(read)), cache: cache, keepsSnapshots: read.count > 1,
                    compiledDecode: true)
                // Only the compiled schedule gives the mix. Without this check a step that falls back
                // to the operations would score as well as they do.
                #expect(
                    (output.merged != nil) == (path != .operations),
                    "\(text.name): a \(path) step took another path")
                let merged = output.merged ?? model.model.hyperConnectionMixer.mixed(output.streams)
                let rows =
                    (model.lmHead.map { $0(merged) } ?? model.model.embedTokens.asLinear(merged))[
                        0, ..<tokens.count]
                eval(rows)
                #expect(
                    drafts.isEmpty
                        || rewindSpeculativePromptCache(cache, numTokens: drafts.count)
                            == drafts.count
                )
                return rows
            }
            var context = Array(text.context)
            if path == .damaged { context.remove(at: context.count - omittedTokenFromEnd) }
            eval(model(batch(context), cache: cache))
            let read = text.scored.dropLast()
            let logits = concatenated(
                stride(from: read.startIndex, to: read.endIndex, by: path.stepTokens).map {
                    rows(after: read[$0 ..< $0 + path.stepTokens])
                })
            eval(logits)
            return logits
        }

        /// The logits after each scored token but the last, of an uncached forward pass with float32 activations.
        /// The quantized weights stay as they are; the scales, biases and norms that set the
        /// precision of the activations become float32, and TF32 is off while the pass runs.
        private static func referenceLogits(of texts: [Text], _ checkpoint: ModelConfiguration)
            async throws -> [MLXArray]
        {
            // Not the shared model: this one changes its weights.
            let model = try await load(checkpoint).model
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
