// Copyright © 2026 Apple Inc.
//
// How near the attention of a prefill step is to float32. A long step reads its keys in one fused
// kernel, over dequantized keys when the cache is quantized. A step of ``Route/matmuls`` is short
// enough that the attention stays a matmul over the score matrix. The suite prefills each text both
// ways and scores the logits of its last tokens against a float32 prefill.
//
// Each line starts with `PREFILL ACCURACY:`. Build for Release and run the suite by itself.
// `PREFILL_ACCURACY_CHECKPOINTS` names the checkpoints of `GenerationMemoryCheckpoint` to score,
// with commas between; without it, oQ4e alone.

import Foundation
import MLX
import MLXLMCommon
import Testing

extension ModelLoadingSuite {
    @Suite(.serialized)
    struct PrefillAccuracyTests {
        /// The ways to read a prompt.
        private enum Route: CaseIterable {
            /// The baseline: steps so short that no attention asks for the fused kernel.
            case matmuls
            /// The steps of a generation.
            case generation
            /// The steps of a generation over a prompt without one token.
            case damaged
        }

        /// A prompt whose last tokens are scored.
        private struct Text {
            let name: String
            let tokens: [Int]
        }

        /// The scored tokens at the end of a text, more than the fused kernel needs to run.
        private static let scoredTokens = 512

        /// The tokens of a step of ``Route/matmuls``.
        private static let matmulStep = 128

        /// The place, from the end of the unscored tokens, of the one ``Route/damaged`` misses.
        private static let omittedTokenFromEnd = 10

        /// The lengths of the texts, and how many texts have each.
        private static let lengths: [(tokens: Int, texts: Int)] = [
            (1024, 8), (8192, 8), (32768, 4),
        ]

        /// The most of each measure over ``Route/matmuls``. As in `Qwen4DecodeAccuracyTests`, over
        /// texts of which each scores more tokens.
        private static let measures = [
            DivergenceMeasure(name: "typical", value: \.typicalDivergence, limit: 1.14),
            DivergenceMeasure(name: "mean", value: \.meanDivergence, limit: 1.35),
        ]

        private static let checkpoints =
            (ProcessInfo.processInfo.environment["PREFILL_ACCURACY_CHECKPOINTS"] ?? "qwen4-oQ4e")
            .split(separator: ",").map(String.init)

        @Test("A prefill is as near float32 through the fused kernel", arguments: checkpoints)
        func thePrefillIsAccurate(checkpoint name: String) async throws {
            let checkpoint = GenerationMemoryCheckpoint(named: name)
            let (texts, references) = try await Self.references(checkpoint)
            let model = try await checkpoint.load().target.model
            for kvCache in [nil, try AffineKVCacheConfiguration(bits: 8)] {
                let label = "\(name), \(kvCache.map { "\($0.bits)-bit" } ?? "full") KV"
                var agreements = [Route: [LogitAgreement]]()
                for (text, reference) in zip(texts, references) {
                    for route in Route.allCases {
                        let agreement = LogitAgreement(
                            of: try Self.logits(
                                text, along: route, model: model,
                                kvCache: kvCache.map { KVCacheConfiguration(strategy: .affine($0)) }
                            ),
                            reference: reference)
                        print("PREFILL ACCURACY: \(label), \(route), \(text.name): \(agreement)")
                        agreements[route, default: []].append(agreement)
                        Memory.clearCache()
                    }
                }
                let baseline = try #require(agreements[.matmuls])
                for measure in Self.measures {
                    let generation = measure.ratio(
                        of: try #require(agreements[.generation]), over: baseline)
                    let damaged = measure.ratio(
                        of: try #require(agreements[.damaged]), over: baseline)
                    print(
                        "PREFILL ACCURACY: \(label), \(measure.name) divergence over the matmuls: "
                            + "generation \(generation); damaged \(damaged)")
                    #expect(generation.mean < measure.limit)
                    #expect(
                        damaged.mean > measure.limit,
                        "the limit is too loose to see a missing token")
                }
            }
        }

        /// The texts, and the logits of a float32 prefill of each.
        private static func references(_ checkpoint: GenerationMemoryCheckpoint) async throws -> (
            [Text], [MLXArray]
        ) {
            let context = try await checkpoint.load().target
            let texts = try texts(context.tokenizer)
            let logits = try withFloat32Activations(of: context.model) {
                try texts.map {
                    try logits($0, along: .matmuls, model: context.model, kvCache: nil)
                }
            }
            try #require(logits.allSatisfy { $0.dtype == .float32 })
            return (texts, logits)
        }

        /// The files and folders of this repository that give the texts: code, prose, kernels and
        /// numbers. The first ones are long enough for every length.
        private static let sources = [
            "Libraries/MLXLMCommon/ChatSession.swift",
            "skills/mlx-swift-lm/references",
            "Libraries/MLXVLM/Models/MiniMaxM3.swift",
            "Libraries/MLXVLM/Models/Inkling2Kernels.swift",
            "Libraries/MLXLMCommon/Documentation.docc",
            "Tests/MLXLMTests/LFM3ReferenceValues.swift",
            "Tests/MLXLMTests/ToolTests.swift",
            "Libraries/MLXLMCommon/TurboQuantKernels.swift",
        ]

        /// The start of the sources, in each of the lengths.
        private static func texts(_ tokenizer: any MLXLMCommon.Tokenizer) throws -> [Text] {
            var texts = [Text]()
            for (index, source) in sources.enumerated() {
                let tokens = tokenizer.encode(
                    text: try contents(of: source), addSpecialTokens: false)
                for length in lengths where index < length.texts {
                    try #require(tokens.count >= length.tokens, "\(source) is too short")
                    texts.append(
                        Text(
                            name: "\(length.tokens) tokens of \(source)",
                            tokens: Array(tokens.prefix(length.tokens))))
                }
            }
            return texts
        }

        /// The text of a file of this repository, or of the Markdown files in a folder of it.
        private static func contents(of source: String) throws -> String {
            let root = URL(filePath: #filePath).deletingLastPathComponent()
                .deletingLastPathComponent().deletingLastPathComponent()
            let url = root.appending(path: source)
            guard url.pathExtension != "swift" else {
                return try String(contentsOf: url, encoding: .utf8)
            }
            let files = try FileManager.default.contentsOfDirectory(
                at: url, includingPropertiesForKeys: nil)
            return
                try files
                .filter { $0.pathExtension == "md" }
                .sorted { $0.path < $1.path }
                .map { try String(contentsOf: $0, encoding: .utf8) }
                .joined(separator: "\n")
        }

        /// The logits after each scored token of `text`.
        private static func logits(
            _ text: Text, along route: Route, model: any LanguageModel,
            kvCache: KVCacheConfiguration?
        ) throws -> MLXArray {
            var tokens = text.tokens
            if route == .damaged {
                tokens.remove(at: tokens.count - scoredTokens - omittedTokenFromEnd)
            }
            let step = route == .matmuls ? matmulStep : model.defaultPrefillStepSize
            let cache = try model.newCache(parameters: GenerateParameters(kvCache: kvCache))
            var state: LMOutput.State?
            func read(_ range: Range<Int>, by step: Int) -> [MLXArray] {
                stride(from: range.lowerBound, to: range.upperBound, by: step).map { start in
                    let chunk = tokens[start ..< min(start + step, range.upperBound)]
                    let output = model(
                        LMInput.Text(tokens: MLXArray(chunk.map(Int32.init))[.newAxis, 0...]),
                        cache: cache, state: state)
                    state = output.state
                    eval(output.logits)
                    Memory.clearCache()
                    return output.logits[0]
                }
            }
            let firstScored = tokens.count - scoredTokens
            _ = read(0 ..< firstScored, by: step)
            let logits = concatenated(read(firstScored ..< tokens.count, by: step))
            eval(logits)
            return logits
        }
    }
}
