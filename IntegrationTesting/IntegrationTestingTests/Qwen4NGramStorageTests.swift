// Copyright © 2026 Apple Inc.
//
// What the n-gram tables of Qwen4-35B-A3B (4-bit and 8-bit) cost in memory and in speed. The model reads them row
// by row from the mapped checkpoint; a row that nothing has read yet is a page fault, so the
// prefill here is of text the process has not seen. Build for Release and run the suite by
// itself, as `Qwen4EngineComparisonTests` says.
//
// Each line starts with `QWEN4 STORAGE:`.

import Foundation
import MLX
import MLXLMCommon
import Testing

extension ModelLoadingSuite {
    @Suite(.serialized)
    struct Qwen4NGramStorageTests {
        /// The start of each printed line.
        private static let label = "QWEN4 STORAGE"

        /// The tokens of each prompt.
        private static let promptTokens = 8192

        /// The prompts, each of other text.
        private static let prompts = 6

        /// The sources of this folder, one text of code and prose, in name order.
        private static func text() throws -> String {
            let folder = URL(filePath: #filePath).deletingLastPathComponent()
            return try FileManager.default.contentsOfDirectory(
                at: folder, includingPropertiesForKeys: nil
            )
            .filter { $0.pathExtension == "swift" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .map { try String(contentsOf: $0, encoding: .utf8) }
            .joined(separator: "\n")
        }

        /// Prints the memory of the process and of the model.
        private static func report(_ moment: String, _ model: any LanguageModel) throws {
            func gibibytes(_ bytes: some BinaryInteger) -> String {
                (Double(bytes) / bytesPerGiB).formatted(.number.precision(.fractionLength(2)))
            }
            let memory = try model.memory()
            print(
                "\(label): \(moment): footprint \(gibibytes(ProcessFootprint.current)) GiB, peak "
                    + "\(gibibytes(ProcessFootprint.peak)) GiB, model \(gibibytes(memory.model)) "
                    + "GiB, of it in files \(gibibytes(memory.backed)) GiB, of that in RAM "
                    + "\(gibibytes(memory.paged)) GiB")
        }

        @Test("Memory, prefill and decode of the 4-bit checkpoint, on text it has not seen")
        func unseenText4Bit() async throws {
            try await Self.measure { try await loadLLMContext(Qwen4Workload.checkpoint) }
        }

        /// The MTP head of the checkpoint loads too, and does not draft.
        @Test("Memory, prefill and decode of the 8-bit checkpoint, on text it has not seen")
        func unseenText8Bit() async throws {
            try await Self.measure { try await Qwen4MoEMTPCheckpoint.affine8.load().target }
        }

        /// Prints the memory of the model that `load` gives, and the speed and the tokens of each
        /// prompt.
        private static func measure(_ load: () async throws -> ModelContext) async throws {
            let clock = ContinuousClock()
            let start = clock.now
            let context = try await load()
            print("\(Self.label): load \(clock.now - start)")
            try Self.report("after the load", context.model)

            let tokens = context.tokenizer.encode(text: try Self.text(), addSpecialTokens: false)
            try #require(tokens.count >= Self.promptTokens * Self.prompts)
            for prompt in 0 ..< Self.prompts {
                let first = prompt * Self.promptTokens
                let input = LMInput(
                    tokens: MLXArray(tokens[first ..< first + Self.promptTokens].map(Int32.init)))
                let parameters = GenerateParameters(maxTokens: 128, temperature: 0)
                var decoded = [Int]()
                for await event in try generateTokens(
                    input: input, parameters: parameters, context: context)
                {
                    switch event {
                    case .token(let token): decoded.append(token)
                    case .info(let info):
                        print(
                            "\(Self.label): prompt \(prompt) of \(Self.promptTokens) tokens: "
                                + "prefill \(info.promptTokensPerSecond) tok/s, decode "
                                + "\(info.tokensPerSecond) tok/s")
                    }
                }
                print("\(Self.label): prompt \(prompt) tokens \(decoded)")
            }
            try Self.report("after \(Self.prompts) prompts", context.model)
        }
    }
}
