// Copyright © 2026 Apple Inc.
//
// Greedy decode speed of Qwen4-35B-A3B on the prompt tokens and the token count of the
// `qwen4_dflash2` example of inferrax (github.com/erfanzar/inferrax). The numbers of the two
// engines on one Mac compare when that example reads the snapshot of ``Qwen4Workload/checkpoint``:
//
//     qwen4_dflash2 --draft-format mxfp4 SNAPSHOT_DIR DFLASH2_DIR code 0,7 5 -1
//
// The suite holds nothing of the times: it prints them. Run it by itself, for Release, or the
// numbers measure another suite or the debug build too:
//
//     xcodebuild test -skipPackagePluginValidation \
//         -project IntegrationTesting/IntegrationTesting.xcodeproj \
//         -scheme IntegrationTesting -destination 'platform=macOS' \
//         -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
//         -only-testing:IntegrationTestingTests/ModelLoadingSuite/Qwen4EngineComparisonTests
//
// Each line starts with `QWEN4 COMPARISON:`.

import BenchmarkHelpers
import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXLMCommon
import Testing
import Tokenizers

@testable import MLXLLM

extension ModelLoadingSuite {
    @Suite(.serialized)
    struct Qwen4EngineComparisonTests {

        /// The tokens each run decodes, as in the inferrax example.
        private static let decodedTokens = 128

        /// The timed runs, after one warm-up run; the median counts.
        private static let timedRuns = 5

        @Test("Greedy decode speed on the inferrax workloads", arguments: Qwen4Workload.all)
        func greedyDecode(workload: Qwen4Workload) async throws {
            let context = try await loadLLMContext(Qwen4Workload.checkpoint)
            let prompt = workload.promptTokens(context.tokenizer)
            let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
            let parameters = GenerateParameters(maxTokens: Self.decodedTokens, temperature: 0)

            var tokens = [Int]()
            var rates = [Double]()
            var promptTimes = [Double]()
            for run in 0 ... Self.timedRuns {
                var completion: GenerateCompletionInfo?
                tokens = []
                for await event in try generateTokens(
                    input: input, parameters: parameters, context: context)
                {
                    switch event {
                    case .token(let token): tokens.append(token)
                    case .info(let info): completion = info
                    }
                }
                guard run > 0 else { continue }
                let info = try #require(completion)
                // The first token belongs to the prompt time, as in the inferrax example.
                rates.append(Double(info.generationTokenCount - 1) / info.generateTime)
                promptTimes.append(Self.milliseconds(.seconds(info.promptTime)))
            }
            print(
                "QWEN4 COMPARISON: \(workload.name) prompt \(prompt.count) tokens, decoded "
                    + "\(tokens.count), median \(BenchmarkStats(times: rates).median) tok/s of \(rates), prompt "
                    + "\(BenchmarkStats(times: promptTimes).median) ms, peak process footprint since launch \(Double(ProcessFootprint.peak) / bytesPerGiB) GiB, "
                    + "peak MLX memory since launch \(Double(Memory.peakMemory) / bytesPerGiB) GiB"
            )
            print("QWEN4 COMPARISON: \(workload.name) tokens \(tokens)")
            #expect(tokens.count == Self.decodedTokens)
        }

        /// Splits a decode step into the time the CPU takes to build the graph, the time it takes to
        /// encode and submit it, and the time it then waits for the token. The GPU starts on the
        /// first command buffers while the CPU still encodes the later ones, so the wait is not the
        /// whole GPU time. The steps do not overlap, unlike those of a generation.
        @Test("Build, submit and wait times of a decode step")
        func decodeStepSplit() async throws {
            let context = try await loadLLMContext(Qwen4Workload.checkpoint)
            let model = context.model
            let prompt = Qwen4Workload.code.promptTokens(context.tokenizer)
            let cache = try model.newCache(parameters: nil)
            var token = argMax(
                model(MLXArray(prompt.map(Int32.init))[.newAxis, 0...], cache: cache)[
                    0..., -1, 0...],
                axis: -1)
            eval(token)

            let clock = ContinuousClock()
            var builds = [Double]()
            var submits = [Double]()
            var waits = [Double]()
            for _ in 0 ..< Self.decodedTokens {
                let start = clock.now
                token = argMax(
                    model(token.reshaped(1, 1), cache: cache)[0..., -1, 0...], axis: -1)
                let built = clock.now
                asyncEval(token)
                let submitted = clock.now
                eval(token)
                let finished = clock.now
                builds.append(Self.milliseconds(built - start))
                submits.append(Self.milliseconds(submitted - built))
                waits.append(Self.milliseconds(finished - submitted))
            }
            print(
                "QWEN4 COMPARISON: step build \(BenchmarkStats(times: builds).median) ms, submit "
                    + "\(BenchmarkStats(times: submits).median) ms, wait \(BenchmarkStats(times: waits).median) ms"
            )
        }

        private static func milliseconds(_ duration: Duration) -> Double {
            duration / .milliseconds(1)
        }
    }
}
