// Copyright © 2026 Apple Inc.

import BenchmarkHelpers
import Foundation
import MLX
import MLXLMCommon
import Testing

/// Measures the greedy decode of a loaded model on one prompt. It prints the times and holds
/// nothing of them. Run a suite that uses it by itself and for Release, or the numbers measure
/// another suite or the debug build too.
struct DecodeSpeedBench {
    /// Starts one generation from an input: the plain decode, or one with a drafter.
    typealias Generate = (LMInput, GenerateParameters) throws -> AsyncStream<TokenGeneration>

    /// The start of each printed line, to find them in the log of a test run.
    let label: String

    /// The tokens each run decodes.
    var decodedTokens = 128

    /// The timed runs, after one warm-up run; the median counts.
    var timedRuns = 5

    /// Prints the decode rate, the accepted drafts of the last run, the prompt time and the peak
    /// memory of `generate` over `prompt`.
    ///
    /// - Parameters:
    ///   - name: The name of the workload in the printed lines.
    ///   - prompt: The token ids of the prompt.
    ///   - generate: Starts one generation.
    func measureGeneration(_ name: String, prompt: [Int], generate: Generate) async throws {
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let parameters = GenerateParameters(maxTokens: decodedTokens, temperature: 0)

        var tokens = [Int]()
        var rates = [Double]()
        var promptTimes = [Double]()
        var drafts = "none"
        for run in 0 ... timedRuns {
            var completion: GenerateCompletionInfo?
            tokens = []
            for await event in try generate(input, parameters) {
                switch event {
                case .token(let token): tokens.append(token)
                case .info(let info): completion = info
                }
            }
            guard run > 0 else { continue }
            let info = try #require(completion)
            // The first token belongs to the prompt time.
            rates.append(Double(info.generationTokenCount - 1) / info.generateTime)
            promptTimes.append(Self.milliseconds(.seconds(info.promptTime)))
            if let accepted = info.acceptedDraftTokens, let proposed = info.proposedDraftTokens {
                drafts = "\(accepted) of \(proposed) accepted"
            }
        }
        print(
            "\(label): \(name) prompt \(prompt.count) tokens, decoded \(tokens.count), "
                + "median \(BenchmarkStats(times: rates).median) tok/s of \(rates), "
                + "drafts \(drafts), "
                + "prompt \(BenchmarkStats(times: promptTimes).median) ms, "
                + "peak process footprint since launch \(Self.gibibytes(ProcessFootprint.peak)) GiB, "
                + "peak MLX memory since launch \(Self.gibibytes(Memory.peakMemory)) GiB")
        print("\(label): \(name) tokens \(tokens)")
        #expect(tokens.count == decodedTokens)
    }

    /// Splits a decode step of `model` into the time the CPU takes to build the graph, the time
    /// it takes to encode and submit it, and the time it then waits for the token. The GPU starts
    /// on the first command buffers while the CPU still encodes the later ones, so the wait is
    /// not the whole GPU time. The steps do not overlap, unlike those of a generation.
    ///
    /// - Parameters:
    ///   - model: The model to step.
    ///   - prompt: The token ids to prefill, short enough for one forward pass.
    func measureStepSplit(_ model: any LanguageModel, prompt: [Int]) throws {
        let cache = try model.newCache(parameters: nil)
        func nextToken(after tokens: MLXArray) -> MLXArray {
            argMax(model(tokens, cache: cache)[0..., -1, 0...], axis: -1)
        }
        var token = nextToken(after: MLXArray(prompt.map(Int32.init))[.newAxis, 0...])
        eval(token)

        let clock = ContinuousClock()
        var builds = [Double]()
        var submits = [Double]()
        var waits = [Double]()
        for _ in 0 ..< decodedTokens {
            let start = clock.now
            token = nextToken(after: token.reshaped(1, 1))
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
            "\(label): step build \(BenchmarkStats(times: builds).median) ms, "
                + "submit \(BenchmarkStats(times: submits).median) ms, "
                + "wait \(BenchmarkStats(times: waits).median) ms")
    }

    private static func milliseconds(_ duration: Duration) -> Double {
        duration / .milliseconds(1)
    }

    private static func gibibytes(_ bytes: some BinaryInteger) -> Double {
        Double(bytes) / bytesPerGiB
    }
}
