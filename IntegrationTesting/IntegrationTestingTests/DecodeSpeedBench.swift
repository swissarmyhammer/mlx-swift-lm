// Copyright © 2026 Apple Inc.

import BenchmarkHelpers
import Foundation
import IntegrationTestHelpers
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

    /// A way to decode a prompt.
    struct Candidate {
        /// The name in the printed lines.
        let name: String
        /// Whether ``generate`` speculates. A drafted generation can fall back to plain decode and
        /// still give every token, so a run with no drafts then fails.
        var drafts = false
        /// Starts one generation.
        let generate: Generate
    }

    /// What the timed runs of a ``Candidate`` gave.
    private struct Runs {
        var tokens = [Int]()
        var rates = [Double]()
        var promptTimes = [Double]()
        var peakMemory = 0
        var last: GenerateCompletionInfo?
    }

    /// Prints the decode rate, the prompt time and the peak memory of `generate` over `prompt`.
    ///
    /// - Parameters:
    ///   - name: The name of the workload in the printed lines.
    ///   - prompt: The token ids of the prompt.
    ///   - drafts: As ``Candidate/drafts``.
    ///   - generate: Starts one generation.
    func measureGeneration(
        _ name: String, prompt: [Int], drafts: Bool = false, generate: @escaping Generate
    ) async throws {
        try await measureGenerations(
            of: [Candidate(name: name, drafts: drafts, generate: generate)], prompt: prompt)
    }

    /// Prints the decode rate, the prompt time and the peak memory of each candidate over `prompt`.
    ///
    /// The candidates take turns, one run each, and each turn starts with the next candidate, so
    /// a change of the speed of the Mac during the measurement changes all of them alike.
    func measureGenerations(of candidates: [Candidate], prompt: [Int]) async throws {
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let parameters = GenerateParameters(maxTokens: decodedTokens, temperature: 0)

        var measured = [Runs](repeating: Runs(), count: candidates.count)
        for turn in 0 ... timedRuns {
            for step in candidates.indices {
                let index = (turn + step) % candidates.count
                Memory.peakMemory = 0
                let (tokens, completion) = try await candidates[index]
                    .generate(input, parameters).collected()
                guard turn > 0 else { continue }
                let info = try #require(completion)
                measured[index].tokens = tokens
                // The first token belongs to the prompt time.
                measured[index].rates.append(
                    Double(info.generationTokenCount - 1) / info.generateTime)
                measured[index].promptTimes.append(info.promptTime * 1000)
                measured[index].peakMemory = max(measured[index].peakMemory, Memory.peakMemory)
                measured[index].last = info
            }
        }
        for (candidate, runs) in zip(candidates, measured) {
            print(
                "\(label): \(candidate.name) prompt \(prompt.count) tokens, "
                    + "decoded \(runs.tokens.count), "
                    + "median \(BenchmarkStats(times: runs.rates).median) tok/s of \(runs.rates), "
                    + "prompt \(BenchmarkStats(times: runs.promptTimes).median) ms, "
                    + "peak MLX memory \(Self.gibibytes(runs.peakMemory)) GiB, "
                    + "peak process footprint since launch "
                    + "\(Self.gibibytes(ProcessFootprint.peak)) GiB")
            if candidate.drafts {
                try reportDrafts(of: #require(runs.last), name: candidate.name)
            }
            print("\(label): \(candidate.name) tokens \(runs.tokens)")
            #expect(runs.tokens.count == decodedTokens)
        }
    }

    /// Prints what the drafter gave to a generation, and fails when the generation did not
    /// speculate to its end.
    private func reportDrafts(of info: GenerateCompletionInfo, name: String) throws {
        let proposed = info.proposedDraftTokens ?? 0
        #expect(proposed > 0, "\(name) proposed no drafts")
        #expect(info.passthroughReason == nil, "\(name) fell back to plain decode")
        let speculation = try #require(info.speculativeDecodingTelemetry)
        let tokensPerRound =
            Double(info.generationTokenCount) / Double(max(speculation.roundCount, 1))
        let acceptance = speculation.depthAcceptanceRates
            .map { $0.formatted(.number.precision(.fractionLength(2))) }
            .joined(separator: " ")
        print(
            "\(label): \(name) drafts \(info.acceptedDraftTokens ?? 0) of \(proposed) accepted, "
                + "rounds \(speculation.roundCount), tokens per round \(tokensPerRound), "
                + "acceptance at each depth \(acceptance)")
    }

    /// Prints the ``StepSplit`` of the decode steps of `model`.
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

        var split = StepSplit()
        for _ in 0 ..< decodedTokens {
            split.time {
                token = nextToken(after: token.reshaped(1, 1))
                return [token]
            }
        }
        print("\(label): step \(split)")
    }

    private static func gibibytes(_ bytes: some BinaryInteger) -> Double {
        Double(bytes) / bytesPerGiB
    }
}

/// The times of steps that do not overlap, unlike those of a generation: the time the CPU takes to
/// build the graph, the time it takes to encode and submit it, and the time it then waits for the
/// result. The GPU starts on the first command buffers while the CPU still encodes the later ones,
/// so the wait is not the whole GPU time.
struct StepSplit: CustomStringConvertible {
    private var builds = [Double]()
    private var submits = [Double]()
    private var waits = [Double]()

    /// Times one step, whose graph `build` gives.
    mutating func time(_ build: () -> [MLXArray]) {
        let clock = ContinuousClock()
        let start = clock.now
        let results = build()
        let built = clock.now
        asyncEval(results)
        let submitted = clock.now
        eval(results)
        let finished = clock.now
        builds.append((built - start) / .milliseconds(1))
        submits.append((submitted - built) / .milliseconds(1))
        waits.append((finished - submitted) / .milliseconds(1))
    }

    /// The median time of a whole step, in milliseconds.
    var total: Double {
        BenchmarkStats(times: zip(zip(builds, submits), waits).map { $0.0 + $0.1 + $1 }).median
    }

    /// The median of each part.
    var description: String {
        "build \(BenchmarkStats(times: builds).median) ms, "
            + "submit \(BenchmarkStats(times: submits).median) ms, "
            + "wait \(BenchmarkStats(times: waits).median) ms"
    }
}
