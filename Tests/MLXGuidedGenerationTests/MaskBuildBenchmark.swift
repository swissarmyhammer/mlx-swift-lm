// Copyright © 2025 Apple Inc.

import Foundation
import MLX
import Testing
import os

@testable import MLXGuidedGeneration

/// Microbenchmark for the per-token grammar-mask materialization.
///
/// `bitmaskToMLXArray` currently runs on the critical path inside
/// `applyMaskAndSample` (top of the loop, right after the previous `eval`).
/// The maintainer asked whether it could instead be built in the eval loop's
/// CPU/GPU overlap window and passed in. That relocation is only worth the
/// signature change + test churn if the build is a measurable share of
/// per-token cost, so this measures it directly. No model required.
///
/// Two views per vocab size:
///  - `build`: cost of `bitmaskToMLXArray` alone — the work on the calling
///    thread (word copy + graph of the GPU bit expansion) that relocation
///    hides behind the forward pass.
///  - `sample`: `applyMaskAndSample` with a prebuilt mask, with a mask built
///    in the same step, and without a mask. All include the argmax + `item()`
///    device sync. `delta` is the prebuilt mask's marginal cost (dense add
///    only); `fresh_delta` adds the build and its GPU expansion, which is the
///    whole per-step cost of the mask.
///
/// It asserts nothing, and writes its timings to the unified log, as the
/// package's other benchmarks do (`BenchmarkLog` in BenchmarkHelpers):
///   xcodebuild test -scheme mlx-swift-lm-Package \
///     -destination 'platform=macOS' \
///     -only-testing:MLXGuidedGenerationTests/MaskBuildBenchmark
/// Read the lines with
/// `/usr/bin/log stream --level info --predicate 'subsystem == "com.apple.FoundationModels-MLX" AND category == "MaskBuildBenchmark"'`.
@Suite(.serialized)
struct MaskBuildBenchmark {

    /// Representative model logit dimensions: Qwen-small, Llama-3, Qwen-2.5, Qwen4, Gemma.
    static let vocabSizes = [32_000, 128_256, 151_936, 248_320, 256_000]

    /// The log every result line of the benchmark goes to.
    private static let logger = Logger(
        subsystem: "com.apple.FoundationModels-MLX", category: "MaskBuildBenchmark")

    /// Writes one result line to the unified log.
    private static func log(_ text: String) {
        logger.notice("\(text, privacy: .public)")
    }

    private static func makeMaskWords(vocab: Int, allowed: Int) -> [UInt32] {
        var words = [UInt32](repeating: 0, count: (vocab + 31) / 32)
        // Spread `allowed` set bits across the vocab. Sparsity barely affects
        // the O(vocab) build cost; this just avoids an all-zero mask.
        let stride = Swift.max(1, vocab / Swift.max(1, allowed))
        var i = 0
        while i < vocab {
            words[i / 32] |= (UInt32(1) << (UInt32(i) % 32))
            i += stride
        }
        return words
    }

    private static func microsPerCall(_ elapsed: Duration, iters: Int) -> Double {
        let c = elapsed.components
        let totalMicros =
            Double(c.seconds) * 1_000_000 + Double(c.attoseconds) / 1_000_000_000_000
        return totalMicros / Double(iters)
    }

    private static func f(_ x: Double) -> String { String(format: "%.1f", x) }

    /// Buffer-reuse variant of `bitmaskToMLXArray`: refills a caller-owned
    /// `[Float]` instead of allocating a fresh one each call. Isolates how much
    /// of the build is recoverable allocation vs the unavoidable O(vocab) refill
    /// + MLXArray host copy. (Local to the benchmark — not a production API,
    /// since buffer-reuse may not be the chosen approach.)
    private static func buildReusing(
        _ maskPtr: UnsafePointer<UInt32>, vocab: Int, into buffer: inout [Float]
    ) -> MLXArray {
        buffer.withUnsafeMutableBufferPointer { b in
            b.update(repeating: -.infinity)
            for i in 0 ..< vocab where (maskPtr[i / 32] >> (UInt32(i) % 32)) & 1 == 1 {
                b[i] = 0.0
            }
        }
        return MLXArray(buffer)
    }

    @Test
    func maskBuildCost() {
        let clock = ContinuousClock()
        let warmup = 50
        let iters = 500

        Self.log("[MASKBENCH] === bitmaskToMLXArray build cost (calling-thread work) ===")
        Self.log("[MASKBENCH] vocab | build_us/call | us/200tok | us/500tok")
        for vocab in Self.vocabSizes {
            let words = Self.makeMaskWords(vocab: vocab, allowed: 256)
            var sink: MLXArray?
            words.withUnsafeBufferPointer { buf in
                let ptr = buf.baseAddress!
                for _ in 0 ..< warmup {
                    sink = GuidedGenerationLoop.bitmaskToMLXArray(
                        ptr, maskBitCount: vocab, totalCount: vocab)
                }
                let start = clock.now
                for _ in 0 ..< iters {
                    sink = GuidedGenerationLoop.bitmaskToMLXArray(
                        ptr, maskBitCount: vocab, totalCount: vocab)
                }
                let per = Self.microsPerCall(clock.now - start, iters: iters)
                _ = sink?.shape
                Self.log(
                    "[MASKBENCH][build] \(vocab) | \(Self.f(per)) | \(Self.f(per * 200)) | \(Self.f(per * 500))"
                )
            }
        }
    }

    @Test
    func maskBuildCostReuse() {
        let clock = ContinuousClock()
        let warmup = 50
        let iters = 500

        Self.log("[MASKBENCH] === bitmaskToMLXArray with a reused [Float] buffer ===")
        Self.log("[MASKBENCH] vocab | reuse_us/call | us/200tok")
        for vocab in Self.vocabSizes {
            let words = Self.makeMaskWords(vocab: vocab, allowed: 256)
            var buffer = [Float](repeating: -.infinity, count: vocab)
            var sink: MLXArray?
            words.withUnsafeBufferPointer { maskBuf in
                let ptr = maskBuf.baseAddress!
                for _ in 0 ..< warmup {
                    sink = Self.buildReusing(ptr, vocab: vocab, into: &buffer)
                }
                let start = clock.now
                for _ in 0 ..< iters {
                    sink = Self.buildReusing(ptr, vocab: vocab, into: &buffer)
                }
                let per = Self.microsPerCall(clock.now - start, iters: iters)
                _ = sink?.shape
                Self.log("[MASKBENCH][reuse] \(vocab) | \(Self.f(per)) | \(Self.f(per * 200))")
            }
        }
    }

    /// One guided sampling step that builds its mask first, as the loop does each token.
    private static func sampleWithFreshMask(
        logits: MLXArray, words: UnsafeBufferPointer<UInt32>, vocab: Int
    ) -> UInt32 {
        let maskArray = GuidedGenerationLoop.bitmaskToMLXArray(
            words.baseAddress!, maskBitCount: vocab, totalCount: vocab)
        return GuidedGenerationLoop.applyMaskAndSample(logits: logits, maskArray: maskArray)
    }

    @Test
    func sampleTimeCost() {
        let clock = ContinuousClock()
        let warmup = 20
        let iters = 200

        Self.log("[MASKBENCH] === applyMaskAndSample per-call (add + argmax/item) ===")
        Self.log(
            "[MASKBENCH] vocab | withMask_us | freshMask_us | nilMask_us | delta_us | fresh_delta_us"
        )
        for vocab in Self.vocabSizes {
            let logits = MLXArray([Float](repeating: 0, count: vocab))[.newAxis, .newAxis, 0...]
            let words = Self.makeMaskWords(vocab: vocab, allowed: 256)
            let maskArray = words.withUnsafeBufferPointer {
                GuidedGenerationLoop.bitmaskToMLXArray(
                    $0.baseAddress!, maskBitCount: vocab, totalCount: vocab)
            }
            var tok: UInt32 = 0

            for _ in 0 ..< warmup {
                tok = GuidedGenerationLoop.applyMaskAndSample(logits: logits, maskArray: maskArray)
            }
            var start = clock.now
            for _ in 0 ..< iters {
                tok = GuidedGenerationLoop.applyMaskAndSample(logits: logits, maskArray: maskArray)
            }
            let withMask = Self.microsPerCall(clock.now - start, iters: iters)

            let freshMask = words.withUnsafeBufferPointer { buffer in
                for _ in 0 ..< warmup {
                    tok = Self.sampleWithFreshMask(logits: logits, words: buffer, vocab: vocab)
                }
                let freshStart = clock.now
                for _ in 0 ..< iters {
                    tok = Self.sampleWithFreshMask(logits: logits, words: buffer, vocab: vocab)
                }
                return Self.microsPerCall(clock.now - freshStart, iters: iters)
            }

            for _ in 0 ..< warmup {
                tok = GuidedGenerationLoop.applyMaskAndSample(logits: logits, maskArray: nil)
            }
            start = clock.now
            for _ in 0 ..< iters {
                tok = GuidedGenerationLoop.applyMaskAndSample(logits: logits, maskArray: nil)
            }
            let nilMask = Self.microsPerCall(clock.now - start, iters: iters)
            _ = tok
            Self.log(
                "[MASKBENCH][sample] \(vocab) | \(Self.f(withMask)) | \(Self.f(freshMask)) | \(Self.f(nilMask)) | \(Self.f(withMask - nilMask)) | \(Self.f(freshMask - nilMask))"
            )
        }
    }
}
