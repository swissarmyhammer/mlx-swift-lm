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

import Foundation
import MLXLMCommon
import Testing

extension ModelLoadingSuite {
    @Suite(.serialized)
    struct Qwen4EngineComparisonTests {

        /// 128 decoded tokens and five timed runs, as in the inferrax example.
        private static let bench = DecodeSpeedBench(label: "QWEN4 COMPARISON")

        @Test("Greedy decode speed on the inferrax workloads", arguments: Qwen4Workload.all)
        func greedyDecode(workload: Qwen4Workload) async throws {
            let context = try await loadLLMContext(Qwen4Workload.checkpoint)
            try await Self.bench.measureGeneration(
                workload.name, prompt: workload.promptTokens(context.tokenizer)
            ) { input, parameters in
                try generateTokens(input: input, parameters: parameters, context: context)
            }
        }

        @Test("Build, submit and wait times of a decode step")
        func decodeStepSplit() async throws {
            let context = try await loadLLMContext(Qwen4Workload.checkpoint)
            try Self.bench.measureStepSplit(
                context.model, prompt: Qwen4Workload.code.promptTokens(context.tokenizer))
        }
    }
}
