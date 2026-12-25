// Copyright © 2026 Apple Inc.
//
// Greedy decode speed of NemoChonk-Nano-95B-A7B (oQ4e), plain and with the drafts of its MTP
// head, and the parts of its decode step. The suite holds nothing of the times: it prints them.
// Run it by itself, for Release:
//
//     xcodebuild test -skipPackagePluginValidation \
//         -project IntegrationTesting/IntegrationTesting.xcodeproj \
//         -scheme IntegrationTesting -destination 'platform=macOS' \
//         -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
//         -only-testing:IntegrationTestingTests/ModelLoadingSuite/NemoChonkDecodeSpeedTests
//
// Each line starts with `NEMOCHONK SPEED:`.

import MLXLMCommon
import Testing

extension ModelLoadingSuite {
    @Suite(.serialized)
    struct NemoChonkDecodeSpeedTests {

        private static let bench = DecodeSpeedBench(label: "NEMOCHONK SPEED")

        @Test("Plain greedy decode speed", arguments: NemoChonkWorkload.all)
        func plainDecode(workload: NemoChonkWorkload) async throws {
            let (target, _) = try await NemoChonkWorkload.loadWithDrafter()
            try await Self.bench.measureGeneration(
                "plain \(workload.name)", prompt: workload.promptTokens(target.tokenizer)
            ) { input, parameters in
                try generateTokens(input: input, parameters: parameters, context: target)
            }
        }

        @Test("MTP greedy decode speed", arguments: NemoChonkWorkload.all, [2, 3, 4])
        func mtpDecode(workload: NemoChonkWorkload, blockSize: Int) async throws {
            let (target, drafter) = try await NemoChonkWorkload.loadWithDrafter()
            try await Self.bench.measureGeneration(
                "MTP block \(blockSize) \(workload.name)",
                prompt: workload.promptTokens(target.tokenizer), drafts: true
            ) { input, parameters in
                try generateTokens(
                    input: input, parameters: parameters, context: target,
                    mtpDrafter: drafter.model, blockSize: blockSize)
            }
        }

        @Test("Build, submit and wait times of a decode step")
        func decodeStepSplit() async throws {
            let (target, _) = try await NemoChonkWorkload.loadWithDrafter()
            try Self.bench.measureStepSplit(
                target.model, prompt: NemoChonkWorkload.code.promptTokens(target.tokenizer))
        }
    }
}
