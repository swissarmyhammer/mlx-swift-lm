// Copyright © 2026 Apple Inc.
//
// Greedy decode speed of Qwen4-35B-A3B on the prompt tokens and the token count of the
// `qwen4_dflash2` example of inferrax (github.com/erfanzar/inferrax). The numbers of the two
// engines on one Mac compare when that example reads the snapshot of
// ``Qwen4Workload/inferraxCheckpoint``:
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
import MLX
import Testing

@testable import MLXLMCommon

extension ModelLoadingSuite {
    @Suite(.serialized)
    struct Qwen4EngineComparisonTests {

        /// 128 decoded tokens and five timed runs, as in the inferrax example.
        private static let bench = DecodeSpeedBench(label: "QWEN4 COMPARISON")

        @Test("Greedy decode speed on the inferrax workloads", arguments: Qwen4Workload.all)
        func greedyDecode(workload: Qwen4Workload) async throws {
            let context = try await loadLLMContext(Qwen4Workload.inferraxCheckpoint)
            try await Self.bench.measureGeneration(
                workload.name, prompt: workload.promptTokens(context.tokenizer)
            ) { input, parameters in
                try generateTokens(input: input, parameters: parameters, context: context)
            }
        }

        /// Tokens enough for a rate of drafts that one easy passage does not set.
        private static let draftingBench = DecodeSpeedBench(label: bench.label, decodedTokens: 256)

        /// The prompts the draft settings are compared on.
        private static let draftedWorkloads =
            Qwen4Workload.all + Qwen4Workload.heldOut + [.longCode]

        /// Plain decode, the MTP head in short rounds and in the longest the target verifies, and
        /// the DFlash 2 draft in those, without and with the confidence floor of its fewest
        /// wasted drafts on ``Qwen4Workload/all``.
        private static let draftings: [Qwen4Drafting] = [
            .none, .mtp(blockSize: 2), .mtp(blockSize: 3), .mtp(blockSize: 4),
            .mtp(blockSize: GatedDeltaDecodeKernel.mostTokens),
            .dflash2(blockSize: GatedDeltaDecodeKernel.mostTokens),
            .dflash2(blockSize: GatedDeltaDecodeKernel.mostTokens, floor: 0.5),
        ]

        @Test(
            "Greedy decode speed of the 8-bit checkpoint, plain and with the drafts of its MTP head",
            arguments: Qwen4Workload.all)
        func eightBitDecode(workload: Qwen4Workload) async throws {
            try await Self.compare(Self.draftings.filter { !$0.readsDFlash2 }, .affine8, workload)
        }

        @Test(
            "Greedy decode speed of the oQ4e checkpoint, plain, with its MTP head and with DFlash 2",
            arguments: draftedWorkloads)
        func oQ4eDecode(workload: Qwen4Workload) async throws {
            try await Self.compare(Self.draftings, .oQ4e, workload)
        }

        /// Times `checkpoint` with each drafting in turn. The inferrax example does not read a
        /// checkpoint with an MTP head.
        private static func compare(
            _ draftings: [Qwen4Drafting], _ checkpoint: Qwen4MoEMTPCheckpoint,
            _ workload: Qwen4Workload
        ) async throws {
            let (target, mtp) = try await checkpoint.load()
            let before = Memory.activeMemory
            let dflash2 =
                draftings.contains(where: \.readsDFlash2)
                ? try await Qwen4Drafting.dflash2Draft() : nil
            if dflash2 != nil {
                print(
                    "\(bench.label): DFlash 2 weights "
                        + "\(Double(Memory.activeMemory - before) / bytesPerGiB) GiB")
            }
            let candidates = draftings.map { drafting in
                let drafter: (any MTPDrafterModel)? =
                    switch drafting {
                    case .none: nil
                    case .mtp: mtp.model
                    case .dflash2: dflash2
                    }
                return DecodeSpeedBench.Candidate(
                    name: "\(checkpoint.label) \(drafting.testDescription) \(workload.name)",
                    drafts: drafter != nil
                ) { input, parameters in
                    guard let drafter else {
                        return try generateTokens(
                            input: input, parameters: parameters, context: target)
                    }
                    return try generateTokens(
                        input: input, parameters: parameters, context: target,
                        mtpDrafter: drafter, blockSize: drafting.blockSize,
                        minimumDraftProbability: drafting.floor)
                }
            }
            try await draftingBench.measureGenerations(
                of: candidates, prompt: workload.promptTokens(target.tokenizer))
        }

        /// The rounds each block size runs in ``draftRounds(workload:)``.
        private static let profiledRounds = 64

        /// The tokens of the answer ``draftConfidence(workload:)`` traces.
        private static let tracedTokens = 384

        /// A profile of each drafter of the oQ4e checkpoint, by its name.
        private static func draftProfiles() async throws -> [(
            name: String, profile: DraftProfile, tokenizer: any Tokenizer
        )] {
            let (target, mtp) = try await Qwen4MoEMTPCheckpoint.oQ4e.load()
            let drafters: [(String, any MTPDrafterModel)] = [
                ("MTP", mtp.model), ("DFlash 2", try await Qwen4Drafting.dflash2Draft()),
            ]
            return try drafters.map { name, drafter in
                let drafter = try #require(drafter as? any StatefulMTPDrafterModel)
                return (
                    name, DraftProfile(label: bench.label, target: target.model, drafter: drafter),
                    target.tokenizer
                )
            }
        }

        @Test(
            "Draft, verify and settle times of the rounds of each drafter",
            arguments: Qwen4Workload.all)
        func draftRounds(workload: Qwen4Workload) async throws {
            for (name, profile, tokenizer) in try await Self.draftProfiles() {
                for blockSize in 2 ... GatedDeltaDecodeKernel.mostTokens {
                    try profile.measureRounds(
                        "\(name) \(workload.name)", prompt: workload.promptTokens(tokenizer),
                        blockSize: blockSize, rounds: Self.profiledRounds)
                }
            }
        }

        @Test(
            "Confidence of each drafter and accepted length at each position",
            arguments: draftedWorkloads)
        func draftConfidence(workload: Qwen4Workload) async throws {
            for (name, profile, tokenizer) in try await Self.draftProfiles() {
                try profile.traceConfidence(
                    "\(name) \(workload.name)", prompt: workload.promptTokens(tokenizer),
                    drafts: (profile.drafter as? DFlash2DraftModel)?.maximumBlockSize.map { $0 - 1 }
                        ?? GatedDeltaDecodeKernel.mostRewoundTokens, tokens: Self.tracedTokens)
            }
        }

        @Test("Build, submit and wait times of a decode step")
        func decodeStepSplit() async throws {
            let context = try await Qwen4MoEMTPCheckpoint.oQ4e.load().target
            try Self.bench.measureStepSplit(
                context.model, prompt: Qwen4Workload.code.promptTokens(context.tokenizer))
        }
    }
}
