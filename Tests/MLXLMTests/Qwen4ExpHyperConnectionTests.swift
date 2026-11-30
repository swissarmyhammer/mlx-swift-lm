// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM

/// The tolerance of a float32 comparison with the reference.
private let float32Tolerance: Float = 1e-5

/// The `qwen4_exp` GatedResidual, with and without the combine, and `_inject` equal the mlx-lm
/// reference.
@Suite struct Qwen4ExpHyperConnectionTests {
    /// Makes a GatedResidual of the tiny config of the goldens and loads its golden parameters.
    private func makeResidual(
        combinesBlock: Bool, parameters: [String: Qwen4ExpGoldenTensor]
    ) throws -> Qwen4ExpGatedResidual {
        let residual = Qwen4ExpGatedResidual(
            hiddenSize: 4, streamCount: 2, lowRank: 3, eps: 1e-6, combinesBlock: combinesBlock)
        try residual.loadGolden(parameters)
        return residual
    }

    @Test func combineMixedOutputMatchesTheReference() throws {
        let residual = try makeResidual(
            combinesBlock: true, parameters: Qwen4ExpGoldens.combineParameters)
        let (mixed, _) = residual.mixedWithInject(Qwen4ExpGoldens.residualHyper.array)
        #expect(
            qwen4ExpMaxDifference(mixed, Qwen4ExpGoldens.combineMixed.array) < float32Tolerance)
    }

    @Test func combineInjectScalesMatchTheReference() throws {
        let residual = try makeResidual(
            combinesBlock: true, parameters: Qwen4ExpGoldens.combineParameters)
        let (_, inject) = residual.mixedWithInject(Qwen4ExpGoldens.residualHyper.array)
        #expect(
            qwen4ExpMaxDifference(inject, Qwen4ExpGoldens.combineInject.array)
                < float32Tolerance)
    }

    @Test func mixerWithoutCombineMatchesTheReference() throws {
        let mixer = try makeResidual(
            combinesBlock: false, parameters: Qwen4ExpGoldens.mixerParameters)
        let mixed = mixer.mixed(Qwen4ExpGoldens.residualHyper.array)
        #expect(
            qwen4ExpMaxDifference(mixed, Qwen4ExpGoldens.mixerMixed.array) < float32Tolerance)
    }

    @Test func injectMatchesTheReference() {
        let output = Qwen4ExpGatedResidual.inject(
            Qwen4ExpGoldens.injectBlock.array, into: Qwen4ExpGoldens.residualHyper.array,
            scales: Qwen4ExpGoldens.combineInject.array)
        #expect(
            qwen4ExpMaxDifference(output, Qwen4ExpGoldens.injectOutput.array) < float32Tolerance)
    }
}
