// Copyright © 2026 Apple Inc.
//
// The contract of ``GPUArchitecture``: it reads the generation and the
// variant from the architecture name MLX gives (`applegpu_g17s`), and it
// tells, as MLX does, if the GPU runs the neural accelerators.

import Foundation
import Testing

@testable import MLXLMCommon

struct GPUArchitectureTests {

    /// The architecture name of an M5 GPU, as MLX gives it.
    private static let m5Name = "applegpu_g17s"

    /// The generation of the M5 GPU.
    private static let m5Generation = 17

    /// The generation of the M4 GPU, the last without neural accelerators.
    private static let m4Generation = 16

    /// The variant letter of a `p` GPU, which takes the neural accelerators
    /// one generation later.
    private static let proVariant: Character = "p"

    /// The variant letter of the M5 GPU.
    private static let m5Variant: Character = "s"

    /// Names that are not the architecture name of an Apple GPU.
    static let foreignNames = ["", "applegpu", "applegpu_17s", "applegpu_gxs", "nvidia_sm90"]

    /// The name of an M5 GPU gives its generation.
    @Test func theNameGivesTheGeneration() {
        #expect(
            GPUArchitecture(name: Self.m5Name, systemRunsNeuralAccelerators: true)?.generation
                == Self.m5Generation)
    }

    /// The name of an M5 GPU gives its variant letter.
    @Test func theNameGivesTheVariant() {
        #expect(
            GPUArchitecture(name: Self.m5Name, systemRunsNeuralAccelerators: true)?.variant
                == Self.m5Variant)
    }

    /// A name that is not the architecture name of an Apple GPU gives no
    /// architecture.
    @Test(arguments: foreignNames)
    func aForeignNameGivesNoArchitecture(name: String) {
        #expect(GPUArchitecture(name: name, systemRunsNeuralAccelerators: true) == nil)
    }

    /// An M5 GPU runs the neural accelerators on a system that runs them.
    @Test func anM5RunsTheNeuralAccelerators() {
        #expect(
            GPUArchitecture(
                generation: Self.m5Generation, variant: Self.m5Variant,
                systemRunsNeuralAccelerators: true
            ).hasNeuralAccelerators)
    }

    /// An M4 GPU has no neural accelerators.
    @Test func anM4HasNoNeuralAccelerators() {
        #expect(
            !GPUArchitecture(
                generation: Self.m4Generation, variant: Self.m5Variant,
                systemRunsNeuralAccelerators: true
            ).hasNeuralAccelerators)
    }

    /// A `p` GPU of the M5 generation has no neural accelerators.
    @Test func aProVariantOfTheM5GenerationHasNoNeuralAccelerators() {
        #expect(
            !GPUArchitecture(
                generation: Self.m5Generation, variant: Self.proVariant,
                systemRunsNeuralAccelerators: true
            ).hasNeuralAccelerators)
    }

    /// A `p` GPU of the generation after the M5 runs the neural accelerators.
    @Test func aProVariantOfTheNextGenerationRunsTheNeuralAccelerators() {
        #expect(
            GPUArchitecture(
                generation: Self.m5Generation + 1, variant: Self.proVariant,
                systemRunsNeuralAccelerators: true
            ).hasNeuralAccelerators)
    }

    /// A system that does not run the neural accelerators (before macOS
    /// 26.2) leaves an M5 GPU without them.
    @Test func anOlderSystemLeavesTheM5WithoutNeuralAccelerators() {
        #expect(
            !GPUArchitecture(
                generation: Self.m5Generation, variant: Self.m5Variant,
                systemRunsNeuralAccelerators: false
            ).hasNeuralAccelerators)
    }
}
