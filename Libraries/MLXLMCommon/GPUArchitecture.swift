// Copyright © 2026 Apple Inc.

import MLX

/// The Apple GPU of the default device, as MLX reads it from the architecture
/// name of the device (`applegpu_g17s` for the M5): its generation, its
/// variant letter, and whether it runs the neural accelerators that MLX gives
/// its NAX kernels.
///
/// The routes of this package that pick between one of their kernels and a
/// kernel of MLX read it, because MLX picks its own kernels by the same
/// facts.
package struct GPUArchitecture: Equatable, Sendable {

    /// The generation of the GPU: 13 for the M1, 14 for the M2, 15 for the
    /// M3, 16 for the M4 and 17 for the M5.
    package let generation: Int

    /// The variant letter after the generation, such as `s` or `d`.
    package let variant: Character

    /// Whether MLX runs its NAX kernels on this GPU: the system runs the
    /// neural accelerators (macOS 26.2 or later) and the GPU is of generation
    /// 17 or later, 18 or later for a `p` variant, as MLX decides in
    /// `is_nax_available`.
    package let hasNeuralAccelerators: Bool

    /// The prefix of the architecture name of an Apple GPU, before the
    /// generation.
    private static let namePrefix = "applegpu_g"

    /// The first generation with neural accelerators.
    private static let neuralAcceleratorGeneration = 17

    /// The variant letter that takes the neural accelerators one generation
    /// later.
    private static let lateNeuralAcceleratorVariant: Character = "p"

    /// The first generation of ``lateNeuralAcceleratorVariant`` with neural
    /// accelerators.
    private static let lateNeuralAcceleratorGeneration = 18

    /// The GPU of a generation and a variant.
    ///
    /// - Parameters:
    ///   - generation: The generation of the GPU.
    ///   - variant: The variant letter of the GPU.
    ///   - systemRunsNeuralAccelerators: Whether the system runs the neural
    ///     accelerators of a GPU that has them.
    package init(generation: Int, variant: Character, systemRunsNeuralAccelerators: Bool) {
        self.generation = generation
        self.variant = variant
        let firstGeneration =
            variant == Self.lateNeuralAcceleratorVariant
            ? Self.lateNeuralAcceleratorGeneration : Self.neuralAcceleratorGeneration
        self.hasNeuralAccelerators = systemRunsNeuralAccelerators && generation >= firstGeneration
    }

    /// The GPU of an architecture name, such as `applegpu_g17s`, or `nil` for
    /// a name that is not that of an Apple GPU.
    ///
    /// - Parameters:
    ///   - name: The architecture name MLX gives.
    ///   - systemRunsNeuralAccelerators: Whether the system runs the neural
    ///     accelerators of a GPU that has them.
    package init?(name: String, systemRunsNeuralAccelerators: Bool) {
        guard name.hasPrefix(Self.namePrefix) else { return nil }
        let suffix = name.dropFirst(Self.namePrefix.count)
        let digits = suffix.prefix { $0.isNumber }
        guard let generation = Int(digits), let variant = suffix.dropFirst(digits.count).first
        else { return nil }
        self.init(
            generation: generation, variant: variant,
            systemRunsNeuralAccelerators: systemRunsNeuralAccelerators)
    }

    /// The GPU of the default device, or `nil` when it is not an Apple GPU.
    package static let current: GPUArchitecture? = GPUArchitecture(
        name: GPU.deviceInfo().architecture,
        systemRunsNeuralAccelerators: systemRunsNeuralAccelerators)

    /// Whether the system runs the neural accelerators: macOS 26.2 or later,
    /// as MLX checks.
    private static var systemRunsNeuralAccelerators: Bool {
        guard #available(macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *) else { return false }
        return true
    }
}
