// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The experts of a layer on their trellis-coded matrices.
final class Inkling2TrellisExperts: Module, Inkling2ExpertBank {
    /// `[2 * I, D]` matrices, all gate rows before the up rows, and `[D, I]` matrices.
    let gateUp: Inkling2TrellisMatrices
    let down: Inkling2TrellisMatrices
    /// The bases of the inputs of both.
    let input: Inkling2CodedRotation
    let inner: Inkling2CodedRotation

    private let activation: @Sendable (MLXArray, MLXArray) -> MLXArray
    private let softcaps: Inkling2ConstantBox

    init(
        _ config: Inkling2TextConfiguration, gateUp: Inkling2TrellisMatrices,
        down: Inkling2TrellisMatrices, input: Inkling2CodedRotation, inner: Inkling2CodedRotation
    ) {
        self.gateUp = gateUp
        self.down = down
        self.input = input
        self.inner = inner
        activation = inkling2SoftcappedSwiGLU(config)
        softcaps = inkling2Softcaps(config)
        super.init()
        freeze()
    }

    func outputs(_ x: MLXArray, _ indices: MLXArray) -> (MLXArray, order: MLXArray?) {
        let k = indices.dim(-1)
        let rows = x.reshaped(-1, x.dim(-1))
        let indices = indices.reshaped(-1, k)
        guard Inkling2CodedPath.unpacks(rows: rows.dim(0)) else {
            let slots = indices.size
            let activations = activations(rows, indices).reshaped(slots, 1, -1)
            let outputs = inkling2TrellisExpertDown(
                activations, experts: down, indices: indices.reshaped(slots, 1),
                weights: MLXArray.ones([slots, 1]), outputDType: x.dtype)
            return (outputs, nil)
        }
        return unpackedOutputs(rows, indices)
    }

    /// The activations `[B, K, I]` of the routed experts, in the basis of the down matrices.
    private func activations(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        inner(
            inkling2TrellisExpertGateUp(
                input(x), experts: gateUp, indices: indices, softcaps: softcaps.value))
    }

    /// The outputs of many rows, sorted by expert: a few experts at a time are decoded, multiply
    /// all of their rows, and are freed before the next.
    private func unpackedOutputs(_ x: MLXArray, _ indices: MLXArray) -> (
        MLXArray, order: MLXArray?
    ) {
        let (width, hidden) = (x.dim(-1), gateUp.scales.dim(1) / gateUpRowsPerChannel)
        let rotated = input(x)
        let order = argSort(indices.reshaped(-1))
        let routed = indices.reshaped(-1)[order]
        let rowOfSlot = order.floorDivide(indices.dim(-1))
        eval(rotated, routed, rowOfSlot)
        let rowOfSlots = rowOfSlot.asArray(Int32.self)
        let outputs = Self.batches(of: routed.asArray(UInt32.self)).map { batch in
            let missing =
                Inkling2CodedPath.filled(batch.slots.count, rows: x.dim(0)) - batch.slots.count
            /// `values` of the slots of the batch, and the last one again up to a common size.
            func filled<T: HasDType>(_ values: [T]) -> MLXArray {
                MLXArray(values + Array(repeating: values[values.count - 1], count: missing))
            }
            let experts = MLXArray(batch.experts)
            let places = filled(batch.places)
            let rows = rotated[filled(Array(rowOfSlots[batch.slots]))].expandedDimensions(axis: 1)
            func product(_ x: MLXArray, _ matrices: Inkling2TrellisMatrices, columns: Int)
                -> MLXArray
            {
                gatherMM(
                    x, matrices.unpacked(experts, columns: columns).swappedAxes(-1, -2),
                    rhsIndices: places, sortedIndices: true)
            }
            let gateUpRows = product(rows, gateUp, columns: width)
            let activated = activation(
                gateUpRows[.ellipsis, ..<hidden], gateUpRows[.ellipsis, hidden...])
            let output = product(inner(activated), down, columns: hidden)
                .squeezed(axis: 1).asType(x.dtype)
            eval(output)
            return output[..<batch.slots.count]
        }
        return (concatenated(outputs), argSort(order))
    }

    /// The bytes of the matrices that are decoded at a time: more than the projections of the
    /// attention of a layer take.
    static func unpackedBytes(_ config: Inkling2TextConfiguration) -> Int {
        let weights = (gateUpRowsPerChannel + 1) * config.intermediateSize * config.hiddenSize
        return Inkling2CodedPath.unpackedExperts * weights * DType.float16.size
    }

    /// The slots of ``Inkling2CodedPath/unpackedExperts`` experts.
    struct Batch: Equatable {
        /// The slots, a range of the sorted ones.
        var slots: Range<Int>
        /// The experts, ascending, and for each slot the place of its expert among them.
        var experts: [UInt32]
        var places: [UInt32]
    }

    /// The slots of ascending experts, a few experts a batch.
    static func batches(of routed: [UInt32]) -> [Batch] {
        var batches: [Batch] = []
        for (slot, expert) in routed.enumerated() {
            if batches.last?.experts.last != expert {
                if batches.last.map({ $0.experts.count < Inkling2CodedPath.unpackedExperts })
                    != true
                {
                    batches.append(Batch(slots: slot ..< slot, experts: [], places: []))
                }
                batches[batches.count - 1].experts.append(expert)
            }
            let last = batches.count - 1
            batches[last].places.append(UInt32(batches[last].experts.count - 1))
            batches[last].slots = batches[last].slots.lowerBound ..< slot + 1
        }
        return batches
    }

    func decode(
        _ x: MLXArray, indices: MLXArray, weights: MLXArray, residual: MLXArray, state: MLXArray,
        convolutionWeight: MLXArray
    ) -> (MLXArray, MLXArray) {
        let sums = inkling2TrellisExpertDown(
            activations(x, indices), experts: down, indices: indices, weights: weights,
            outputDType: x.dtype)
        return inkling2ExpertConvolution(
            sums: sums, residual: residual, state: state, convolutionWeight: convolutionWeight)
    }
}
