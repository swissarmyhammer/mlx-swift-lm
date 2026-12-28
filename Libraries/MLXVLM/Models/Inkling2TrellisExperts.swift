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

    /// The outputs of many rows, batch by batch, and the place of the output of each slot: a few
    /// experts at a time are decoded, multiply all of their rows, and are freed before the next.
    private func unpackedOutputs(_ x: MLXArray, _ indices: MLXArray) -> (
        MLXArray, order: MLXArray?
    ) {
        let (width, hidden) = (x.dim(-1), gateUp.scales.dim(1) / gateUpRowsPerChannel)
        let (count, k) = (x.dim(0), indices.dim(-1))
        let rotated = input(x)
        eval(rotated, indices)
        let batches = Self.batches(of: indices.asArray(UInt32.self))
        let outputs = batches.map { batch in
            let size = Inkling2CodedPath.filled(batch.slots.count, rows: count)
            let experts = MLXArray(
                Self.filled(batch.experts, to: Inkling2CodedPath.unpackedExperts))
            let places = MLXArray(Self.filled(batch.places, to: size))
            let rows = rotated[MLXArray(Self.filled(batch.slots.map { $0 / Int32(k) }, to: size))]
                .expandedDimensions(axis: 1)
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
        var order = [UInt32](repeating: 0, count: indices.size)
        for (place, slot) in batches.lazy.flatMap(\.slots).enumerated() {
            order[Int(slot)] = UInt32(place)
        }
        return (concatenated(outputs), MLXArray(order))
    }

    /// The bytes of the matrices that are decoded at a time: more than the projections of the
    /// attention of a layer take.
    static func unpackedBytes(_ config: Inkling2TextConfiguration) -> Int {
        let weights = (gateUpRowsPerChannel + 1) * config.intermediateSize * config.hiddenSize
        return Inkling2CodedPath.unpackedExperts * weights * DType.float16.size
    }

    /// The slots of up to ``Inkling2CodedPath/unpackedExperts`` experts.
    struct Batch: Equatable {
        /// The experts, ascending.
        var experts: [UInt32] = []
        /// The slots of the experts, one expert after the other.
        var slots: [Int32] = []
        /// The place of the expert of each slot among ``experts``.
        var places: [UInt32] = []
    }

    /// The slots of a call in batches of nearly the same size, from the expert of each slot.
    ///
    /// The busiest expert goes first, each into the smallest batch that has room for one more.
    /// The products of the batches then take buffers of one size, which each batch and each layer
    /// leaves to the next. In the order of the experts, the batches would have many sizes, and the
    /// pool of freed buffers no room for all of them.
    static func batches(of routed: [UInt32]) -> [Batch] {
        var slots = [[Int32]](repeating: [], count: Int(routed.max() ?? 0) + 1)
        for (slot, expert) in routed.enumerated() {
            slots[Int(expert)].append(Int32(slot))
        }
        let busiest = slots.indices.filter { !slots[$0].isEmpty }
            .sorted { (slots[$1].count, $0) < (slots[$0].count, $1) }
        let limit = Inkling2CodedPath.unpackedExperts
        var groups = [(experts: [Int], slots: Int)](
            repeating: ([], 0), count: (busiest.count + limit - 1) / limit)
        for expert in busiest {
            let open = groups.indices.filter { groups[$0].experts.count < limit }
            guard let smallest = open.min(by: { groups[$0].slots < groups[$1].slots }) else {
                preconditionFailure("The batches have room for every expert")
            }
            groups[smallest].experts.append(expert)
            groups[smallest].slots += slots[expert].count
        }
        return groups.map { group in
            var batch = Batch()
            for (place, expert) in group.experts.sorted().enumerated() {
                batch.experts.append(UInt32(expert))
                batch.slots += slots[expert]
                batch.places += Array(repeating: UInt32(place), count: slots[expert].count)
            }
            return batch
        }
    }

    /// `values`, and the last one again up to `count` of them.
    private static func filled<T>(_ values: [T], to count: Int) -> [T] {
        values + Array(repeating: values[values.count - 1], count: count - values.count)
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
