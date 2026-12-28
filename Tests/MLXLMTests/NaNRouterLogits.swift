// Copyright © 2026 Apple Inc.

import MLX
import Testing

/// Router logits with NaN in them, for the kernels that pick the experts of a row. A chosen
/// expert that does not exist makes the next read go out of the bounds of the experts.
struct NaNRouterLogits {
    /// The finite logits of the last row, which are fewer than the experts that a row chooses.
    private static let fewFinite = 4

    /// The number of experts.
    let experts: Int

    /// The float32 logits `[rows, experts]`. The first row has no NaN.
    let logits: MLXArray

    /// Draws the logits from the random state of the caller.
    init(experts: Int) {
        let nan = MLXArray(Float.nan)
        let finite = MLXRandom.normal([1, experts])
        let positions = MLXArray(0 ..< experts)[.newAxis]
        self.experts = experts
        logits = concatenated([
            finite,
            broadcast(nan, to: [1, experts]),  // each logit
            MLX.where(positions .< 32, nan, finite),  // each logit of one SIMD width
            MLX.where(positions % 3 .== 0, nan, finite),  // some logits of each SIMD width
            MLX.where(positions .>= Self.fewFinite, nan, finite),
        ])
    }

    /// Expects that the experts of each row exist and differ, and that the finite logits come
    /// first, as in a row without NaN.
    ///
    /// - Parameters:
    ///   - indices: The chosen experts, uint32 `[rows, k]`, the best first.
    ///   - weights: Their weights, float32 `[rows, k]`.
    func expectExpertsThatExist(indices: MLXArray, weights: MLXArray) {
        eval(indices, weights)
        for row in 0 ..< logits.dim(0) {
            let chosen = indices[row].asArray(UInt32.self)
            #expect(chosen.allSatisfy { $0 < experts }, "row \(row)")
            #expect(Set(chosen).count == chosen.count, "row \(row)")
        }
        let best = indices[-1].asArray(UInt32.self).prefix(Self.fewFinite)
        #expect(Set(best) == Set(0 ..< UInt32(Self.fewFinite)))
        for row in [0, 3] {
            #expect(weights[row].asArray(Float.self).allSatisfy { $0.isFinite }, "row \(row)")
        }
    }
}
