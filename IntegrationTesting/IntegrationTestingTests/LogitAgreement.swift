// Copyright © 2026 Apple Inc.
//
// How near the logits of one route through a model are to those of a float32 run, and how two
// routes compare. The divergence depends on the text far more than on the route, so a suite scores
// two routes on the same texts and holds the ratio of the two.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The agreement of next-token logits with reference logits, row by row.
struct LogitAgreement: CustomStringConvertible {
    /// The KL divergence of each row from its reference row, in nats.
    let divergences: [Float]
    /// The share of the rows whose best token is the best token of the reference.
    let topTokenAgreement: Double

    var meanDivergence: Float { divergences.reduce(0, +) / Float(divergences.count) }
    /// The geometric mean of the divergences. A smaller one than the floor is rounding of the
    /// float32 comparison itself.
    var typicalDivergence: Float {
        exp(divergences.map { log(max($0, 1e-6)) }.reduce(0, +) / Float(divergences.count))
    }
    var largestDivergence: Float { divergences.max() ?? 0 }

    /// Compares `logits` with `reference`, both `[rows, vocabulary]`.
    init(of logits: MLXArray, reference: MLXArray) {
        let expected = logSoftmax(reference.asType(.float32), axis: -1)
        let actual = logSoftmax(logits.asType(.float32), axis: -1)
        divergences = (exp(expected) * (expected - actual)).sum(axis: -1).asArray(Float.self)
        topTokenAgreement = Double(
            (argMax(expected, axis: -1) .== argMax(actual, axis: -1))
                .asType(.float32).mean().item(Float.self))
    }

    var description: String {
        "typical KL \(typicalDivergence), mean KL \(meanDivergence), largest KL "
            + "\(largestDivergence), same best token \(topTokenAgreement)"
    }
}

/// A measure of the divergence of a text, and the most a route may have of it over the route it is
/// held to.
struct DivergenceMeasure {
    let name: String
    let value: (LogitAgreement) -> Float
    let limit: Float

    /// The ratio of two routes over the same texts, where each text counts the same.
    struct Ratio: CustomStringConvertible {
        /// The geometric mean over the texts.
        let mean: Float
        /// The standard deviation of the logarithms of the ratios of single texts.
        let deviation: Float

        var description: String {
            "\(mean), deviation of the logarithm between texts \(deviation)"
        }
    }

    /// The ratio of a route over a baseline, from their agreements text by text.
    func ratio(of route: [LogitAgreement], over baseline: [LogitAgreement]) -> Ratio {
        let logs = zip(route, baseline).map { log(value($0) / value($1)) }
        let count = Float(logs.count)
        let mean = logs.reduce(0, +) / count
        let variance = logs.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / (count - 1)
        return Ratio(mean: exp(mean), deviation: variance.squareRoot())
    }
}

/// Runs `body` while `model` computes in float32: the quantized weights stay as they are, the
/// scales, biases and norms that set the precision of the activations become float32, and TF32 is
/// off. The rows that a model reads from the mapped checkpoint become float32 too. The model keeps
/// this precision, so do not pass a shared one.
func withFloat32Activations<Result>(
    of model: any LanguageModel, _ body: () throws -> Result
) throws -> Result {
    model.update(
        parameters: model.mapParameters { $0.dtype == .bfloat16 ? $0.asType(.float32) : $0 })
    (model as? any MappedRowTablesProviding)?.mappedRowTables.forEach { $0.precision = .float32 }
    eval(model)
    try MLXSetting.tf32.set(false)
    defer { try? MLXSetting.tf32.set(true) }
    return try body()
}
