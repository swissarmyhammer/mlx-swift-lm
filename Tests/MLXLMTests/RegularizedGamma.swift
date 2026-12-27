// Copyright © 2026 Apple Inc.

import Foundation

/// The regularized upper incomplete gamma function `Q(a, x)`, and the chi-square survival
/// function it gives.
enum RegularizedGamma {

    /// The chi-square distribution of `k` degrees of freedom is the gamma distribution of shape
    /// `k / 2` at `x / 2`.
    private static let chiSquareScale = 2.0

    /// The step of the denominator term of the continued fraction.
    private static let fractionStep = 2.0

    /// The iterations after which the series and the continued fraction stop.
    private static let maximumIterations = 500

    /// The relative change below which an iteration has converged.
    private static let tolerance = 1e-12

    /// The smallest magnitude the continued fraction divides by.
    private static let tiny = 1e-300

    /// The probability that a chi-square variable of `degreesOfFreedom` exceeds `statistic`.
    static func chiSquareSurvival(statistic: Double, degreesOfFreedom: Int) -> Double {
        upper(shape: Double(degreesOfFreedom) / chiSquareScale, x: statistic / chiSquareScale)
    }

    /// `Q(shape, x)`.
    private static func upper(shape: Double, x: Double) -> Double {
        guard x > 0 else { return 1 }
        return x < shape + 1
            ? 1 - lowerSeries(shape: shape, x: x) : upperFraction(shape: shape, x: x)
    }

    /// `P(shape, x)` by its power series.
    private static func lowerSeries(shape: Double, x: Double) -> Double {
        var denominator = shape
        var term = 1 / shape
        var sum = term
        for _ in 0 ..< maximumIterations {
            denominator += 1
            term *= x / denominator
            sum += term
            if abs(term) < abs(sum) * tolerance { break }
        }
        return sum * Foundation.exp(-x + shape * Foundation.log(x) - lgamma(shape))
    }

    /// `Q(shape, x)` by its continued fraction (modified Lentz).
    private static func upperFraction(shape: Double, x: Double) -> Double {
        var b = x + 1 - shape
        var c = 1 / tiny
        var d = 1 / b
        var fraction = d
        for index in 1 ... maximumIterations {
            let step = Double(index)
            let a = -step * (step - shape)
            b += fractionStep
            d = a * d + b
            d = abs(d) < tiny ? tiny : d
            c = b + a / c
            c = abs(c) < tiny ? tiny : c
            d = 1 / d
            let delta = d * c
            fraction *= delta
            if abs(delta - 1) < tolerance { break }
        }
        return Foundation.exp(-x + shape * Foundation.log(x) - lgamma(shape)) * fraction
    }
}
