// Copyright © 2026 Apple Inc.
//
// What the attention of one MTP verify costs at 32k and at 100k keys, at each row count of a
// verify: the route of a verify over random caches, against the SDPA of MLX with the causal mask
// that the route replaced. It loads no model. Run it in Release:
// `xcodebuild test -project IntegrationTesting/IntegrationTesting.xcodeproj -scheme IntegrationTesting -destination 'platform=macOS,arch=arm64' -configuration Release ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES -only-testing:IntegrationTestingTests/MTPVerifyAttentionProfileTests`
//
// Every measurement line goes to the unified log under the `MTP VERIFY PROFILE:` prefix:
// `log show --info --start <time> --predicate 'subsystem == "com.apple.FoundationModels-MLX" AND category == "MTPVerifyProfile"'`

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLX
import MLXNN
import Testing
import os

@testable import MLXFoundationModels
@testable import MLXLLM
@testable import MLXLMCommon

/// The time limit of the test, in minutes: a few hundred timed attention passes.
private let verifyProfileTimeLimitMinutes = 10

/// Times the attention of a verify over random caches at 32k and at 100k keys.
///
/// Each part is the median of ``timedRepeats`` runs, each with a GPU sync before and after it.
@Suite(.serialized, .timeLimit(.minutes(verifyProfileTimeLimitMinutes)))
struct MTPVerifyAttentionProfileTests {

    /// The keys of each cache of the profile.
    private static let keyCounts = [32_768, 100_000]

    /// The runs of each timed part.
    private static let timedRepeats = 8

    /// The seed of the random queries of the attention passes.
    private static let querySeed: UInt64 = 20_261_030

    /// Prefix that makes every measurement line greppable in the log.
    private static let measurementPrefix = "MTP VERIFY PROFILE:"

    /// The log every measurement line of this suite goes to.
    private static let measurementLog = Logger(
        subsystem: "com.apple.FoundationModels-MLX", category: "MTPVerifyProfile")

    /// The attention of a verify alone, over random caches of 16 layers with 24 query heads and
    /// 4 KV heads: the route of a verify, and the SDPA of MLX with the causal mask that the route
    /// replaced.
    @Test func verifyAttentionAtThirtyTwoAndOneHundredThousandKeys() {
        MLXRandom.seed(Self.querySeed)
        for keyCount in Self.keyCounts {
            let caches = (0 ..< Self.attentionLayerCount).map { _ in
                MLXRandom.normal([
                    Self.keysAndValues, 1, Self.kvHeadCount, keyCount, Self.headWidth,
                ]).asType(.bfloat16)
            }
            eval(caches)
            let routes = (1 ... Self.mostVerifyRows).map { rows in
                let queries = caches.map { _ in
                    MLXRandom.normal([1, Self.queryHeadCount, rows, Self.headWidth])
                        .asType(.bfloat16)
                }
                eval(queries)
                let operands = zip(queries, caches).map { ($0, $1[0], $1[1], Self.attentionScale) }
                return (
                    route: Self.median { Self.verifyRouteMilliseconds(operands) },
                    sdpa: Self.median { Self.sdpaMilliseconds(operands) }
                )
            }
            let format = { (values: [Double]) in
                values.map { String(format: "%.2f", $0) }.joined(separator: ", ")
            }
            Self.log(
                """
                \(keyCount) keys, \(Self.attentionLayerCount) layers, rows 1...: verify route \
                [\(format(routes.map { $0.route }))] ms, SDPA of MLX [\(format(routes.map { $0.sdpa }))] ms
                """)
            #expect(routes.allSatisfy { $0.route > 0 && $0.sdpa > 0 })
        }
    }

    /// The full-attention layers of the measured shape.
    private static let attentionLayerCount = 16

    /// The KV heads of the measured shape.
    private static let kvHeadCount = 4

    /// The query heads of the measured shape.
    private static let queryHeadCount = 24

    /// The width of one attention head of the measured shape.
    private static let headWidth = 256

    /// The tensors of one cache: the keys and the values.
    private static let keysAndValues = 2

    /// The most tokens of a verify the profile measures: the bonus token and four drafts, a
    /// block of five.
    private static let mostVerifyRows = 5

    /// The score factor of a head of 256 numbers.
    private static let attentionScale = 1 / Float(headWidth).squareRoot()

    /// The milliseconds of the SDPA of MLX over each operand, with the causal mask as `.causal`
    /// for more than one query token.
    private static func sdpaMilliseconds(
        _ operands: [(MLXArray, MLXArray, MLXArray, Float)]
    ) -> Double {
        GPUWallTime.milliseconds {
            eval(
                operands.map { queries, keys, values, scale in
                    MLXFast.scaledDotProductAttention(
                        queries: queries, keys: keys, values: values, scale: scale,
                        mask: queries.dim(HeadRowsAxis.row) > 1 ? .causal : .none)
                })
        }
    }

    /// The milliseconds of the attention of each operand on the route of a verify, with the causal
    /// mask as `.causal` for more than one query token.
    private static func verifyRouteMilliseconds(
        _ operands: [(MLXArray, MLXArray, MLXArray, Float)]
    ) -> Double {
        GPUWallTime.milliseconds {
            eval(
                operands.map { queries, keys, values, scale in
                    PrefillAttentionKernel.scaledDotProductAttention(
                        queries: queries, keys: keys, values: values, scale: scale,
                        mask: queries.dim(HeadRowsAxis.row) > 1 ? .causal : .none)
                })
        }
    }

    /// The median of ``timedRepeats`` runs of `sample`.
    private static func median(_ sample: () -> Double) -> Double {
        GPUWallTime.median(repeats: timedRepeats, sample)
    }

    /// Writes `measurement` under the measurement prefix.
    private static func log(_ measurement: String) {
        measurementLog.info(
            "\(measurementPrefix, privacy: .public) \(measurement, privacy: .public)")
    }
}

#endif
