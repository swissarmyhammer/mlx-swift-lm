// Copyright © 2026 Apple Inc.

import MLX
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLXLMCommon

/// Which rows of its own block a DFlash 2 draft lets a position read.
@Suite("DFlash 2 block causality", .serialized)
struct DFlash2CausalityTests {
    private static let hiddenSize = 32
    private static let blockSize = 4

    /// The largest change of an output that does not read the changed row.
    private static let tolerance: Float = 1e-5

    /// A draft configuration, the way a checkpoint writes it.
    struct Checkpoint: CustomTestStringConvertible, Sendable {
        let isCausal: Bool?
        let layerType: String
        var testDescription: String {
            "\(layerType), is_causal \(isCausal.map(String.init) ?? "missing")"
        }

        func configuration() throws -> DFlash2Configuration {
            try TinyDFlash2Draft.configuration(
                TinyDFlash2Draft.json(
                    hiddenSize: hiddenSize, targetLayers: 4, taps: [1], blockSize: blockSize,
                    isCausal: isCausal, layerType: layerType))
        }
    }

    /// The largest change of each block position's output when the row `changed` of the sequence of
    /// `contextRows` context rows and one block changes.
    private static func changes(
        of configuration: DFlash2Configuration, contextRows: Int, changed: Int
    ) -> [Float] {
        MLXRandom.seed(17)
        let attention = DFlash2Attention(configuration)
        attention.update(
            parameters: attention.parameters().mapValues { MLXRandom.normal($0.shape) })
        let rows = MLXRandom.normal([1, contextRows + blockSize, hiddenSize])
        let other = MLXArray.arange(0, contextRows + blockSize).reshaped(1, -1, 1) .== changed

        func output(_ rows: MLXArray) -> MLXArray {
            let cache = configuration.makeContextCache()
            attention.appendContext(rows[0..., ..<contextRows], cache: cache)
            return attention(rows[0..., contextRows...], cache: cache)
        }
        return abs(output(rows) - output(which(other, -rows, rows)))
            .max(axes: [0, 2]).asArray(Float.self)
    }

    @Test(
        "A causal draft hides the later rows of a block, any other draft shows the whole block",
        arguments: [
            (Checkpoint(isCausal: true, layerType: "sliding_attention"), true),
            (Checkpoint(isCausal: true, layerType: "full_attention"), true),
            (Checkpoint(isCausal: false, layerType: "sliding_attention"), false),
            (Checkpoint(isCausal: false, layerType: "full_attention"), false),
            (Checkpoint(isCausal: nil, layerType: "sliding_attention"), true),
            (Checkpoint(isCausal: nil, layerType: "full_attention"), false),
        ], [3, 12])
    func laterRowsAreHidden(draft: (checkpoint: Checkpoint, isCausal: Bool), contextRows: Int)
        throws
    {
        let configuration = try draft.checkpoint.configuration()
        for row in 0 ..< Self.blockSize {
            let changes = Self.changes(
                of: configuration, contextRows: contextRows, changed: contextRows + row)
            for (position, change) in changes.enumerated() {
                let reads = position >= row || !draft.isCausal
                #expect(
                    (change > Self.tolerance) == reads,
                    "position \(position), changed row \(row): \(change)")
            }
        }
    }

    @Test("Every position of a causal block reads the newest context row")
    func causalBlockReadsTheContext() throws {
        let checkpoint = Checkpoint(isCausal: true, layerType: "sliding_attention")
        let changes = Self.changes(
            of: try checkpoint.configuration(), contextRows: 12, changed: 11)
        #expect(changes.allSatisfy { $0 > Self.tolerance })
    }
}
