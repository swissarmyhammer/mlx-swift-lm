// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

/// Which keys a row of a sliding layer attends past its window, and at which distance: one decode
/// step after another over the wrapped ring, and a verify pass over the keys in temporal order.
@Suite("Inkling2 sliding window")
struct Inkling2WindowTests {

    /// How the tokens after the cached ones run.
    enum Path: String, CaseIterable {
        case steps, verify
    }

    /// A sliding layer's attention over made-up cached keys and values.
    private struct Layer {
        static let (heads, kvHeads, headDim, relativeDim) = (4, 2, 32, 16)
        static let hidden = heads * headDim
        static let width = 4

        let attention: Inkling2Attention
        let window: Int
        /// The cached tokens. The ring has wrapped, and the last few came one at a time.
        let cached: Int
        private let keys: MLXArray
        private let values: MLXArray
        private let inputs: MLXArray

        /// - Parameter distance: the only distance the layer attends to, or `nil` to attend to
        ///   the whole window.
        init(window: Int, attendingOnlyTo distance: Int? = nil) throws {
            var json = try #require(
                JSONSerialization.jsonObject(with: Data(Inkling2ConfigurationTests.miniJSON.utf8))
                    as? [String: Any])
            var text = try #require(json["text_config"] as? [String: Any])
            text["hidden_size"] = Self.hidden
            text["swa_num_attention_heads"] = Self.heads
            text["swa_num_key_value_heads"] = Self.kvHeads
            text["swa_head_dim"] = Self.headDim
            text["sliding_window_size"] = window
            json["text_config"] = text
            let config = try JSONDecoder().decode(
                Inkling2Configuration.self, from: JSONSerialization.data(withJSONObject: json))

            self.window = window
            cached = 2 * window + 3
            let random = MLXRandom.RandomState(seed: 7)
            func normal(_ shape: [Int]) -> MLXArray {
                MLXRandom.normal(shape, key: random).asType(.bfloat16)
            }
            keys = normal([1, Self.kvHeads, cached, Self.headDim])
            values = normal([1, Self.kvHeads, cached, Self.headDim])
            var inputs = normal([Self.width, 1, Self.hidden])
            attention = Inkling2Attention(config.textConfiguration, sliding: true)
            var weights = attention.parameters().flattened().map { path, weight in
                (path, path.hasSuffix("_proj.weight") ? normal(weight.shape) * 0.1 : weight)
            }
            if let distance {
                // The first input is 1, and so is the first relative state of every head.
                inputs = concatenated(
                    [MLXArray.ones(like: inputs[0..., 0..., ..<1]), inputs[0..., 0..., 1...]],
                    axis: -1)
                let firstOfHead =
                    (MLXArray(0 ..< Self.heads * Self.relativeDim) % Self.relativeDim) .== 0
                let firstInput = MLXArray(0 ..< Self.hidden) .== 0
                let bias =
                    (MLXArray(0 ..< Self.relativeDim)[0..., .newAxis] .== 0)
                    & (MLXArray(0 ..< window) .== distance)
                weights = weights.map { path, weight in
                    switch path {
                    case "r_proj.weight": (path, firstOfHead[0..., .newAxis] & firstInput)
                    case "rel_logits_proj.proj": (path, bias.asType(.float32) * 200)
                    default: (path, weight)
                    }
                }
            }
            self.inputs = inputs
            try attention.update(
                parameters: ModuleParameters.unflattened(
                    weights.map { ($0, $1.asType(.bfloat16)) }), verify: .all)
            eval(attention, keys, values, inputs)
        }

        /// The outputs of the tokens after the cached ones, `[width, hidden]`, with another key
        /// and value at the cached `position`.
        func outputs(_ path: Path, changing position: Int? = nil) -> MLXArray {
            var (keys, values) = (keys, values)
            if let position {
                let changed = MLXArray(0 ..< cached)[0..., .newAxis] .== position
                keys = which(changed, -keys, keys)
                values = which(changed, 1000 * values, values)
            }
            let cache = RotatingKVCache(maxSize: window)
            let prefilled = cached - 5
            for rows in [0 ..< prefilled] + (prefilled ..< cached).map({ $0 ..< $0 + 1 }) {
                _ = cache.update(keys: keys[0..., 0..., rows], values: values[0..., 0..., rows])
            }
            let state = MLXArray.zeros([1, 3, Self.kvHeads * Self.headDim], dtype: .bfloat16)
            var states = (state, state)
            let runs =
                path == .steps ? (0 ..< Self.width).map { $0 ..< $0 + 1 } : [0 ..< Self.width]
            let outputs = runs.map { rows in
                let x = inputs[rows]
                let (output, keyState, valueState) = attention.decode(
                    queryInput: x, keyInput: x, valueInput: x, cache: cache, states: states,
                    sequential: path == .verify)
                states = (keyState, valueState)
                return output
            }
            let all = concatenated(outputs).squeezed(axis: 1)
            eval(all)
            return all
        }

        /// The rows after the cached tokens whose output changes with another key and value at
        /// `position`.
        func rows(_ path: Path, thatRead position: Int, unchanged: MLXArray) -> [Int] {
            let changed = outputs(path, changing: position)
            return (0 ..< Self.width).filter {
                !arrayEqual(changed[$0], unchanged[$0]).item(Bool.self)
            }
        }
    }

    /// The key that has just left the window of a row changes nothing, and the oldest key inside
    /// it does. 1024 is the window of Inkling 2 Mini, whose verify pass takes the split kernel.
    @Test("A row reads exactly the keys of its window", arguments: [8, 1024], Path.allCases)
    func readsItsWindow(window: Int, path: Path) throws {
        let layer = try Layer(window: window)
        let unchanged = layer.outputs(path)
        let oldest = layer.cached - window
        for position in [oldest - 1, layer.cached - 1] + (oldest ... oldest + Layer.width + 1) {
            let expected = (0 ..< Layer.width).filter { layer.cached + $0 - position < window }
            #expect(
                layer.rows(path, thatRead: position, unchanged: unchanged) == expected,
                "key \(position - layer.cached)")
        }
    }

    /// A relative bias that leaves one distance only: each row reads the one key at that distance.
    @Test("A row sees each key at its distance", arguments: [8, 1024], Path.allCases)
    func seesDistances(window: Int, path: Path) throws {
        for distance in [Layer.width, window / 2 + 1, window - 2, window - 1] {
            let layer = try Layer(window: window, attendingOnlyTo: distance)
            let unchanged = layer.outputs(path)
            for row in 0 ..< Layer.width {
                for nearby in -1 ... 1 {
                    let position = layer.cached + row - distance + nearby
                    let reader = row + nearby
                    let expected = (0 ..< Layer.width).contains(reader) ? [reader] : []
                    guard position < layer.cached else { continue }
                    #expect(
                        layer.rows(path, thatRead: position, unchanged: unchanged) == expected,
                        "distance \(distance), key \(position - layer.cached)")
                }
            }
        }
    }

    /// One pass over all tokens in float32, with a plain window mask and no cache, is the referee:
    /// past the window neither path may be farther from it than the other by more than rounding.
    @Test("Decode steps and verify passes are equally near a float32 pass", arguments: [8, 1024])
    func refereeInFloat32(window: Int) throws {
        let (prompt, width, passes) = (window + 76, 4, 12)
        let json = Inkling2TinyModels.targetJSON.replacingOccurrences(
            of: "\"sliding_window_size\": 8", with: "\"sliding_window_size\": \(window)")
        let model = try Inkling2TinyModels.target(json: json, bfloat16: true)
        let referee = try Inkling2TinyModels.target(json: json, bfloat16: false)
        let weights = model.parameters().flattened().map { path, weight in
            (path, weight.dtype == .bfloat16 ? weight.asType(.float32) : weight)
        }
        try referee.update(parameters: ModuleParameters.unflattened(weights), verify: .none)

        let count = prompt + width * passes
        let tokens = MLXArray((0 ..< count).map { Int32(($0 * 7 + $0 / 5) % 48) })[.newAxis]
        let expected = referee(tokens, cache: nil)[0, prompt...]
        func error(width: Int) throws -> Float {
            let cache = try model.newCache(parameters: nil)
            eval(model(tokens[0..., ..<prompt], cache: cache))
            let logits = stride(from: prompt, to: count, by: width).map { start in
                let logits = model(tokens[0..., start ..< start + width], cache: cache)[0]
                eval(logits)
                return logits
            }
            return sqrt((concatenated(logits).asType(.float32) - expected).square().mean())
                .item(Float.self)
        }
        let (steps, verify) = (try error(width: 1), try error(width: width))
        #expect(verify < 1.25 * steps && steps < 1.25 * verify, "steps \(steps), verify \(verify)")
    }
}
