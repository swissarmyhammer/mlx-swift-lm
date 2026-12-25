// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// A tiny `mistral_large5` model in float32: every block kind (GDP with a dense FFN, GDP alone,
/// attention with a MoE, GDP with a MoE), and an indexer top-k of 4, so that a prompt of more
/// than 4 tokens takes the sparse attention path.
enum MistralLarge5TinyFixture {
    static let json = """
        {
          "model_type": "mistral_large5",
          "text_config": {
            "vocab_size": 64, "hidden_size": 64, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 32, "v_head_dim": 32,
            "intermediate_size": 96, "rms_norm_eps": 1e-5, "tie_word_embeddings": false,
            "hybrid_layer_pattern": "M-M*EME",
            "activation_tanh_clamp_scale": 16.0, "num_residual_streams": 3,
            "wide_residual_max_forget": 0.1,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 32, "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
            "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
            "moe_latent_size": 16, "n_shared_experts": 1, "routed_scaling_factor": 3.16,
            "use_load_balancing_bias": true, "router_bias_space": "score",
            "scoring_func": "sigmoid", "norm_topk_prob": true,
            "index_topk": 4, "index_n_heads": 2, "index_head_dim": 16,
            "indexer_norm_eps": 1e-6, "unemb_logits_in_fp32": true,
            "mtp_config": {
              "n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": true,
              "shortcut_moe": true,
              "dsa": {"topk": 4, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6}
            }
          }
        }
        """

    /// The number types of the tiny model.
    enum Precision: CaseIterable {
        /// float32, which the GDP kernels do not take: the recurrence and its norm are two steps.
        case float32
        /// bfloat16 with a value head of 64, as in the checkpoint: the GDP layers run their
        /// kernels, with the norm in the pass of the recurrence.
        case bfloat16

        /// `json` with the value head of this precision.
        func json(_ json: String) -> String {
            guard self == .bfloat16 else { return json }
            return json.replacingOccurrences(
                of: "\"linear_value_head_dim\": 16", with: "\"linear_value_head_dim\": 64")
        }

        /// The largest gap from `expected`: the gap of the float32 model, and for bfloat16 the
        /// rounding on top of it, two places of the largest value.
        func tolerance(_ float32: Float, for expected: MLXArray) -> Float {
            guard self == .bfloat16 else { return float32 }
            return float32 + abs(expected.asType(.float32)).max().item(Float.self) / 64
        }
    }

    static func configuration(json: String = json) throws -> MistralLarge5Configuration {
        try JSONDecoder().decode(MistralLarge5Configuration.self, from: Data(json.utf8))
    }

    /// A model with seeded random weights; the router biases and the wide-residual logits are
    /// random too, so that no stream weight is the 0.5 of a zero logit.
    static func model(
        json: String = json, precision: Precision = .float32
    ) throws -> MistralLarge5Model {
        OwnRandomState.seed(7)
        let model = MistralLarge5Model(try configuration(json: precision.json(json)))
        var updates: [(String, MLXArray)] = []
        for (key, value) in model.parameters().flattened()
        where key.hasSuffix("_logit") || key.hasSuffix("router_biases") {
            updates.append((key, MLXRandom.normal(value.shape) * 0.5))
        }
        model.update(parameters: ModuleParameters.unflattened(updates))
        if precision == .bfloat16 {
            model.update(parameters: model.mapParameters { $0.asType(.bfloat16) })
            for case let gdp as MistralLarge5GDPAttention in model.model.layers.map(\.selfAttn) {
                #expect(
                    MistralLarge5GDPKernel.canRun(dtype: .bfloat16, convWeight: gdp.conv1d.weight))
                #expect(
                    MistralLarge5GDPRecurrence.canNormalize(
                        keyDim: gdp.keyHeadDim, valueDim: gdp.valueHeadDim))
            }
        }
        // A loaded model is in this mode. In training mode the model takes the ops, not the kernels.
        model.train(false)
        eval(model)
        return model
    }
}

private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
    abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
}

@Suite("mistral_large5", .serialized, .ownRandomState)
struct MistralLarge5Tests {
    @Test("The hybrid layer pattern splits into the mixer and the FFN of each block")
    func layerPattern() throws {
        let (mixers, ffns) = try MistralLarge5LayerPattern.parse("M-M*EME")
        #expect(mixers == [.linearAttention, .linearAttention, .fullAttention, .linearAttention])
        #expect(ffns == [.dense, .none, .moe, .moe])
        #expect(throws: MistralLarge5ConfigurationError.self) {
            try MistralLarge5LayerPattern.parse("M-E")
        }
    }

    @Test("The NemoChonk layer pattern gives 40 blocks with an indexer at each attention block")
    func nemoChonkPattern() throws {
        let pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        let json = #"{"text_config": {"hybrid_layer_pattern": "\#(pattern)"}}"#
        let text = try JSONDecoder().decode(
            MistralLarge5Configuration.self, from: Data(json.utf8)
        ).textConfig
        #expect(text.hiddenLayers == 40)
        #expect(text.mixers.filter { $0 == .fullAttention }.count == 8)
        #expect(text.feedForwards.filter { $0 == .none }.count == 8)
        #expect(
            (0 ..< 40).filter { text.hasIndexer(layer: $0) }
                == [3, 7, 12, 17, 22, 27, 32, 36])
        #expect(text.indexTopK == 2048)
    }

    @Test("The GDP kernel matches the ops recurrence", arguments: [false, true])
    func gdpKernelMatchesReference(masked: Bool) {
        OwnRandomState.seed(3)
        let (b, t, h, dk, dv, m) = (2, 5, 3, 64, 16, 3)
        let q = MLXRandom.normal([b, t, h, dk])
        let k = MLXRandom.normal([b, t, h, m, dk])
        let v = MLXRandom.normal([b, t, h, m, dv])
        let g = MLXRandom.uniform(low: 0.5, high: 1.0, [b, t, h])
        let beta = MLXRandom.uniform(low: 0, high: 1, [b, t, h, m])
        let state = MLXRandom.normal([b, h, dv, dk]) * 0.1
        let mask: MLXArray? =
            masked
            ? MLXArray([true, true, false, true, true, false, true, true, true, true])
                .reshaped(b, t) : nil
        for keepsAll in [false, true] {
            let (y, s) = MistralLarge5GDPRecurrence.callAsFunction(
                q: q, k: k, v: v, g: g, beta: beta, state: state, mask: mask,
                keepsAllStates: keepsAll, useKernel: true)
            let (yRef, sRef) = MistralLarge5GDPRecurrence.reference(
                q: q, k: k, v: v, g: g, beta: beta, state: state, mask: mask,
                keepsAllStates: keepsAll)
            #expect(maxDifference(y, yRef) < 1e-4, "output, all states \(keepsAll)")
            #expect(maxDifference(s, sRef) < 1e-4, "state, all states \(keepsAll)")
        }
    }

    @Test("The kernel path of the model gives the logits of the op path of training mode")
    func kernelsMatchTheOpsOfTrainingMode() throws {
        let model = try MistralLarge5TinyFixture.model()
        let tokens = MLXArray([Int32(1), 7, 3, 9, 2, 11])[.newAxis]
        let fused = model(tokens, cache: try model.newCache(parameters: nil))
        model.train(true)
        let ops = model(tokens, cache: try model.newCache(parameters: nil))
        model.train(false)
        // float32: the kernels and the ops add the squares of the norms in another order.
        #expect(maxDifference(fused, ops) < 1e-4)

        // The kernel keeps its factors; an update of the logits after the first call must
        // reach it.
        var updates: [(String, MLXArray)] = []
        for (key, value) in model.parameters().flattened() where key.hasSuffix("_logit") {
            updates.append((key, value + 0.7))
        }
        model.update(parameters: ModuleParameters.unflattened(updates))
        let fusedAfter = model(tokens, cache: try model.newCache(parameters: nil))
        model.train(true)
        let opsAfter = model(tokens, cache: try model.newCache(parameters: nil))
        model.train(false)
        #expect(maxDifference(fusedAfter, opsAfter) < 1e-4)
        #expect(maxDifference(fusedAfter, fused) > 1e-3)
    }

    @Test(
        "The MXFP4 expert kernels give the weighted expert sum of the op path",
        arguments: [(1, false), (2, false), (4, false), (6, false), (3, true), (6, true)])
    func expertKernelsMatchTheOps(rows: Int, sameExperts: Bool) throws {
        OwnRandomState.seed(UInt64(17 + rows))
        let experts = 64
        let k = 10
        let inputs = 256
        let hidden = 512
        let mlp = MistralLarge5SwitchMLP(
            inputDims: inputs, hiddenDims: hidden, expertCount: experts, clampScale: 16)
        mlp.update(
            parameters: ModuleParameters.unflattened([
                ("w1.weight", MLXRandom.normal([experts, hidden, inputs]) * 0.2),
                ("w2.weight", MLXRandom.normal([experts, inputs, hidden]) * 0.05),
            ]))
        mlp.update(
            modules: ModuleChildren.unflattened([
                ("w1", QuantizedSwitchLinear(mlp.w1, groupSize: 32, bits: 4, mode: .mxfp4)),
                ("w2", QuantizedSwitchLinear(mlp.w2, groupSize: 32, bits: 4, mode: .mxfp4)),
            ]))
        let (up, down) = try #require(mlp.expertKernelProjections)

        let x = MLXRandom.normal([1, rows, inputs]).asType(.bfloat16)
        // Random choices share some experts between rows; the same choices for each row share
        // all of them. The kernels read each expert once for all its routes.
        let choices = MLXRandom.uniform(0 ..< 1, [1, sameExperts ? 1 : rows, experts])
        let indices = broadcast(
            argSort(choices, axis: -1)[.ellipsis, ..<k], to: [1, rows, k]
        ).asType(.uint32)
        let weights = softmax(MLXRandom.normal([1, rows, k]), axis: -1) * 3.16

        let kernel = MistralLarge5ExpertKernel.run(
            x: x, indices: indices, weights: weights, up: up, down: down,
            clampScale: MLXArray([Float(16)]))
        let ops = (mlp(x, indices) * expandedDimensions(weights, axis: -1).asType(x.dtype))
            .sum(axis: -2)

        #expect(kernel.shape == [1, rows, inputs])
        #expect(kernel.dtype == .bfloat16)
        // One unit of the last bfloat16 place, from the order of the adds of the dot products.
        let scale = abs(ops.asType(.float32)).max().item(Float.self)
        #expect(maxDifference(kernel, ops) <= scale * 1.6e-2)
    }

    @Test(
        "The stream kernel writes one update or the sum of two, and reads, as the ops do",
        arguments: [DType.float32, .bfloat16, .float16], [1, 2])
    func streamKernelMatchesTheOpsInEachDType(_ dtype: DType, addends: Int) throws {
        OwnRandomState.seed(11)
        let hidden = 3072
        let streams = MLXRandom.normal([2, 3, 3, hidden]).asType(dtype)
        let updates = (0 ..< addends).map { _ in MLXRandom.normal([2, 3, hidden]).asType(dtype) }
        let update = updates.dropFirst().reduce(updates[0], +)
        let writer = MistralLarge5WideResidual(streamCount: 3, maxForget: 0.1)
        writer.update(
            parameters: ModuleParameters.unflattened([
                ("read_logit", MLXRandom.normal([3])),
                ("write_logit", MLXRandom.normal([3])),
                ("retention_logit", MLXRandom.normal([3])),
            ]))
        let reader = MistralLarge5WideResidualReadout(streamCount: 3)
        reader.update(
            parameters: ModuleParameters.unflattened([("read_logit", MLXRandom.normal([3]))]))
        let norms = (0 ..< 2).map { _ in RMSNorm(dimensions: hidden, eps: 1e-5) }
        for norm in norms {
            norm.update(
                parameters: ModuleParameters.unflattened([
                    ("weight", (1 + 0.1 * MLXRandom.normal([hidden])).asType(dtype))
                ]))
        }

        let written = writer.write(streams, update)
        let expected = [writer.read(written, norm: norms[0]), reader.read(written, norm: norms[1])]
        let reads = MistralLarge5StreamKernel.reads(
            [(writer, norms[0]), (reader, norms[1])], dtype: dtype)
        let (kernelStreams, kernelReads) = MistralLarge5StreamKernel.run(
            streams: streams, updates: updates, write: writer.writeFactors, reads: reads)
        let (readOnlyStreams, readOnly) = MistralLarge5StreamKernel.run(
            streams: written, updates: [], write: nil, reads: reads)

        #expect(maxDifference(kernelStreams, written) == 0)
        #expect(maxDifference(readOnlyStreams, written) == 0)
        // The kernel adds the squares of the norm in another order than `MLXFast.rmsNorm`. In
        // float32 this moves the last places; the rounding to a 16-bit dtype hides it (the
        // seeded data gives the same bits).
        let tolerance: Float = dtype == .float32 ? 1e-5 : 0
        for (actual, wanted) in zip(kernelReads + readOnly, expected + expected) {
            #expect(actual.dtype == dtype)
            #expect(maxDifference(actual, wanted) <= tolerance)
        }
    }

    @Test("The matvec kernels give the bits of a projection of one row", arguments: [512, 3072])
    func matvecKernelsMatchTheOps(outputs: Int) throws {
        OwnRandomState.seed(31)
        let dense = Linear(
            weight: (MLXRandom.normal([outputs, 3072]) * 0.05).asType(.bfloat16), bias: nil)
        let quantized = QuantizedLinear(dense, groupSize: 64, bits: 8)
        let fourBits = QuantizedLinear(dense, groupSize: 64, bits: 4)
        for layer in [dense, quantized, fourBits] { layer.train(false) }
        let x = MLXRandom.normal([1, 1, 3072]).asType(.bfloat16)
        let clampScale: Float = 2
        let clamped = (clampScale * tanh(quantized(x).asType(.float32) / clampScale))
            .asType(.bfloat16)
        let relu = maximum(clamped, MLXArray(0, dtype: .bfloat16))

        let cases = [
            (MistralLarge5MatvecKernel.run(x, dense), dense(x)),
            (MistralLarge5MatvecKernel.run(x, quantized), quantized(x)),
            (
                MistralLarge5MatvecKernel.activated(
                    x, quantized, clampScale: MLXArray([clampScale])), relu * relu
            ),
        ]
        for (kernel, ops) in cases {
            let kernel = try #require(kernel)
            #expect(kernel.shape == [1, 1, outputs])
            #expect(kernel.dtype == .bfloat16)
            #expect(maxDifference(kernel, ops) == 0)
        }

        // A block of rows, a layer with another weight layout and a layer in training mode stay
        // on the MLX path.
        #expect(MistralLarge5MatvecKernel.run(broadcast(x, to: [1, 2, 3072]), quantized) == nil)
        #expect(
            MistralLarge5MatvecKernel.run(x, fourBits) == nil)
        for layer in [dense, quantized] {
            layer.train(true)
            #expect(MistralLarge5MatvecKernel.run(x, layer) == nil)
        }
    }

    @Test("A model in training mode has a gradient, in the dtype that the kernels take")
    func trainingModeHasAGradient() throws {
        let model = try MistralLarge5TinyFixture.model(precision: .bfloat16)
        model.train(true)
        let tokens = MLXArray([Int32(1), 7, 3, 9, 2, 11])[.newAxis]
        // An MLX array function with no gradient stops the process, thus a kernel on this path
        // fails the run.
        let gradient = valueAndGrad(model: model) { model, tokens in
            [logSoftmax(model(tokens, cache: nil).asType(.float32), axis: -1)[.ellipsis, 5].sum()]
        }(model, tokens).1
        let sizes = gradient.flattened().map { key, value in
            (key, abs(value.asType(.float32)).max().item(Float.self))
        }
        #expect(sizes.allSatisfy { $0.1.isFinite })
        #expect(sizes.contains { $0.0.contains("wqkv_gate") && $0.1 > 0 })
        #expect(sizes.contains { $0.0.contains("switch_mlp") && $0.1 > 0 })
    }

    @Test("The GDP kernels give the output and the states of the op path, in bfloat16")
    func gdpKernelsMatchTheOps() throws {
        let configuration = try MistralLarge5TinyFixture.configuration(
            json: MistralLarge5TinyFixture.Precision.bfloat16.json(MistralLarge5TinyFixture.json))
        OwnRandomState.seed(23)
        let layer = MistralLarge5GDPAttention(configuration.textConfig)
        var updates: [(String, MLXArray)] = []
        for (key, value) in layer.parameters().flattened() {
            let random = MLXRandom.normal(value.shape) * (key == "A_log" ? 0.5 : 0.2)
            updates.append(
                (key, random.asType(key == "A_log" || key == "dt_bias" ? .float32 : .bfloat16)))
        }
        layer.update(parameters: ModuleParameters.unflattened(updates))

        // Both paths read the same arrays.
        let blocks = [(3, false), (1, false), (3, true)].map { steps, keeps in
            let x = (MLXRandom.normal([1, steps, 64]) * 0.5).asType(.bfloat16)
            eval(x)
            return (x, keeps)
        }
        func run(_ kernels: Bool) -> (outputs: [MLXArray], cache: MambaCache) {
            layer.train(!kernels)
            let cache = MambaCache()
            let outputs = blocks.map { x, keeps in
                layer(x, mask: nil, cache: cache, keepsSnapshots: keeps)
            }
            return (outputs, cache)
        }
        let fused = run(true)
        let ops = run(false)

        for (actual, wanted) in zip(fused.outputs, ops.outputs) {
            #expect(actual.dtype == .bfloat16)
            let scale = abs(wanted.asType(.float32)).max().item(Float.self)
            #expect(maxDifference(actual, wanted) <= scale * 2e-2)
        }
        for slot in [0, 1] {
            let actual = try #require(fused.cache[slot])
            let wanted = try #require(ops.cache[slot])
            let scale = abs(wanted.asType(.float32)).max().item(Float.self)
            #expect(maxDifference(actual, wanted) <= scale * 2e-2)
        }
        #expect(fused.cache.offset == ops.cache.offset)
    }

    /// `rows` split into the first `mainRows` and a tail buffer of `capacity` rows, whose rows
    /// after the rest of `rows` hold random values that a kernel must not read.
    private static func split(
        _ rows: MLXArray, mainRows: Int, capacity: Int
    ) -> (main: MLXArray, tail: MLXArray) {
        let rest = rows[.ellipsis, mainRows..., 0...]
        var shape = rows.shape
        shape[2] = capacity - rest.dim(2)
        let unused = (MLXRandom.normal(shape) * 100).asType(rows.dtype)
        return (rows[.ellipsis, ..<mainRows, 0...], concatenated([rest, unused], axis: 2))
    }

    @Test(
        "The indexer score kernel gives the scores of the ops, from one or two key buffers",
        arguments: [1, 3, 8], [false, true])
    func indexerScoreKernelMatchesTheOps(rows: Int, splitsKeys: Bool) throws {
        OwnRandomState.seed(UInt64(rows))
        let keyCount = 3000
        let q = MLXRandom.normal([1, rows, 4, 128]).asType(.bfloat16)
        let keys = MLXRandom.normal([1, 1, keyCount, 128]).asType(.bfloat16)
        let weights = MLXRandom.normal([1, rows, 4]) * 0.05
        let offset = keyCount - rows
        let kernel: MLXArray
        if splitsKeys {
            let parts = Self.split(keys, mainRows: keyCount - 100, capacity: 256)
            kernel = MistralLarge5SparseKernel.scores(
                q: q, weights: weights, keys: parts.main, tailKeys: parts.tail, offset: offset)
        } else {
            kernel = MistralLarge5SparseKernel.scores(
                q: q, weights: weights, keys: keys, tailKeys: nil, offset: offset)
        }

        // The op path of `MistralLarge5Indexer`.
        let dots = matmul(q.transposed(0, 2, 1, 3), keys.swappedAxes(-1, -2)).asType(.float32)
        var wanted = (maximum(dots, 0) * weights.transposed(0, 2, 1)[.ellipsis, .newAxis])
            .sum(axis: 1)
        let keyPositions = MLXArray.arange(0, keyCount, dtype: .int32)[.newAxis, .newAxis, 0...]
        let queryPositions = MLXArray.arange(offset, keyCount, dtype: .int32)[
            .newAxis, 0..., .newAxis]
        wanted = MLX.where(keyPositions .<= queryPositions, wanted, MLXArray(-Float.infinity))

        #expect(kernel.shape == [1, rows, keyCount])
        let hidden = keyPositions .> queryPositions
        #expect(MLX.where(hidden, kernel, MLXArray(Float(0))).max().item(Float.self) == 0)
        #expect(
            MLX.where(hidden, kernel, MLXArray(-Float.infinity)).max().item(Float.self)
                == -Float.infinity)
        // A dot that rounds to the other side of a bfloat16 step moves its term by one step.
        let finiteKernel = MLX.where(hidden, MLXArray(Float(0)), kernel)
        let finiteWanted = MLX.where(hidden, MLXArray(Float(0)), wanted)
        let scale = abs(finiteWanted).max().item(Float.self)
        #expect(abs(finiteKernel - finiteWanted).max().item(Float.self) <= scale * 1e-2)
    }

    @Test(
        "The sparse attention kernel gives the attention of the ops over the selected keys",
        arguments: [(1, 64), (3, 64), (1, 2048), (4, 2048)], [false, true])
    func sparseAttentionKernelMatchesTheOps(shape: (rows: Int, topK: Int), splitsKeys: Bool)
        throws
    {
        let (rows, topK) = shape
        OwnRandomState.seed(UInt64(rows * topK))
        let keyCount = 5000
        let heads = 16
        let queries = MLXRandom.normal([1, rows, heads, 256]).asType(.bfloat16)
        let keys = MLXRandom.normal([1, 1, keyCount, 256]).asType(.bfloat16)
        let values = MLXRandom.normal([1, 1, keyCount, 256]).asType(.bfloat16)
        let offset = keyCount - rows
        // Distinct picks; some after the last row, which must have no weight, and one -1.
        let order = argSort(MLXRandom.uniform(0 ..< 1, [rows, keyCount]), axis: -1)
        var selected = order[0..., ..<topK].asType(.int32)
        selected[0..., 0] = MLXArray(Int32(keyCount - 1))
        selected[0..., 1] = MLXArray(Int32(-1))
        selected[0..., 2] = MLXArray(Int32(0))
        selected = selected[.newAxis]
        let scale = Float(1) / 16

        let kernel: MLXArray
        if splitsKeys {
            // Picks in the main part, in the tail and at the last main row.
            let mainRows = keyCount - 100
            selected[0..., 0..., 3] = MLXArray(Int32(mainRows - 1))
            selected[0..., 0..., 4] = MLXArray(Int32(mainRows))
            let keyParts = Self.split(keys, mainRows: mainRows, capacity: 256)
            let valueParts = Self.split(values, mainRows: mainRows, capacity: 256)
            kernel = MistralLarge5SparseKernel.attend(
                queries: queries, keys: keyParts.main, values: valueParts.main,
                tailKeys: keyParts.tail, tailValues: valueParts.tail, selected: selected,
                offset: offset, scale: scale)
        } else {
            kernel = MistralLarge5SparseKernel.attend(
                queries: queries, keys: keys, values: values, selected: selected,
                offset: offset, scale: scale)
        }

        // The op path of `MistralLarge5Attention.sparseAttention`.
        let queryPositions = MLXArray.arange(offset, keyCount, dtype: .int32)[0..., .newAxis]
        let valid = (selected[0] .<= queryPositions) & (selected[0] .>= 0)
        let idx = maximum(selected[0], 0)
        let keySel = take(keys[0, 0], idx, axis: 0).reshaped(rows, 1, topK, 256)
        let valueSel = take(values[0, 0], idx, axis: 0).reshaped(rows, 1, topK, 256)
        let wanted = MLXFast.scaledDotProductAttention(
            queries: queries[0].reshaped(rows, heads, 1, 256), keys: keySel, values: valueSel,
            scale: scale, mask: .array(valid.reshaped(rows, 1, 1, topK))
        ).reshaped(1, rows, heads, 256)

        #expect(kernel.shape == [1, rows, heads, 256])
        #expect(kernel.dtype == .bfloat16)
        let scaleOfValues = abs(wanted.asType(.float32)).max().item(Float.self)
        #expect(maxDifference(kernel, wanted) <= scaleOfValues * 2e-2)
    }

    @Test("The tail KV cache holds the keys and values of a KVCacheSimple through writes and trims")
    func tailCacheMatchesSimpleCache() throws {
        let cache = MistralLarge5KVCache()
        let simple = KVCacheSimple()
        OwnRandomState.seed(41)
        func check() throws {
            #expect(cache.offset == simple.offset)
            let actual = try #require(cache.currentKeyValues())
            let wanted = try #require(simple.currentKeyValues())
            #expect(actual.keys.shape == wanted.keys.shape)
            #expect(maxDifference(actual.keys, wanted.keys) == 0)
            #expect(maxDifference(actual.values, wanted.values) == 0)
        }
        func write(_ rows: Int) throws {
            let keys = MLXRandom.normal([1, 1, rows, 8]).asType(.bfloat16)
            let values = MLXRandom.normal([1, 1, rows, 4]).asType(.bfloat16)
            let parts = cache.append(keys: keys, values: values)
            _ = simple.update(keys: keys, values: values)
            #expect(parts.count == simple.offset)
            let joined = parts.joined()
            let wanted = try #require(simple.currentKeyValues())
            #expect(maxDifference(joined.keys, wanted.keys) == 0)
            #expect(maxDifference(joined.values, wanted.values) == 0)
            try check()
        }
        // Short writes go to the tail; a long write and a full tail move rows to the main part.
        try write(3)
        try write(300)
        for _ in 0 ..< 260 { try write(1) }
        try write(4)
        #expect(cache.trim(2) == 2)
        #expect(simple.trim(2) == 2)
        try check()
        try write(8)
        // A trim past the tail cuts the main part.
        let tailRows = cache.offset - 300 - 3 - 256
        #expect(cache.trim(tailRows + 5) == tailRows + 5)
        simple.trim(tailRows + 5)
        try check()
        try write(1)

        // A copy takes no later write of the cache it copies.
        let copy = try #require(cache.copy() as? MistralLarge5KVCache)
        let before = try #require(copy.currentKeyValues())
        try write(2)
        let after = try #require(copy.currentKeyValues())
        #expect(copy.offset == before.keys.dim(2))
        #expect(maxDifference(after.keys, before.keys) == 0)

        // The saved state is the state of a `KVCacheSimple`, and it restores.
        #expect(cache.metaState == simple.metaState)
        let restored = try MistralLarge5KVCache.restore(
            state: cache.state, metaState: cache.metaState)
        #expect(restored.offset == cache.offset)
        let restoredValues = try #require(restored.currentKeyValues())
        let wanted = try #require(simple.currentKeyValues())
        #expect(maxDifference(restoredValues.keys, wanted.keys) == 0)
        #expect(throws: KVCacheError.self) {
            try MistralLarge5KVCache.restore(state: [wanted.keys], metaState: [""])
        }
    }

    @Test(
        "The router kernel picks the experts and the weights of the op router",
        arguments: [false, true])
    func routerKernelMatchesTheOps(tied: Bool) throws {
        OwnRandomState.seed(5)
        let experts = 512
        let k = 10
        // Whole logits and no bias tie many experts: the lowest index then comes first.
        let normal = MLXRandom.normal([3, 2, experts])
        let logits = (tied ? round(normal) : normal).asType(.bfloat16)
        let bias = tied ? MLXArray.zeros([experts]) : MLXRandom.normal([experts]) * 0.1
        let scale: Float = 3.16
        let (indices, weights) = MistralLarge5RouterKernel.run(
            logits: logits, bias: bias, k: k, normalizes: true, scale: MLXArray([scale]))

        let scores = sigmoid(logits.asType(.float32))
        let keys = scores + bias
        let expectedIndices = argSort(-keys, axis: -1)[.ellipsis, ..<k]
        var expectedWeights = takeAlong(scores, expectedIndices, axis: -1)
        expectedWeights = expectedWeights / expectedWeights.sum(axis: -1, keepDims: true) * scale

        #expect(indices.dtype == .uint32)
        #expect(indices.shape == [3, 2, k])
        #expect(
            indices.asType(.int32).asArray(Int32.self)
                == expectedIndices.asType(.int32).asArray(Int32.self))
        #expect(maxDifference(weights, expectedWeights) < 1e-6)
    }

    @Test(
        "NaN router logits give experts that exist, and leave the other rows as they are",
        arguments: [512, 64])
    func routerKernelKeepsNaNInRange(experts: Int) throws {
        OwnRandomState.seed(5)
        let k = 10
        let nan = MLXArray(Float.nan)
        let finite = MLXRandom.normal([1, experts])
        let positions = MLXArray(0 ..< experts)[.newAxis]
        let logits = concatenated([
            finite,
            broadcast(nan, to: [1, experts]),  // each logit
            MLX.where(positions .< 32, nan, finite),  // each logit of one SIMD group
            MLX.where(positions % 3 .== 0, nan, finite),  // some logits of each SIMD group
            MLX.where(positions .>= 4, nan, finite),  // fewer finite logits than chosen experts
        ]).asType(.bfloat16)
        let bias = MLXRandom.normal([experts]) * 0.1
        let (indices, weights) = MistralLarge5RouterKernel.run(
            logits: logits, bias: bias, k: k, normalizes: true, scale: MLXArray([Float(3.16)]))
        eval(indices, weights)

        for row in 0 ..< logits.dim(0) {
            let chosen = indices[row].asArray(UInt32.self)
            #expect(chosen.allSatisfy { $0 < experts }, "row \(row)")
            #expect(Set(chosen).count == k, "row \(row)")
        }
        // The finite logits come first, as in a row without NaN.
        #expect(Set(indices[4].asArray(UInt32.self).prefix(4)) == [0, 1, 2, 3])
        #expect(weights[0].asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(weights[3].asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test(
        "A prefill and a token-by-token decode give the same logits, over the sparse path",
        arguments: MistralLarge5TinyFixture.Precision.allCases)
    func prefillMatchesDecode(precision: MistralLarge5TinyFixture.Precision) throws {
        let model = try MistralLarge5TinyFixture.model(precision: precision)
        let tokens: [Int32] = [1, 7, 3, 9, 2, 11, 5, 13, 4, 8]
        let full = model(MLXArray(tokens)[.newAxis], cache: try model.newCache(parameters: nil))

        let cache = try model.newCache(parameters: nil)
        var stepped: [MLXArray] = []
        // Two tokens on the dense path (no more keys than the top-k of 4), then a chunk of
        // four past the top-k, then one token at a time. The full prefill takes the sparse
        // path for every row, thus its first rows must mask the keys after them.
        stepped.append(model(MLXArray(Array(tokens[..<2]))[.newAxis], cache: cache))
        stepped.append(model(MLXArray(Array(tokens[2 ..< 6]))[.newAxis], cache: cache))
        for token in tokens[6...] {
            stepped.append(model(MLXArray([token])[.newAxis], cache: cache))
        }
        let incremental = concatenated(stepped, axis: 1)
        #expect(full.shape == [1, tokens.count, 64])
        #expect(maxDifference(full, incremental) < precision.tolerance(1e-3, for: full))
    }

    @Test(
        "A verify rewound by each count of rejected drafts holds the cache of the kept tokens",
        arguments: MistralLarge5TinyFixture.Precision.allCases)
    func rewoundVerifyMatchesKeptTokens(precision: MistralLarge5TinyFixture.Precision) throws {
        let model = try MistralLarge5TinyFixture.model(precision: precision)
        let prompt: [Int32] = [1, 7, 3, 9, 2, 11]
        let verify: [Int32] = [4, 8, 6, 10]

        func verifiedCache(_ tokens: ArraySlice<Int32>) throws -> [KVCache] {
            let cache = try model.newCache(parameters: nil)
            eval(model(MLXArray(prompt)[.newAxis], cache: cache))
            var state = LMOutput.State()
            state[mtpEmitFlagKey] = true
            state[mtpVerifyKeepsSnapshotsKey] = true
            let output = model(
                LMInput.Text(tokens: MLXArray(Array(tokens))[.newAxis]), cache: cache,
                state: state)
            eval(output.logits)
            #expect(output.state?[mtpLastHiddenStatesKey]?.shape == [1, tokens.count, 64])
            return cache
        }

        #expect(model.maximumNativeTargetCacheRewind == GatedDeltaDecodeKernel.mostRewoundTokens)
        for rollback in 1 ..< verify.count {
            let rewound = try verifiedCache(verify[...])
            #expect(rewindSpeculativePromptCache(rewound, numTokens: rollback) == rollback)
            let kept = try verifiedCache(verify.dropLast(rollback))
            #expect(rewound.map(\.offset) == kept.map(\.offset), "rollback \(rollback)")
            for (layer, (got, expected)) in zip(rewound, kept).enumerated() {
                try #require(got.state.count == expected.state.count, "layer \(layer)")
                for (a, b) in zip(got.state, expected.state) {
                    #expect(
                        maxDifference(a, b) < precision.tolerance(1e-5, for: b),
                        "rollback \(rollback) layer \(layer)")
                }
            }
            // The next token after the rewind gives the logits of the run of the kept tokens.
            let next = MLXArray([Int32(12)])[.newAxis]
            let expected = model(next, cache: kept)
            #expect(
                maxDifference(model(next, cache: rewound), expected)
                    < precision.tolerance(1e-4, for: expected))
        }
    }

    @Test("Each GDP block keeps a MambaCache and each attention block a CacheList")
    func cacheKinds() throws {
        let model = try MistralLarge5TinyFixture.model()
        let cache = try model.newCache(parameters: nil)
        #expect(cache.count == 4)
        #expect(cache[0] is MambaCache && cache[1] is MambaCache && cache[3] is MambaCache)
        #expect(cache[2] is CacheList)
    }

    @Test("The text model drops the MTP head and the vision encoder, and strips the prefix")
    func textCheckpointNames() throws {
        let model = try MistralLarge5TinyFixture.model()
        let weights = [
            "language_model.model.norm.weight": MLXArray.ones([64]),
            "language_model.lm_head.weight": MLXArray.ones([64, 64]),
            "language_model.mtp.norm.weight": MLXArray.ones([64]),
            "vision_tower.patch_conv.weight": MLXArray.ones([1]),
            "multi_modal_projector.norm.weight": MLXArray.ones([1]),
        ]
        let sanitized = try model.sanitize(weights: weights)
        #expect(Set(sanitized.keys) == ["model.norm.weight", "lm_head.weight"])
        #expect(
            model.excludedCheckpointNamespaces.contains("language_model.mtp")
                && model.excludedCheckpointNamespaces.contains("vision_tower"))
    }

    @Test("The MTP drafter keeps only the MTP tensors, in its mtp namespace, and drafts")
    func drafter() throws {
        let configuration = try MistralLarge5TinyFixture.configuration()
        let drafter = MistralLarge5MTPDraftModel(configuration)
        drafter.train(false)
        let sanitized = try drafter.sanitize(weights: [
            "language_model.mtp.norm.weight": MLXArray.ones([64]),
            "language_model.model.norm.weight": MLXArray.ones([64]),
        ])
        #expect(Set(sanitized.keys) == ["mtp.norm.weight"])
        let keys = Set(drafter.parameters().flattened().map(\.0))
        #expect(keys.contains("mtp.eagle_linear.weight"))
        #expect(keys.contains("mtp.layers.0.self_attn.indexer.wq_b.weight"))
        #expect(keys.contains("mtp.layers.0.mlp.shortcut_norm.weight"))
        #expect(!keys.contains("mtp.layers.0.mlp.shortcut_wide_residual.read_logit"))

        let target = try MistralLarge5TinyFixture.model()
        try drafter.validateCompatibility(with: target)
        var state = drafter.makeState(parameters: nil)
        let tokens = MLXArray([Int32(3), 5, 7, 9, 11, 13])[.newAxis]
        let hidden = MLXRandom.normal([1, 6, 64])
        #expect(
            drafter.appendDrafterState(
                target: target, tokens: tokens, targetHidden: hidden, positionDeltas: nil,
                state: &state, sampler: ArgMaxSampler()))
        let drafts = drafter.draftBlock(
            target: target, lastToken: MLXArray([Int32(2)]), lastHidden: hidden[0..., (-1)...],
            sharedKV: [:], positionDeltas: nil, queryOffset: 6, blockSize: 4, state: &state,
            sampler: ArgMaxSampler())
        #expect(drafts.size == 3)
    }
}
