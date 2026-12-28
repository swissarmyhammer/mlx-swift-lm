// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// A model on the packed bytes of a made-up checkpoint against the same model on plain weights.
@Suite(.serialized)
struct Inkling2CodedModelTests {

    private static func makeModel() throws -> Inkling2 {
        Inkling2(
            try JSONDecoder().decode(
                Inkling2Configuration.self, from: Data(Inkling2CodedCheckpoint.configuration.utf8)))
    }

    private static func load(_ weights: [String: MLXArray]) throws -> Inkling2 {
        let model = try makeModel()
        let checkpoint = try model.prepareCheckpoint(ModelCheckpoint(weights: weights))
        try model.update(parameters: .unflattened(checkpoint.weights), verify: [.all])
        eval(model)
        try model.prepare()
        return model
    }

    /// The weights of `layout` with every coded matrix decoded, by the names of a plain
    /// checkpoint.
    private static func decoded(_ layout: Inkling2CodedLayout) throws -> [String: MLXArray] {
        var weights = layout.weights
        func set(_ path: String, _ weight: MLXArray) {
            weights["\(path).weight"] = weight.asType(.bfloat16)
        }
        for (path, module) in layout.modules {
            weights = weights.filter { !$0.key.hasPrefix(path + ".") }
            switch module {
            case let linear as Inkling2CodedLinear:
                let matrix = linear.rotation.inverse(
                    linear.matrix.unpacked(), outputDType: .float32)
                set(
                    path,
                    linear.correction.map {
                        matrix + matmul($0.factor.asType(.float32), $0.inputs.asType(.float32))
                    } ?? matrix)
            case let experts as Inkling2TrellisExperts:
                let all = MLXArray(0 ..< UInt32(experts.gateUp.layout.dim(0)))
                func plain(_ matrices: Inkling2TrellisMatrices, _ rotation: Inkling2CodedRotation)
                    -> MLXArray
                {
                    rotation.inverse(
                        matrices.unpacked(all, columns: rotation.signs.size),
                        outputDType: .float32)
                }
                // The rows of a plain checkpoint alternate between gate and up.
                let gateUp = plain(experts.gateUp, experts.input)
                let (count, rows, columns) = gateUp.shape3
                set(
                    "\(path).gate_up_proj",
                    gateUp.reshaped(count, 2, -1, columns).swappedAxes(1, 2)
                        .reshaped(count, rows, columns))
                set("\(path).down_proj", plain(experts.down, experts.inner))
            case let head as Inkling2CodedHead:
                let columns = head.plain.dim(1)
                let coded = concatenated([
                    head.fourBit.unpacked(), head.threeBit.unpacked(),
                    head.trellis.unpacked(MLXArray([0] as [UInt32]), columns: columns)[0],
                ])
                let rows = concatenated([
                    head.rotation.inverse(coded, outputDType: .float32),
                    head.plain.asType(.float32),
                ])
                set(path, padded(rows[head.rowOfToken]))
            case let embedding as Inkling2CodedEmbedding:
                let tokens = MLXArray(0 ..< Int32(embedding.tierOfToken.size))
                set(path, padded(embedding(tokens)))
            default:
                Issue.record("\(path) is no coded module")
            }
        }
        return weights
    }

    /// The rows of the vocabulary and the padding of the model's.
    private static func padded(_ rows: MLXArray) -> MLXArray {
        concatenated([rows, MLXArray.zeros([4, rows.dim(1)], dtype: rows.dtype)])
    }

    /// Prompts on both sides of the switch between the packed and the unpacked products.
    @Test(
        "A model on packed bytes computes what its decoded weights compute",
        arguments: [6, Inkling2CodedPath.maximumDirectRows + 6])
    func logits(length: Int) throws {
        let tensors = Inkling2CodedCheckpoint.tensors(seed: 3)
        let layout = try Inkling2CodedLayout(
            tensors, text: Self.makeModel().config.textConfiguration)
        let coded = try Self.load(tensors)
        let plain = try Self.load(Self.decoded(layout))
        var generator = SeededGenerator(seed: 4)
        let tokens = MLXArray(
            (0 ..< length + 3).map { _ in
                Int32.random(in: 0 ..< Int32(Inkling2CodedCheckpoint.vocabulary), using: &generator)
            }, [1, length + 3])

        /// The logits of the prompt, two decode steps, and a verify pass of the last tokens.
        func run(_ model: Inkling2) throws -> [MLXArray] {
            let cache = try model.newCache(parameters: nil)
            return [0 ..< length, length ..< length + 1, length + 1 ..< length + 3].map {
                let logits = model(tokens[0..., $0], cache: cache)
                eval(logits)
                return logits
            }
        }
        // The half precision of the activations moves the logits of a random model by up to a
        // twentieth on either path. A wrong product moves them by their own size.
        for (coded, plain) in zip(try run(coded), try run(plain)) {
            #expect(coded.shape == plain.shape)
            #expect(codedError(coded, plain.asType(.float32)) < 0.1)
        }
    }

    /// The small dense matrices beside the coded ones round differently when several rows take
    /// one matmul, but only in a few rows of a hundred, so the test runs many sequences. Each
    /// stays inside the sliding window, past which a verify pass adds in another order.
    @Test("A verify pass computes the logits of decode steps bit for bit")
    func verifyPass() throws {
        let model = try Self.load(Inkling2CodedCheckpoint.tensors(seed: 3))
        var generator = SeededGenerator(seed: 7)
        let (prompt, count) = (4, 8)

        /// The logits of the tokens after the prompt, `width` tokens a pass.
        func logits(_ tokens: MLXArray, width: Int) throws -> MLXArray {
            let cache = try model.newCache(parameters: nil)
            eval(model(tokens[0..., ..<prompt], cache: cache))
            return concatenated(
                stride(from: prompt, to: count, by: width).map {
                    let logits = model(tokens[0..., $0 ..< $0 + width], cache: cache)
                    eval(logits)
                    return logits
                }, axis: 1)
        }
        for _ in 0 ..< 24 {
            let vocabulary = Int32(Inkling2CodedCheckpoint.vocabulary)
            let tokens = MLXArray(
                (0 ..< count).map { _ in Int32.random(in: 0 ..< vocabulary, using: &generator) },
                [1, count])
            let steps = try logits(tokens, width: 1)
            #expect(arrayEqual(steps, try logits(tokens, width: 4)).item(Bool.self))
        }
    }

    @Test("A lookup decodes the rows of every tier")
    func embedding() throws {
        let tensors = Inkling2CodedCheckpoint.tensors(seed: 5)
        let layout = try Inkling2CodedLayout(
            tensors, text: Self.makeModel().config.textConfiguration)
        let embedding = try #require(
            layout.modules.first { $0.0.hasSuffix("embed_tokens") }?.1 as? Inkling2CodedEmbedding)
        let width = Inkling2CodedCheckpoint.width
        let tokens = Inkling2CodedCheckpoint.vocabulary

        func bytes(_ name: String, row: Int) -> [Int] {
            tensors[name]![row].reshaped(-1).asArray(UInt8.self).map(Int.init)
        }
        func bits(_ bytes: [Int]) -> [Int] {
            bytes.flatMap { byte in (0 ..< 8).map { byte >> $0 & 1 } }
        }
        let codebook = tensors["vocab_lut_i8"]!.reshaped(-1).asArray(Int8.self)
        let tiers = tensors["embed.tier_of_tok"]!.asArray(UInt8.self)
        let rows = tensors["embed.row_of_tok"]!.asArray(UInt32.self).map(Int.init)
        var coded: [Float] = []
        for (tier, row) in zip(tiers, rows) {
            func scaled(_ levels: [Float], by name: String) -> [Float] {
                let scales = tensors[name]![row].reshaped(-1).asArray(Float.self)
                return levels.enumerated().map { $1 * scales[$0 / (width / scales.count)] }
            }
            switch Inkling2CodedEmbedding.Tier(rawValue: tier)! {
            case .fourBit:
                let codes = bytes("embed.q4_q", row: row).flatMap { [$0 & 15, $0 >> 4] }
                coded += scaled(
                    codes.map { Inkling2LevelFormat.fourBit.levels[$0] }, by: "embed.q4_sc")
            case .threeBit:
                let stream = bits(bytes("embed.q3_q", row: row))
                coded += scaled(
                    (0 ..< width).map {
                        let code =
                            stream[3 * $0] | stream[3 * $0 + 1] << 1 | stream[3 * $0 + 2] << 2
                        return Inkling2LevelFormat.threeBit.levels[code]
                    }, by: "embed.q3_sc")
            case .trellis:
                let row = bytes("embed.tail_p", row: row)
                let weights = stride(from: 0, to: row.count, by: 126).flatMap { ring in
                    decodeTrellisRing(
                        row[ring ..< ring + 126].flatMap { byte in
                            (0 ..< 8).map { byte >> (7 - $0) & 1 }
                        }, rate: 7, codebook: codebook)
                }
                coded += scaled(weights, by: "embed.tail_al")
            case .plain:
                coded += [Float](repeating: 0, count: width)
            }
        }
        let isPlain = MLXArray(tiers.map { $0 == 3 }, [tokens, 1])
        let expected = which(
            isPlain, tensors["embed.t0_w"]!.take(MLXArray(rows.map { Int32($0 % 4) }), axis: 0),
            embedding.rotation.inverse(
                MLXArray(coded, [tokens, width]), outputDType: .float32))
        let actual = embedding(MLXArray(0 ..< Int32(tokens), [2, tokens / 2]))
        #expect(actual.shape == [2, tokens / 2, width])
        #expect(actual.dtype == .bfloat16)
        #expect(codedError(actual.reshaped(tokens, width), expected) < 0.005)
    }

    @Test("Batches fill up to whole multiples of a 32nd of the rows")
    func filled() {
        let sizes = (1 ... 800).map { Inkling2CodedPath.filled($0, rows: 100) }
        #expect(zip(1 ... 800, sizes).allSatisfy { $0 <= $1 && $1 < $0 + 3 && $1 % 3 == 0 })
        #expect(Inkling2CodedPath.filled(3, rows: 4) == 3)
    }

    @Test("A batch holds the slots of its experts in ascending order of the experts")
    func batch() {
        #expect(
            Inkling2TrellisExperts.batches(of: [7, 2, 7, 5])
                == [.init(experts: [2, 5, 7], slots: [1, 3, 0, 2], places: [0, 1, 2, 2])])
    }

    @Test("Uneven experts fill batches of nearly the same size, each slot in one of them")
    func evenBatches() {
        let limit = Inkling2CodedPath.unpackedExperts
        // Expert `e` has `e + 1` slots, so batches in the order of the experts would be uneven.
        let routed = (0 ..< UInt32(4 * limit)).flatMap { Array(repeating: $0, count: Int($0) + 1) }
        let batches = Inkling2TrellisExperts.batches(of: routed)
        #expect(batches.count == 4)
        #expect(batches.allSatisfy { $0.experts.count == limit })
        let sizes = batches.map(\.slots.count)
        #expect(sizes.max()! - sizes.min()! <= 1)
        #expect(batches.flatMap(\.slots).sorted() == routed.indices.map(Int32.init))
        for batch in batches {
            #expect(
                zip(batch.slots, batch.places).allSatisfy {
                    routed[Int($0)] == batch.experts[Int($1)]
                })
            #expect(batch.places == batch.places.sorted())
        }
    }

    @Test("One expert more than a batch holds opens a second batch, and the two share the experts")
    func batchLimit() {
        let limit = Inkling2CodedPath.unpackedExperts
        let experts = Inkling2TrellisExperts.batches(of: Array(0 ... UInt32(limit)))
            .map(\.experts.count)
        #expect(experts.sorted() == [limit / 2, limit / 2 + 1])
        #expect(Inkling2TrellisExperts.batches(of: []).isEmpty)
    }

    @Test("A checkpoint without a tensor of the layout does not load")
    func missingTensor() throws {
        var tensors = Inkling2CodedCheckpoint.tensors(seed: 3)
        tensors["head.t1_sc"] = nil
        #expect(throws: Inkling2CodedLayout.LayoutError.missing("head.t1_sc")) {
            try Self.load(tensors)
        }
    }
}
