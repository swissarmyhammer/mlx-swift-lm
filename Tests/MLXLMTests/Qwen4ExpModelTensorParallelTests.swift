// Copyright © 2026 Apple Inc.
//
// The tensor-parallel plan of the assembled qwen4_exp model on the tiny shard checkpoint of
// `TinyShardCheckpoint`: the gated delta net and the MoE block split, run as two processes in one
// process (the shares sum to the whole block), and the placement of every tensor. The
// two-process run of the whole model is `scripts/shard-check.sh --tiny qwen4_exp`.

import Foundation
import IntegrationTestHelpers
import MLX
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The tiny shard checkpoint of `qwen4_exp` and its plan across two processes.
enum Qwen4ExpShardFixture {

    /// The model type of the tiny checkpoint.
    static let family = "qwen4_exp"

    /// The model type of the tiny checkpoint in the shape of Qwen4-35B-A3B.
    static let moeFamily = "qwen4_moe"

    /// The families whose tiny checkpoints load as a qwen4_exp model.
    static let families = [family, moeFamily]

    /// The processes of the plans.
    static let groupSize = 2

    /// The configuration of the tiny shard checkpoint of `family`.
    static func configuration(of family: String = family) throws -> Qwen4ExpConfiguration {
        try JSONDecoder().decode(
            Qwen4ExpConfiguration.self,
            from: Data(TinyShardCheckpoint.configurationJSON(of: family).utf8))
    }

    /// The text configuration of the tiny shard checkpoint of `family`.
    static func textConfiguration(of family: String = family) throws
        -> Qwen4ExpTextConfiguration
    {
        try configuration(of: family).textConfiguration
    }

    /// The plan of the tiny shard checkpoint of `family` across ``groupSize`` processes.
    static func plan(of family: String = family) throws -> Qwen4ExpTensorParallelPlan {
        try Qwen4ExpTensorParallelPlan(
            configuration: textConfiguration(of: family), groupSize: groupSize)
    }

    /// The model of the tiny shard checkpoint of `family`.
    static func model(of family: String = family) async throws -> Qwen4ExpModel {
        try #require(try await TinyShardCheckpoint.makeModel(of: family) as? Qwen4ExpModel)
    }

    /// Keeps the share of process `rank` of `groupSize` in `block`: a slice of the inner width of
    /// every expert and of the shared expert, with the input shard of the shared expert down
    /// projection.
    static func keepShare(rank: Int, of groupSize: Int, in block: Qwen4ExpSparseMoeBlock) throws {
        let down = block.sharedExpert.downProj
        TensorParallelShares.keep(
            rank: rank, of: groupSize, in: block, Qwen4ExpTensorParallelPlan.expertBlockSplits)
        try TensorParallelShares.replaceWithInputShard(
            of: block.sharedExpert, key: "down_proj", whole: down,
            path: "mlp.shared_expert.down_proj", rank: rank, groupSize: groupSize)
    }
}

struct Qwen4ExpTensorParallelPlanTests {

    @Test(
        "a cluster worker lists each qwen4_exp family among the families it shards",
        arguments: Qwen4ExpShardFixture.families)
    func workerShardsTheFamily(family: String) {
        #expect(RemoteModelExecutor.shardableModelFamilies.contains(family))
    }

    @Test("the qwen4_moe checkpoint pads its n-gram rows to a multiple that moves the shards")
    func qwen4MoEPadsTheNGramRows() throws {
        let configuration = try Qwen4ExpShardFixture.textConfiguration(
            of: Qwen4ExpShardFixture.moeFamily)
        let hasher = Qwen4ExpNGramHasher(
            configuration: configuration.pleConfiguration.ngram, pleLayerIndex: 0)
        let shardCount = try #require(configuration.ngramShardCount)

        #expect(
            try Qwen4ExpShardFixture.configuration(of: Qwen4ExpShardFixture.moeFamily).modelType
                == "qwen4_moe")
        #expect(configuration.pleLayerIds.count == 1)
        #expect(configuration.ngramVocabularyPaddingMultiple > 1)
        #expect(
            Qwen4ExpNGramShardPlan.shardRows(
                of: hasher, shardCount: shardCount,
                paddingMultiple: configuration.ngramVocabularyPaddingMultiple)
                != Qwen4ExpNGramShardPlan.shardRows(of: hasher, shardCount: shardCount))
    }

    @Test("the text configuration reads split_ngram_parts")
    func readsTheNGramShardCount() throws {
        #expect(try Qwen4ExpShardFixture.textConfiguration().ngramShardCount == 4)
    }

    @Test("each process keeps half of the gated delta key and value heads")
    func splitsTheGatedDeltaHeads() throws {
        let plan = try Qwen4ExpShardFixture.plan()

        let heads: [Int] = [plan.linearKeyHeads, plan.linearValueHeads]
        #expect(heads == [1, 2])
    }

    @Test("the fused q, k, v projection of the gated delta net splits at the end of q and of k")
    func segmentsTheGatedDeltaInput() throws {
        let configuration = try Qwen4ExpShardFixture.textConfiguration()
        let keyDim = configuration.linearKeyHeads * configuration.linearKeyHeadDim

        #expect(
            try Qwen4ExpShardFixture.plan().gatedDeltaInputSegments
                == .indices([keyDim, 2 * keyDim]))
    }

    @Test("an expert width that the group does not divide throws")
    func indivisibleExpertWidthThrows() throws {
        var configuration = try Qwen4ExpShardFixture.textConfiguration()
        configuration.moeIntermediateSize += 1

        #expect(
            throws: TensorParallelShardingError.indivisible(
                quantity: "moeIntermediateSize", count: configuration.moeIntermediateSize,
                groupSize: Qwen4ExpShardFixture.groupSize)
        ) {
            try Qwen4ExpTensorParallelPlan(
                configuration: configuration, groupSize: Qwen4ExpShardFixture.groupSize)
        }
    }

    @Test("a PLE without split_ngram_parts does not split")
    func pleWithoutShardCountThrows() throws {
        var configuration = try Qwen4ExpShardFixture.textConfiguration()
        configuration.ngramShardCount = nil

        #expect(
            throws: TensorParallelShardingError.unsupported(
                feature: "a PLE n-gram embedding without split_ngram_parts")
        ) {
            try Qwen4ExpTensorParallelPlan(
                configuration: configuration, groupSize: Qwen4ExpShardFixture.groupSize)
        }
    }

    @Test(
        "each PLE layer of the tiny checkpoint has a head that straddles the two processes",
        arguments: Qwen4ExpShardFixture.families)
    func everyPLELayerHasAStraddlingHead(family: String) throws {
        let configuration = try Qwen4ExpShardFixture.textConfiguration(of: family)
        let plan = try Qwen4ExpShardFixture.plan(of: family)

        let straddles = try configuration.pleLayerIds.indices.map { pleLayerIndex in
            let ngram = try plan.ngramPlan(
                hasher: Qwen4ExpNGramHasher(
                    configuration: configuration.pleConfiguration.ngram,
                    pleLayerIndex: pleLayerIndex))
            return zip(ngram.windows(rank: 0), ngram.windows(rank: 1)).contains {
                $0.count > 0 && $1.count > 0
            }
        }

        #expect(straddles == configuration.pleLayerIds.map { _ in true })
    }
}

/// The gated delta net and the MoE block split across two processes, run in one process.
struct Qwen4ExpBlockShareSumTests {

    /// The seed of the weights of the whole blocks.
    private static let weightSeed: UInt64 = 51

    /// The seed of the block input.
    private static let inputSeed: UInt64 = 52

    /// The tokens of the prefill.
    private static let prefillTokens = 6

    /// The decode steps after the prefill.
    private static let decodeSteps = 2

    /// The largest difference float32 sums in another order leave.
    private static let tolerance: Float = 1e-4

    private static let groupSize = Qwen4ExpShardFixture.groupSize

    private static func input(tokens: Int) throws -> MLXArray {
        MLXRandom.normal(
            [1, tokens, try Qwen4ExpShardFixture.textConfiguration().hiddenSize],
            key: MLXRandom.key(inputSeed))
    }

    /// The output of each call of `net`: a prefill, then one call per decode token, through one
    /// cache.
    private static func run(_ net: Qwen4ExpGatedDeltaNet) throws -> [MLXArray] {
        let x = try input(tokens: prefillTokens + decodeSteps)
        let cache = ArraysCache(size: Qwen4ExpGatedDeltaNet.cacheSlotCount)
        let prefill = net(x[0..., ..<prefillTokens], mask: nil, cache: cache)
        let decode = (prefillTokens ..< prefillTokens + decodeSteps).map { token in
            net(x[0..., token ..< token + 1], mask: nil, cache: cache)
        }
        let outputs = [prefill] + decode
        eval(outputs)
        return outputs
    }

    /// The gated delta net of process `rank`: the heads of the process, with the rows, the
    /// conv channels and the per-head parameters of its heads, and the input shard of the output
    /// projection.
    private static func share(
        of whole: Qwen4ExpGatedDeltaNet, rank: Int, plan: Qwen4ExpTensorParallelPlan
    ) throws -> Qwen4ExpGatedDeltaNet {
        let configuration = try Qwen4ExpShardFixture.textConfiguration()
        let source = try TensorParallelShares.copy(of: whole) {
            Qwen4ExpGatedDeltaNet(configuration)
        }
        let conv = TensorParallel.Split(axis: 0, segments: plan.gatedDeltaInputSegments)
        TensorParallelShares.keep(
            rank: rank, of: groupSize, in: source,
            plan.gatedDeltaSplits.merging(["conv1d": conv]) { $1 })
        try TensorParallelShares.replaceWithInputShard(
            of: source, key: "out_proj", whole: whole.outProj, path: "linear_attn.out_proj",
            rank: rank, groupSize: groupSize)

        var shareConfiguration = configuration
        shareConfiguration.linearKeyHeads = plan.linearKeyHeads
        shareConfiguration.linearValueHeads = plan.linearValueHeads
        let net = Qwen4ExpGatedDeltaNet(shareConfiguration)
        try net.update(parameters: source.parameters(), verify: .all)
        return net
    }

    @Test("the gated delta head shares sum to the whole net through a prefill and a decode")
    func gatedDeltaSharesSum() throws {
        let configuration = try Qwen4ExpShardFixture.textConfiguration()
        let plan = try Qwen4ExpShardFixture.plan()
        let whole = withRandomState(MLXRandom.RandomState(seed: Self.weightSeed)) {
            Qwen4ExpGatedDeltaNet(configuration)
        }
        let expected = try Self.run(whole)

        let rankOutputs = try (0 ..< Self.groupSize).map {
            try Self.run(try Self.share(of: whole, rank: $0, plan: plan))
        }

        let largest =
            zip(TensorParallelShares.sumOfSteps(rankOutputs), expected).map {
                maxAbsoluteDifference($0, $1)
            }
            .max() ?? 0
        #expect(largest < Self.tolerance)
    }

    /// The MoE block of process `rank`.
    private static func share(
        of whole: Qwen4ExpSparseMoeBlock, rank: Int
    ) throws -> Qwen4ExpSparseMoeBlock {
        let configuration = try Qwen4ExpShardFixture.textConfiguration()
        let block = try TensorParallelShares.copy(of: whole) {
            Qwen4ExpSparseMoeBlock(configuration)
        }
        try Qwen4ExpShardFixture.keepShare(rank: rank, of: groupSize, in: block)
        return block
    }

    @Test("the expert width shares sum to the whole MoE block")
    func expertSharesSum() throws {
        let configuration = try Qwen4ExpShardFixture.textConfiguration()
        let whole = withRandomState(MLXRandom.RandomState(seed: Self.weightSeed)) {
            Qwen4ExpSparseMoeBlock(configuration)
        }
        let x = try Self.input(tokens: Self.prefillTokens)
        let expected = whole(x)

        let sum = try TensorParallelShares.sum(over: Self.groupSize) { rank in
            try Self.share(of: whole, rank: rank)(x)
        }

        #expect(maxAbsoluteDifference(sum, expected) < Self.tolerance)
    }
}

/// Every tensor of the model is split, kept whole, or split by n-gram shard, exactly as agreed
/// with the cluster planner.
struct Qwen4ExpPlacementTests {

    /// The tensors of a decoder layer that split, by path relative to the layer: the
    /// attention and gated delta projections by head, the conv and per-head parameters of the
    /// gated delta net, and the inner width of the experts and of the shared expert.
    private static let splitPrefixes = [
        "self_attn.q_proj.", "self_attn.k_proj.", "self_attn.v_proj.", "self_attn.o_proj.",
        "linear_attn.in_proj_qkv.", "linear_attn.in_proj_z.", "linear_attn.in_proj_b.",
        "linear_attn.in_proj_a.", "linear_attn.out_proj.", "linear_attn.conv1d.",
        "linear_attn.A_log", "linear_attn.dt_bias", "mlp.switch_mlp.gate_proj.",
        "mlp.switch_mlp.up_proj.", "mlp.switch_mlp.down_proj.", "mlp.shared_expert.gate_proj.",
        "mlp.shared_expert.up_proj.", "mlp.shared_expert.down_proj.",
    ]

    /// The tensors of a decoder layer that split by n-gram shard.
    private static let ngramShardPrefixes = ["ple.ple_embedding.ngram_embedding."]

    /// The tensors of a decoder layer that every process keeps whole: the norms, the router and
    /// the shared expert gate, the hyper connections, the QSA indexer, and the PLE but its
    /// n-gram tables.
    private static let wholeLayerPrefixes = [
        "self_attn.q_norm.", "self_attn.k_norm.", "self_attn.indexer.", "linear_attn.norm.",
        "mlp.gate.", "mlp.shared_expert_gate.", "attn_hyper_connection.",
        "mlp_hyper_connection.", "ple.key_proj.", "ple.value_proj.", "ple.conv1d.",
        "ple.norm_key.", "ple.norm_query.", "ple.norm_conv.",
    ]

    /// The tensors outside the decoder layers, all whole.
    private static let wholeModelPrefixes = [
        "model.embed_tokens.", "model.hyper_connection_mixer.", "lm_head.",
    ]

    /// The prefix of the decoder layers.
    private static let layersPrefix = "model.layers."

    /// The agreed placement of a tensor of a decoder layer, by path relative to the layer, or
    /// nil for a tensor the agreement does not name.
    private static func agreedPlacement(ofLayerTensor path: String) -> Qwen4ExpTensorPlacement? {
        let lists: [(prefixes: [String], placement: Qwen4ExpTensorPlacement)] = [
            (splitPrefixes, .split), (ngramShardPrefixes, .ngramShards),
            (wholeLayerPrefixes, .whole),
        ]
        return lists.first { $0.prefixes.contains(where: path.hasPrefix) }?.placement
    }

    /// The layer index and the layer-relative path of a tensor of a decoder layer.
    private static func layerTensor(_ path: String) throws -> (layer: Int, path: String)? {
        if !path.hasPrefix(layersPrefix) { return nil }
        let rest = path.dropFirst(layersPrefix.count)
        let index = try #require(rest.firstIndex(of: "."))
        return (try #require(Int(rest[..<index])), String(rest[rest.index(after: index)...]))
    }

    @Test(
        "the plan places every tensor of each decoder layer as agreed",
        arguments: Qwen4ExpShardFixture.families)
    func layerTensorsArePlacedAsAgreed(family: String) async throws {
        let model = try await Qwen4ExpShardFixture.model(of: family)
        let plan = try Qwen4ExpShardFixture.plan(of: family)

        let layerTensors = try model.parameters().flattened().compactMap { path, _ in
            try Self.layerTensor(path).map { (path: path, layer: $0.layer, relative: $0.path) }
        }
        let unnamed = layerTensors.filter {
            Self.agreedPlacement(ofLayerTensor: $0.relative) == nil
        }
        let mismatches = layerTensors.compactMap { tensor -> String? in
            let kind = model.model.layers[tensor.layer].kind
            let placed = plan.placement(ofLayerTensor: tensor.relative, kind: kind)
            return placed == Self.agreedPlacement(ofLayerTensor: tensor.relative)
                ? nil : tensor.path
        }

        #expect(unnamed.map(\.path) == [])
        #expect(mismatches == [])
    }

    @Test(
        "every tensor outside the decoder layers is one the agreement keeps whole",
        arguments: Qwen4ExpShardFixture.families)
    func modelTensorsAreWhole(family: String) async throws {
        let model = try await Qwen4ExpShardFixture.model(of: family)

        let unnamed = model.parameters().flattened().map(\.0).filter { path in
            !path.hasPrefix(Self.layersPrefix)
                && !Self.wholeModelPrefixes.contains(where: path.hasPrefix)
        }

        #expect(unnamed == [])
    }
}
