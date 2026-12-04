// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

private typealias Reference = Qwen4ExpMTPReferenceValues
private typealias Fixtures = Qwen4ExpMTPFixtures

/// The largest difference of a float32 output from the reference.
private let referenceTolerance: Float = 1e-4

/// The largest difference of two Swift paths that build the same drafter state.
private let samePathTolerance: Float = 1e-5

/// The seed of the verify hidden rows of a commit.
private let verifySeed: UInt64 = 900

/// The token the target gives after the accepted drafts of a commit.
private let commitFinalToken: Int32 = 5

/// The drafter state after the prefill of `promptTokens`, the reference prompt by default.
///
/// - Parameters:
///   - drafter: the drafter.
///   - target: the target whose embedding and head the drafter reads.
///   - promptTokens: the prompt, `[1, T]`, or `nil` for the reference prompt.
///   - targetHidden: the target's hidden streams of the prompt, or `nil` for the reference's.
///   - firstBonus: the token after the prompt, or `nil` for the reference's.
private func preparedState(
    _ drafter: Qwen4ExpMTPDraftModel, target: Qwen4ExpMTPFixtureTarget,
    promptTokens: MLXArray? = nil, targetHidden: MLXArray? = nil, firstBonus: MLXArray? = nil
) throws -> MTPDrafterState {
    var state = drafter.makeState(parameters: nil)
    drafter.prepareDrafterState(
        target: target, promptTokens: promptTokens ?? Fixtures.prompt,
        targetHidden: try targetHidden ?? Fixtures.targetHidden(),
        firstBonus: firstBonus ?? Fixtures.bonus, positionDeltas: nil, state: &state,
        sampler: ArgMaxSampler())
    return state
}

// MARK: - Sanitize

@Suite("qwen4_exp MTP drafter sanitize")
struct Qwen4ExpMTPSanitizeTests {

    @Test("Every MTP prefix of a checkpoint becomes the drafter's mtp namespace")
    func stripsPrefixes() throws {
        let drafter = Qwen4ExpMTPDraftModel(try Fixtures.configuration())
        let value = MLXArray.zeros([2])
        let sanitized = try drafter.sanitize(weights: [
            "language_model.mtp.fc_hidden.weight": value,
            "model.mtp.fc_embedding.weight": value,
            "mtp.layers.0.mlp.gate.weight": value,
        ])
        #expect(
            Set(sanitized.keys) == [
                "mtp.fc_hidden.weight", "mtp.fc_embedding.weight", "mtp.layers.0.mlp.gate.weight",
            ])
    }

    @Test("A target tensor beside the MTP tensors does not reach the drafter")
    func dropsTargetTensors() throws {
        let drafter = Qwen4ExpMTPDraftModel(try Fixtures.configuration())
        let sanitized = try drafter.sanitize(weights: [
            "language_model.model.embed_tokens.weight": MLXArray.zeros([2])
        ])
        #expect(sanitized.isEmpty)
    }

    @Test("The fused expert gate_up_proj splits into the gate, then the up projection")
    func splitsGateUp() throws {
        let drafter = Qwen4ExpMTPDraftModel(try Fixtures.configuration())
        let gateUp = MLXArray(0 ..< 24, [1, 4, 6]).asType(.float32)
        let sanitized = try drafter.sanitize(weights: [
            "mtp.layers.0.mlp.experts.gate_up_proj": gateUp
        ])
        let gate = try #require(sanitized["mtp.layers.0.mlp.switch_mlp.gate_proj.weight"])
        let up = try #require(sanitized["mtp.layers.0.mlp.switch_mlp.up_proj.weight"])
        #expect(gate.asArray(Float.self) == gateUp[0..., ..<2, 0...].asArray(Float.self))
        #expect(up.asArray(Float.self) == gateUp[0..., 2..., 0...].asArray(Float.self))
    }

    @Test("The stacked expert down_proj becomes the switch MLP down projection")
    func movesDown() throws {
        let drafter = Qwen4ExpMTPDraftModel(try Fixtures.configuration())
        let sanitized = try drafter.sanitize(weights: [
            "mtp.layers.0.mlp.experts.down_proj": MLXArray.zeros([1, 2, 3])
        ])
        #expect(Set(sanitized.keys) == ["mtp.layers.0.mlp.switch_mlp.down_proj.weight"])
    }

    @Test("A centered norm of the checkpoint folds to its 1 + w scale")
    func foldsNorms() throws {
        let drafter = Qwen4ExpMTPDraftModel(try Fixtures.configuration())
        let sanitized = try drafter.sanitize(weights: [
            "mtp.pre_fc_norm_hidden.weight": MLXArray([Float(0.25), -0.5])
        ])
        #expect(sanitized["mtp.pre_fc_norm_hidden.weight"]?.asArray(Float.self) == [1.25, 0.5])
    }

    @Test("A weight that is no norm keeps its value")
    func keepsOtherWeights() throws {
        let drafter = Qwen4ExpMTPDraftModel(try Fixtures.configuration())
        let sanitized = try drafter.sanitize(weights: [
            "mtp.layers.0.mlp.gate.weight": MLXArray([Float(0.25), -0.5])
        ])
        #expect(sanitized["mtp.layers.0.mlp.gate.weight"]?.asArray(Float.self) == [0.25, -0.5])
    }

    @Test("The block inject of a hyper connection merges after the mix rows of its down")
    func mergesBlockInject() throws {
        let drafter = Qwen4ExpMTPDraftModel(try Fixtures.configuration())
        let sanitized = try drafter.sanitize(weights: Fixtures.checkpointWeights())
        let text = try Fixtures.configuration().textConfiguration
        let down = try #require(
            sanitized["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"])
        #expect(
            down.shape == [
                text.hyperConnectionLowRank + text.hyperConnectionCount,
                text.hyperConnectionCount * text.hiddenSize,
            ])
    }

    @Test("The reference checkpoint fills every drafter parameter, with none left over")
    func checkpointFillsTheDrafter() throws {
        _ = try Fixtures.drafter()
    }
}

// MARK: - The real checkpoint layout

@Suite("qwen4_exp MTP drafter of the real 4-bit-mtp layout")
struct Qwen4ExpMTPRealLayoutTests {

    /// The safetensors dtype names of the real file, as MLX dtypes.
    private static let dtypes: [String: DType] = ["BF16": .bfloat16, "U32": .uint32]

    /// The tensors of the real MTP file.
    private static let mtpTensorCount = 54

    @Test("The 54 tensors of model-mtp-00001-of-00001.safetensors fill the drafter of its config")
    func realTensorsFillTheDrafter() throws {
        let data = try Qwen4ExpMTPCheckpointLayout.configData()
        let configuration = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data)
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let drafter = Qwen4ExpMTPDraftModel(configuration)
        // Lazy zeros: the shapes and dtypes decide the load, and nothing evaluates.
        let weights = Dictionary(
            uniqueKeysWithValues: try Qwen4ExpMTPCheckpointLayout.tensors().map { tensor in
                (
                    tensor.name,
                    MLXArray.zeros(tensor.shape, dtype: try #require(Self.dtypes[tensor.dtype]))
                )
            })
        #expect(weights.count == Self.mtpTensorCount)

        let checkpoint = try drafter.prepareCheckpoint(
            ModelCheckpoint(weights: weights, perLayerQuantization: base.perLayerQuantization))
        try applyCheckpoint(checkpoint, to: drafter)
    }

    @Test("The drafter reads the files that the index maps the MTP tensors to")
    func namesTheMTPKeyPrefixes() throws {
        let drafter = Qwen4ExpMTPDraftModel(try Fixtures.configuration())
        #expect(
            drafter.indexedWeightKeyPrefixes == ["language_model.mtp.", "model.mtp.", "mtp."])
    }
}

// MARK: - Loading from the full checkpoint directory

@Suite("qwen4_exp MTP drafter loading")
struct Qwen4ExpMTPLoadingTests {

    /// Target tensors of the real index, which the fixture maps to its target shards.
    private static let targetKeys = [
        "language_model.model.embed_tokens.weight", "language_model.lm_head.weight",
        "language_model.model.layers.0.linear_attn.in_proj_qkv.weight",
    ]

    /// Writes the full checkpoint layout: `config.json`, an index that maps the target tensors to
    /// two target shards and the MTP tensors to the MTP file, the MTP file, and two target shards
    /// that are not safetensors files at all, so that reading one fails the load.
    private static func writeFullCheckpoint(in directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(Reference.configJSON.utf8).write(to: directory.appending(component: "config.json"))
        let mtpWeights = Fixtures.checkpointWeights()
        try save(
            arrays: mtpWeights,
            url: directory.appending(component: Qwen4ExpMTPCheckpointLayout.fileName))
        let shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        for shard in shards {
            try Data("not a safetensors file".utf8).write(to: directory.appending(component: shard))
        }
        let weightMap = Dictionary(
            uniqueKeysWithValues: mtpWeights.keys.map { ($0, Qwen4ExpMTPCheckpointLayout.fileName) }
                + targetKeys.enumerated().map { ($1, shards[$0 % shards.count]) })
        let index = try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
        try index.write(to: directory.appending(component: "model.safetensors.index.json"))
    }

    /// Writes the layout of `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`: the MTP tensors split
    /// between two target shards that hold target tensors too, and a third target shard that is
    /// not a safetensors file at all, so that reading it fails the load.
    private static func writeSharedShardCheckpoint(in directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(Reference.configJSON.utf8).write(to: directory.appending(component: "config.json"))
        let shards = [
            "model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ]
        let mtpKeys = Fixtures.checkpointWeights().keys.sorted()
        let mtpWeights = Fixtures.checkpointWeights()
        var weightMap: [String: String] = [:]
        var shardArrays: [[String: MLXArray]] = [[:], [:]]
        for (position, key) in mtpKeys.enumerated() {
            shardArrays[position % 2][key] = mtpWeights[key]
            weightMap[key] = shards[position % 2]
        }
        for (position, key) in targetKeys.enumerated() {
            let shard = position % shards.count
            weightMap[key] = shards[shard]
            if shard < shardArrays.count {
                shardArrays[shard][key] = MLXArray.ones([2, 2])
            }
        }
        for (shard, arrays) in shardArrays.enumerated() {
            try save(arrays: arrays, url: directory.appending(component: shards[shard]))
        }
        try Data("not a safetensors file".utf8).write(
            to: directory.appending(component: shards[2]))
        let index = try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
        try index.write(to: directory.appending(component: "model.safetensors.index.json"))
    }

    @Test("MTP tensors that share target shards load from those shards alone")
    func loadsMTPTensorsFromSharedShards() async throws {
        await Qwen4ExpMTPRegistration.register()
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "qwen4-moe-mtp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try Self.writeSharedShardCheckpoint(in: directory)

        let context = try await MTPDrafterModelFactory.shared.load(
            from: directory, using: UnusedTokenizerLoader())

        let loaded = try #require(context.model as? Qwen4ExpMTPDraftModel)
        let expected = try Fixtures.drafter()
        let loadedParameters = Dictionary(uniqueKeysWithValues: loaded.parameters().flattened())
        let expectedParameters = Dictionary(
            uniqueKeysWithValues: expected.parameters().flattened())
        #expect(Set(loadedParameters.keys) == Set(expectedParameters.keys))
        for (key, value) in expectedParameters {
            let actual = try #require(loadedParameters[key])
            #expect(qwen4ExpMaxDifference(actual, value) == 0, "\(key)")
        }
    }

    @Test("A directory with the full index and the MTP file loads exactly the MTP tensors")
    func loadsOnlyTheMTPFile() async throws {
        await Qwen4ExpMTPRegistration.register()
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "qwen4-exp-mtp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try Self.writeFullCheckpoint(in: directory)

        let context = try await MTPDrafterModelFactory.shared.load(
            from: directory, using: UnusedTokenizerLoader())

        let loaded = try #require(context.model as? Qwen4ExpMTPDraftModel)
        let expected = try Fixtures.drafter()
        let loadedParameters = Dictionary(uniqueKeysWithValues: loaded.parameters().flattened())
        let expectedParameters = Dictionary(
            uniqueKeysWithValues: expected.parameters().flattened())
        #expect(Set(loadedParameters.keys) == Set(expectedParameters.keys))
        for (key, value) in expectedParameters {
            let actual = try #require(loadedParameters[key])
            #expect(qwen4ExpMaxDifference(actual, value) == 0, "\(key)")
        }
    }
}

// MARK: - Registration

@Suite("qwen4_exp MTP drafter registration")
struct Qwen4ExpMTPRegistrationTests {

    @Test("The registration drafts for a qwen4_exp target")
    func draftsForQwen4ExpTarget() throws {
        #expect(MTPDrafterRegistration.qwen4Exp.drafts(for: try Fixtures.target()))
    }

    @Test("The registration does not draft for another target")
    func doesNotDraftForOtherTargets() {
        #expect(!MTPDrafterRegistration.qwen4Exp.drafts(for: Qwen4ExpMTPOtherTarget()))
    }

    @Test("The registered model type builds the drafter from the target's config.json")
    func registeredTypeBuildsTheDrafter() async throws {
        await Qwen4ExpMTPRegistration.register()
        let model = try await MTPDrafterTypeRegistry.shared.createModel(
            configuration: Data(Reference.configJSON.utf8), modelType: "qwen4_exp")
        #expect(model is Qwen4ExpMTPDraftModel)
    }

    @Test("The registered qwen4_moe type builds the drafter from the target's config.json")
    func registeredQwen4MoETypeBuildsTheDrafter() async throws {
        await Qwen4ExpMTPRegistration.register()
        let model = try await MTPDrafterTypeRegistry.shared.createModel(
            configuration: Data(Reference.configJSON.utf8), modelType: "qwen4_moe")
        #expect(model is Qwen4ExpMTPDraftModel)
    }

    @Test("The registry entry of the 4-bit-mtp checkpoint downloads the MTP file and config.json")
    func registryDownloadsTheMTPFileAlone() {
        #expect(
            MTPDrafterRegistry.qwen3_8_flash_next_4bit_mtp.downloadPatterns == [
                Qwen4ExpMTPCheckpointLayout.fileName, "config.json",
            ])
        #expect(
            MTPDrafterRegistry.shared.contains(id: "mlx-community/Qwen3.8-Flash-Next-4bit-mtp"))
    }

    @Test("A target of another stream shape is not compatible")
    func otherStreamShapeIsIncompatible() throws {
        let drafter = try Fixtures.drafter()
        let target = try Fixtures.target()
        let other = Qwen4ExpMTPFixtureTarget(
            embedding: target.embedTokens.weight, head: target.lmHead.weight,
            streams: Qwen4ExpHyperStreamShape(
                hiddenSize: target.mtpHyperStreams.hiddenSize, streamCount: 2,
                vocabularySize: target.mtpHyperStreams.vocabularySize))
        #expect(throws: MTPDrafterCompatibilityError.self) {
            try drafter.validateCompatibility(with: other)
        }
    }

    @Test("A round holds no more drafts than the target rewinds in place")
    func blockSizeFollowsTheTargetRewind() throws {
        let drafter = try Fixtures.drafter()
        let drafts = try #require(drafter.maximumBlockSize) - GatedDeltaDecodeKernel.decodeTokens
        #expect(drafts == GatedDeltaDecodeKernel.mostRewoundTokens)
    }

    @Test("The drafter states the width of the target hidden rows it reads")
    func hiddenSizeIsTheStreamWidth() throws {
        let text = try Fixtures.configuration().textConfiguration
        #expect(try Fixtures.drafter().hiddenSize == text.hyperConnectionCount * text.hiddenSize)
    }
}

// MARK: - Against the mlx-vlm reference

@Suite("qwen4_exp MTP drafter against the mlx-vlm reference")
struct Qwen4ExpMTPReferenceTests {

    @Test("The predictor streams of the shifted prompt match the reference")
    func prefillStreams() throws {
        let drafter = try Fixtures.drafter()
        let target = try Fixtures.target()
        let shifted = concatenated(
            [Fixtures.prompt[0..., 1...], Fixtures.bonus.reshaped(1, 1)], axis: 1)
        let streams = drafter.mtp(
            inputsEmbeds: target.embedTokens(shifted), hiddenStates: try Fixtures.targetHidden(),
            cache: drafter.makeState(parameters: nil).cache, positionOffset: 0)
        let expected = MLXArray(Reference.prefillStreams, streams.shape)
        #expect(qwen4ExpMaxDifference(streams, expected) < referenceTolerance)
    }

    @Test("The prefill seeds the first draft of the reference")
    func seedToken() throws {
        let state = try preparedState(try Fixtures.drafter(), target: try Fixtures.target())
        #expect(state.seedToken?.asArray(Int32.self) == [Reference.drafts[0]])
    }

    @Test("A round drafts the tokens of the reference")
    func drafts() throws {
        let drafter = try Fixtures.drafter()
        let target = try Fixtures.target()
        var state = try preparedState(drafter, target: target)
        let drafts = drafter.draftBlock(
            target: target, lastToken: Fixtures.bonus, lastHidden: try Fixtures.targetHidden(),
            sharedKV: [:], positionDeltas: nil, queryOffset: Reference.prompt.count,
            blockSize: Reference.blockSize, state: &state, sampler: ArgMaxSampler())
        #expect(drafts.asArray(Int32.self) == Reference.drafts)
    }

    @Test("The logits of each draft of a round match the reference")
    func draftLogits() throws {
        let drafter = try Fixtures.drafter()
        let target = try Fixtures.target()
        var state = try preparedState(drafter, target: target)
        let output = drafter.draftBlockWithLogits(
            target: target, lastToken: Fixtures.bonus, lastHidden: try Fixtures.targetHidden(),
            sharedKV: [:], positionDeltas: nil, queryOffset: Reference.prompt.count,
            blockSize: Reference.blockSize, state: &state, processor: nil,
            sampler: ArgMaxSampler())
        let expected = MLXArray(
            Reference.seedLogits + Reference.chainLogits, output.processedLogits.shape)
        #expect(qwen4ExpMaxDifference(output.processedLogits, expected) < referenceTolerance)
    }
}

// MARK: - The drafter state

@Suite("qwen4_exp MTP drafter state")
struct Qwen4ExpMTPStateTests {

    @Test("A commit of one accepted draft leaves the state a cold prefill of the same tokens gives")
    func commitEqualsColdPrefill() throws {
        let drafter = try Fixtures.drafter()
        let target = try Fixtures.target()
        let hidden = try Fixtures.targetHidden()
        let accepted = 1
        let verifyHidden = Fixtures.hashedArray(
            seed: verifySeed, shape: [1, accepted + 1, hidden.dim(-1)],
            scale: Reference.inputScale)

        var committed = try preparedState(drafter, target: target)
        let drafts = drafter.draftBlock(
            target: target, lastToken: Fixtures.bonus, lastHidden: hidden, sharedKV: [:],
            positionDeltas: nil, queryOffset: Reference.prompt.count,
            blockSize: Reference.blockSize, state: &committed, sampler: ArgMaxSampler())
        drafter.commitDrafterState(
            target: target, targetHidden: verifyHidden, draftTokens: drafts,
            acceptedCount: accepted, finalToken: MLXArray([commitFinalToken]),
            positionDeltas: nil, state: &committed, sampler: ArgMaxSampler())

        let cold = try preparedState(
            drafter, target: target,
            promptTokens: concatenated(
                [Fixtures.prompt, Fixtures.bonus.reshaped(1, 1), drafts[0..., ..<accepted]],
                axis: 1),
            targetHidden: concatenated([hidden, verifyHidden], axis: 1),
            firstBonus: MLXArray([commitFinalToken]))

        #expect(committed.nextPosition == cold.nextPosition)
        let committedSeed = try #require(committed.seedHidden)
        let coldSeed = try #require(cold.seedHidden)
        #expect(qwen4ExpMaxDifference(committedSeed, coldSeed) < samePathTolerance)
    }

    @Test("A drafter state of the reference prefill holds one entry per prompt token")
    func prefillIsAligned() throws {
        let state = try preparedState(try Fixtures.drafter(), target: try Fixtures.target())
        #expect(state.isAligned)
        #expect(state.nextPosition == Reference.prompt.count)
    }
}
