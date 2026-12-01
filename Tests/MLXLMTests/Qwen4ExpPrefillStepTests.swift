// Copyright © 2026 Apple Inc.
//
// The prefill step of qwen4_exp (Qwen3.8-Flash-Next): the 2048-token step of Qwen 3.5, its cap at
// the attention shape of the checkpoint, the forwards of a prompt and of a checkpoint feed, a
// prefill past the indexer budget at the real attention widths in steps of 2048 against steps of
// 512, and the peak memory of the indexer's block scores for a step of 2048 rows.
//
// XCTest, not Swift Testing: the peak-memory check reads the process-wide peak, and XCTest runs
// its cases one at a time.

import Foundation
import MLX
import MLXLMTestSupport
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpPrefillStepTests: XCTestCase {

    /// The prefill step of Qwen 3.5, the chunk of mlx-vlm and mlx-lm.
    private let qwen35PrefillStep = 2048

    /// The generic prefill step, which the past-budget check compares against.
    private let genericPrefillStep = PrefillParameters.defaultStepSize

    /// A prompt that two forwards of ``qwen35PrefillStep`` tokens prefill.
    private let twoStepPromptLength = 4096

    /// A prompt that runs past the indexer budget of 2048 keys for two of its three steps.
    private let pastBudgetPromptLength = 6144

    /// The seed of the weights of the model at the real attention widths.
    private let weightSeed: UInt64 = 20_261_206

    /// The seed of the prompt tokens.
    private let promptSeed: UInt64 = 20_261_207

    /// The vocabulary of the model at the real attention widths.
    private static let vocabularySize = 256

    /// One full-attention layer at the attention widths of Qwen3.8-Flash-Next: 24 query heads, 2
    /// KV heads of 256, and the QSA indexer of 4 heads of 128 with a budget of 2048 keys in
    /// blocks of 4. The hidden state, the experts and the hyper connections are small: they do
    /// not change the attention a step runs.
    private static let realAttentionJSON = """
        {
          "model_type": "qwen4_exp",
          "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 512, "num_hidden_layers": 1, "layer_types": ["full_attention"],
            "full_attention_interval": 1,
            "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256,
            "vocab_size": \(vocabularySize), "rms_norm_eps": 1e-6, "eos_token_id": 255,
            "rope_parameters": {
              "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25
            },
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "hc_count": 4, "hc_lowrank": 32,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 64,
            "ple_embed_dim": 512, "ple_layer_ids": [], "ple_conv_kernel_size": 4,
            "output_gate_type": "sigmoid", "tie_word_embeddings": false
          }
        }
        """

    /// The configuration at the real attention widths.
    private func realAttentionConfiguration() throws -> Qwen4ExpConfiguration {
        try JSONDecoder().decode(
            Qwen4ExpConfiguration.self, from: Data(Self.realAttentionJSON.utf8))
    }

    /// The model at the real attention widths, on seeded bfloat16 weights, in inference mode.
    private func realAttentionModel() throws -> Qwen4ExpModel {
        let configuration = try realAttentionConfiguration()
        let model = withRandomState(MLXRandom.RandomState(seed: weightSeed)) {
            Qwen4ExpModel(configuration)
        }
        model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
        try model.prepare()
        model.train(false)
        eval(model)
        return model
    }

    /// A seeded prompt of `count` tokens without a batch axis, as the token iterator hands it
    /// to a prepare.
    private func prompt(count: Int, vocabularySize: Int) -> LMInput {
        LMInput(
            tokens: MLXRandom.randInt(
                low: 0, high: vocabularySize, [count], key: MLXRandom.key(promptSeed)))
    }

    // MARK: - The step and its cap

    func testDefaultStepIsTheStepOfQwen35() throws {
        let model = Qwen4ExpModel(try realAttentionConfiguration())
        XCTAssertEqual(model.defaultPrefillStepSize, qwen35PrefillStep)
    }

    func testRealAttentionShapeHasNoCap() throws {
        let model = Qwen4ExpModel(try realAttentionConfiguration())
        XCTAssertNil(
            Qwen35PrefillPolicy.maximumStepSize(queryHeads: 24, kvHeads: 2, headDimension: 256))
        XCTAssertNil(model.maximumPrefillStepSize)
    }

    // MARK: - Forwards

    func testFourThousandTokenPromptPrefillsInTwoForwards() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        let log = PrefillProgressLog()
        _ = try model.prepare(
            prompt(count: twoStepPromptLength, vocabularySize: model.vocabularySize),
            cache: try model.newCache(parameters: nil), state: nil,
            prefill: log.recordingPrefill())

        let processed = log.processed
        let forwards = zip(processed, [0] + processed).map { $0 - $1 }
        XCTAssertEqual(forwards.count, 2, "progress \(processed)")
        XCTAssertLessThanOrEqual(forwards.max() ?? 0, qwen35PrefillStep, "progress \(processed)")
    }

    func testCheckpointFeedReadsOneStepInOneForward() async throws {
        let model = try await Qwen4ExpTinyFixture.loadModel()
        XCTAssertEqual(
            try PrefillProgressLog.progressOfCheckpointFeed(model, tokenCount: qwen35PrefillStep),
            [qwen35PrefillStep])
    }

    // MARK: - Past the indexer budget

    /// The cache offsets and the next-token logits of a prefill of `input` in steps of
    /// `stepSize`, then `nextTokenLogits` over the tokens the prefill leaves, as the token
    /// iterator runs them.
    private func prefill(_ model: Qwen4ExpModel, _ input: LMInput, stepSize: Int) throws -> (
        offsets: [Int], logits: MLXArray
    ) {
        let cache = try model.newCache(parameters: nil)
        let prepared = try model.prepare(
            input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: stepSize))
        let remainder = try XCTUnwrap(
            Self.remainder(of: prepared), "a qwen4_exp prepare leaves the remainder to the iterator"
        )
        let logits = model.nextTokenLogits(remainder[text: .newAxis], cache: cache, state: nil)
            .logits[0..., -1, 0...]
        eval(logits)
        return (cache.map(\.offset), logits)
    }

    /// The tokens a prepare leaves to the iterator, or `nil` when it gave the logits.
    private static func remainder(of prepared: PrepareResult) -> LMInput.Text? {
        switch prepared {
        case .tokens(let remainder): remainder
        case .logits: nil
        }
    }

    func testPastBudgetPrefillInStepsOf2048MatchesStepsOf512() throws {
        let model = try realAttentionModel()
        let input = prompt(count: pastBudgetPromptLength, vocabularySize: model.vocabularySize)

        let wide = try prefill(model, input, stepSize: qwen35PrefillStep)
        let generic = try prefill(model, input, stepSize: genericPrefillStep)

        XCTAssertEqual(wide.offsets, generic.offsets)
        let gap = AttentionKernelTolerance.worstGap(wide.logits, generic.logits)
        XCTAssertLessThanOrEqual(gap, AttentionKernelTolerance.bfloat16, "worst gap \(gap)")
        XCTAssertEqual(
            argMax(wide.logits, axis: -1).item(Int.self),
            argMax(generic.logits, axis: -1).item(Int.self))
    }

    // MARK: - The indexer's block scores

    /// The keys the indexer cache holds after the measured call: far past the budget, so the
    /// block scores dominate the indexer's memory, and enough that the scores of a step of
    /// 2048 rows pass `Qwen4ExpIndexer.scoreBufferBudgetBytes`.
    private let indexedKeys = 65_536

    /// The memory of a step of 2048 rows, as a multiple of a step of 512 over the same keys,
    /// that the indexer stays under. Scoring every row at once costs about 4 times; chunked, a
    /// step of 2048 adds only the boolean mask of its extra rows.
    private let stepMemoryRatio = 2

    /// The peak memory growth of the indexer's selection and its sparse mask for a call of
    /// `rows` query rows after `indexedKeys - rows` past keys, at the real indexer widths.
    private func indexerPeakGrowth(rows: Int) throws -> Int {
        let configuration = try realAttentionConfiguration().textConfiguration
            .attentionConfiguration
        let indexer = withRandomState(MLXRandom.RandomState(seed: weightSeed)) {
            Qwen4ExpIndexer(configuration)
        }
        indexer.update(parameters: indexer.parameters().mapValues { $0.asType(.bfloat16) })
        let cache = Qwen4ExpIndexerKeyCache()
        let headDim = configuration.indexerHeadDim
        let pastCount = indexedKeys - rows
        let pastKeys = MLXRandom.normal([1, 1, pastCount, headDim], key: MLXRandom.key(promptSeed))
            .asType(.bfloat16)
        _ = cache.update(keys: pastKeys, values: MLXArray.zeros([1, 1, pastCount, 1]))
        let projectedWidth = (configuration.indexerHeads + configuration.indexerKVHeads) * headDim
        let projected = MLXRandom.normal([1, rows, projectedWidth], key: MLXRandom.key(weightSeed))
            .asType(.bfloat16)
        eval(indexer, projected, cache.state)
        Memory.clearCache()
        let baseline = Memory.activeMemory
        Memory.peakMemory = 0

        let selection = try XCTUnwrap(
            indexer.select(
                projected: projected, cache: cache, leftPadding: nil, cachesBlocks: true))
        eval(selection.mask)

        return Memory.peakMemory - baseline
    }

    /// The keys of the chunked-mask check: past the indexer budget, the last
    /// ``qwen35PrefillStep`` of them the call's own.
    private let chunkCheckKeys = 8192

    func testIndexerMaskScoredInChunksOf512EqualsTheMaskOfOneChunk() throws {
        let configuration = try realAttentionConfiguration().textConfiguration
            .attentionConfiguration
        let indexer = withRandomState(MLXRandom.RandomState(seed: weightSeed)) {
            Qwen4ExpIndexer(configuration)
        }
        indexer.update(parameters: indexer.parameters().mapValues { $0.asType(.bfloat16) })
        let queries = MLXRandom.normal(
            [1, qwen35PrefillStep, configuration.indexerHeads, configuration.indexerHeadDim],
            key: MLXRandom.key(weightSeed)
        ).asType(.bfloat16)
        let keys = MLXRandom.normal(
            [1, chunkCheckKeys, configuration.indexerHeadDim], key: MLXRandom.key(promptSeed)
        ).asType(.bfloat16)
        let positions = Qwen4ExpPositions(
            cacheOffset: chunkCheckKeys - qwen35PrefillStep, leftPadding: nil)

        let pooled = indexer.pooledBlocks(keys, positions: positions)

        let oneChunk = indexer.selection(
            queries: queries, pooled: pooled, keyCount: chunkCheckKeys, positions: positions,
            chunkRows: qwen35PrefillStep
        ).mask
        let chunked = indexer.selection(
            queries: queries, pooled: pooled, keyCount: chunkCheckKeys, positions: positions,
            chunkRows: Qwen4ExpIndexer.scoredRowsPerChunk
        ).mask

        XCTAssertEqual(chunked.shape, oneChunk.shape)
        XCTAssertEqual((chunked .!= oneChunk).sum().item(Int.self), 0)
    }

    func testIndexerOfAStepOf2048NeedsLessThanTwiceTheMemoryOfAStepOf512() throws {
        let generic = try indexerPeakGrowth(rows: genericPrefillStep)
        let wide = try indexerPeakGrowth(rows: qwen35PrefillStep)

        XCTAssertLessThan(
            wide, stepMemoryRatio * generic,
            "peak growth of a step of 2048: \(wide) bytes; of a step of 512: \(generic) bytes")
    }
}
