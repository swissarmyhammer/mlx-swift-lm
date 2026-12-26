// Copyright © 2026 Apple Inc.

// Qwen4-35B-A3B (`model_type` `qwen4_moe`), the `qwen4_exp` architecture of Qwen3.8-Flash-Next
// at 35B with 3B active, through the `qwen4_exp` text model on one Mac.
//
// `mlx-community/Qwen4-35B-A3B-4bit` is an mlx-lm checkpoint: keys under `model.`, the n-gram
// tables already per head, the vision tower under `model.vision_tower`, and no MTP head.
// `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` is an mlx-vlm checkpoint with the MTP head in 3 of its
// 7 target shards, and ships no `tokenizer.json` and no Jinja template: it takes the tokenizer
// of the 4-bit checkpoint, and both render with `Qwen4ChatTemplate`.

import BenchmarkHelpers
import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXLMCommon
import Testing
import Tokenizers

@testable import MLXLLM

/// The revision of `mlx-community/Qwen4-35B-A3B-4bit` the tests pin.
private let qwen4MoEFourBitRevision = "8f55c0174eea7d6ee46ccaefdc1b59b219800209"

/// `mlx-community/Qwen4-35B-A3B-4bit`, pinned.
let qwen4MoEFourBit = ModelConfiguration(
    id: "mlx-community/Qwen4-35B-A3B-4bit", revision: qwen4MoEFourBitRevision)

/// The revision of `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` the tests pin.
private let qwen4MoEOQ4eMTPRevision = "b2ba2a33a33b9885ec2795ad418bcf54735499d1"

/// `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, pinned, with the tokenizer of the 4-bit checkpoint. It
/// holds its own MTP head, and it is the one Qwen4 checkpoint of every suite whose subject is not
/// another quantization or layout.
let qwen4MoEOQ4eMTP = ModelConfiguration(
    id: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    revision: qwen4MoEOQ4eMTPRevision,
    tokenizerSource: .id("mlx-community/Qwen4-35B-A3B-4bit", revision: qwen4MoEFourBitRevision))

/// The revision of `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` the tests pin.
private let qwen4MoEOQ8eMTPRevision = "29cb24835d3c523ee1a1ebc70e29a33d450f61c0"

/// `mlx-community/Qwen4-35B-A3B-oQ8e-mtp`, pinned, with the tokenizer of the 4-bit checkpoint.
private let qwen4MoEOQ8eMTP = ModelConfiguration(
    id: "mlx-community/Qwen4-35B-A3B-oQ8e-mtp",
    revision: qwen4MoEOQ8eMTPRevision,
    tokenizerSource: .id("mlx-community/Qwen4-35B-A3B-4bit", revision: qwen4MoEFourBitRevision))

/// The revision of `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` the tests pin.
private let qwen4MoEOQ3eMTPRevision = "ef6dc3d4873ef511aa6303ee7975250b15664bff"

/// `mlx-community/Qwen4-35B-A3B-oQ3e-mtp`, pinned, with the tokenizer of the 4-bit checkpoint.
private let qwen4MoEOQ3eMTP = ModelConfiguration(
    id: "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
    revision: qwen4MoEOQ3eMTPRevision,
    tokenizerSource: .id("mlx-community/Qwen4-35B-A3B-4bit", revision: qwen4MoEFourBitRevision))

/// The revision of `mlx-community/Qwen4-35B-A3B-affine8-mtp` the tests pin.
private let qwen4MoEAffine8MTPRevision = "493eceb3fa7b3dad47dc80194b398c686a01d876"

/// `mlx-community/Qwen4-35B-A3B-affine8-mtp`, pinned, with the tokenizer of the 4-bit
/// checkpoint. It keeps the HF layout, with its stacked experts quantized in place.
private let qwen4MoEAffine8MTP = ModelConfiguration(
    id: "mlx-community/Qwen4-35B-A3B-affine8-mtp",
    revision: qwen4MoEAffine8MTPRevision,
    tokenizerSource: .id("mlx-community/Qwen4-35B-A3B-4bit", revision: qwen4MoEFourBitRevision))

/// A pinned Qwen4-35B-A3B checkpoint that carries its MTP head.
struct Qwen4MoEMTPCheckpoint: Sendable, CustomTestStringConvertible {
    /// The configuration of the target, with the tokenizer of the 4-bit checkpoint.
    let configuration: ModelConfiguration

    /// The pinned revision.
    let revision: String

    /// The quantization, as the output names it.
    let label: String

    var testDescription: String { label }

    static let oQ4e = Qwen4MoEMTPCheckpoint(
        configuration: qwen4MoEOQ4eMTP, revision: qwen4MoEOQ4eMTPRevision, label: "oQ4e")

    static let affine8 = Qwen4MoEMTPCheckpoint(
        configuration: qwen4MoEAffine8MTP, revision: qwen4MoEAffine8MTPRevision,
        label: "affine8")

    /// The target and the drafter from its MTP head, loaded together: the model manager keeps one
    /// value in memory.
    func load() async throws -> (target: ModelContext, drafter: MTPDrafterContext) {
        // `TestModelManager.key` refuses the tokenizer override, so the key names it.
        try await TestModelManager.shared.load(
            "llm-context:\(configuration.name)@\(revision)"
                + "+tokenizer@\(qwen4MoEFourBitRevision)+mtp"
        ) {
            await Qwen4ExpMTPRegistration.register()
            let target = try await LLMModelFactory.shared.load(
                from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
                configuration: configuration)
            let drafter = try await MTPDrafterModelFactory.shared.load(
                from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
                configuration: ModelConfiguration(id: configuration.name, revision: revision))
            return (target, drafter)
        }
    }
}

/// The DFlash 2 draft of Qwen4-35B-A3B, pinned.
private let qwen4MoEDFlash2 = ModelConfiguration(
    id: "RadixArk/Qwen4-35B-A3B-Dflash2", revision: "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8")

/// How a run of a Qwen4-35B-A3B checkpoint drafts.
enum Qwen4Drafting: Sendable, CustomTestStringConvertible {
    /// Plain decode.
    case none
    /// The MTP head of the checkpoint, in rounds of a block size.
    case mtp(blockSize: Int)
    /// The DFlash 2 draft, in rounds of a block size at most, which end before the first draft
    /// below a confidence floor. Zero drafts the whole block.
    case dflash2(blockSize: Int, floor: Float = 0)

    var testDescription: String {
        switch self {
        case .none: "plain"
        case .mtp(let blockSize): "MTP block \(blockSize)"
        case .dflash2(let blockSize, let floor): "DFlash 2 block \(blockSize) floor \(floor)"
        }
    }

    /// The tokens of a round, or `nil` for plain decode.
    var blockSize: Int? {
        switch self {
        case .none: nil
        case .mtp(let blockSize), .dflash2(let blockSize, _): blockSize
        }
    }

    /// Whether the DFlash 2 draft gives the drafts.
    var readsDFlash2: Bool {
        if case .dflash2 = self { true } else { false }
    }

    /// The confidence floor of the rounds: the default one for the MTP head.
    var floor: Float {
        switch self {
        case .none, .mtp: SpeculativeDecodingConfig.defaultMTPMinimumDraftProbability
        case .dflash2(_, let floor): floor
        }
    }

    /// The target of `checkpoint`, and the drafter, or `nil` for plain decode.
    func load(_ checkpoint: Qwen4MoEMTPCheckpoint) async throws -> (
        target: ModelContext, drafter: (any MTPDrafterModel)?
    ) {
        let (target, mtp) = try await checkpoint.load()
        switch self {
        case .none: return (target, nil)
        case .mtp: return (target, mtp.model)
        case .dflash2: return (target, try await Self.dflash2Draft())
        }
    }

    /// The DFlash 2 draft. The model manager keeps one value, the target, so the draft is loaded
    /// for each test that reads it.
    static func dflash2Draft() async throws -> DFlash2DraftModel {
        await DFlash2DraftRegistration.register()
        let drafter = try await MTPDrafterModelFactory.shared.load(
            from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
            configuration: qwen4MoEDFlash2)
        return try #require(drafter.model as? DFlash2DraftModel)
    }
}

/// The MTP checkpoints the tests load, one at a time: those that are local, as a case of one that
/// is not would download it.
private let qwen4MoEMTPCheckpoints = [
    Qwen4MoEMTPCheckpoint(
        configuration: qwen4MoEOQ3eMTP, revision: qwen4MoEOQ3eMTPRevision, label: "oQ3e"),
    .oQ4e,
    Qwen4MoEMTPCheckpoint(
        configuration: qwen4MoEOQ8eMTP, revision: qwen4MoEOQ8eMTPRevision, label: "oQ8e"),
    .affine8,
].filter(\.configuration.isLocal)

/// The tokens a greedy answer may take.
private let qwen4MoEMaxTokens = 48

/// The tokens an MTP run and its plain baseline generate.
private let qwen4MoEMTPMaxTokens = 96

/// A conversation and the text the Python reference (jinja2, as `transformers` renders the
/// original `chat_template.jinja` of the 4-bit checkpoint) writes for it.
struct Qwen4TemplateCase: Sendable {
    let messages: [[String: any Sendable]]
    let additionalContext: [String: any Sendable]
    let addGenerationPrompt: Bool
    let expected: String
}

/// The reference renders. Tool specifications are left out: the Swift renderer writes the keys
/// of a `tojson` dictionary sorted, the reference in insertion order, for every model alike.
private let qwen4TemplateCases = [
    Qwen4TemplateCase(
        messages: [["role": "user", "content": "What is the capital of France?"]],
        additionalContext: [:],
        addGenerationPrompt: true,
        expected:
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>"
    ),
    Qwen4TemplateCase(
        messages: [["role": "user", "content": "Hi"]],
        additionalContext: ["enable_thinking": false],
        addGenerationPrompt: true,
        expected:
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
    ),
    Qwen4TemplateCase(
        messages: [["role": "user", "content": "Hi"]],
        additionalContext: ["enable_thinking": true],
        addGenerationPrompt: true,
        expected:
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    ),
    Qwen4TemplateCase(
        messages: [
            ["role": "system", "content": "You are terse."], ["role": "user", "content": "Hi"],
            ["role": "assistant", "content": "Hello.", "reasoning_content": "Greet back."],
            ["role": "user", "content": "Bye"],
        ],
        additionalContext: [:],
        addGenerationPrompt: true,
        expected:
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>Greet back.</think>Hello.<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>"
    ),
    Qwen4TemplateCase(
        messages: [
            ["role": "user", "content": "Two lookups"],
            [
                "role": "assistant", "content": "",
                "tool_calls": [
                    [
                        "id": "a", "type": "function",
                        "function": ["name": "f", "arguments": ["x": 1]],
                    ],
                    [
                        "id": "b", "type": "function",
                        "function": ["name": "f", "arguments": ["x": 2]],
                    ],
                ],
            ], ["role": "tool", "tool_call_id": "b", "content": "two"],
            ["role": "tool", "tool_call_id": "a", "content": "one"],
        ],
        additionalContext: [:],
        addGenerationPrompt: true,
        expected:
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nTwo lookups<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=f>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\none\n<|im_end|>\n<|im_start|>tool\ntwo\n<|im_end|>\n<|im_start|>assistant\n<think>"
    ),
    Qwen4TemplateCase(
        messages: [
            ["role": "user", "content": "Hi"], ["role": "assistant", "content": "Hello there."],
        ],
        additionalContext: [:],
        addGenerationPrompt: false,
        expected:
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello there.<|im_end|>\n"
    ),
]

extension ModelLoadingSuite {
    @Suite(.serialized) struct Qwen4MoECheckpointIntegrationTests {
        private let downloader = #hubDownloader()
        private let tokenizerLoader = #huggingFaceTokenizerLoader()
    }
}

extension ModelLoadingSuite.Qwen4MoECheckpointIntegrationTests {
    /// Renders each reference conversation through the prompt path of a `qwen4_moe` model and
    /// the tokenizer of the 4-bit checkpoint. It reads no weights and runs nothing on the GPU.
    @Test("The Qwen4 template renders as the Python reference")
    func templateRendersAsTheReference() async throws {
        let tokenizer = try await QwenTemplate.qwen4.tokenizer()

        for (index, reference) in qwen4TemplateCases.enumerated() {
            let rendered = try #require(
                try tokenizer.applyChatTemplate(
                    messages: reference.messages, tools: nil,
                    additionalContext: reference.additionalContext,
                    addGenerationPrompt: reference.addGenerationPrompt))
            #expect(
                rendered == tokenizer.encode(text: reference.expected, addSpecialTokens: false),
                "case \(index): \(tokenizer.decode(tokenIds: rendered, skipSpecialTokens: false))")
        }
    }

    /// Renders the reference conversation with thinking off through the thinking render of
    /// the Qwen4 protocol, the template of the 4-bit checkpoint and its tokenizer. It reads no
    /// weights and runs nothing on the GPU.
    ///
    /// The render keeps the system block of the reference with thinking on, thus the prompt
    /// cache of a turn with thinking on carries, and ends with the generation prompt of the
    /// reference with thinking off, `<think></think>`.
    @Test("A thinking off prompt of the Qwen4 protocol ends as the Python reference")
    func thinkingOffPromptEndsAsTheReference() async throws {
        let tokenizer = try await QwenTemplate.qwen4.tokenizer()
        let processor = LLMUserInputProcessor(
            tokenizer: tokenizer, configuration: qwen4MoEFourBit,
            messageGenerator: DefaultMessageGenerator())
        let thinkingOn = try #require(Self.reference(enablingThinking: true))
        let thinkingOff = try #require(Self.reference(enablingThinking: false))
        let systemAndTurnEnd = try #require(Self.generationPromptStart(of: thinkingOn.expected))
        let generationPromptStart = try #require(
            Self.generationPromptStart(of: thinkingOff.expected))
        let expected =
            thinkingOn.expected[..<systemAndTurnEnd]
            + thinkingOff.expected[generationPromptStart...]

        let render = try ThinkingRender(config: QwenReasoningProtocol.qwen4, thinkingEnabled: false)
        let prompt = try await render.prepare(
            UserInput(chat: [.user("Hi")]), processor: processor, tokenizer: tokenizer)

        #expect(
            prompt.text.tokens.asArray(Int.self)
                == tokenizer.encode(text: String(expected), addSpecialTokens: false),
            "\(tokenizer.decode(tokenIds: prompt.text.tokens.asArray(Int.self), skipSpecialTokens: false))"
        )
    }

    @Test("The 4-bit checkpoint loads as the qwen4_exp text model and answers greedily")
    func fourBitAnswersGreedily() async throws {
        let context = try await TestModelManager.shared.load(
            TestModelManager.key("llm-context", qwen4MoEFourBit)
        ) {
            try await LLMModelFactory.shared.load(
                from: downloader, using: tokenizerLoader, configuration: qwen4MoEFourBit)
        }
        #expect(context.model is Qwen4ExpModel)

        let input = try await context.processor.prepare(input: Self.capitalQuestion)
        let result = try await generateTokens(
            input: input,
            parameters: GenerateParameters(maxTokens: qwen4MoEMaxTokens, temperature: 0),
            context: context
        ).collected()
        let text = context.tokenizer.decode(tokenIds: result.tokens)
        let completion = try #require(result.info)
        print(
            "Qwen4-35B-A3B-4bit: prompt \(completion.promptTokensPerSecond) tok/s, "
                + "decode \(completion.tokensPerSecond) tok/s: \(text.debugDescription)")
        #expect(text.contains("Paris"))
    }

    /// MTP decodes the tokens of plain greedy decoding, or parts from them only as rounding does
    /// (``MTPChatTokenMatch``).
    @Test(
        "The MTP head drafts tokens the greedy target accepts",
        arguments: qwen4MoEMTPCheckpoints)
    func mtpMatchesTheGreedyTarget(checkpoint: Qwen4MoEMTPCheckpoint) async throws {
        #expect(try await checkpoint.load().drafter.model is Qwen4ExpMTPDraftModel)
        try await expectGreedyTokens(of: checkpoint, drafting: .mtp(blockSize: 3))
    }

    /// The DFlash 2 draft reads the taps of the target, and its drafts change only the speed.
    @Test("The DFlash 2 draft drafts tokens the greedy oQ4e target accepts", arguments: [4, 8])
    func dflash2MatchesTheGreedyTarget(blockSize: Int) async throws {
        try await expectGreedyTokens(of: .oQ4e, drafting: .dflash2(blockSize: blockSize))
    }

    /// Holds that a drafted greedy decode of `checkpoint` accepts drafts, and writes the tokens of
    /// its plain decode or parts from them at a near tie.
    private func expectGreedyTokens(
        of checkpoint: Qwen4MoEMTPCheckpoint, drafting: Qwen4Drafting
    ) async throws {
        let (target, model) = try await drafting.load(checkpoint)
        let drafter = try #require(model)
        #expect(target.model is Qwen4ExpModel)

        let input = try await target.processor.prepare(
            input: UserInput(
                chat: [.user("Write a Swift function that returns the n-th Fibonacci number.")],
                additionalContext: ["enable_thinking": false]))
        let parameters = GenerateParameters(maxTokens: qwen4MoEMTPMaxTokens, temperature: 0)
        let plain = try await generateTokens(input: input, parameters: parameters, context: target)
            .collected()
        let speculative = try await generateTokens(
            input: input, parameters: parameters, context: target,
            mtpDrafter: drafter, blockSize: drafting.blockSize,
            minimumDraftProbability: drafting.floor
        ).collected()

        let plainInfo = try #require(plain.info)
        let info = try #require(speculative.info)
        print(
            "Qwen4-35B-A3B-\(checkpoint.label): plain \(plainInfo.tokensPerSecond) tok/s, "
                + "\(drafting.testDescription) \(info.tokensPerSecond) tok/s, accepted \(info.acceptedDraftTokens ?? 0) "
                + "of \(info.proposedDraftTokens ?? 0): "
                + target.tokenizer.decode(tokenIds: plain.tokens).debugDescription)
        let match = MTPChatTokenMatch(
            mtp: speculative.tokens.map { MTPChatToken(token: $0) },
            plain: try Benchmark.plainTokensWithCandidates(
                input: input, context: target, parameters: parameters, count: plain.tokens.count))
        print(
            "Qwen4-35B-A3B-\(checkpoint.label) \(drafting.testDescription) vs plain: \(match.summary)"
        )
        #expect(!plain.tokens.isEmpty)
        #expect(match.holds, "\(match.summary)")
        #expect((info.acceptedDraftTokens ?? 0) > 0)
        #expect(info.passthroughReason == nil)
    }

    /// The reference render that states `enable_thinking` as `enabled`.
    private static func reference(enablingThinking enabled: Bool) -> Qwen4TemplateCase? {
        qwen4TemplateCases.first { $0.additionalContext["enable_thinking"] as? Bool == enabled }
    }

    /// Where the generation prompt of a reference render starts: its last assistant header, or
    /// nil when the render holds none.
    private static func generationPromptStart(of render: String) -> String.Index? {
        render.range(of: "<|im_start|>assistant\n", options: .backwards)?.lowerBound
    }

    /// A one-word question with thinking off.
    private static let capitalQuestion = UserInput(
        chat: [.user("What is the capital of France? Answer in one word.")],
        additionalContext: ["enable_thinking": false])
}
