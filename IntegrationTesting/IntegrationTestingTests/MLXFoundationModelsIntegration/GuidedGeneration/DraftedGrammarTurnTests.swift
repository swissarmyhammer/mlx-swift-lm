// Copyright © 2026 Apple Inc.
//
// The grammar turns of an agent on real checkpoints with their drafters: a tool call with a long
// argument, and a JSON answer. Each turn runs with the drafter and without it. Run it in Release and
// by itself, as `Qwen4EngineComparisonTests` says.
//
// A verify of many positions rounds apart from a forward of one, thus the two texts can part, and
// equal tokens cannot say whether the drafter costs accuracy. So the suite also reads the same
// invoices both ways and compares the values with those the invoices were made from.
//
// The lines start with `GRAMMAR TURN:` and `GRAMMAR ACCURACY:`. The accuracy of one model takes long.
// To run a part of it in one process, name the part in the environment:
//
//   GRAMMAR_ACCURACY_TURNS     `json` or `toolCall`; without it, both
//   GRAMMAR_ACCURACY_MODE      `greedy` or `seeded`; without it, both
//   GRAMMAR_ACCURACY_INVOICES  the first invoice and the one after the last, such as "0-50"
//   GRAMMAR_ACCURACY_CACHES    1 keeps the prompt caches of the turns, as an app does

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import BenchmarkHelpers
import Foundation
import FoundationModels
import IntegrationTestHelpers
import MLXLMCommon
import Testing
import os

@testable import MLXFoundationModels
@testable import MLXGuidedGeneration

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
extension DraftedAgentModel {
    /// Whether the model can be made to call a tool, which a grammar constrains. The protocol of
    /// Muse Glimmer writes tool calls in frames of its own, without a grammar.
    fileprivate var requiresToolCalls: Bool { self != .museGlimmer }
}

/// The arguments of the tool that writes a file.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct WriteFileArguments {
    @Guide(description: "The path of the file")
    var path: String

    @Guide(description: "The whole text of the file")
    var content: String
}

/// Takes one call and ends the turn with it.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private struct EndingTool<Arguments: Generable & Sendable>: FoundationModels.Tool {
    struct Called: Error {}

    let name: String
    let description: String
    let received = OSAllocatedUnfairLock<Arguments?>(initialState: nil)

    func call(arguments: Arguments) async throws -> String {
        received.withLock { $0 = arguments }
        throw Called()
    }
}

/// One finding of a review.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct ReviewFinding {
    @Guide(description: "What is wrong, in one sentence")
    var problem: String

    @Guide(description: "How to correct it, in one sentence")
    var correction: String
}

/// The JSON answer.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct Review {
    @Guide(.count(8))
    var findings: [ReviewFinding]
}

@Suite(.serialized, .timeLimit(.minutes(120)))
struct DraftedGrammarTurnTests {

    /// The grammar turns.
    enum Workload: String, CaseIterable, Sendable {
        case toolCall, json

        var prompt: String {
            switch self {
            case .toolCall:
                "Write the file Sources/LRUCache.swift: a generic LRU cache in Swift with a "
                    + "doubly linked list and a dictionary, get, set, remove and a capacity, "
                    + "with documentation comments."
            case .json:
                "Review this function and give eight findings.\n"
                    + "func load(path: String) -> [String: Int] {\n"
                    + "    let text = try! String(contentsOfFile: path)\n"
                    + "    var counts: [String: Int] = [:]\n"
                    + "    for w in text.split(separator: \" \") {\n"
                    + "        counts[String(w)] = counts[String(w)] == nil ? 1 : "
                    + "counts[String(w)]! + 1\n    }\n    return counts\n}"
            }
        }
    }

    /// The tokens a turn may write.
    private static let tokenBudget = 6_144

    /// The tokens a reading of an invoice may write, more than twice those of a right one. A model
    /// that repeats itself stops here, with the drafter and without it.
    private static let invoiceTokenBudget = 1_024

    /// The largest gap of the two best logits that a verify may round the other way.
    private static let nearTieGap: Float = 1

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func options(
        seed: UInt64?, tool: Bool, tokenBudget: Int = tokenBudget
    ) -> GenerationOptions {
        GenerationOptions(
            samplingMode: seed.map { .random(probabilityThreshold: 0.95, seed: $0) } ?? .greedy,
            temperature: seed == nil ? nil : 0.6, maximumResponseTokens: tokenBudget,
            toolCallingMode: tool ? .required : nil)
    }

    /// One turn in a new session: the answer of its grammar pass, what the pass recorded, and the
    /// seconds of the turn.
    ///
    /// A JSON turn starts its answer at once, thus the grammar pass is the whole turn also for a
    /// model that thinks first (Muse Glimmer).
    ///
    /// - Parameters:
    ///   - prompt: The question.
    ///   - tool: The tool whose arguments are the answer, or `nil` for a JSON answer.
    ///   - options: The options of the turn.
    ///   - model: The model.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func turn<Answer: Generable & Sendable>(
        _ prompt: String, tool: EndingTool<Answer>?, options: GenerationOptions,
        model: MLXLanguageModel
    ) async throws -> (answer: Answer, sink: GuidedGenerationDiagnosticSink, seconds: Double) {
        let sink = GuidedGenerationDiagnosticSink()
        let start = ContinuousClock.now
        let answer = try await GuidedGenerationDiagnosticSink.$current.withValue(sink) {
            guard let tool else {
                return try await LanguageModelSession(model: model)
                    .respond(
                        to: prompt, generating: Answer.self, options: options,
                        contextOptions: ContextOptions(reasoningLevel: .custom("no_think"))
                    ).content
            }
            do {
                _ = try await LanguageModelSession(model: model, tools: [tool])
                    .respond(to: prompt, options: options)
            } catch  where tool.received.withLock({ $0 }) != nil {
                // The tool ends the turn.
            }
            return try #require(tool.received.withLock { $0 }, "The model called no tool")
        }
        return (answer, sink, (ContinuousClock.now - start).seconds)
    }

    /// The turn of `workload`: what its grammar pass recorded, and the seconds of the turn.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func turn(
        _ workload: Workload, sampled: Bool, model: MLXLanguageModel
    ) async throws -> (sink: GuidedGenerationDiagnosticSink, seconds: Double) {
        let options = options(seed: sampled ? 7 : nil, tool: workload == .toolCall)
        switch workload {
        case .toolCall:
            let tool = EndingTool<WriteFileArguments>(
                name: "write_file", description: "Write a text file")
            let turn = try await turn(workload.prompt, tool: tool, options: options, model: model)
            return (turn.sink, turn.seconds)
        case .json:
            let turn = try await turn(
                workload.prompt, tool: EndingTool<Review>?.none, options: options, model: model)
            return (turn.sink, turn.seconds)
        }
    }

    /// The draft changes no token of a grammar pass but at a near tie, greedy or with a seed, and
    /// makes the turn faster.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(arguments: DraftedAgentModel.local)
    func grammarTurnsAreFasterWithTheDraft(agent: DraftedAgentModel) async throws {
        await releaseAllGPUMemory()
        let plainModel = try agent.model(speculates: false)
        let draftedModel = try agent.model(speculates: true)
        // The first turn loads the target and the draft.
        _ = try await Self.turn(.json, sampled: false, model: draftedModel)

        for workload in Workload.allCases where agent.requiresToolCalls || workload == .json {
            for sampled in [false, true] {
                let plain = try await Self.turn(workload, sampled: sampled, model: plainModel)
                let drafted = try await Self.turn(workload, sampled: sampled, model: draftedModel)

                let rates = [plain, drafted].map {
                    Double($0.sink.generatedTokenCount) / $0.seconds
                }
                let index = commonPrefixLength(
                    drafted.sink.sampledTokenIDs, plain.sink.sampledTokenIDs)
                let parts =
                    drafted.sink.sampledTokenIDs != plain.sink.sampledTokenIDs
                print(
                    "GRAMMAR TURN: \(agent) \(workload) \(sampled ? "seed 7" : "greedy"): "
                        + String(format: "plain %.1f tok/s, drafted %.1f tok/s", rates[0], rates[1])
                        + ", tokens \(plain.sink.generatedTokenCount) and "
                        + "\(drafted.sink.generatedTokenCount), drafted "
                        + "\(drafted.sink.draftedTokenCount), accepted "
                        + "\(drafted.sink.acceptedDraftTokenCount), parts "
                        + (parts ? drafted.sink.divergence(from: plain.sink) ?? "" : "nowhere")
                        + ", fallbacks \(drafted.sink.speculationFallbacks)")
                #expect(drafted.sink.speculationFallbacks.isEmpty)
                #expect(drafted.sink.draftedTokenCount > 0)
                #expect(rates[1] > rates[0])
                if parts, !sampled {
                    let margins = plain.sink.decisionMargins
                    #expect(margins.indices.contains(index) && margins[index] < Self.nearTieGap)
                }
            }
        }
        await draftedModel.evict()
        await plainModel.evict()
        await releaseAllGPUMemory()
    }

    /// The invoices to read, enough that a loss of a few in a hundred shows.
    private static let invoices = 0 ..< 100

    /// The settings of the part of the accuracy that a process measures.
    private enum AccuracySetting: String {
        case turns = "TURNS"
        case mode = "MODE"
        case invoices = "INVOICES"
        case caches = "CACHES"

        var text: String? {
            ProcessInfo.processInfo.environment["GRAMMAR_ACCURACY_\(rawValue)"]
        }

        func takes(_ name: String) -> Bool { text.map { $0 == name } ?? true }
    }

    /// The chance below which the turns that only plain decode got right are too many to be the
    /// luck of two equal decodes.
    private static let significance = 0.05

    /// The draft costs no accuracy: of the turns that only one of the two decodes got right, plain
    /// decode does not hold more than chance gives it.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Test(arguments: DraftedAgentModel.local)
    func grammarTurnsAreAsAccurateWithTheDraft(agent: DraftedAgentModel) async throws {
        await releaseAllGPUMemory()
        // No turn goes on from another one. Hundreds of kept prompt caches would also reach the
        // number of buffers Metal allows a process.
        if AccuracySetting.caches.text != "1" {
            await MLXLanguageModel.configurePromptCache(memoryBudgetBytes: 0)
            await MLXLanguageModel.configurePromptCache(diskBudgetBytes: 0)
        }
        let models = [
            try agent.model(speculates: false), try agent.model(speculates: true),
        ]
        let bounds = AccuracySetting.invoices.text?.split(separator: "-").compactMap { Int($0) }
        let range = bounds.map { $0[0] ..< $0[1] } ?? Self.invoices
        for calls in agent.requiresToolCalls ? [false, true] : [false]
        where AccuracySetting.turns.takes(calls ? "toolCall" : "json") {
            for sampled in [false, true]
            where AccuracySetting.mode.takes(sampled ? "seeded" : "greedy") {
                var scores = [[InvoiceCase.Score]](repeating: [], count: models.count)
                for index in range {
                    let invoice = InvoiceCase(index: index)
                    let options = Self.options(
                        seed: sampled ? UInt64(index) : nil, tool: calls,
                        tokenBudget: Self.invoiceTokenBudget)
                    for (place, model) in models.enumerated() {
                        let tool = EndingTool<Invoice>(
                            name: "file_invoice", description: "File the values of an invoice")
                        do {
                            let turn = try await Self.turn(
                                invoice.prompt, tool: calls ? tool : nil, options: options,
                                model: model)
                            scores[place].append(invoice.score(of: turn.answer))
                            #expect(turn.sink.speculationFallbacks.isEmpty)
                        } catch {
                            print("GRAMMAR ACCURACY: \(agent) invoice \(index) failed: \(error)")
                            scores[place].append(.invalid)
                        }
                    }
                }
                let pairs = zip(scores[0], scores[1])
                let onlyPlain = pairs.count { $0.isRight && !$1.isRight }
                let onlyDrafted = pairs.count { !$0.isRight && $1.isRight }
                let chance = chanceOfAtLeast(onlyPlain, of: onlyPlain + onlyDrafted)
                let summaries = scores.map { scores in
                    "\(scores.count(where: \.isValid)) valid, \(scores.count(where: \.isRight)) right, "
                        + "\(scores.map(\.rightValues).reduce(0, +)) right values"
                }
                print(
                    "GRAMMAR ACCURACY: \(agent) \(calls ? "toolCall" : "json") "
                        + "\(sampled ? "seeded" : "greedy"), invoices \(range) of "
                        + "\(InvoiceCase.valueCount) values: plain \(summaries[0]); drafted "
                        + "\(summaries[1]); only plain right \(onlyPlain), only drafted right "
                        + "\(onlyDrafted), chance \(chance)")
                #expect(chance >= Self.significance)
            }
        }
        for model in models { await model.evict() }
        await releaseAllGPUMemory()
    }
}

/// The chance that `trials` tosses of a fair coin give at least `successes` heads.
private func chanceOfAtLeast(_ successes: Int, of trials: Int) -> Double {
    var term = pow(0.5, Double(trials))
    var chance = 0.0
    for heads in 0 ... trials {
        if heads >= successes { chance += term }
        term *= Double(trials - heads) / Double(heads + 1)
    }
    return min(chance, 1)
}

// MARK: - Invoices

/// One line of an invoice.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct InvoiceLine: Equatable {
    @Guide(description: "The name of the product, without the quantity")
    var product: String

    @Guide(description: "The pieces ordered")
    var quantity: Int

    @Guide(description: "The price of one piece in cents")
    var unitPriceInCents: Int

    @Guide(description: "The quantity times the price of one piece, in cents")
    var lineTotalInCents: Int
}

/// The values of an invoice.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct Invoice: Equatable {
    var customer: String
    var city: String

    @Guide(description: "The date of the order as YYYY-MM-DD")
    var orderDate: String

    var isUrgent: Bool

    @Guide(description: "The lines in the order of the text")
    var lines: [InvoiceLine]

    @Guide(description: "The pieces of all lines together")
    var totalQuantity: Int
}

/// An invoice in prose, and the values it was made from.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private struct InvoiceCase {

    /// What a turn got right.
    struct Score {
        let isValid: Bool
        let rightValues: Int

        static let invalid = Score(isValid: false, rightValues: 0)

        var isRight: Bool { rightValues == InvoiceCase.valueCount }
    }

    private static let lineCount = 6
    private static let valuesOfLine = 4
    private static let valuesBesideLines = 5

    /// The values of an invoice.
    static let valueCount = valuesBesideLines + lineCount * valuesOfLine

    private static let customers = [
        "Amelia Hartmann", "Jonas Okafor", "Priya Raman", "Mateo Silva", "Ingrid Solberg",
        "Kenji Watanabe", "Leila Haddad",
    ]
    private static let cities = [
        "Rotterdam", "Aarhus", "Porto", "Leipzig", "Ghent", "Tampere", "Graz", "Lyon", "Bergen",
        "Cork", "Turin",
    ]
    private static let months = [
        "January", "February", "March", "April", "May", "June", "July", "August", "September",
        "October", "November", "December",
    ]
    private static let products = [
        "brass hinge", "oak shelf", "desk lamp", "steel bracket", "copper pipe", "ceramic tile",
        "door handle", "paint roller", "wall clock", "extension cable", "storage box",
        "garden hose", "work glove",
    ]

    let prompt: String
    private let expected: Invoice

    /// The invoice of a case, always the same one.
    init(index: Int) {
        // A linear congruential generator: the same values on every Mac and in every version.
        var state = UInt64(index) &* 0x9E37_79B9_7F4A_7C15 &+ 1
        func pick(_ range: Range<Int>) -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return range.lowerBound + Int((state >> 33) % UInt64(range.count))
        }
        let (year, month, day) = (pick(2019 ..< 2026), pick(1 ..< 13), pick(1 ..< 29))
        let start = pick(0 ..< Self.products.count)
        let lines = (0 ..< Self.lineCount).map { line in
            let (quantity, price) = (pick(2 ..< 13), 25 * pick(5 ..< 400))
            return InvoiceLine(
                product: Self.products[(start + line * 2) % Self.products.count],
                quantity: quantity, unitPriceInCents: price, lineTotalInCents: quantity * price)
        }
        expected = Invoice(
            customer: Self.customers[pick(0 ..< Self.customers.count)],
            city: Self.cities[pick(0 ..< Self.cities.count)],
            orderDate: String(format: "%04d-%02d-%02d", year, month, day),
            isUrgent: pick(0 ..< 2) == 1, lines: lines,
            totalQuantity: lines.map(\.quantity).reduce(0, +))
        let order = lines.map {
            String(
                format: "%d of the %@ at %d.%02d euros each", $0.quantity, $0.product,
                $0.unitPriceInCents / 100, $0.unitPriceInCents % 100)
        }
        prompt = """
            Read this order and give its values.

            On \(day) \(Self.months[month - 1]) \(year) \(expected.customer) wrote to us from \
            \(expected.city). The order is \(order.joined(separator: ", ")). \
            \(expected.isUrgent
                ? "It cannot wait: the site stands still until the goods arrive."
                : "There is no hurry, any week of the next month is fine.")
            """
    }

    /// How many values of `invoice` are those of this case. A line counts at its place.
    func score(of invoice: Invoice) -> Score {
        func count(_ matches: [Bool]) -> Int { matches.count { $0 } }
        let lines = zip(invoice.lines, expected.lines).map { line, expected in
            count([
                line.product.lowercased() == expected.product,
                line.quantity == expected.quantity,
                line.unitPriceInCents == expected.unitPriceInCents,
                line.lineTotalInCents == expected.lineTotalInCents,
            ])
        }
        let extraLines = max(0, invoice.lines.count - expected.lines.count)
        return Score(
            isValid: true,
            rightValues: max(
                0,
                count([
                    invoice.customer == expected.customer, invoice.city == expected.city,
                    invoice.orderDate == expected.orderDate,
                    invoice.isUrgent == expected.isUrgent,
                    invoice.totalQuantity == expected.totalQuantity,
                ]) + lines.reduce(0, +) - extraLines))
    }
}

#endif
