// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMTestSupport
import Testing

@testable import MLXLMCommon

/// A cluster model answers whether a prompt-cache checkpoint applies to it
/// (`PromptCacheCheckpoint.applies(to:)`) as the local model of its checkpoint answers, with at
/// most one cache on the worker to learn it, and with none when its load learned it from the
/// local model.
@Suite("A cluster model answers whether a prompt-cache checkpoint applies", .serialized)
struct ClusterPromptCacheCheckpointProbeTests {

    /// The answers of a cluster model over a worker of the local model of `context`: first of a
    /// model connected alone, which asks its worker, then of a model that takes the place of
    /// the local model in `context`, as `loadClusterModelContext` puts it there.
    ///
    /// - Parameters:
    ///   - context: A context of the local model.
    ///   - worker: Makes a worker that runs the local model, one for each cluster model.
    /// - Returns: The two answers.
    private static func clusterAnswers(
        context: ModelContext, worker: () -> InProcessRemoteModelWorker
    ) throws -> [Bool] {
        let connected = try ClusterLanguageModel.connect(over: worker())
        let served = context.serving(through: try ClusterLanguageModel.connect(over: worker()))
        return [connected, served.model].map { PromptCacheCheckpoint.applies(to: $0) }
    }

    /// The ``RemoteModelOp/newCache(_:quantization:)`` ops `worker` ran.
    private static func newCacheCount(of worker: InProcessRemoteModelWorker) -> Int {
        worker.requests.filter { request in
            guard case .newCache = request.op else { return false }
            return true
        }.count
    }

    @Test("a cluster model over a hybrid Qwen 3.5 worker answers as the local model")
    func aHybridQwen35WorkerAnswersAsTheLocalModel() throws {
        let fixture = try Qwen35MTPFixture()
        let local = PromptCacheCheckpoint.applies(to: fixture.target)

        let answers = try Self.clusterAnswers(
            context: fixture.makeModelContext(), worker: { fixture.makeWorker() })

        #expect(answers == [local, local])
    }

    @Test("a cluster model over a hybrid qwen4_exp worker answers as the local model")
    func aHybridQwen4ExpWorkerAnswersAsTheLocalModel() async throws {
        let fixture = try await Qwen4ExpClusterFixture.make()
        let local = PromptCacheCheckpoint.applies(to: fixture.target)

        let answers = try Self.clusterAnswers(
            context: fixture.makeModelContext(), worker: { fixture.makeWorker() })

        #expect(answers == [local, local])
    }

    @Test("a cluster model over an attention-only worker answers as the local model")
    func anAttentionOnlyWorkerAnswersAsTheLocalModel() throws {
        let target = try Qwen35AttentionOnlyTarget.make()
        var context = try Qwen35MTPFixture().makeModelContext()
        context.model = target
        let local = PromptCacheCheckpoint.applies(to: target)

        let answers = try Self.clusterAnswers(
            context: context,
            worker: {
                InProcessRemoteModelWorker(
                    model: target, vocabularySize: Qwen35MTPFixture.vocabularySize)
            })

        #expect(answers == [local, local])
    }

    @Test("a cluster model that takes the place of the local model answers with no op")
    func aServedClusterModelAnswersWithNoNewCache() throws {
        let fixture = try Qwen35MTPFixture()
        let worker = fixture.makeWorker()
        let context = fixture.makeModelContext().serving(
            through: try ClusterLanguageModel.connect(over: worker))

        _ = PromptCacheCheckpoint.applies(to: context.model)

        #expect(Self.newCacheCount(of: worker) == 0)
    }

    @Test("a cluster model connected alone asks its worker one time")
    func aConnectedClusterModelAsksItsWorkerOneTime() throws {
        let worker = try Qwen35MTPFixture().makeWorker()
        let model = try ClusterLanguageModel.connect(over: worker)

        _ = PromptCacheCheckpoint.applies(to: model)
        _ = PromptCacheCheckpoint.applies(to: model)

        #expect(Self.newCacheCount(of: worker) == 1)
    }

    @Test("a cluster model learns the answer from the first cache it makes")
    func aClusterModelLearnsTheAnswerFromItsFirstCache() throws {
        let worker = try Qwen35MTPFixture().makeWorker()
        let model = try ClusterLanguageModel.connect(over: worker)
        let cache = try model.newCache(parameters: nil)

        _ = PromptCacheCheckpoint.applies(to: model)

        #expect(Self.newCacheCount(of: worker) == 1)
        withExtendedLifetime(cache) {}
    }
}
