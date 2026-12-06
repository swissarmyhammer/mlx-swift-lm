// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon
import MLXLMTestSupport
import MLXNN
import XCTest

@testable import MLXLMCommon

private final class AdapterLifecycleModel: Module, LanguageModel, KVCacheDimensionProvider {
    /// The width of the identity projection of the fixture, and of its replacement.
    static let projectionWidth = 2

    @ModuleInfo(key: "projection") var projection: Linear

    let kvHeads: [Int] = []
    var kvCacheStart: KVCacheStart { .deferred }
    private(set) var preparationCount = 0

    override init() {
        _projection.wrappedValue = Linear(weight: MLXArray.eye(Self.projectionWidth))
        super.init()
    }

    func prepare() throws {
        preparationCount += 1
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        projection(inputs)
    }
}

private struct ReplacingModelAdapter: ModelAdapter {
    enum ExpectedFailure: Error { case load }

    let failWhileLoading: Bool

    init(failWhileLoading: Bool = false) {
        self.failWhileLoading = failWhileLoading
    }

    func load(into model: LanguageModel) throws {
        guard let model = model as? AdapterLifecycleModel else {
            throw ModelAdapterError.incompatibleModelType
        }
        try replaceProjection(in: model)
        if failWhileLoading {
            throw ExpectedFailure.load
        }
    }

    func fuse(with model: LanguageModel) throws {
        try load(into: model)
    }

    func unload(from model: LanguageModel) {
        guard let model = model as? AdapterLifecycleModel else { return }
        do {
            try replaceProjection(in: model)
        } catch {
            XCTFail("adapter test fixture could not restore its projection: \(error)")
        }
    }

    private func replaceProjection(in model: AdapterLifecycleModel) throws {
        try model.replaceChildren([
            "projection": Linear(weight: MLXArray.eye(AdapterLifecycleModel.projectionWidth))
        ])
    }
}

final class ModelAdapterLifecycleTests: XCTestCase {
    /// The preparations the model has run after each topology boundary: one per boundary.
    private enum PreparationCount {
        static let afterLoad = 1
        static let afterFuse = 2
        static let afterUnload = 3
        static let insidePerform = 4
        static let afterPerform = 5
        static let afterFailedLoad = 1
    }

    func testConvenienceOperationsPrepareExactlyOncePerTopologyBoundary() throws {
        let model = AdapterLifecycleModel()
        let adapter = ReplacingModelAdapter()

        try model.load(adapter: adapter)
        XCTAssertEqual(model.preparationCount, PreparationCount.afterLoad)

        try model.fuse(with: adapter)
        XCTAssertEqual(model.preparationCount, PreparationCount.afterFuse)

        model.unload(adapter: adapter)
        XCTAssertEqual(model.preparationCount, PreparationCount.afterUnload)

        try model.perform(with: adapter) {
            XCTAssertEqual(model.preparationCount, PreparationCount.insidePerform)
        }
        XCTAssertEqual(model.preparationCount, PreparationCount.afterPerform)
    }

    func testThrowingAdapterStillPreparesPartiallyMutatedModel() {
        let model = AdapterLifecycleModel()
        let adapter = ReplacingModelAdapter(failWhileLoading: true)

        XCTAssertThrowsError(try model.load(adapter: adapter))
        XCTAssertEqual(model.preparationCount, PreparationCount.afterFailedLoad)
    }
}
