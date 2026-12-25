// Copyright © 2026 Apple Inc.

import MLX
import Testing

/// Gives each test case a random state of its own.
///
/// Swift Testing runs suites side by side, and `MLXRandom.seed` seeds one state for the whole
/// process. A test of another suite can then draw between the seed and a draw of this test,
/// which gives the test other data at some runs. In a suite with this trait, the draws come
/// from the state of the test case, and ``seed(_:)`` seeds that state.
struct OwnRandomState: SuiteTrait, TestTrait, TestScoping {
    /// The random state of the current test case.
    @TaskLocal private static var current: MLXRandom.RandomState?

    var isRecursive: Bool { true }

    func provideScope(
        for test: Test, testCase: Test.Case?, performing function: @Sendable () async throws -> Void
    ) async throws {
        let state = MLXRandom.RandomState(seed: 0)
        try await Self.$current.withValue(state) {
            try await withRandomState(state) { try await function() }
        }
    }

    /// Seeds the random state of the current test case.
    static func seed(_ seed: UInt64) {
        guard let current else {
            preconditionFailure("the suite does not have the trait .ownRandomState")
        }
        current.seed(seed)
    }
}

extension Trait where Self == OwnRandomState {
    /// Gives each test case a random state of its own.
    static var ownRandomState: Self { OwnRandomState() }
}
