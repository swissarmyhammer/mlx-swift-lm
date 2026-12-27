// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// The MLX errors of one generation.
///
/// An MLX operation cannot throw. It reports its error to a handler, and without a handler it ends
/// the process. Inside a scope the first error is kept: the generation stops at the next token, and
/// the owner of the scope throws the error as the outcome of the reply.
///
/// The scope is task-local, thus it covers the prefill, the token loop on its worker, the drafting
/// and the evaluations of the tasks that start inside it. A detached task and a dispatch queue need
/// a scope of their own.
///
/// After an error the arrays, the KV caches and the drafter state of the generation can be half
/// written. The owner of the scope drops them.
package final class MLXFailureScope: @unchecked Sendable {

    @TaskLocal private static var current: MLXFailureScope?

    private let lock = NSLock()
    private var firstError: MLXError?

    /// The first MLX error of the current scope, or `nil`.
    package static var failure: MLXError? {
        current.flatMap { scope in scope.lock.withLock { scope.firstError } }
    }

    /// Throws the first MLX error of the current scope, if there is one.
    package static func check() throws {
        if let failure { throw failure }
    }

    /// Keeps the first error. Later ones are mostly its consequences.
    private func record(_ message: String) {
        lock.withLock { firstError = firstError ?? .caught(message) }
    }

    /// Runs `body` in the current scope, or in a new one when there is none.
    ///
    /// For a body that states the error itself, such as a token loop: this method does not throw
    /// it.
    static func enter<R>(_ body: () -> R) -> R {
        guard current == nil else { return body() }
        let scope = MLXFailureScope()
        return withErrorHandler({ scope.record($0) }) { $current.withValue(scope, operation: body) }
    }

    /// Runs `body` in the current scope, or in a new one when there is none, and throws an MLX
    /// error in place of the outcome of `body`.
    package static func run<R>(_ body: () throws -> R) throws -> R {
        try enter {
            let outcome = Result(catching: body)
            return failure.map { .failure($0) } ?? outcome
        }.get()
    }

    /// Runs `body` in a new scope, and throws an MLX error in place of the outcome of `body`.
    package static func run<R>(_ body: () async throws -> R) async throws -> R {
        let scope = MLXFailureScope()
        return try await withErrorHandler({ scope.record($0) }) {
            try await $current.withValue(scope) {
                do {
                    let result = try await body()
                    try check()
                    return result
                } catch {
                    throw failure ?? error
                }
            }
        }
    }
}
