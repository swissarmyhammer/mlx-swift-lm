// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// The MLX errors of one call: a generation, an embedding, a rerank, a decision or a load.
///
/// An MLX operation cannot throw. It reports its error to a handler, and without a handler it ends
/// the process. Inside a scope the first error is kept: the generation stops at the next token, and
/// the owner of the scope throws the error as the outcome of the reply.
///
/// The scope is task-local, thus it covers the prefill, the token loop on its worker, the drafting
/// and the evaluations of the tasks that start inside it. A detached task and a dispatch queue need
/// a scope of their own.
///
/// Between the failure and the throw the code goes on with arrays that have no contents; see
/// `MLXArray`. Calls that cannot throw have no scope, so an MLX error there ends the process:
/// `update(_:)` and `evict(_:)` of a container, and a direct call of a model. The public
/// `withError(_:)` of MLX gives such a call a scope for its operations, but
/// ``preconditionOnResults(_:_:file:line:)`` asks this scope alone.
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

/// A `precondition` on arrays that MLX operations made: their shape, their type, or a number taken
/// from them.
///
/// After an operation failed the arrays state the shape of an array with no contents, so a false
/// `condition` tells nothing then: the code goes on to the place where the scope throws the error.
package func preconditionOnResults(
    _ condition: @autoclosure () -> Bool, _ message: @autoclosure () -> String = "",
    file: StaticString = #file, line: UInt = #line
) {
    precondition(
        condition() || MLXFailureScope.failure != nil, message(), file: file, line: line)
}

extension MLXArray {
    /// The values of an array that holds `count` of them.
    ///
    /// The result of a failed operation reads as one zero. Zeros fill up to `count` then, so the
    /// code can index the values on its way to the place where the scope throws the error.
    package func asArray<T: HasDType & ExpressibleByIntegerLiteral>(
        _ type: T.Type, count: Int
    ) -> [T] {
        let values = asArray(type)
        preconditionOnResults(values.count == count, "\(values.count) values, not \(count)")
        return values.count == count
            ? values : Array((values + repeatElement(0, count: count)).prefix(count))
    }
}
