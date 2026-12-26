// Copyright © 2026 Apple Inc.

import MLX
import MLXLMTestSupport

@testable import MLXLMCommon

/// Counts the Metal buffers that the caches of a session hold, on the calling thread alone.
///
/// A token stream ends before its generation task releases what it owns. A task keeps its value
/// until the runtime destroys it, and the value of an MTP generation holds the drafter's cache.
/// MLX keeps the compiled traces of a worker thread, with their buffers, until the thread exits,
/// some seconds after its last task. A count read after a stream thus moves with the scheduler.
/// This census runs the token loop of the streams on its own thread instead, through
/// ``SynchronousGenerationLoop``, so the caches and the traces are all that is left when a call
/// returns, and a count is exact.
///
/// The count is global to the process, so only an XCTest case, which runs alone, may use it.
struct SessionBufferCensus<Caches> {

    /// The calls of a short session: the prompt and one turn.
    private static var shortSessionCalls: Int { 2 }

    /// The calls of a long session.
    private static var longSessionCalls: Int { 12 }

    /// The model and the tokenizer of the calls.
    let context: ModelContext

    /// The tokens of the first call.
    let prompt: [Int]

    /// The tokens each later call feeds after the caches, as the next turn of a session.
    let turn: [Int]

    /// Makes the caches of a session.
    let makeCaches: () throws -> Caches

    /// Makes the iterator of one call, which feeds the input after the caches.
    let makeIterator: (LMInput, Caches) throws -> any TokenIteratorProtocol

    /// The buffers the caches of a short session hold, and those the caches of a long session
    /// hold.
    ///
    /// - Returns: The two counts, which are equal unless the caches gain buffers call by call.
    /// - Throws: The error of a cache or of an iterator.
    func buffersHeldByShortAndLongSessions() throws -> (short: Int, long: Int) {
        try MetalBufferCensus.countingEveryBuffer {
            (
                short: try buffersHeld(afterCalls: Self.shortSessionCalls),
                long: try buffersHeld(afterCalls: Self.longSessionCalls)
            )
        }
    }

    /// The buffers the caches of a session hold after `calls` calls: the live buffers with the
    /// caches, less the live buffers once the caches are released.
    ///
    /// The difference leaves out what the process keeps beside the caches, such as the compiled
    /// trace of each shape a call meets.
    private func buffersHeld(afterCalls calls: Int) throws -> Int {
        let withCaches = try liveBuffersWithCaches(afterCalls: calls)
        return withCaches - MetalBufferCensus.settledBufferCount
    }

    /// The live buffers after `calls` calls of a session, while its caches live.
    private func liveBuffersWithCaches(afterCalls calls: Int) throws -> Int {
        let caches = try makeCaches()
        for call in 0 ..< calls {
            try generate(call == 0 ? prompt : turn, after: caches)
        }
        return withExtendedLifetime(caches) { MetalBufferCensus.settledBufferCount }
    }

    /// Runs one call of `tokens` after `caches` to its end, on the calling thread.
    private func generate(_ tokens: [Int], after caches: Caches) throws {
        let input = LMInput(tokens: MLXArray(tokens.map(Int32.init)))
        _ = SynchronousGenerationLoop.run(
            promptTokenCount: tokens.count, modelConfiguration: context.configuration,
            tokenizer: context.tokenizer, iterator: try makeIterator(input, caches),
            didGenerate: { _, _ in .more })
    }
}
