// Copyright © 2026 Apple Inc.

import MLX

/// The most bytes of freed buffers that MLX keeps for reuse in a process that serves models.
///
/// MLX has one buffer pool for each process, and its own limit is the whole working set. The
/// arrays of a prefill step come from the pool of the step before, which makes a long prompt fast,
/// but the pool also takes each KV cache that a session releases. Thus the limit follows the
/// memory of the Mac and not the models: every model of the process shares the pool.
///
/// No load applies the limit, because the pool belongs to the host. A process that serves models
/// calls ``applyOnce()`` before its first load, and counts ``bytes(workingSetBytes:)`` in its
/// memory budget.
public enum BufferPoolLimit {
    /// The part of the working set that the pool takes on a small Mac: one twelfth.
    private static let workingSetDivisor = 12

    /// The most bytes of the pool on any Mac. A larger pool made no decode faster, and no prefill
    /// of 8K or 32K tokens by 1% (Qwen4 35B-A3B oQ4e and Qwen3.5 9B on an M5 Ultra).
    private static let ceiling = 1 << 30

    /// The limit on a Mac.
    ///
    /// - Parameter workingSetBytes: The working set that Metal recommends for the Mac.
    /// - Returns: The bytes.
    public static func bytes(workingSetBytes: Int) -> Int {
        min(workingSetBytes / workingSetDivisor, ceiling)
    }

    /// Sets the limit of this process, one time. A later value of `Memory.cacheLimit` stays, and
    /// so does the limit of MLX where Metal recommends no working set.
    public static func applyOnce() {
        _ = applied
    }

    private static let applied: Void = {
        guard let workingSet = recommendedWorkingSetBytes() else { return }
        Memory.cacheLimit = bytes(workingSetBytes: workingSet)
    }()
}
