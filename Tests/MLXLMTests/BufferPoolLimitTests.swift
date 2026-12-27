// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("Limit of the MLX buffer pool")
struct BufferPoolLimitTests {
    @Test(
        "a small Mac gives a twelfth of its working set, and no Mac gives more than 1 GiB",
        arguments: [(3, 256), (6, 512), (12, 1024), (24, 1024), (384, 1024)])
    func limitFollowsTheWorkingSet(workingSetGiB: Int, limitMiB: Int) {
        #expect(BufferPoolLimit.bytes(workingSetBytes: workingSetGiB << 30) == limitMiB << 20)
    }

    /// The body runs in a process of its own, because the limit holds for the whole process.
    @Test("the limit of this Mac is set one time, and a later limit of the host stays")
    func limitIsSetOneTime() async {
        await #expect(processExitsWith: .success) {
            let workingSet = try #require(recommendedWorkingSetBytes())
            BufferPoolLimit.applyOnce()
            #expect(Memory.cacheLimit == BufferPoolLimit.bytes(workingSetBytes: workingSet))

            Memory.cacheLimit = 1 << 20
            BufferPoolLimit.applyOnce()
            #expect(Memory.cacheLimit == 1 << 20)
        }
    }
}
