// Copyright © 2026 Apple Inc.

import MLX
import MLXLMTestSupport

@testable import MLXLMCommon

/// A plain cache that also keeps state no token reads.
final class UnreadStateCache: KVCacheSimple {
    let unread = UnreadCacheState()

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        unread.add(keys)
        return super.update(keys: keys, values: values)
    }

    override var evaluationState: [MLXArray] {
        super.evaluationState + [unread.array]
    }

    override func innerState() -> [MLXArray] {
        super.innerState() + [unread.array]
    }
}
