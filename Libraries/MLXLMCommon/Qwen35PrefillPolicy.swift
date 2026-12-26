// Copyright © 2026 Apple Inc.

import Foundation

/// The prefill step of the Qwen 3.5 family when the caller sets none, which the text models of
/// `MLXLLM` and the vision-language model of `MLXVLM` share.
///
/// The models give it as their ``LanguageModel/defaultPrefillStepSize``, thus the feeds of a
/// prompt cache up to a checkpoint (see `PromptCacheCheckpoint`) take it too. The step does not
/// move a checkpoint of the hybrid caches: each feed ends at a message boundary, never at a
/// prefill chunk boundary.
package enum Qwen35PrefillPolicy {

    /// The step of a mixture of experts: the prefill chunk of mlx-vlm and mlx-lm.
    ///
    /// A long step gives each expert enough rows to fill its matmul tiles. Qwen4-35B-A3B
    /// prefills 8k tokens on an M5 Ultra at 5916 tokens a second in steps of 2048, at 5059 in
    /// steps of 1024 and at 4174 in steps of 512.
    package static let expertsStepSize = 2048

    /// The prefill step of a model.
    ///
    /// A dense model reads its prompt as fast in steps of ``PrefillParameters/defaultStepSize``
    /// as in longer ones, for less memory: Qwen3.8-27B holds 1.4 GiB less at its peak than in
    /// steps of 2048, on an M5 Ultra and on an M3 Ultra.
    ///
    /// - Parameter experts: The routed experts of each layer, or 0 for a dense model.
    package static func stepSize(experts: Int) -> Int {
        experts > 0 ? expertsStepSize : PrefillParameters.defaultStepSize
    }
}
