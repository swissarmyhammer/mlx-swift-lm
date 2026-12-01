// Copyright © 2026 Apple Inc.

// The compiled decode schedule of `qwen4_exp`: the decode step of the model as compiled
// segments, split at the KV write of each full-attention layer, as Qwen 3.5 runs its step
// (`CompiledDecodeSchedule`). A `qwen4_exp` layer reads its cache slots differently from a
// Qwen 3.5 layer — the hyper-connection streams, the PLE slots and token ids of a linear layer,
// and the indexer of a full-attention layer — so this schedule keeps the segment layout of
// ``CompiledDecodeSegment`` and the trace cache of ``CompiledDecodeSegmentCache``, and runs
// its own segment bodies and its own attention step.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The segments of a `qwen4_exp` decode step, and the runner that steps the caches of the model
/// through them.
///
/// Each segment runs, in one compiled trace, the tail of the full-attention layer before it,
/// its linear layers with their cache slots passed in and out, and the head of the
/// full-attention layer after it. Between two segments the runner runs the attention of that
/// layer over its cache: RoPE, the indexer, the KV write and the attention, which no trace can
/// hold because the cache grows at each token. The last segment ends with the final mixer of the
/// streams.
struct Qwen4ExpDecodeSchedule: Sendable {

    /// The segments of a step, in order.
    let segments: [CompiledDecodeSegment]

    /// The cache slots of each decoder layer: two or four for a linear layer, none for a
    /// full-attention layer.
    let slotCounts: [Int]

    /// The places of the leading arguments of a segment.
    enum Argument {
        /// The streams, or for the first segment the token ids it embeds.
        static let carry = 0
        /// The token ids, for the PLE.
        static let ids = 1
        /// The inject scales of the attention tail a segment opens with.
        static let inject = 2
        /// The output of the heads over the cache, of that tail.
        static let attention = 3
        /// The output gate of that tail.
        static let gate = 4
        /// The first slot of a segment that opens without an attention tail.
        static let firstSlot = 2
        /// The first slot of a segment that opens with an attention tail.
        static let firstSlotAfterTail = 5
    }

    /// The places of the outputs of an attention head among the outputs of a segment, after
    /// its streams and its slots.
    enum HeadOutput {
        /// The inject scales of the attention output.
        static let inject = 0
        /// The normed queries before RoPE.
        static let queries = 1
        /// The output gate.
        static let gate = 2
        /// The normed keys before RoPE.
        static let keys = 3
        /// The values.
        static let values = 4
        /// The indexer projection.
        static let indexer = 5
    }

    /// The schedule of `layers`.
    ///
    /// - Parameter layers: The decoder layers of the model, in order.
    init(layers: [Qwen4ExpDecoderLayer]) {
        segments = CompiledDecodeSegment.schedule(
            linearLayers: layers.map { $0.kind == .linearAttention })
        slotCounts = layers.map(\.slotCount)
    }

    /// The caches a step reads and writes, segment by segment.
    struct Caches {
        /// For each segment, the cache of each of its linear layers.
        let linear: [[ArraysCache]]
        /// For each segment, the cache of the attention layer it closes with, or `nil`.
        let attention: [CacheList?]
    }

    /// The caches of a decode step over `ids`, or `nil` when the step takes the general path:
    /// a step of more than one token, a cache list that does not hold one cache for each layer,
    /// a linear cache without every slot (a first token) or with a batch mask, or an attention
    /// cache that needs a mask or does not fit (``fitsCompiledDecodeSchedule(_:)``).
    ///
    /// Cache kinds can change mid-generation, so a model asks again on every step.
    ///
    /// - Parameters:
    ///   - cache: The cache of each decoder layer.
    ///   - ids: The token ids of the step, `[B, S]`.
    /// - Returns: The caches of the step, or `nil`.
    func caches(_ cache: [KVCache], ids: MLXArray) -> Caches? {
        guard ids.dim(1) == GatedDeltaDecodeKernel.decodeTokens, cache.count == slotCounts.count
        else { return nil }
        let linear = segments.map { segment in
            segment.linearLayers.compactMap { linearCache(cache[$0], layer: $0, ids: ids) }
        }
        let attention = segments.map { segment in
            segment.attentionPreLayer.flatMap { attentionCache(cache[$0], ids: ids) }
        }
        let linearFit = zip(segments, linear).allSatisfy {
            $0.linearLayers.count == $1.count
        }
        let attentionFit = zip(segments, attention).allSatisfy {
            ($0.attentionPreLayer == nil) == ($1 == nil)
        }
        guard linearFit, attentionFit else { return nil }
        return Caches(linear: linear, attention: attention)
    }

    /// The cache of linear layer `layer` when it holds every slot and no batch mask.
    private func linearCache(_ cache: KVCache, layer: Int, ids: MLXArray) -> ArraysCache? {
        guard let cache = cache as? ArraysCache, cache.makeMask(N: ids.dim(1)) == nil,
            (0 ..< slotCounts[layer]).allSatisfy({ cache[$0] != nil })
        else { return nil }
        return cache
    }

    /// The cache of a full-attention layer when its children fit the schedule and the step
    /// needs no attention mask.
    private func attentionCache(_ cache: KVCache, ids: MLXArray) -> CacheList? {
        guard let list = cache as? CacheList,
            [Qwen4ExpAttentionCacheChild.attention, Qwen4ExpAttentionCacheChild.indexer]
                .allSatisfy({ fitsCompiledDecodeSchedule(list[$0]) }),
            case .none = createAttentionMask(
                h: ids, cache: list[Qwen4ExpAttentionCacheChild.attention])
        else { return nil }
        return list
    }

    /// Runs the segments of a step in order: each linear layer writes its slots into its cache
    /// and advances it by the token, and each full-attention layer runs `attention` between two
    /// segments.
    ///
    /// - Parameters:
    ///   - ids: The token ids of the step, `[B, 1]`.
    ///   - caches: The caches of the step, from ``caches(_:ids:)``.
    ///   - runSegment: Runs segment `index` over its flat argument list.
    ///   - attention: Runs the attention of a full-attention layer over its cache, and gives
    ///     back the output of its heads.
    /// - Returns: The streams after the last layer, and their mix.
    func run(
        _ ids: MLXArray, caches: Caches, segment runSegment: (Int, [MLXArray]) -> [MLXArray],
        attention: (Int, CacheList, Qwen4ExpAttentionProjections) -> MLXArray
    ) -> (streams: MLXArray, merged: MLXArray) {
        var carry = ids
        var pendingTail: [MLXArray] = []
        var outputs: [MLXArray] = []
        for (index, segment) in segments.enumerated() {
            let linear = Array(zip(segment.linearLayers, caches.linear[index]))
            let slots = linear.flatMap { layer, cache in
                (0 ..< slotCounts[layer]).compactMap { cache[$0] }
            }
            outputs = runSegment(index, [carry, ids] + pendingTail + slots)
            carry = outputs[Argument.carry]
            var position = Argument.carry + 1
            for (layer, cache) in linear {
                for slot in 0 ..< slotCounts[layer] {
                    cache[slot] = outputs[position + slot]
                }
                position += slotCounts[layer]
                cache.advance(GatedDeltaDecodeKernel.decodeTokens)
            }
            pendingTail = []
            if let layer = segment.attentionPreLayer, let cache = caches.attention[index] {
                let head = Array(outputs[position...])
                let projections = Qwen4ExpAttentionProjections(
                    queries: head[HeadOutput.queries], gate: head[HeadOutput.gate],
                    keys: head[HeadOutput.keys], values: head[HeadOutput.values],
                    indexer: head[HeadOutput.indexer])
                pendingTail = [
                    head[HeadOutput.inject], attention(layer, cache, projections),
                    projections.gate,
                ]
            }
        }
        guard let merged = outputs.last else {
            preconditionFailure("a decode schedule has at least one segment")
        }
        return (carry, merged)
    }
}

extension Qwen4ExpModelInner {

    /// Runs segment `index` of a decode step, as the body of its trace.
    ///
    /// In: ``Qwen4ExpDecodeSchedule/Argument``, then the slots of each linear layer. Out: the
    /// streams, the slots of each linear layer after the token, then the
    /// ``Qwen4ExpDecodeSchedule/HeadOutput`` arrays of a segment that closes with an attention
    /// head, or the mix of the streams for the last segment.
    ///
    /// - Parameters:
    ///   - index: The segment.
    ///   - arguments: The flat argument list.
    /// - Returns: The flat output list.
    func decodeSegmentBody(at index: Int, _ arguments: [MLXArray]) -> [MLXArray] {
        typealias Argument = Qwen4ExpDecodeSchedule.Argument
        let segment = decodeSchedule.segments[index]
        let ids = arguments[Argument.ids]
        let carry = arguments[Argument.carry]
        // Each block output stays pending until the `hc_norm` after it injects it.
        var hyper = Qwen4ExpHyperStreams(
            index == 0 ? tiled(embedTokens(carry), repetitions: [1, 1, streamCount]) : carry)
        var position = Argument.firstSlot
        if let tail = segment.attentionPostLayer {
            hyper = layers[tail].attentionTail(
                hyper.streams, inject: arguments[Argument.inject],
                attention: arguments[Argument.attention], gate: arguments[Argument.gate])
            position = Argument.firstSlotAfterTail
        }
        var slots: [MLXArray] = []
        for layer in segment.linearLayers {
            let count = decodeSchedule.slotCounts[layer]
            let step = layers[layer].linearDecodeBody(
                hyper, ids: ids, slots: Array(arguments[position ..< position + count]))
            hyper = step.hyper
            slots += step.slots
            position += count
        }
        guard let head = segment.attentionPreLayer else {
            let (streams, normed) = hyper.normed(by: hyperConnectionMixer.hcNorm)
            return [streams] + slots + [hyperConnectionMixer.mixed(normed: normed)]
        }
        let (streams, inject, projections) = layers[head].attentionHead(hyper)
        return [streams] + slots + [
            inject, projections.queries, projections.gate, projections.keys,
            projections.values, projections.indexer,
        ]
    }

    /// The compile state of segment `index`: the layers it runs with their fused projections,
    /// the embedding of the first segment and the final mixer of the last.
    ///
    /// - Parameters:
    ///   - index: The segment.
    ///   - trace: The traces that read this state.
    /// - Returns: The modules whose weights the segment reads.
    func decodeSegmentTraceState(at index: Int, of trace: any CompiledTraceInvalidating)
        -> [Module]
    {
        let segments = decodeSchedule.segments
        var modules: [Module] = segments[index].layerIndices.flatMap {
            [layers[$0] as Module] + layers[$0].fusedProjectionTraceState(of: trace)
        }
        if index == segments.indices.first {
            modules.append(embedTokens)
        }
        if index == segments.indices.last {
            modules.append(hyperConnectionMixer)
        }
        return modules
    }

    /// One decode step through the compiled segments, or `nil` when the step takes the general
    /// path; see ``Qwen4ExpDecodeSchedule/caches(_:ids:)``.
    ///
    /// - Parameters:
    ///   - ids: The token ids of the step.
    ///   - cache: The cache of each layer.
    /// - Returns: The streams after the last layer and their mix, or `nil`.
    func compiledDecodeStep(_ ids: MLXArray, cache: [KVCache]) -> (
        streams: MLXArray, merged: MLXArray
    )? {
        guard !training, let caches = decodeSchedule.caches(cache, ids: ids) else { return nil }
        return decodeSchedule.run(
            ids, caches: caches,
            segment: { index, arguments in compiledSegments(self, at: index, arguments) },
            attention: { layer, cache, projections in
                guard let attention = layers[layer].selfAttn else {
                    preconditionFailure("only a full-attention layer has an attention")
                }
                return attention.attend(projections, mask: .none, cache: cache)
            })
    }

    /// The compiled segment traces of a decode step that have run.
    var compiledDecodeSegmentCount: Int { compiledSegments.compiledCount }
}
