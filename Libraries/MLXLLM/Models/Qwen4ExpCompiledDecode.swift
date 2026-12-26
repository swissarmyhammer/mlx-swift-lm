// Copyright © 2026 Apple Inc.

// The compiled decode schedule of `qwen4_exp`: the decode step and the speculative verify of the
// model as compiled segments, split at the KV write of each full-attention layer, as Qwen 3.5
// runs its step and its verify (`CompiledDecodeSchedule`). A `qwen4_exp` layer reads its cache
// slots differently from a Qwen 3.5 layer — the hyper-connection streams, the PLE slots and token
// ids of a linear layer, and the indexer of a full-attention layer — so this schedule keeps the
// segment layout of ``CompiledDecodeSegment`` and the trace caches of
// ``KeyedCompiledDecodeSegmentCaches``, and runs its own segment bodies and its own attention
// step.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The static shape of a compiled `qwen4_exp` step. Each shape traces a schedule of its own.
struct Qwen4ExpStepShape: Hashable, Sendable {
    /// The shape of a verify, or `nil` for a decode step of one token.
    let verify: CompiledVerifyShape?

    /// The decoder layers whose features the step gives, for a draft that reads them (DFlash 2).
    ///
    /// The feature of a layer is the output of the hyper connection that reads its streams: the
    /// token mixer input of the layer after it, or the final mix for the last layer.
    let taps: [Int]

    /// The layers whose token mixer inputs are the features of `taps`, in the order of `taps`:
    /// the layer count stands for the final mix.
    static func mixerLayers(of taps: [Int]) -> [Int] { taps.map { $0 + 1 } }

    /// The layers of `segment` whose token mixer inputs are features of the step.
    func mixerLayers(in segment: CompiledDecodeSegment) -> [Int] {
        Self.mixerLayers(of: taps).filter {
            segment.linearLayers.contains($0) || segment.attentionPreLayer == $0
        }
    }
}

/// What a forward pass of ``Qwen4ExpModelInner`` gives.
struct Qwen4ExpStepOutput {
    /// The streams after the last decoder layer, `[B, S, streamCount * hiddenSize]`.
    let streams: MLXArray

    /// The mix of ``streams``, `[B, S, hiddenSize]`, when the pass made it.
    let merged: MLXArray?

    /// The feature of each tapped layer, `[B, S, hiddenSize]`; see ``Qwen4ExpStepShape/taps``.
    let features: [MLXArray]
}

/// The segments of a `qwen4_exp` decode step or speculative verify, and the runner that steps
/// the caches of the model through them.
///
/// Each segment runs, in one compiled trace, the tail of the full-attention layer before it,
/// its linear layers with their cache slots passed in and out, and the head of the
/// full-attention layer after it, RoPE included: the runner passes the RoPE offsets of the head
/// in as an argument, so the trace holds as the offset moves. Between two segments the runner
/// runs the attention of that layer over its cache: the indexer, the KV write and the
/// attention, which no trace can hold because the cache grows at each token. The last segment
/// ends with the final mixer of the streams.
///
/// A verify of a ``CompiledVerifyShape`` runs the same segments over all of its tokens, in a
/// trace of its own; each linear layer then also gives back what a rollback of its rejected
/// tokens restores, which the runner keeps in its `MambaCache`.
struct Qwen4ExpDecodeSchedule: Sendable {

    /// The segments of a step, in order.
    let segments: [CompiledDecodeSegment]

    /// The cache slots of each decoder layer: two or four for a linear layer, none for a
    /// full-attention layer.
    let slotCounts: [Int]

    /// The places of the leading arguments of a segment. A segment that closes with an attention
    /// head takes the RoPE offsets of that head last, after its slots: `[B]` int32, the offset
    /// of the attention cache of the head (``ropeOffsets(of:rows:)``).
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
        /// The normed queries after RoPE.
        static let queries = 1
        /// The output gate.
        static let gate = 2
        /// The normed keys after RoPE.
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

    /// The caches of a decode step or of a verify of `verify` over `ids`, or `nil` when the step
    /// takes the general path: a step of other tokens than the shape holds, a cache list that
    /// does not hold one cache for each layer, a linear cache without every slot (a first
    /// token), with a batch mask or, for a verify, without rollback slots (not a `MambaCache`),
    /// or an attention cache that does not fit (``fitsCompiledDecodeSchedule(_:)``) or, for a
    /// decode step, needs a mask.
    ///
    /// Cache kinds can change mid-generation, so a model asks again on every step.
    ///
    /// - Parameters:
    ///   - cache: The cache of each decoder layer.
    ///   - ids: The token ids of the step, `[B, S]`.
    ///   - verify: The shape of a verify, or `nil` for a decode step.
    /// - Returns: The caches of the step, or `nil`.
    func caches(_ cache: [KVCache], ids: MLXArray, verify: CompiledVerifyShape?) -> Caches? {
        guard ids.dim(1) == Self.tokens(of: verify), cache.count == slotCounts.count
        else { return nil }
        let linear = segments.map { segment in
            segment.linearLayers.compactMap {
                linearCache(cache[$0], layer: $0, ids: ids, verify: verify)
            }
        }
        let attention = segments.map { segment in
            segment.attentionPreLayer.flatMap {
                attentionCache(cache[$0], ids: ids, verify: verify)
            }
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

    /// The tokens of a step: one for a decode step, the tokens of the shape for a verify.
    ///
    /// - Parameter verify: The shape of a verify, or `nil` for a decode step.
    /// - Returns: The tokens of the step.
    static func tokens(of verify: CompiledVerifyShape?) -> Int {
        verify?.tokens ?? GatedDeltaDecodeKernel.decodeTokens
    }

    /// The cache of linear layer `layer` when it holds every slot and no batch mask, and for a
    /// verify keeps rollback slots.
    private func linearCache(
        _ cache: KVCache, layer: Int, ids: MLXArray, verify: CompiledVerifyShape?
    ) -> ArraysCache? {
        guard let cache = cache as? ArraysCache, verify == nil || cache is MambaCache,
            cache.makeMask(N: ids.dim(1)) == nil,
            (0 ..< slotCounts[layer]).allSatisfy({ cache[$0] != nil })
        else { return nil }
        return cache
    }

    /// The cache of a full-attention layer when its children fit the schedule and, for a
    /// decode step, the step needs no attention mask. A verify takes the mask of
    /// ``attentionMask(_:ids:)``.
    private func attentionCache(_ cache: KVCache, ids: MLXArray, verify: CompiledVerifyShape?)
        -> CacheList?
    {
        guard let list = cache as? CacheList,
            [Qwen4ExpAttentionCacheChild.attention, Qwen4ExpAttentionCacheChild.indexer]
                .allSatisfy({ fitsCompiledDecodeSchedule(list[$0]) })
        else { return nil }
        guard verify == nil else { return list }
        guard
            case .none = createAttentionMask(
                h: ids, cache: list[Qwen4ExpAttentionCacheChild.attention])
        else { return nil }
        return list
    }

    /// The attention mask of a step over `ids`, the same for each full-attention layer, as the
    /// general path makes it: the mask the attention cache of the first full-attention layer
    /// makes, or `.none` for a model with no such layer.
    ///
    /// - Parameters:
    ///   - caches: The caches of the step, from ``caches(_:ids:verify:)``.
    ///   - ids: The token ids of the step, `[B, S]`.
    /// - Returns: The mask mode of the step.
    func attentionMask(_ caches: Caches, ids: MLXArray)
        -> MLXFast.ScaledDotProductAttentionMaskMode
    {
        caches.attention.lazy.compactMap { $0 }.first.map {
            createAttentionMask(h: ids, cache: $0[Qwen4ExpAttentionCacheChild.attention])
        } ?? .none
    }

    /// The outputs of linear layer `layer` in a segment: its slots and, for a verify, its
    /// rollback arrays: the snapshot slots, then one window for each slot past the two of the
    /// gated delta net.
    private func outputCount(ofLayer layer: Int, verify: CompiledVerifyShape?) -> Int {
        guard verify != nil else { return slotCounts[layer] }
        let windows = slotCounts[layer] - Qwen4ExpGatedDeltaNet.cacheSlotCount
        return slotCounts[layer] + GatedDeltaDecodeKernel.Snapshots.traceArrayCount + windows
    }

    /// Writes what linear layer `layer` gave back into its cache: its slots, then, for a verify,
    /// the windows of its PLE slots and the snapshot slots of its gated delta net, as the
    /// general path of the layer saves them. The cache advances by the tokens of the step.
    ///
    /// - Parameters:
    ///   - outputs: The outputs of the layer, ``outputCount(ofLayer:verify:)`` of them.
    ///   - layer: The decoder layer.
    ///   - cache: The cache of the layer.
    ///   - verify: The shape of a verify, or `nil` for a decode step.
    private func commit(
        _ outputs: ArraySlice<MLXArray>, layer: Int, to cache: ArraysCache,
        verify: CompiledVerifyShape?
    ) {
        let slots = outputs.prefix(slotCounts[layer])
        for (slot, state) in slots.enumerated() {
            cache[slot] = state
        }
        if let verify {
            keepRollback(outputs.dropFirst(slots.count), of: cache, verify: verify)
        }
        cache.advance(Self.tokens(of: verify))
    }

    /// Keeps the rollback arrays of a linear layer in its cache, before the cache advances: the
    /// window of each PLE slot (``MambaCache/saveSpeculativeWindow(_:ofSlot:stateRows:)``),
    /// then the snapshot slots of the gated delta net, which take the windows.
    ///
    /// - Parameters:
    ///   - rollback: The snapshot slots of ``GatedDeltaDecodeKernel/Snapshots/traceArrays``,
    ///     then one window for each PLE slot, in slot order.
    ///   - cache: The cache of the layer.
    ///   - verify: The shape of the verify.
    private func keepRollback(
        _ rollback: ArraySlice<MLXArray>, of cache: ArraysCache, verify: CompiledVerifyShape
    ) {
        guard let cache = cache as? MambaCache else {
            preconditionFailure("a verify that keeps snapshots runs over a MambaCache")
        }
        let snapshots = rollback.prefix(GatedDeltaDecodeKernel.Snapshots.traceArrayCount)
        let windows = rollback.dropFirst(snapshots.count)
        // A window holds the state of its slot, then one row per token of the verify.
        for (slot, window) in zip(Qwen4ExpGatedDeltaNet.cacheSlotCount..., windows) {
            cache.saveSpeculativeWindow(
                window, ofSlot: slot, stateRows: window.dim(1) - verify.tokens)
        }
        cache.saveSpeculativeSnapshots(
            GatedDeltaDecodeKernel.Snapshots(traceArrays: Array(snapshots)))
    }

    /// The RoPE offsets of the head of the full-attention layer whose cache is `cache`: the
    /// position of the first token of the step in each row, the offset of the attention cache.
    ///
    /// - Parameters:
    ///   - cache: The cache of the full-attention layer.
    ///   - rows: The rows of the batch.
    /// - Returns: The offsets, `[rows]` int32.
    static func ropeOffsets(of cache: CacheList, rows: Int) -> MLXArray {
        let offset = Int32(cache[Qwen4ExpAttentionCacheChild.attention].offset)
        return MLXArray(Array(repeating: offset, count: rows))
    }

    /// Runs the segments of a step in order: each linear layer writes its slots (and for a
    /// verify its rollback arrays) into its cache and advances it by the tokens, and each
    /// full-attention layer runs `attention` between two segments over the projections its
    /// head rotated.
    ///
    /// - Parameters:
    ///   - ids: The token ids of the step, `[B, S]`.
    ///   - caches: The caches of the step, from ``caches(_:ids:verify:)``.
    ///   - shape: The shape of the step.
    ///   - runSegment: Runs segment `index` over its flat argument list.
    ///   - attention: Runs the attention of a full-attention layer over its cache, from the
    ///     projections after RoPE, and gives back the output of its heads.
    /// - Returns: The streams after the last layer, their mix, and the features of the taps.
    func run(
        _ ids: MLXArray, caches: Caches, shape: Qwen4ExpStepShape,
        segment runSegment: (Int, [MLXArray]) -> [MLXArray],
        attention: (Int, CacheList, Qwen4ExpAttentionProjections) -> MLXArray
    ) -> Qwen4ExpStepOutput {
        var carry = ids
        var mixerInputs: [Int: MLXArray] = [:]
        var pendingTail: [MLXArray] = []
        var outputs: [MLXArray] = []
        for (index, segment) in segments.enumerated() {
            let linear = Array(zip(segment.linearLayers, caches.linear[index]))
            let slots = linear.flatMap { layer, cache in
                (0 ..< slotCounts[layer]).compactMap { cache[$0] }
            }
            let headOffsets =
                caches.attention[index].map { [Self.ropeOffsets(of: $0, rows: ids.dim(0))] }
                ?? []
            outputs = runSegment(index, [carry, ids] + pendingTail + slots + headOffsets)
            carry = outputs[Argument.carry]
            var position = Argument.carry + 1
            for layer in shape.mixerLayers(in: segment) {
                mixerInputs[layer] = outputs[position]
                position += 1
            }
            for (layer, cache) in linear {
                let count = outputCount(ofLayer: layer, verify: shape.verify)
                commit(
                    outputs[position ..< position + count], layer: layer, to: cache,
                    verify: shape.verify)
                position += count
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
        mixerInputs[slotCounts.count] = merged
        return Qwen4ExpStepOutput(
            streams: carry, merged: merged,
            features: Qwen4ExpStepShape.mixerLayers(of: shape.taps).compactMap { mixerInputs[$0] })
    }
}

extension Qwen4ExpModelInner {

    /// Runs segment `index` of a step of `shape`, as the body of its trace.
    ///
    /// In: ``Qwen4ExpDecodeSchedule/Argument``, then the slots of each linear layer, then the
    /// RoPE offsets of a segment that closes with an attention head. Out: the streams, the token
    /// mixer inputs of ``Qwen4ExpStepShape/mixerLayers(in:)``, the slots of each linear layer
    /// after the tokens (followed, for a verify, by its rollback arrays), then the
    /// ``Qwen4ExpDecodeSchedule/HeadOutput`` arrays of a segment that closes with an attention
    /// head, its queries and keys rotated, or the mix of the streams for the last segment.
    ///
    /// - Parameters:
    ///   - index: The segment.
    ///   - arguments: The flat argument list.
    ///   - shape: The shape of the step.
    /// - Returns: The flat output list.
    func decodeSegmentBody(at index: Int, _ arguments: [MLXArray], shape: Qwen4ExpStepShape)
        -> [MLXArray]
    {
        typealias Argument = Qwen4ExpDecodeSchedule.Argument
        let segment = decodeSchedule.segments[index]
        let ids = arguments[Argument.ids]
        let carry = arguments[Argument.carry]
        // Each block output stays pending until the `hc_norm` after it injects it.
        var hyper = Qwen4ExpHyperStreams(
            index == decodeSchedule.segments.indices.first
                ? tiled(embedTokens(carry), repetitions: [1, 1, streamCount]) : carry)
        var position = Argument.firstSlot
        if let tail = segment.attentionPostLayer {
            hyper = layers[tail].attentionTail(
                hyper.streams, inject: arguments[Argument.inject],
                attention: arguments[Argument.attention], gate: arguments[Argument.gate])
            position = Argument.firstSlotAfterTail
        }
        let linear = runLinearLayers(
            segment.linearLayers, from: hyper, ids: ids, arguments: arguments,
            firstSlot: position, keepsSnapshots: shape.verify != nil)
        hyper = linear.hyper
        var mixerInputs = linear.mixerInputs
        /// The outputs before those of the end of the segment.
        func leading(_ streams: MLXArray) -> [MLXArray] {
            [streams] + shape.mixerLayers(in: segment).compactMap { mixerInputs[$0] }
                + linear.slots
        }
        guard let head = segment.attentionPreLayer, let ropeOffsets = arguments.last else {
            let (streams, normed) = hyper.normed(by: hyperConnectionMixer.hcNorm)
            return leading(streams) + [hyperConnectionMixer.mixed(normed: normed)]
        }
        let (streams, mixerInput, inject, projections) = layers[head].attentionHead(
            hyper, ropeOffset: ropeOffsets)
        mixerInputs[head] = mixerInput
        return leading(streams) + [
            inject, projections.queries, projections.gate, projections.keys,
            projections.values, projections.indexer,
        ]
    }

    /// The linear layers `layerIndices` over `hyper`, each reading its slots from `arguments`.
    ///
    /// - Parameters:
    ///   - layerIndices: The linear layers, in order.
    ///   - hyper: The streams before the first of them.
    ///   - ids: The token ids of the step.
    ///   - arguments: The flat argument list of the segment.
    ///   - firstSlot: The position in `arguments` of the first slot of the first layer.
    ///   - keepsSnapshots: Whether the step is a verify, which keeps its rollback arrays.
    /// - Returns: The streams after the last of them, the token mixer input of each by its layer,
    ///   and the slots of each after the tokens, each followed by its rollback arrays.
    private func runLinearLayers(
        _ layerIndices: [Int], from hyper: Qwen4ExpHyperStreams, ids: MLXArray,
        arguments: [MLXArray], firstSlot: Int, keepsSnapshots: Bool
    ) -> (hyper: Qwen4ExpHyperStreams, mixerInputs: [Int: MLXArray], slots: [MLXArray]) {
        let result = layerIndices.reduce(
            into: (
                hyper: hyper, mixerInputs: [Int: MLXArray](), slots: [MLXArray](),
                position: firstSlot
            )
        ) { state, layer in
            let count = decodeSchedule.slotCounts[layer]
            let step = layers[layer].linearDecodeBody(
                state.hyper, ids: ids,
                slots: Array(arguments[state.position ..< state.position + count]),
                keepsSnapshots: keepsSnapshots)
            state.hyper = step.hyper
            state.mixerInputs[layer] = step.mixerInput
            state.slots += step.slots + step.rollback
            state.position += count
        }
        return (result.hyper, result.mixerInputs, result.slots)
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
        let layerModules: [Module] = segments[index].layerIndices.flatMap {
            [layers[$0] as Module] + layers[$0].fusedProjectionTraceState(of: trace)
        }
        let embedding: [Module] = index == segments.indices.first ? [embedTokens] : []
        let mixer: [Module] = index == segments.indices.last ? [hyperConnectionMixer] : []
        return layerModules + embedding + mixer
    }

    /// One step through a compiled schedule, or `nil` when the step takes the general path: a
    /// decode step that keeps no snapshots, or a speculative verify of
    /// ``CompiledVerifyShape/tokenRange`` tokens that keeps them; see
    /// ``Qwen4ExpDecodeSchedule/caches(_:ids:verify:)``.
    ///
    /// - Parameters:
    ///   - ids: The token ids of the step.
    ///   - cache: The cache of each layer.
    ///   - keepsSnapshots: Whether the step is a speculative verify whose rejected tokens a
    ///     rollback rewinds in place.
    ///   - taps: The decoder layers whose features the step gives.
    /// - Returns: What the step gives, or `nil`.
    func compiledStep(_ ids: MLXArray, cache: [KVCache], keepsSnapshots: Bool, taps: [Int])
        -> Qwen4ExpStepOutput?
    {
        let verify = keepsSnapshots ? CompiledVerifyShape(tokens: ids.dim(1)) : nil
        guard keepsSnapshots == (verify != nil) else { return nil }
        return compiledStep(
            ids, cache: cache, shape: Qwen4ExpStepShape(verify: verify, taps: taps))
    }

    /// One step through the compiled segments of its shape, or `nil` when the caches do not suit
    /// the schedule.
    ///
    /// Each attention layer runs its rotated projections over the cache with the mask of the
    /// general path: none for a decode step, the causal mask of the first attention cache for a
    /// verify.
    ///
    /// - Parameters:
    ///   - ids: The token ids of the step.
    ///   - cache: The cache of each layer.
    ///   - shape: The shape of the step.
    /// - Returns: What the step gives, or `nil`.
    private func compiledStep(_ ids: MLXArray, cache: [KVCache], shape: Qwen4ExpStepShape)
        -> Qwen4ExpStepOutput?
    {
        guard !training,
            let caches = decodeSchedule.caches(cache, ids: ids, verify: shape.verify)
        else { return nil }
        let mask = decodeSchedule.attentionMask(caches, ids: ids)
        return decodeSchedule.run(
            ids, caches: caches, shape: shape,
            segment: { index, arguments in
                compiledSegments(self, key: shape, at: index, arguments)
            },
            attention: { layer, cache, projections in
                guard let attention = layers[layer].selfAttn else {
                    preconditionFailure("only a full-attention layer has an attention")
                }
                return attention.attend(rotated: projections, mask: mask, cache: cache)
            })
    }

    /// The compiled segment traces of a decode step that have run.
    var compiledDecodeSegmentCount: Int { compiledSegments.compiledCount { $0.verify == nil } }

    /// The compiled segment traces of every verify shape that has run.
    var compiledVerifySegmentCount: Int { compiledSegments.compiledCount { $0.verify != nil } }
}
