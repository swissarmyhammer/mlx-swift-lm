// Copyright © 2026 Apple Inc.

// Port of the `qwen4_exp` per-layer embedding (PLE) of mlx-lm bf0446b
// (`mlx_lm/models/qwen4_exp/layers.py`: `RMSNorm` with `group_size`, `_keep_last`,
// `NGramEmbedding`, `PLELayer`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The slots of the `ArraysCache` of a `qwen4_exp` linear-attention layer with a PLE.
///
/// The gated delta net of the layer holds slots 0 (conv state) and 1 (recurrent state). The PLE
/// adds its own two slots.
public enum Qwen4ExpPLECacheSlot {
    /// The state of the dilated short conv of the PLE.
    public static let convState = 2

    /// The last `ngram_size - 1` tokens of the n-gram context, each XOR the EOS token id.
    ///
    /// The XOR makes the zeros that batching writes in a new row read as EOS, which is the
    /// context of a row with no tokens yet.
    public static let ngramContext = 3

    /// The number of slots of the `ArraysCache` of a layer with a PLE.
    public static let count = 4
}

/// The hash parameters of the `qwen4_exp` n-gram embedding, from the text config.
public struct Qwen4ExpNGramConfiguration: Sendable, Equatable {
    /// `vocab_size`: the number of token ids.
    public var vocabularySize: Int

    /// The first `eos_token_id`: the token that ends the n-gram context.
    public var eosTokenId: Int

    /// `ngram_size`: the length of the longest n-gram.
    public var ngramSize: Int

    /// `heads_per_ngram`: the number of hash heads of each n-gram length.
    public var headsPerNgram: Int

    /// `ple_embed_dim`: the width of the concatenated head embeddings.
    public var embeddingDimensions: Int

    /// `ngram_vocab_size_base`: the head table sizes are the primes after this value.
    public var vocabularySizeBase: Int

    /// `seed`: the seed of the hash multipliers (1234 when the config has none).
    public var seed: Int

    /// Creates the hash parameters.
    ///
    /// - Parameters:
    ///   - vocabularySize: `vocab_size`.
    ///   - eosTokenId: the first `eos_token_id`.
    ///   - ngramSize: `ngram_size`; at least 2.
    ///   - headsPerNgram: `heads_per_ngram`.
    ///   - embeddingDimensions: `ple_embed_dim`; a multiple of the head count.
    ///   - vocabularySizeBase: `ngram_vocab_size_base`.
    ///   - seed: `seed`.
    public init(
        vocabularySize: Int, eosTokenId: Int, ngramSize: Int, headsPerNgram: Int,
        embeddingDimensions: Int, vocabularySizeBase: Int, seed: Int
    ) {
        self.vocabularySize = vocabularySize
        self.eosTokenId = eosTokenId
        self.ngramSize = ngramSize
        self.headsPerNgram = headsPerNgram
        self.embeddingDimensions = embeddingDimensions
        self.vocabularySizeBase = vocabularySizeBase
        self.seed = seed
    }

    /// The number of hash heads: `headsPerNgram` for each n-gram length from 2 to `ngramSize`.
    public var headCount: Int { (ngramSize - 1) * headsPerNgram }

    /// The width of the embedding of one head.
    public var headDimensions: Int { embeddingDimensions / headCount }

    /// The number of tokens of context before the new tokens: `ngramSize - 1`.
    public var contextLength: Int { ngramSize - 1 }
}

/// The parameters of a `qwen4_exp` PLE layer, from the text config.
public struct Qwen4ExpPLEConfiguration: Sendable, Equatable {
    /// The hash parameters of the n-gram embedding of the layer.
    public var ngram: Qwen4ExpNGramConfiguration

    /// `hidden_size`: the width of one hyper-connection stream.
    public var hiddenSize: Int

    /// `hc_count`: the number of hyper-connection streams.
    public var streamCount: Int

    /// `ple_conv_kernel_size`: the kernel size of the dilated short conv.
    public var convKernelSize: Int

    /// `rms_norm_eps`.
    public var rmsNormEps: Float

    /// Creates the parameters of a PLE layer.
    ///
    /// - Parameters:
    ///   - ngram: the hash parameters of the n-gram embedding.
    ///   - hiddenSize: `hidden_size`.
    ///   - streamCount: `hc_count`.
    ///   - convKernelSize: `ple_conv_kernel_size`.
    ///   - rmsNormEps: `rms_norm_eps`.
    public init(
        ngram: Qwen4ExpNGramConfiguration, hiddenSize: Int, streamCount: Int,
        convKernelSize: Int, rmsNormEps: Float
    ) {
        self.ngram = ngram
        self.hiddenSize = hiddenSize
        self.streamCount = streamCount
        self.convKernelSize = convKernelSize
        self.rmsNormEps = rmsNormEps
    }

    /// The width of all hyper-connection streams together.
    public var streamsDimensions: Int { hiddenSize * streamCount }
}

/// An RMSNorm over each `groupSize` slice of the last axis; `weight` holds the folded `1 + w`.
///
/// The `qwen4_exp` hyper-connection and PLE norms normalize each stream on its own, then scale
/// all streams by one weight of the full width.
public final class Qwen4ExpGroupedRMSNorm: Module, UnaryLayer {
    /// The scale of each channel of the full width.
    public let weight: MLXArray

    /// The width of each group that is normalized on its own.
    public let groupSize: Int

    /// The epsilon of the norm.
    public let epsilon: Float

    /// Creates a grouped RMSNorm of unit weight.
    ///
    /// - Parameters:
    ///   - dimensions: the full width; a multiple of `groupSize`.
    ///   - groupSize: the width of each group.
    ///   - epsilon: the epsilon of the norm.
    public init(dimensions: Int, groupSize: Int, epsilon: Float) {
        precondition(dimensions % groupSize == 0, "\(dimensions) is not a multiple of \(groupSize)")
        self.weight = MLXArray.ones([dimensions])
        self.groupSize = groupSize
        self.epsilon = epsilon
        super.init()
    }

    /// Normalizes each group of `x`, then scales by `weight`.
    ///
    /// - Parameter x: an array whose last axis has the full width.
    /// - Returns: the normalized array, of the shape of `x`.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let shape = x.shape
        let groups = x.reshaped(shape.dropLast() + [-1, groupSize])
        let unit = MLXArray.ones([groupSize], dtype: x.dtype)
        return MLXFast.rmsNorm(groups, weight: unit, eps: epsilon).reshaped(shape) * weight
    }
}

/// The integer hash of the `qwen4_exp` n-gram embedding: the per-head table sizes, the
/// multipliers and the rows of each n-gram.
///
/// The values are rebuilt from the config; a checkpoint stores them too, and
/// ``Qwen4ExpCheckpoint/checkNGramConstant(_:value:hasher:)`` compares the two.
public struct Qwen4ExpNGramHasher: Sendable {
    /// The hash parameters.
    public let configuration: Qwen4ExpNGramConfiguration

    /// The index of the PLE layer among the PLE layers (not the decoder layer index).
    public let pleLayerIndex: Int

    /// One odd multiplier for each token of an n-gram, newest first (`layer_multipliers`).
    public let multipliers: [Int64]

    /// The number of rows of the table of each head (`ngram_heads_vocab_sizes`).
    public let headVocabularySizes: [Int]

    /// The first row of each head in the concatenation of all head tables
    /// (`ngram_heads_offsets`).
    public let headOffsets: [Int]

    /// Rebuilds the hash constants of one PLE layer.
    ///
    /// - Parameters:
    ///   - configuration: the hash parameters.
    ///   - pleLayerIndex: the index of the PLE layer among the PLE layers.
    public init(configuration: Qwen4ExpNGramConfiguration, pleLayerIndex: Int) {
        precondition(
            configuration.ngramSize >= Qwen4ExpNGramMath.shortestNGram,
            "an n-gram has at least \(Qwen4ExpNGramMath.shortestNGram) tokens")
        self.configuration = configuration
        self.pleLayerIndex = pleLayerIndex
        let sizes = Qwen4ExpNGramMath.primes(
            after: configuration.vocabularySizeBase - 1,
            skipping: pleLayerIndex * configuration.headCount,
            count: configuration.headCount)
        self.headVocabularySizes = sizes
        self.headOffsets = Qwen4ExpNGramMath.offsets(of: sizes)
        self.multipliers = Qwen4ExpNGramMath.multipliers(
            vocabularySize: configuration.vocabularySize, ngramSize: configuration.ngramSize,
            seed: configuration.seed + Qwen4ExpNGramMath.layerSeedStride * pleLayerIndex)
    }

    /// The tokens the hash reads: the `ngramSize - 1` tokens of context, then `ids`.
    ///
    /// - Parameters:
    ///   - ids: the new token ids, `[B, S]`.
    ///   - context: the tokens before `ids`, `[B, ngramSize - 1]`; `nil` reads as EOS, the
    ///     start of a sequence.
    /// - Returns: the history, `[B, ngramSize - 1 + S]`, of the dtype of `ids`.
    public func history(ids: MLXArray, context: MLXArray?) -> MLXArray {
        let previous =
            context
            ?? MLXArray.full(
                [ids.dim(0), configuration.contextLength], values: eosToken(dtype: ids.dtype))
        return concatenated([previous, ids], axis: 1)
    }

    /// The EOS token id as a scalar of `dtype`.
    ///
    /// - Parameter dtype: the dtype of the token ids it is compared or combined with.
    /// - Returns: a scalar array.
    func eosToken(dtype: DType) -> MLXArray {
        MLXArray(Int64(configuration.eosTokenId)).asType(dtype)
    }

    /// The row of each head's table for each new token of `history`.
    ///
    /// Head `h` of n-gram length `l` reads the hash of the `l` newest tokens modulo its table
    /// size. All integer math is MLX int64, as in the reference: for an id in the vocabulary
    /// each product fits in int64 and the XOR is never negative; an id past it wraps, and the
    /// mx `%` then keeps the sign of the (positive) table size.
    ///
    /// - Parameter history: the context and the new tokens, as from ``history(ids:context:)``.
    /// - Returns: the head-local rows, `[B, S, headCount]`, int64.
    public func rows(history: MLXArray) -> MLXArray {
        let products = zip(ngramTokens(history.asType(.int64)), multipliers).map {
            $0 * MLXArray($1)
        }
        // Hash `l - 2` is the XOR of the `l` newest products: the hash of the l-gram.
        let hashes = products.dropFirst().reduce(into: [products[0]]) {
            $0.append($0[$0.count - 1] ^ $1)
        }.dropFirst()
        let perHead = configuration.headsPerNgram
        let rows = hashes.enumerated().map { length, hash in
            let first = length * perHead
            let sizes = headVocabularySizes[first ..< first + perHead].map { Int64($0) }
            return hash.expandedDimensions(axis: -1) % MLXArray(sizes)
        }
        return concatenated(rows, axis: -1)
    }

    /// `x[t], x[t-1], ...` for each new token of `history`; a token older than an EOS reads as
    /// EOS (HF `_shift_right_ignore_eos`).
    private func ngramTokens(_ history: MLXArray) -> [MLXArray] {
        let context = configuration.contextLength
        let newCount = history.dim(1) - context
        let eos = eosToken(dtype: history.dtype)
        func back(_ step: Int) -> MLXArray {
            history[0..., (context - step) ..< (context - step + newCount)]
        }
        // The tokens of the shortest n-gram are read as they are; each older token reads as EOS
        // when the token after it is EOS.
        let shortest = Qwen4ExpNGramMath.shortestNGram
        return (shortest ..< configuration.ngramSize).reduce(into: (0 ..< shortest).map(back)) {
            tokens, step in
            tokens.append(MLX.where(tokens[tokens.count - 1] .== eos, eos, back(step)))
        }
    }
}

/// The n-gram hash tables of a `qwen4_exp` PLE layer, one `Embedding` per head.
///
/// A call hashes the n-grams that end at each new token (``Qwen4ExpNGramHasher/rows(history:)``)
/// and then gathers one row of each head table (``lookup(rows:)``). The two steps are separate
/// so that a tensor-parallel rank can replace the gather with a gather of the rows it holds plus
/// an all-sum, without a change to the hash.
public final class Qwen4ExpNGramEmbedding: Module {
    /// The hash of this layer.
    public let hasher: Qwen4ExpNGramHasher

    /// One table per head, `[headVocabularySizes[h], headDimensions]`, or the rows of each
    /// head that a tensor-parallel process holds (``windows``).
    @ModuleInfo(key: "ngram_embedding") public var tables: [Embedding]

    /// The tables read from the mapped checkpoint, in place of ``tables``, or `nil` when the
    /// tables are in memory.
    let mappedTables: Qwen4ExpMappedNGramTables?

    /// The rows of each head table that this tensor-parallel process holds, or `nil` when the
    /// tables are whole.
    private(set) var windows: [Qwen4ExpNGramRowWindow]?

    /// The group whose all-sum adds the lookups of the processes that each hold some rows, or
    /// `nil` when the tables are whole or a caller sums the lookups itself.
    private(set) var group: MLXDistributed.Group?

    /// Creates the tables of one PLE layer, of random weight.
    ///
    /// - Parameters:
    ///   - configuration: the hash parameters.
    ///   - pleLayerIndex: the index of the PLE layer among the PLE layers.
    public init(_ configuration: Qwen4ExpNGramConfiguration, pleLayerIndex: Int) {
        let hasher = Qwen4ExpNGramHasher(configuration: configuration, pleLayerIndex: pleLayerIndex)
        self.hasher = hasher
        _tables.wrappedValue = hasher.headVocabularySizes.map {
            Embedding(embeddingCount: $0, dimensions: configuration.headDimensions)
        }
        self.mappedTables = nil
        super.init()
    }

    /// Creates the embedding of one PLE layer over tables in the mapped checkpoint.
    ///
    /// - Parameters:
    ///   - hasher: the hash of the layer.
    ///   - mappedTables: the tables of every head.
    init(hasher: Qwen4ExpNGramHasher, mappedTables: Qwen4ExpMappedNGramTables) {
        self.hasher = hasher
        self.mappedTables = mappedTables
        _tables.wrappedValue = []
        super.init()
    }

    /// The embedding of the n-grams that end at each token of `ids`.
    ///
    /// - Parameters:
    ///   - ids: the new token ids, `[B, S]`.
    ///   - cache: the layer cache; its ``Qwen4ExpPLECacheSlot/ngramContext`` slot carries the
    ///     context from one call to the next.
    ///   - hidden: the input of the layer, whose graph holds every all-sum of the layers before
    ///     it, or `nil` outside a model. The all-sum of a tensor-parallel lookup depends on it:
    ///     the lookup depends on the token ids alone, so without it the all-sum could run before
    ///     those of earlier layers on one process and after them on another, which pairs the
    ///     wrong all-sums across the processes.
    /// - Returns: the concatenated head embeddings, `[B, S, embeddingDimensions]`, summed over
    ///   the processes of ``group`` when the tables keep the rows of one process.
    public func callAsFunction(
        _ ids: MLXArray, cache: ArraysCache?, keepsSnapshots: Bool = false,
        after hidden: MLXArray? = nil
    ) -> MLXArray {
        let step = embedding(
            ids, storedContext: cache?[Qwen4ExpPLECacheSlot.ngramContext],
            lengths: cache?.currentLengths, after: hidden)
        if let cache {
            Qwen4ExpPLELayer.store(
                step.storedContext, window: step.storedHistory, in: cache,
                slot: Qwen4ExpPLECacheSlot.ngramContext,
                stateRows: hasher.configuration.contextLength, keepsSnapshots: keepsSnapshots)
        }
        return step.embedding
    }

    /// The embedding of the n-grams that end at each token of `ids`, with the n-gram context
    /// passed in and out, so that a compiled trace can run it.
    ///
    /// - Parameters:
    ///   - ids: the new token ids, `[B, S]`.
    ///   - storedContext: the ``Qwen4ExpPLECacheSlot/ngramContext`` slot before the call, each
    ///     token XOR the EOS id, or `nil` for no context yet.
    ///   - lengths: the real new tokens of each row of a right-padded batch, or `nil`.
    ///   - hidden: the input of the layer, which orders the all-sum of a tensor-parallel
    ///     lookup; see ``callAsFunction(_:cache:keepsSnapshots:after:)``.
    /// - Returns: the embedding `[B, S, embeddingDimensions]`, the slot after the call, and the
    ///   whole history in the form of the slot, the window of a verify.
    func embedding(
        _ ids: MLXArray, storedContext: MLXArray?, lengths: MLXArray?, after hidden: MLXArray?
    ) -> (embedding: MLXArray, storedContext: MLXArray, storedHistory: MLXArray) {
        guard let mappedTables else {
            let step = hash(ids, storedContext: storedContext, lengths: lengths)
            let embedding = lookup(rows: step.rows)
            guard let group else { return (embedding, step.storedContext, step.storedHistory) }
            let ordered = hidden.map { depends(input: embedding, dependencies: [$0]) } ?? embedding
            return (
                MLXDistributed.allSum(ordered, group: group), step.storedContext,
                step.storedHistory
            )
        }
        // The CPU reads the mapped rows. It hashes the tokens too, so that it needs nothing of
        // this step from the GPU: it reads the rows while the GPU runs the layers before this.
        let step = Device.withDefaultDevice(.cpu) {
            hash(ids, storedContext: storedContext, lengths: lengths)
        }
        return (mappedTables.lookup(rows: step.rows), step.storedContext, step.storedHistory)
    }

    /// The rows of the n-grams that end at each token of `ids`, and the n-gram context after the
    /// call; see ``embedding(_:storedContext:lengths:after:)``.
    private func hash(_ ids: MLXArray, storedContext: MLXArray?, lengths: MLXArray?) -> (
        rows: MLXArray, storedContext: MLXArray, storedHistory: MLXArray
    ) {
        let eos = hasher.eosToken(dtype: ids.dtype)
        let history = hasher.history(ids: ids, context: storedContext.map { $0 ^ eos })
        let context = Qwen4ExpPLELayer.keepLast(
            history, count: hasher.configuration.contextLength, lengths: lengths)
        return (hasher.rows(history: history), context ^ eos, history ^ eos)
    }

    /// Gathers one row of each head table.
    ///
    /// A tensor-parallel process that holds only some rows (``keepRows(_:)``) gathers the rows
    /// it holds and writes zeros for the others, so the sum over the processes is the whole
    /// lookup.
    ///
    /// - Parameter rows: the head-local rows, `[B, S, headCount]`.
    /// - Returns: the concatenated head embeddings, `[B, S, embeddingDimensions]`.
    public func lookup(rows: MLXArray) -> MLXArray {
        if let mappedTables {
            return mappedTables.lookup(rows: rows)
        }
        guard let windows else {
            return concatenated(
                tables.enumerated().map { head, table in table(rows[.ellipsis, head]) }, axis: -1)
        }
        return concatenated(heldLookups(rows: rows, windows: windows), axis: -1)
    }

    /// The embedding of each head from the rows this process holds, zero where it holds no
    /// row.
    private func heldLookups(rows: MLXArray, windows: [Qwen4ExpNGramRowWindow]) -> [MLXArray] {
        let held = zip(tables, windows).enumerated().map { head, tableAndWindow in
            let (table, window) = tableAndWindow
            return window.count > 0
                ? Self.heldLookup(
                    rows[.ellipsis, head], table: table, window: window,
                    headOffset: hasher.headOffsets[head])
                : nil
        }
        guard let reference = held.lazy.compactMap({ $0 }).first else {
            preconditionFailure("keepRows(_:) keeps the rows of at least one head")
        }
        let zeros = MLXArray.zeros(like: reference)
        return held.map { $0 ?? zeros }
    }

    /// The embedding of the head-local `rows` from `table`, which holds the rows of `window`,
    /// zero for a row outside it.
    private static func heldLookup(
        _ rows: MLXArray, table: Embedding, window: Qwen4ExpNGramRowWindow, headOffset: Int
    ) -> MLXArray {
        let local = rows - MLXArray(Int64(window.start - headOffset))
        let isHeld = (local .>= 0) .&& (local .< window.count)
        let embedding = table(clip(local, min: 0, max: window.count - 1))
        return MLX.where(isHeld[.ellipsis, .newAxis], embedding, MLXArray.zeros(like: embedding))
    }

    /// Keeps only the rows of each head table in `windows`, the rows of the checkpoint shards
    /// of one tensor-parallel process; ``lookup(rows:)`` then gives that process's part of the
    /// sum over the processes, which a call sums across `group`.
    ///
    /// - Parameters:
    ///   - windows: one window per head, inside its whole table, at least one of them not
    ///     empty.
    ///   - group: the group whose all-sum adds the lookups of its processes after each call, or
    ///     `nil` for a caller that sums the lookups itself.
    func keepRows(
        _ windows: [Qwen4ExpNGramRowWindow], summingAcross group: MLXDistributed.Group? = nil
    ) {
        precondition(self.windows == nil, "the tables already keep the rows of one process")
        precondition(windows.count == tables.count, "one window per head table")
        precondition(windows.contains { $0.count > 0 }, "a process holds the rows of a head")
        for (head, (table, window)) in zip(tables, windows).enumerated() {
            let first = window.start - hasher.headOffsets[head]
            let kept = table.parameters().flattened().map { key, value in
                (key, contiguous(value[first ..< first + window.count]))
            }
            table.update(parameters: ModuleParameters.unflattened(kept))
        }
        self.windows = windows
        self.group = group
    }
}

/// The per-layer embedding of `qwen4_exp`: an n-gram embedding, gated per hyper-connection
/// stream by the hidden state, plus a dilated short conv of the gated value.
public final class Qwen4ExpPLELayer: Module {
    /// The width of one hyper-connection stream.
    public let hiddenSize: Int

    /// The number of hyper-connection streams.
    public let streamCount: Int

    /// The number of past steps the dilated short conv reads: `(kernel - 1) * ngramSize`.
    public let convStateLength: Int

    /// The n-gram hash tables.
    @ModuleInfo(key: "ple_embedding") public var pleEmbedding: Qwen4ExpNGramEmbedding

    @ModuleInfo(key: "key_proj") var keyProjection: Linear
    @ModuleInfo(key: "value_proj") var valueProjection: Linear
    @ModuleInfo(key: "norm_key") var normKey: Qwen4ExpGroupedRMSNorm
    @ModuleInfo(key: "norm_query") var normQuery: Qwen4ExpGroupedRMSNorm
    @ModuleInfo(key: "norm_conv") var normConv: Qwen4ExpGroupedRMSNorm
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d

    /// The floor of the magnitude of a gate before its square root.
    private static let gateFloor: Float = 1e-6

    /// Creates a PLE layer of random weight.
    ///
    /// - Parameters:
    ///   - configuration: the parameters of the layer.
    ///   - pleLayerIndex: the index of the PLE layer among the PLE layers.
    public init(_ configuration: Qwen4ExpPLEConfiguration, pleLayerIndex: Int) {
        let width = configuration.streamsDimensions
        let hidden = configuration.hiddenSize
        let embedding = configuration.ngram.embeddingDimensions
        let epsilon = configuration.rmsNormEps
        self.hiddenSize = hidden
        self.streamCount = configuration.streamCount
        self.convStateLength = (configuration.convKernelSize - 1) * configuration.ngram.ngramSize
        _pleEmbedding.wrappedValue = Qwen4ExpNGramEmbedding(
            configuration.ngram, pleLayerIndex: pleLayerIndex)
        _keyProjection.wrappedValue = Linear(embedding, width, bias: false)
        _valueProjection.wrappedValue = Linear(embedding, hidden, bias: false)
        _normKey.wrappedValue = Qwen4ExpGroupedRMSNorm(
            dimensions: width, groupSize: hidden, epsilon: epsilon)
        _normQuery.wrappedValue = Qwen4ExpGroupedRMSNorm(
            dimensions: width, groupSize: hidden, epsilon: epsilon)
        _normConv.wrappedValue = Qwen4ExpGroupedRMSNorm(
            dimensions: width, groupSize: hidden, epsilon: epsilon)
        _conv1d.wrappedValue = Conv1d(
            inputChannels: width, outputChannels: width, kernelSize: configuration.convKernelSize,
            stride: 1, padding: 0, dilation: configuration.ngram.ngramSize, groups: width,
            bias: false)
        super.init()
    }

    /// The PLE update of the hyper-connection streams.
    ///
    /// The caller adds the result to `hidden`. The layer reads and writes cache slots
    /// ``Qwen4ExpPLECacheSlot/convState`` and ``Qwen4ExpPLECacheSlot/ngramContext``; it does
    /// not advance the cache, which the gated delta net of the same layer does.
    ///
    /// - Parameters:
    ///   - hidden: the hyper-connection streams, `[B, S, streamCount * hiddenSize]`.
    ///   - ids: the token ids, `[B, S]`.
    ///   - cache: the layer cache, or `nil` for a single shot.
    ///   - mask: `[B, S]`, true at real tokens; padding reads as EOS and adds nothing.
    /// - Returns: the update, of the shape of `hidden`.
    public func callAsFunction(
        _ hidden: MLXArray, ids: MLXArray, cache: ArraysCache?, mask: MLXArray?,
        keepsSnapshots: Bool = false
    ) -> MLXArray {
        let step = forward(
            hidden, ids: ids, convState: cache?[Qwen4ExpPLECacheSlot.convState],
            ngramContext: cache?[Qwen4ExpPLECacheSlot.ngramContext], mask: mask,
            lengths: cache?.currentLengths)
        if let cache {
            Self.store(
                step.convState, window: step.convWindow, in: cache,
                slot: Qwen4ExpPLECacheSlot.convState, stateRows: convStateLength,
                keepsSnapshots: keepsSnapshots)
            Self.store(
                step.ngramContext, window: step.ngramWindow, in: cache,
                slot: Qwen4ExpPLECacheSlot.ngramContext,
                stateRows: pleEmbedding.hasher.configuration.contextLength,
                keepsSnapshots: keepsSnapshots)
        }
        return step.update
    }

    /// The PLE update with its two slots passed in and out, so that a compiled trace can run
    /// it.
    ///
    /// - Parameters:
    ///   - hidden: the hyper-connection streams, `[B, S, streamCount * hiddenSize]`.
    ///   - ids: the token ids, `[B, S]`.
    ///   - convState: the ``Qwen4ExpPLECacheSlot/convState`` slot, or `nil` for zeros.
    ///   - ngramContext: the ``Qwen4ExpPLECacheSlot/ngramContext`` slot, or `nil` for none.
    ///   - mask: `[B, S]`, true at real tokens; padding reads as EOS and adds nothing.
    ///   - lengths: the real new tokens of each row of a right-padded batch, or `nil`.
    /// - Returns: the update and the slots after the call.
    func forward(
        _ hidden: MLXArray, ids: MLXArray, convState: MLXArray?, ngramContext: MLXArray?,
        mask: MLXArray?, lengths: MLXArray?
    ) -> Qwen4ExpPLEStep {
        let eos = pleEmbedding.hasher.eosToken(dtype: ids.dtype)
        let maskedIds = mask.map { MLX.where($0, ids, eos) } ?? ids
        let lookup = pleEmbedding.embedding(
            maskedIds, storedContext: ngramContext, lengths: lengths, after: hidden)
        let embedding = lookup.embedding

        let key = normKey(keyProjection(embedding)).splitStreams(streamCount)
        let value = valueProjection(embedding)
        let query = normQuery(hidden).splitStreams(streamCount)

        var gate = (key * query).sum(axis: -1, keepDims: true) / Float(hiddenSize).squareRoot()
        gate = sqrt(maximum(abs(gate), Self.gateFloor)) * sign(gate)
        var gated =
            (sigmoid(gate) * value.expandedDimensions(axis: Qwen4ExpHyperStreams.streamAxis))
            .mergedStreams()
        if let mask {
            gated = MLX.where(mask[.ellipsis, .newAxis], gated, MLXArray.zeros(like: gated))
        }
        let normed = normConv(gated)
        let window = concatenated(
            [
                convState
                    ?? MLXArray.zeros(
                        [normed.dim(0), convStateLength, normed.dim(-1)], dtype: normed.dtype),
                normed,
            ], axis: 1)
        return Qwen4ExpPLEStep(
            update: gated + silu(conv1d(window)),
            convState: Self.keepLast(window, count: convStateLength, lengths: lengths),
            ngramContext: lookup.storedContext, convWindow: window,
            ngramWindow: lookup.storedHistory)
    }

    /// Writes a PLE slot after a call and, for a verify that keeps snapshots, the input window of
    /// the slot over the call.
    ///
    /// - Parameters:
    ///   - value: The slot after the call.
    ///   - window: The state of the slot before the call, then one row per token of the call.
    ///   - cache: The layer cache.
    ///   - slot: The PLE slot of ``Qwen4ExpPLECacheSlot``.
    ///   - stateRows: The rows of state the slot keeps.
    ///   - keepsSnapshots: Whether the call is a verify whose rollback needs the window.
    static func store(
        _ value: MLXArray, window: MLXArray, in cache: ArraysCache, slot: Int, stateRows: Int,
        keepsSnapshots: Bool
    ) {
        cache[slot] = value
        if keepsSnapshots {
            saveVerifyWindow(window, of: cache, slot: slot, stateRows: stateRows)
        }
    }

    /// Records the input window of a PLE slot over a speculative verify pass, so that a rollback
    /// of the pass restores the slot to its state after the accepted tokens.
    ///
    /// - Parameters:
    ///   - window: The state of the slot before the pass, then one row per token of the pass,
    ///     on axis 1.
    ///   - cache: The layer cache, a `MambaCache` of the PLE slots.
    ///   - slot: The PLE slot of ``Qwen4ExpPLECacheSlot``.
    ///   - stateRows: The rows of state the slot keeps.
    static func saveVerifyWindow(
        _ window: MLXArray, of cache: ArraysCache, slot: Int, stateRows: Int
    ) {
        guard let cache = cache as? MambaCache else {
            preconditionFailure("a verify that keeps snapshots runs over a MambaCache")
        }
        cache.saveSpeculativeWindow(window, ofSlot: slot, stateRows: stateRows)
    }

    /// The last `count` steps of `x` (axis 1); a right-padded row ends at its length.
    ///
    /// - Parameters:
    ///   - x: `[B, T]` or `[B, T, C]`, with the `count` steps of state first.
    ///   - count: the number of steps to keep.
    ///   - lengths: the number of real new steps of each row, or `nil` when no row is padded.
    /// - Returns: the kept steps, `[B, count]` or `[B, count, C]`.
    static func keepLast(_ x: MLXArray, count: Int, lengths: MLXArray?) -> MLXArray {
        guard let lengths else {
            // A copy: a slice would keep all of `x` alive in the cache.
            return contiguous(x[0..., (-count)...])
        }
        var positions =
            clip(lengths, min: 0, max: x.dim(1) - count)[0..., .newAxis]
            + MLXArray(0 ..< count)
        if x.ndim > positions.ndim {
            positions = positions[.ellipsis, .newAxis]
        }
        return takeAlong(x, positions, axis: 1)
    }
}

/// What one call of a `qwen4_exp` PLE layer gives: the update of the streams, its two cache
/// slots after the call, and the input windows of the slots that a verify keeps for a rollback.
struct Qwen4ExpPLEStep {
    /// The update the caller adds to the streams, `[B, S, streamCount * hiddenSize]`.
    let update: MLXArray
    /// The ``Qwen4ExpPLECacheSlot/convState`` slot after the call.
    let convState: MLXArray
    /// The ``Qwen4ExpPLECacheSlot/ngramContext`` slot after the call.
    let ngramContext: MLXArray
    /// The conv state before the call, then the conv input of each token.
    let convWindow: MLXArray
    /// The n-gram context before the call, then each token, in the form of the slot.
    let ngramWindow: MLXArray
}

/// The integer math of the `qwen4_exp` n-gram hash constants.
enum Qwen4ExpNGramMath {
    /// The splitmix64 increment, also the stride of the multiplier seeds.
    static let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15

    /// The first splitmix64 mixing multiplier.
    static let mix1: UInt64 = 0xBF58_476D_1CE4_E5B9

    /// The second splitmix64 mixing multiplier.
    static let mix2: UInt64 = 0x94D0_49BB_1331_11EB

    /// The xor-shift of splitmix64 before its multiply by ``mix1`` (the reference's `>> 30`).
    static let xorShiftBeforeFirstMultiply: UInt64 = 30

    /// The xor-shift of splitmix64 before its multiply by ``mix2`` (the reference's `>> 27`).
    static let xorShiftBeforeSecondMultiply: UInt64 = 27

    /// The xor-shift that ends splitmix64 (the reference's `>> 31`).
    static let finalXorShift: UInt64 = 31

    /// The seed of PLE layer `i` is `seed + layerSeedStride * i` (`_PRIME_1`).
    static let layerSeedStride = 10007

    /// The tokens of the shortest n-gram the hash reads: a token and the one before it.
    static let shortestNGram = 2

    /// Each multiplier is odd: `oddStep * k + 1` (`2 * (x % half) + 1`).
    static let oddStep: UInt64 = 2

    /// The headroom of a product: `token * multiplier` stays below `Int64.max / productHeadroom`.
    static let productHeadroom: Int64 = 2

    /// The smallest prime, the only even one; the odd candidate divisors step by it.
    static let smallestPrime = 2

    /// The smallest odd prime, the first divisor an odd candidate is tried against.
    static let smallestOddPrime = 3

    /// splitmix64, with the 64-bit wraparound of the reference's `& _MASK64`.
    static func splitmix64(_ value: UInt64) -> UInt64 {
        var mixed = value &+ gamma
        mixed = (mixed ^ (mixed >> xorShiftBeforeFirstMultiply)) &* mix1
        mixed = (mixed ^ (mixed >> xorShiftBeforeSecondMultiply)) &* mix2
        return mixed ^ (mixed >> finalXorShift)
    }

    /// Odd hash multipliers, small enough that `token * multiplier` fits in int64
    /// (`_ngram_multipliers`).
    static func multipliers(vocabularySize: Int, ngramSize: Int, seed: Int) -> [Int64] {
        let half = UInt64(max(1, Int64.max / Int64(max(vocabularySize, 1)) / productHeadroom))
        let base = UInt64(bitPattern: Int64(seed))
        return (1 ... ngramSize).map { position in
            let mixed = splitmix64(base &+ gamma &* UInt64(position))
            return Int64(oddStep * (mixed % half) + 1)
        }
    }

    /// The first row of each table in the concatenation of tables of `sizes` rows.
    static func offsets(of sizes: [Int]) -> [Int] {
        Array(sizes.reduce(into: [0]) { $0.append($0[$0.count - 1] + $1) }.dropLast())
    }

    /// Whether `value` is prime (`_is_prime`).
    static func isPrime(_ value: Int) -> Bool {
        guard value >= smallestPrime else { return false }
        guard !value.isMultiple(of: smallestPrime) else { return value == smallestPrime }
        var divisor = smallestOddPrime
        while divisor * divisor <= value {
            if value.isMultiple(of: divisor) { return false }
            divisor += smallestPrime
        }
        return true
    }

    /// `count` consecutive primes after `start`, after skipping the first `skipped` of them.
    ///
    /// Head `g` of the reference reads `_nth_prime_after(start, count: g + 1)`, the
    /// `(g + 1)`-th prime after `start`; this walks the primes once for all heads.
    static func primes(after start: Int, skipping skipped: Int, count: Int) -> [Int] {
        var candidate = start
        func nextPrime() -> Int {
            repeat { candidate += 1 } while !isPrime(candidate)
            return candidate
        }
        for _ in 0 ..< skipped { _ = nextPrime() }
        return (0 ..< count).map { _ in nextPrime() }
    }
}
