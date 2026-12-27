//
//  Qwen4ExpAttention.swift
//  mlx-swift-lm
//
//  Port of the QSA attention of mlx-lm (bf0446b) mlx_lm/models/qwen4_exp/layers.py:
//  `QSAIndexer` and `Attention`.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The sizes of a qwen4_exp full attention layer and of its QSA indexer.
///
/// The fields mirror the text configuration of the checkpoint; the model reads them from its
/// own configuration. It decodes from keys named like its fields.
struct Qwen4ExpAttentionConfiguration: Sendable, Decodable {
    /// The width of the hidden states.
    let hiddenSize: Int
    /// The query heads of the attention.
    let attentionHeads: Int
    /// The key and value heads of the attention.
    let kvHeads: Int
    /// The width of one attention head.
    let headDim: Int
    /// The epsilon of every RMSNorm of the layer.
    let rmsNormEps: Float
    /// The RoPE base of the attention and of the indexer.
    let ropeTheta: Float
    /// The part of ``headDim`` that RoPE rotates, in the attention and in the indexer.
    let partialRotaryFactor: Float
    /// The query heads of the indexer.
    let indexerHeads: Int
    /// The key heads of the indexer. The reference reads one key head.
    let indexerKVHeads: Int
    /// The width of one indexer head.
    let indexerHeadDim: Int
    /// The most past tokens a query attends to once the context passes this many tokens.
    let indexerBudget: Int
    /// The tokens of one compressed key block.
    let indexerCompressRatio: Int

    /// The rotated dimensions of each head: the attention and the indexer both rotate
    /// `headDim * partialRotaryFactor` dimensions, as the reference does.
    var rotaryDimensions: Int { Int(Float(headDim) * partialRotaryFactor) }
}

/// The axes of a `[batch, tokens, heads, dim]` tensor.
private enum ProjectedAxis {
    /// The rows of the batch.
    static let batch = 0
    /// The tokens of the call.
    static let tokens = 1
    /// The heads.
    static let heads = 2
    /// The width of one head.
    static let dim = 3
}

/// The axis order that swaps the tokens and the heads of a `[batch, tokens, heads, dim]`
/// tensor, and back.
private let swappedTokensAndHeads = [
    ProjectedAxis.batch, ProjectedAxis.heads, ProjectedAxis.tokens, ProjectedAxis.dim,
]

/// The places of the two children of the cache of a qwen4_exp full attention layer.
enum Qwen4ExpAttentionCacheChild {
    /// The attention keys and values.
    static let attention = 0
    /// The indexer keys, beside a one-wide placeholder for the values that nothing reads.
    static let indexer = 1
}

/// The cache of the indexer keys of a qwen4_exp full attention layer: the keys, beside a
/// one-wide placeholder for the values that nothing reads, and the pooled key blocks of the
/// indexer.
///
/// The cache keeps each complete block of keys pooled, normed and rotated, as the indexer scores
/// it: block `n` pools keys `n * ratio ..< (n + 1) * ratio` from the first token. A decode step
/// past the budget then pools only the block it completes, instead of every block. The blocks
/// are a function of the keys, so a trim drops the blocks it leaves incomplete, and a prompt
/// cache file does not save them: a loaded cache pools them again at its first call past the
/// budget, which also restores a file that an earlier version saved.
///
/// It is an `AuxiliaryKVCache`. The indexer picks blocks with these keys and never attends over
/// them, so KV quantization (affine, TurboQuant, variance-normalized), the capacity of a window
/// and ``KVCacheStatus`` leave it alone, while generation still trims, copies, checkpoints and
/// saves it with the attention cache beside it.
///
/// Beside a rotating attention window it keeps no keys. The indexer pools its key blocks by
/// absolute position from the first token, which a ring that evicts and reorders its rows
/// cannot give, so the window bounds the past of each query instead and the indexer gives no
/// mask (see ``Qwen4ExpIndexer``). The cache then counts the tokens only, to stay in step with
/// the attention cache through trims, rewinds and saves.
///
/// It also carries the left padding of a left-padded batch for the attention side (see
/// ``leftPadding``).
final class Qwen4ExpIndexerKeyCache: BaseKVCache, AuxiliaryKVCache, PromptCacheRestorable {
    /// The class name of the cache in a prompt cache file.
    override class var serializedClassName: String? { "MLXLLM.Qwen4ExpIndexerKeyCache" }

    /// Registers the type for prompt cache files once, on first use, so that a file saved in
    /// another process loads.
    ///
    /// The registration fails only when another type took the class name. The cache then still
    /// works: saving it throws a ``KVCacheError`` that names the other type, so the failure is
    /// logged here rather than stopping the process.
    private static let registration: Void = {
        do {
            try registerKVCacheType(Qwen4ExpIndexerKeyCache.self)
        } catch {
            logger.error("Cannot register the qwen4_exp indexer cache: \(error)")
        }
    }()

    /// The label of the log of the cache.
    static let logLabel = "Qwen4ExpIndexerKeyCache"

    /// The log of the prompt cache registration and of a rejected meta state. Each use makes
    /// the logger again, so it writes through the ``MLXLogger/factory`` installed at that time;
    /// both events are rare.
    private static var logger: MLXLogger { MLXLogger(label: logLabel) }

    /// The meta state of a cache that keeps the keys.
    private static let keysMode = "keys"

    /// The meta state of a cache that counts the tokens only.
    private static let countMode = "count"

    /// The values of the meta state without a left padding: the mode, then the offset.
    private static let metaStateCount = 2

    /// The values of the meta state with a left padding: the mode, the offset, then the left
    /// padding of each row, joined by commas.
    private static let paddedMetaStateCount = 3

    /// The place of the mode in the meta state.
    private static let modeIndex = 0

    /// The place of the offset in the meta state.
    private static let offsetIndex = 1

    /// The place of the left padding in the meta state.
    private static let leftPaddingIndex = 2

    /// The separator of the rows of the left padding in the meta state.
    private static let leftPaddingSeparator: Character = ","

    /// The arrays of the state of a cache that holds keys: the keys and the placeholder.
    private static let keysStateCount = 2

    /// The axis of the rows in a `[batch, heads, tokens, dim]` key array.
    private static let batchAxis = 0

    /// The axis of the tokens in a `[batch, heads, tokens, dim]` key array.
    private static let tokenAxis = 2

    /// The axis of the one key head in a `[batch, 1, tokens, dim]` key array.
    private static let headAxis = 1

    /// The width of the value placeholder: nothing reads the values.
    private static let placeholderValueWidth = 1

    /// Whether the cache keeps the keys: `false` beside a rotating attention window.
    let storesKeys: Bool

    /// The keys and the value placeholder, while ``storesKeys``.
    private var storage = KVCacheSimple()

    /// The pooled key blocks, shape `[batch, 1, blocks, headDim]`, beside a placeholder for the
    /// values. The indexer keeps them in float32, the dtype it scores them in, so that a step
    /// does not convert every block again.
    private var blockStorage = KVCacheSimple()

    /// The keys of one pooled block, from the first append of blocks on.
    private var tokensPerBlock: Int?

    /// The left padding of each row of a left-padded batch, `[B]`, or `nil` for a batch
    /// without padding.
    ///
    /// The fork has no batch attention cache, which keeps the padding in mlx-lm
    /// (`BatchKVCache.left_padding`). The linear caches hold it too
    /// (``ArraysCache/sequenceLeftPadding``), but ``ArraysCache/finalize()`` clears it after
    /// each call that `withPreparedCache` runs, as mlx-lm does. ``Qwen4ExpModelInner`` copies
    /// the padding here at the first call of the batch; this cache keeps it through
    /// ``finalize()``, copies, rewinds and prompt cache files, so the attention layers mask the
    /// padding of each row at every call. A trim that empties the cache drops it: no row holds
    /// a token then.
    var leftPadding: MLXArray?

    /// A cache that keeps the keys, or beside a window one that counts the tokens only.
    ///
    /// - Parameter storesKeys: Whether the cache keeps the keys.
    init(storesKeys: Bool = true) {
        _ = Self.registration
        self.storesKeys = storesKeys
        super.init()
    }

    /// The mode of the meta state.
    private var mode: String { storesKeys ? Self.keysMode : Self.countMode }

    /// Appends the keys and the placeholder values of one call.
    ///
    /// - Returns: Every key and placeholder of the cache.
    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        precondition(storesKeys, "a windowed indexer cache counts the tokens and keeps no keys")
        let all = storage.update(keys: keys, values: values)
        offset = storage.offset
        return all
    }

    /// The one-wide placeholder values beside `keys`, which nothing reads.
    ///
    /// - Parameter keys: The keys, shape `[batch, heads, tokens, dim]`.
    /// - Returns: Zeros of shape `[batch, heads, tokens, 1]`.
    static func placeholderValues(for keys: MLXArray) -> MLXArray {
        var shape = keys.shape
        shape[shape.count - 1] = placeholderValueWidth
        return MLXArray.zeros(shape, dtype: keys.dtype)
    }

    /// The number of pooled blocks the cache keeps.
    var blockCount: Int { blockStorage.offset }

    /// The pooled blocks the cache keeps, shape `[batch, blocks, headDim]`, or `nil` for none.
    var blocks: MLXArray? {
        guard blockCount > 0, let stored = blockStorage.currentKeyValues() else { return nil }
        return stored.keys.squeezed(axis: Self.headAxis)
    }

    /// Appends the pooled blocks that follow the cached ones.
    ///
    /// - Parameters:
    ///   - blocks: The next pooled blocks, shape `[batch, blocks, headDim]`.
    ///   - tokensPerBlock: The keys of one block, which a trim reads to drop the blocks it
    ///     leaves incomplete.
    /// - Returns: Every pooled block of the cache, shape `[batch, blocks, headDim]`.
    func appendBlocks(_ blocks: MLXArray, tokensPerBlock: Int) -> MLXArray {
        precondition(storesKeys, "a windowed indexer cache keeps no blocks")
        preconditionOnResults(
            (blockCount + blocks.dim(1)) * tokensPerBlock <= offset,
            "an indexer cache keeps only complete blocks")
        self.tokensPerBlock = tokensPerBlock
        let rows = blocks.expandedDimensions(axis: Self.headAxis)
        return blockStorage.update(keys: rows, values: Self.placeholderValues(for: rows)).0
            .squeezed(axis: Self.headAxis)
    }

    /// Counts the tokens of one call, whose keys a windowed cache does not keep.
    ///
    /// - Parameter count: The tokens of the call.
    func count(_ count: Int) {
        precondition(!storesKeys, "an indexer cache that keeps keys appends them")
        offset += count
    }

    override func innerState() -> [MLXArray] {
        storage.innerState() + blockStorage.innerState()
    }

    /// Every array the cache holds: the keys and their placeholder, and the pooled blocks and
    /// theirs, which ``state`` leaves out.
    ///
    /// Nothing reads the placeholder of the blocks, so only this evaluation collapses the graph
    /// that each append of blocks extends. Left to ``state``, that graph keeps a buffer of each
    /// append alive for as long as the cache and its copies live, and a cluster worker that
    /// keeps a session's cache for hundreds of calls reaches the Metal limit of live buffers.
    override var evaluationState: [MLXArray] {
        innerState()
    }

    /// The keys and the value placeholder; the pooled blocks are not part of it (see
    /// ``Qwen4ExpIndexerKeyCache``). Setting it drops the pooled blocks.
    override var state: [MLXArray] {
        get { storage.state }
        set {
            storage = KVCacheSimple()
            if !newValue.isEmpty {
                storage.state = newValue
            }
            blockStorage = KVCacheSimple()
            tokensPerBlock = nil
            offset = storage.offset
        }
    }

    /// The mode, the offset and, for a left-padded batch, the left padding of each row joined
    /// by commas. Setting it takes the offset and the left padding of a meta state that
    /// ``validatedMetaState(_:)`` accepts, and logs a warning for any other and keeps the cache
    /// as it was: a prompt cache file is checked by
    /// ``validatePromptCacheRestore(state:metaState:)``, which throws a ``KVCacheError`` for a
    /// malformed meta state before any setter runs.
    override var metaState: [String] {
        get {
            let base = [mode, String(offset)]
            guard let leftPadding else { return base }
            return base
                + [
                    leftPadding.asArray(Int.self).map(String.init)
                        .joined(separator: String(Self.leftPaddingSeparator))
                ]
        }
        set {
            do {
                let validated = try validatedMetaState(newValue)
                offset = validated.offset
                leftPadding = validated.leftPadding.rows.map { MLXArray($0) }
            } catch {
                Self.logger.warning("Ignored the meta state \(newValue): \(error)")
            }
        }
    }

    /// The lengths of a meta state: without and with a left padding.
    private static let metaStateCounts = metaStateCount ... paddedMetaStateCount

    /// The left padding that a meta state saves.
    private struct SavedLeftPadding {
        /// The left padding of each row, or `nil` when the meta state saves none.
        let rows: [Int]?
    }

    /// The values of a meta state that ``validatedMetaState(_:)`` accepts.
    private struct ValidatedMetaState {
        /// The offset, which is not negative.
        let offset: Int
        /// The left padding the meta state saves.
        let leftPadding: SavedLeftPadding
    }

    /// The offset and the left padding of a meta state of the mode of this cache.
    ///
    /// - Parameter metaState: The mode, the offset and, optionally, the left padding of each
    ///   row.
    /// - Returns: The offset, which is not negative, and the saved left padding.
    /// - Throws: ``KVCacheError`` when the meta state does not hold the mode of this cache and
    ///   an offset, or when its left padding is not a count for each row.
    private func validatedMetaState(_ metaState: [String]) throws -> ValidatedMetaState {
        guard Self.metaStateCounts.contains(metaState.count), metaState[Self.modeIndex] == mode,
            let offset = Int(metaState[Self.offsetIndex]), offset >= 0
        else {
            throw KVCacheError(
                message: "The prompt cache holds an indexer cache of another mode or offset.")
        }
        return ValidatedMetaState(
            offset: offset, leftPadding: try Self.leftPadding(in: metaState))
    }

    /// The left padding of a meta state.
    ///
    /// - Parameter metaState: The meta state.
    /// - Returns: The left padding it saves, which holds no rows when it saves none.
    /// - Throws: ``KVCacheError`` when the saved padding is not a count for each row.
    private static func leftPadding(in metaState: [String]) throws -> SavedLeftPadding {
        guard metaState.indices.contains(leftPaddingIndex) else {
            return SavedLeftPadding(rows: nil)
        }
        let rows = metaState[leftPaddingIndex].split(
            separator: leftPaddingSeparator, omittingEmptySubsequences: false)
        let padding = rows.compactMap { Int($0) }
        guard padding.count == rows.count, padding.allSatisfy({ $0 >= 0 }) else {
            throw KVCacheError(
                message:
                    "The prompt cache holds an indexer left padding that is not a count per row.")
        }
        return SavedLeftPadding(rows: padding)
    }

    override var isTrimmable: Bool { true }

    @discardableResult
    override func trim(_ n: Int) -> Int {
        let trimmed = min(offset, n)
        if storesKeys {
            storage.trim(trimmed)
        }
        offset -= trimmed
        if offset == 0 {
            leftPadding = nil
        }
        if let tokensPerBlock {
            blockStorage.trim(max(0, blockCount - offset / tokensPerBlock))
        }
        return trimmed
    }

    override func copy() -> any KVCache {
        let copy = Qwen4ExpIndexerKeyCache(storesKeys: storesKeys)
        copy.storage = Self.copied(storage)
        copy.blockStorage = Self.copied(blockStorage)
        copy.tokensPerBlock = tokensPerBlock
        copy.offset = offset
        copy.leftPadding = leftPadding
        return copy
    }

    /// A copy of the live rows of `storage`.
    private static func copied(_ storage: KVCacheSimple) -> KVCacheSimple {
        let copy = KVCacheSimple()
        let state = storage.state
        if !state.isEmpty {
            copy.state = state.map { $0[.ellipsis] }
        }
        return copy
    }

    // MARK: - Prompt cache files

    /// Checks that the saved values are a cache of the mode of this one: the keys of `offset`
    /// tokens, or no array for a counting cache, and a left padding, when the file saves one,
    /// that is a count for each row of the saved keys.
    ///
    /// - Throws: ``KVCacheError`` when the values do not fit.
    func validatePromptCacheRestore(state: [MLXArray], metaState: [String]) throws {
        let validated = try validatedMetaState(metaState)
        let offset = validated.offset
        let padding = validated.leftPadding
        let fits =
            storesKeys
            ? (state.isEmpty && offset == 0)
                || (state.count == Self.keysStateCount
                    && state.allSatisfy {
                        $0.ndim > Self.tokenAxis && $0.dim(Self.tokenAxis) == offset
                    })
            : state.isEmpty
        guard fits else {
            throw KVCacheError(
                message: "The prompt cache holds indexer keys that do not fit their offset.")
        }
        if let rows = padding.rows?.count {
            guard state.allSatisfy({ $0.dim(Self.batchAxis) == rows }) else {
                throw KVCacheError(
                    message:
                        "The prompt cache holds an indexer left padding for other rows."
                )
            }
        }
    }

    func restorePromptCache(state: [MLXArray], metaState: [String]) {
        self.state = state
        self.metaState = metaState
    }

    /// Rebuilds the cache from the values that a prompt cache file saved.
    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        let cache = Qwen4ExpIndexerKeyCache(
            storesKeys: metaState.indices.contains(modeIndex) && metaState[modeIndex] == keysMode)
        try cache.validatePromptCacheRestore(state: state, metaState: metaState)
        cache.restorePromptCache(state: state, metaState: metaState)
        return cache
    }
}

/// The positions of the tokens of one call, per row of the batch.
///
/// A left-padded row starts its real tokens after its padding, so its positions are the buffer
/// positions minus the padding, as the per-row offset of the batch cache of the reference.
struct Qwen4ExpPositions {
    /// The tokens that the cache held before the call, padding included.
    let cacheOffset: Int
    /// The left padding of each row, shape `[batch]`, or `nil` for no padding.
    let leftPadding: MLXArray?

    /// The RoPE offset of the first token of the call: one scalar without padding, one offset
    /// per row with it.
    var ropeOffset: RoPEOffset {
        guard let leftPadding else { return .scalar(cacheOffset) }
        return .batch(MLXArray(Int32(cacheOffset)) - leftPadding.asType(.int32))
    }

    /// The position of the first token of the call, shape `[batch, 1]`, or `[1, 1]` without
    /// padding.
    var firstPositions: MLXArray {
        let start = MLXArray(Int32(cacheOffset))
        guard let leftPadding else { return start.reshaped(1, 1) }
        return (start - leftPadding.asType(.int32)).reshaped(-1, 1)
    }

    /// The left padding of each row, shape `[batch]`; zeros without padding.
    func padding(rows: Int) -> MLXArray {
        leftPadding?.asType(.int32) ?? MLXArray.zeros([rows], dtype: .int32)
    }

    /// The positions of the tokens of the call from its token `tokens` on.
    ///
    /// - Parameter tokens: The tokens of the call before the first one of the result.
    /// - Returns: The positions of a call that starts `tokens` tokens later.
    func advanced(by tokens: Int) -> Qwen4ExpPositions {
        Qwen4ExpPositions(cacheOffset: cacheOffset + tokens, leftPadding: leftPadding)
    }
}

/// The QSA indexer of qwen4_exp: it picks, for each query, a budget of compressed key blocks of
/// the past, and gives the boolean mask of the picked tokens.
///
/// The indexer keeps its own keys in a cache beside the attention cache. Below the budget every
/// past token fits and it picks nothing, after only its projection and the key append, so the
/// attention keeps its causal mask and its fast path.
final class Qwen4ExpIndexer: Module {
    @ModuleInfo(key: "index_qk_proj") var indexQKProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayerNorm: RMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: RMSNorm

    /// The query heads.
    let heads: Int
    /// The width of one head.
    let headDim: Int
    /// The most past tokens a query attends to.
    let budget: Int
    /// The tokens of one compressed key block.
    let compressRatio: Int
    /// The most key blocks a query picks.
    let blockTopK: Int

    /// The RoPE of the queries.
    let rope: RoPE
    /// The RoPE of the key blocks: block `n` stands at position `n * compressRatio`.
    let blockRope: RoPE

    /// The axis of the key blocks in the score tensor `[batch, queries, blocks]`.
    private static let blockAxis = -1

    /// The axis of the tokens of one block in the pooled tensor `[batch, blocks, ratio, dim]`.
    private static let tokensOfBlockAxis = 2

    /// The most query rows the indexer scores at once when a call's block scores pass
    /// ``scoreBufferBudgetBytes``: the generic prefill step. The float32 block scores of a call
    /// hold `rows * keys / compressRatio * heads` numbers, so a prefill step of 2048 rows at 100k
    /// keys scores its rows in chunks of this many and keeps the score buffer of a step of 512
    /// (about 0.2 GB per layer, not 0.8 GB).
    static let scoredRowsPerChunk = PrefillParameters.defaultStepSize

    /// The bytes of float32 block scores up to which a call scores every row at once: those of
    /// a step of 2048 rows at 32k keys. Each chunk is evaluated before the next, a sync that
    /// cost a step of 2048 rows at 8k keys about a fifth of its time, so a call below the
    /// budget keeps one chunk.
    static let scoreBufferBudgetBytes = 256 << 20

    /// The bytes of one float32 block score.
    private static let scoreBytes = MemoryLayout<Float>.size

    /// The query rows of each chunk of a call: every row while its block scores fit in
    /// ``scoreBufferBudgetBytes``, else ``scoredRowsPerChunk``.
    ///
    /// - Parameters:
    ///   - batch: The rows of the batch.
    ///   - tokens: The queries of the call.
    ///   - keyCount: The keys of the cache.
    /// - Returns: The query rows of each chunk.
    private func rowsPerChunk(batch: Int, tokens: Int, keyCount: Int) -> Int {
        let bytesPerRow = batch * (keyCount / compressRatio) * heads * Self.scoreBytes
        return tokens * bytesPerRow > Self.scoreBufferBudgetBytes
            ? Self.scoredRowsPerChunk : tokens
    }

    init(_ configuration: Qwen4ExpAttentionConfiguration) {
        heads = configuration.indexerHeads
        headDim = configuration.indexerHeadDim
        budget = configuration.indexerBudget
        compressRatio = configuration.indexerCompressRatio
        blockTopK = configuration.indexerBudget / configuration.indexerCompressRatio
        rope = RoPE(
            dimensions: configuration.rotaryDimensions, traditional: false,
            base: configuration.ropeTheta)
        blockRope = RoPE(
            dimensions: configuration.rotaryDimensions, traditional: false,
            base: configuration.ropeTheta, scale: Float(configuration.indexerCompressRatio))
        _indexQKProj.wrappedValue = Linear(
            configuration.hiddenSize,
            (configuration.indexerHeads + configuration.indexerKVHeads)
                * configuration.indexerHeadDim,
            bias: false)
        _qLayerNorm.wrappedValue = RMSNorm(
            dimensions: configuration.indexerHeadDim, eps: configuration.rmsNormEps)
        _kLayerNorm.wrappedValue = RMSNorm(
            dimensions: configuration.indexerHeadDim, eps: configuration.rmsNormEps)
        super.init()
    }

    /// Appends the keys of `x` to `cache` and gives the sparse mask of the call, as the
    /// reference computes it: every block pooled again from the keys.
    ///
    /// - Parameters:
    ///   - x: The hidden states of the call, shape `[batch, tokens, hidden]`.
    ///   - cache: The indexer cache, which this call extends, or `nil` for no past.
    ///   - leftPadding: The left padding of each row, shape `[batch]`, or `nil`.
    /// - Returns: The boolean mask of the kept keys, shape `[batch, 1, tokens, keys]`, causal and
    ///   without padding, or `nil` when every past token fits in the budget or a window bounds
    ///   the past (a ``Qwen4ExpIndexerKeyCache`` that keeps no keys).
    func callAsFunction(_ x: MLXArray, cache: KVCache?, leftPadding: MLXArray? = nil) -> MLXArray? {
        select(
            projected: indexQKProj(x), cache: cache, leftPadding: leftPadding,
            cachesBlocks: false)?.mask
    }

    /// Appends the keys of a call to `cache` and picks the key blocks of each query, from the
    /// output of ``indexQKProj``.
    ///
    /// - Parameters:
    ///   - projected: The indexer projection of the call, shape `[batch, tokens, (heads + 1) *
    ///     headDim]`: the queries, then the key.
    ///   - cache: The indexer cache, which this call extends, or `nil` for no past.
    ///   - leftPadding: The left padding of each row, shape `[batch]`, or `nil`.
    ///   - cachesBlocks: Whether the call scores the pooled blocks that a
    ///     ``Qwen4ExpIndexerKeyCache`` keeps, and pools only the blocks it lacks, instead of
    ///     pooling every block again as the reference does. A left-padded call pools every block
    ///     either way: its blocks start at the padding of each row.
    /// - Returns: The picked blocks, or `nil` when every past token fits in the budget or a
    ///   window bounds the past (a ``Qwen4ExpIndexerKeyCache`` that keeps no keys).
    func select(
        projected: MLXArray, cache: KVCache?, leftPadding: MLXArray?, cachesBlocks: Bool
    ) -> Qwen4ExpBlockSelection? {
        let batch = projected.dim(0)
        let tokens = projected.dim(1)
        // Beside a window the window bounds the past: the window mask is enough.
        if let windowed = cache as? Qwen4ExpIndexerKeyCache, !windowed.storesKeys {
            windowed.count(tokens)
            return nil
        }
        let queryWidth = heads * headDim
        let positions = Qwen4ExpPositions(cacheOffset: cache?.offset ?? 0, leftPadding: leftPadding)
        let newKeys = projected[.ellipsis, queryWidth...].reshaped(batch, 1, tokens, headDim)
        let keys = appendKeys(newKeys, to: cache)[0..., 0]

        // Every visible token fits in the budget: the causal mask is enough.
        guard keys.dim(1) > budget else { return nil }

        let indexerCache = cachesBlocks ? cache as? Qwen4ExpIndexerKeyCache : nil
        let pooled =
            indexerCache.map { cachedBlocks(keys, cache: $0, positions: positions) }
            ?? pooledBlocks(keys, positions: positions)
        let queries = projected[.ellipsis, ..<queryWidth].reshaped(batch, tokens, heads, headDim)
        return selection(
            queries: queries, pooled: pooled, keyCount: keys.dim(1), positions: positions)
    }

    /// Appends `keys` to `cache` with a one-wide placeholder for the values.
    ///
    /// - Returns: Every key of the cache, shape `[batch, 1, keys, headDim]`, or `keys` without a
    ///   cache.
    private func appendKeys(_ keys: MLXArray, to cache: KVCache?) -> MLXArray {
        guard let cache else { return keys }
        return cache.update(
            keys: keys, values: Qwen4ExpIndexerKeyCache.placeholderValues(for: keys)
        ).0
    }

    /// The blocks that each query of a call picks, with what the mask and the gather of their
    /// tokens read.
    ///
    /// A call whose block scores pass ``scoreBufferBudgetBytes``, a long prefill step, scores
    /// its rows ``scoredRowsPerChunk`` at a time and evaluates the top blocks of each chunk
    /// before the next, so the float32 block scores of only one chunk are alive. Any other call,
    /// a decode step or a verify among them, is one chunk and evaluates nothing here.
    ///
    /// - Parameters:
    ///   - queries: The queries of the call, shape `[batch, tokens, heads, headDim]`.
    ///   - pooled: Every pooled block, shape `[batch, blocks, headDim]`.
    ///   - keyCount: The keys of the cache.
    ///   - positions: The positions of the call.
    /// - Returns: The selection of the call.
    private func selection(
        queries: MLXArray, pooled: MLXArray, keyCount: Int, positions: Qwen4ExpPositions
    ) -> Qwen4ExpBlockSelection {
        selection(
            queries: queries, pooled: pooled, keyCount: keyCount, positions: positions,
            chunkRows: rowsPerChunk(
                batch: queries.dim(0), tokens: queries.dim(1), keyCount: keyCount))
    }

    /// The selection of ``selection(queries:pooled:keyCount:positions:)``, scored `chunkRows`
    /// query rows at a time.
    ///
    /// - Parameters:
    ///   - queries: The queries of the call, shape `[batch, tokens, heads, headDim]`.
    ///   - pooled: Every pooled block, shape `[batch, blocks, headDim]`.
    ///   - keyCount: The keys of the cache.
    ///   - positions: The positions of the call.
    ///   - chunkRows: The query rows of each chunk; each chunk of a call of several is
    ///     evaluated before the next.
    /// - Returns: The selection of the call.
    func selection(
        queries: MLXArray, pooled: MLXArray, keyCount: Int, positions: Qwen4ExpPositions,
        chunkRows: Int
    ) -> Qwen4ExpBlockSelection {
        let tokens = queries.dim(1)
        let starts = Array(stride(from: 0, to: tokens, by: chunkRows))
        let chunks = starts.map { start in
            let chunk = chunkSelection(
                queries: queries[0..., start ..< min(start + chunkRows, tokens)],
                pooled: pooled, positions: positions.advanced(by: start))
            // MLX evaluates one graph of every chunk at once, which holds the scores of all of
            // them; each chunk is evaluated before the next is built, so only one is alive.
            if starts.count > 1 {
                eval(chunk.top, chunk.picked, chunk.completeBlocks)
            }
            return chunk
        }
        /// One part of every chunk, joined along the query rows.
        func joined(_ part: (ChunkSelection) -> MLXArray) -> MLXArray {
            chunks.count == 1 ? part(chunks[0]) : concatenated(chunks.map(part), axis: 1)
        }
        return Qwen4ExpBlockSelection(
            top: joined { $0.top }, picked: joined { $0.picked },
            completeBlocks: joined { $0.completeBlocks },
            padding: positions.padding(rows: queries.dim(0)),
            isPadded: positions.leftPadding != nil, keyCount: keyCount,
            compressRatio: compressRatio)
    }

    /// The blocks that the queries of one chunk pick: the parts of a
    /// ``Qwen4ExpBlockSelection`` that follow the rows of the chunk.
    private struct ChunkSelection {
        /// The top blocks of each query, shape `[batch, rows, picks]`, int32.
        let top: MLXArray
        /// Whether each block of ``top`` is complete before its query, shape
        /// `[batch, rows, picks]`.
        let picked: MLXArray
        /// The complete blocks before each query, shape `[batch, rows]`, int32.
        let completeBlocks: MLXArray
    }

    /// The blocks that each query of one chunk picks.
    ///
    /// - Parameters:
    ///   - queries: The queries of the chunk, shape `[batch, rows, heads, headDim]`.
    ///   - pooled: Every pooled block, shape `[batch, blocks, headDim]`.
    ///   - positions: The positions of the first row of the chunk.
    /// - Returns: The top blocks of the chunk.
    private func chunkSelection(
        queries: MLXArray, pooled: MLXArray, positions: Qwen4ExpPositions
    ) -> ChunkSelection {
        let batch = queries.dim(0)
        let tokens = queries.dim(1)
        let blockCount = pooled.dim(1)
        let scores = blockScores(
            queries: queries, pooled: pooled, ropeOffset: positions.ropeOffset)

        // Only blocks fully in the query's past; positions exclude the padding.
        let queryPositions = positions.firstPositions + MLXArray(Int32(0) ..< Int32(tokens))
        let completeBlocks = floorDivide(
            maximum(queryPositions + 1, 0), MLXArray(Int32(compressRatio)))
        let topCount = min(blockTopK, blockCount)
        if Qwen4ExpBlockTopKKernel.canRun(k: topCount, blocks: blockCount) {
            // The blocks of the stable partition below, in its order, in one dispatch.
            let top = Qwen4ExpBlockTopKKernel.topBlocks(
                scores: scores, completeBlocks: broadcast(completeBlocks, to: [batch, tokens]),
                k: topCount)
            return ChunkSelection(
                top: top,
                picked: top .< completeBlocks.expandedDimensions(axis: Self.blockAxis),
                completeBlocks: completeBlocks)
        }
        // MLX builds the block numbers of this fallback: a Swift range of every block, built on
        // the host, costs about 50 ns a block, 1.1 ms of each layer at 90k keys (^kzjzz19).
        let visible = broadcast(
            MLXArray.arange(blockCount, dtype: .int32)
                .< completeBlocks.expandedDimensions(axis: Self.blockAxis),
            to: [batch, tokens, blockCount])
        let top = argPartition(
            -which(visible, scores, MLXArray(-Float.infinity)), kth: topCount - 1,
            axis: Self.blockAxis
        )[.ellipsis, ..<topCount].asType(.int32)
        return ChunkSelection(
            top: top, picked: takeAlong(visible, top, axis: Self.blockAxis),
            completeBlocks: completeBlocks)
    }

    /// Every pooled block of `keys`, from the blocks `cache` keeps: the call pools only the
    /// blocks that the cache lacks, and the cache keeps them. A left-padded call pools every
    /// block of its rows instead (see ``select(projected:cache:leftPadding:cachesBlocks:)``).
    ///
    /// - Parameters:
    ///   - keys: Every key of the cache, shape `[batch, keys, headDim]`.
    ///   - cache: The indexer cache, which holds `keys`.
    ///   - positions: The positions of the call.
    /// - Returns: The pooled blocks, shape `[batch, blocks, headDim]`, in float32 when the cache
    ///   keeps them.
    private func cachedBlocks(
        _ keys: MLXArray, cache: Qwen4ExpIndexerKeyCache, positions: Qwen4ExpPositions
    ) -> MLXArray {
        guard positions.leftPadding == nil else { return pooledBlocks(keys, positions: positions) }
        let blockCount = keys.dim(1) / compressRatio
        let cachedCount = cache.blockCount
        preconditionOnResults(
            cachedCount <= blockCount, "the indexer cache keeps only complete blocks")
        if cachedCount == blockCount, let blocks = cache.blocks {
            return blocks
        }
        // Float32 holds each pooled value exactly, and the scores read the blocks in float32,
        // so the cache keeps them in float32 and a step converts none of them.
        return cache.appendBlocks(
            pooledBlocks(keys, blocks: cachedCount ..< blockCount).asType(.float32),
            tokensPerBlock: compressRatio)
    }

    /// The mean of each block of ``compressRatio`` keys after a row's padding, normalized and
    /// rotated to the position of its first token: every block of `keys`, as the reference
    /// pools them at each call.
    ///
    /// - Parameters:
    ///   - keys: Every key of the cache, shape `[batch, keys, headDim]`.
    ///   - positions: The positions of the call, whose left padding starts the blocks of each
    ///     row.
    /// - Returns: The pooled blocks, shape `[batch, blocks, headDim]`.
    func pooledBlocks(_ keys: MLXArray, positions: Qwen4ExpPositions) -> MLXArray {
        let keyCount = keys.dim(1)
        let blockCount = keyCount / compressRatio
        guard let leftPadding = positions.leftPadding else {
            return pooledBlocks(keys, blocks: 0 ..< blockCount)
        }
        // With left padding, each row's blocks start at its first real token. A block that runs
        // past the buffer is never visible.
        let gathered = minimum(
            leftPadding.asType(.int32).reshaped(-1, 1)
                + MLXArray.arange(blockCount * compressRatio, dtype: .int32),
            MLXArray(Int32(keyCount - 1)))
        return normalizedBlocks(
            takeAlong(keys, gathered.expandedDimensions(axis: -1), axis: 1), firstBlock: 0)
    }

    /// The pooled blocks `blocks` of `keys` without padding: block `n` pools keys
    /// `n * compressRatio ..< (n + 1) * compressRatio`.
    ///
    /// - Parameters:
    ///   - keys: Every key of the cache, shape `[batch, keys, headDim]`.
    ///   - blocks: The blocks to pool.
    /// - Returns: The pooled blocks, shape `[batch, blocks.count, headDim]`.
    private func pooledBlocks(_ keys: MLXArray, blocks: Range<Int>) -> MLXArray {
        normalizedBlocks(
            keys[0..., (blocks.lowerBound * compressRatio) ..< (blocks.upperBound * compressRatio)],
            firstBlock: blocks.lowerBound)
    }

    /// The mean of each run of ``compressRatio`` keys, normalized and rotated to the position of
    /// its first token. Each block is pooled, normed and rotated on its own, so a block pooled
    /// alone equals the same block pooled among all of them.
    ///
    /// - Parameters:
    ///   - tokens: The keys of whole blocks, shape `[batch, blocks * compressRatio, headDim]`.
    ///   - firstBlock: The index of the first block, whose position RoPE takes.
    /// - Returns: The pooled blocks, shape `[batch, blocks, headDim]`.
    private func normalizedBlocks(_ tokens: MLXArray, firstBlock: Int) -> MLXArray {
        let pooled = tokens.reshaped(tokens.dim(0), -1, compressRatio, headDim)
            .asType(.float32).mean(axis: Self.tokensOfBlockAxis).asType(tokens.dtype)
        return blockRope(kLayerNorm(pooled), offset: firstBlock)
    }

    /// The score of each block for each query: the sum over the heads of `relu(q · k)`, over
    /// the square root of the head width.
    ///
    /// - Returns: The scores in float32, shape `[batch, tokens, blocks]`.
    private func blockScores(queries: MLXArray, pooled: MLXArray, ropeOffset: RoPEOffset)
        -> MLXArray
    {
        let rotated = applyRotaryPosition(
            rope, to: qLayerNorm(queries).transposed(axes: swappedTokensAndHeads),
            offset: ropeOffset)
        let scores = einsum(
            "bhsd,bnd->bsnh", rotated.asType(.float32), pooled.asType(.float32))
        return maximum(scores, 0).sum(axis: -1) / sqrt(Float(headDim))
    }
}

/// The full attention layer of qwen4_exp: gated attention whose query projection also carries
/// the output gate, with the QSA indexer picking the keys once the context passes its budget.
///
/// Its cache is ``makeCache()``: the attention keys and values, then the indexer keys. Both
/// children take every token, so they trim, copy and serialize in step.
final class Qwen4ExpAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    @ModuleInfo(key: "indexer") var indexer: Qwen4ExpIndexer

    /// The query heads: all of them, or the share of one tensor-parallel process.
    private(set) var attentionHeads: Int
    /// The key and value heads: all of them, or the share of one tensor-parallel process.
    private(set) var kvHeads: Int
    /// The factor of each score before the softmax.
    let scale: Float
    /// The partial RoPE of the queries and keys.
    let rope: RoPE

    /// Whether a call past the indexer budget keeps the pooled key blocks in the indexer cache
    /// and, for a decode step or a speculative verify, attends over the gathered keys of the
    /// blocks each query picks (see ``attend(_:mask:cache:leftPadding:)``). `false` takes the
    /// path of the mlx-lm reference at every call: every block pooled again, and every key
    /// masked. The two give the same output up to the order of the sums; the profile and the
    /// parity tests compare them.
    var gathersSparseAttention = true

    /// The query projection holds the queries, then the output gate: two halves per head.
    private static let queryProjectionParts = 2

    /// The axis of the tokens in a `[batch, heads, tokens, headDim]` array.
    private static let tokenAxis = 2

    /// The places of the outputs of ``fusedProjection``, in the order of its keys.
    private enum ProjectionPart {
        static let queries = 0
        static let keys = 1
        static let values = 2
        static let indexer = 3
    }

    /// The query, key, value and indexer projections as one quantized matmul for a decode
    /// step or a short verify, once the loader prepares them.
    private let fusedProjection = FusedQuantizedProjectionGroup(
        keys: ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"])

    init(_ configuration: Qwen4ExpAttentionConfiguration) {
        attentionHeads = configuration.attentionHeads
        kvHeads = configuration.kvHeads
        scale = Float(1 / Double(configuration.headDim).squareRoot())
        rope = RoPE(
            dimensions: configuration.rotaryDimensions, traditional: false,
            base: configuration.ropeTheta)
        let queryWidth = configuration.attentionHeads * configuration.headDim
        let keyValueWidth = configuration.kvHeads * configuration.headDim
        _qProj.wrappedValue = Linear(
            configuration.hiddenSize, queryWidth * Self.queryProjectionParts, bias: false)
        _kProj.wrappedValue = Linear(configuration.hiddenSize, keyValueWidth, bias: false)
        _vProj.wrappedValue = Linear(configuration.hiddenSize, keyValueWidth, bias: false)
        _oProj.wrappedValue = Linear(queryWidth, configuration.hiddenSize, bias: false)
        _qNorm.wrappedValue = RMSNorm(
            dimensions: configuration.headDim, eps: configuration.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(
            dimensions: configuration.headDim, eps: configuration.rmsNormEps)
        _indexer.wrappedValue = Qwen4ExpIndexer(configuration)
        super.init()
    }

    /// Takes the head counts of one process of a tensor-parallel group, whose projections keep
    /// the rows of its heads.
    ///
    /// - Parameter shares: The heads of the process.
    func adoptShardedHeads(_ shares: Qwen4ExpAttentionShares) {
        attentionHeads = shares.attentionHeads
        kvHeads = shares.kvHeads
    }

    /// A new cache for one layer: the attention keys and values, then the indexer keys.
    static func makeCache() -> CacheList {
        CacheList(KVCacheSimple(), Qwen4ExpIndexerKeyCache())
    }

    /// A new cache for one layer under the parameters of a generation: the attention cache of
    /// ``makeAttentionKVCache(parameters:start:)``, a ``RotatingKVCache`` under a window, then the
    /// indexer cache, which beside a window counts the tokens and keeps no keys (see
    /// ``Qwen4ExpIndexerKeyCache``).
    ///
    /// KV quantization applies to the attention cache, and never to the indexer cache.
    ///
    /// mlx-lm makes `CacheList(KVCache(), KVCache())` whatever the parameters. A window here
    /// replaces the sparse attention of the indexer with the window: each query attends to the
    /// window, at most `maxKVSize` tokens, which is the rule of the indexer (every past token
    /// in the budget needs no mask) for a window no longer than `indexer_budget`.
    ///
    /// - Parameters:
    ///   - parameters: The parameters of the generation, or `nil`.
    ///   - start: How the attention cache starts.
    /// - Throws: ``KVCacheConfigurationError`` when the request is invalid.
    static func makeCache(parameters: GenerateParameters?, start: KVCacheStart) throws -> CacheList
    {
        let attention = try makeAttentionKVCache(parameters: parameters, start: start)
        return CacheList(
            attention, Qwen4ExpIndexerKeyCache(storesKeys: !(attention is RotatingKVCache)))
    }

    /// The attention of `x` over the past in `cache`.
    ///
    /// Below the indexer budget the attention keeps `mask` and takes the path of the Qwen3.5
    /// attention through
    /// ``PrefillAttentionKernel/attentionWithCacheUpdate(queries:keys:values:cache:scale:mask:)``.
    /// Past the budget the blocks of the indexer, causal and without padding, replace `mask`:
    /// see ``attend(_:mask:cache:leftPadding:)``.
    ///
    /// - Parameters:
    ///   - x: The hidden states of the call, shape `[batch, tokens, hidden]`.
    ///   - mask: The attention mask of the call below the budget.
    ///   - cache: The cache of ``makeCache()``, which this call extends, or `nil`.
    ///   - leftPadding: The left padding of each row, shape `[batch]`, or `nil`.
    /// - Returns: The output, shape `[batch, tokens, hidden]`.
    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: CacheList?,
        leftPadding: MLXArray? = nil
    ) -> MLXArray {
        let projections = project(x)
        let output = attend(projections, mask: mask, cache: cache, leftPadding: leftPadding)
        return mergeHeadsAndProject(output, gate: projections.gate)
    }

    /// The projections of `x` before RoPE and the cache: the part of the attention a compiled
    /// decode trace runs before the KV write.
    ///
    /// - Parameter x: The hidden states of the call, shape `[batch, tokens, hidden]`.
    /// - Returns: The projections.
    func project(_ x: MLXArray) -> Qwen4ExpAttentionProjections {
        let batch = x.dim(0)
        let tokens = x.dim(1)
        let projected = fusedProjection(x, [qProj, kProj, vProj, indexer.indexQKProj])
        let split = projected[ProjectionPart.queries].reshaped(batch, tokens, attentionHeads, -1)
            .split(parts: Self.queryProjectionParts, axis: -1)
        return Qwen4ExpAttentionProjections(
            queries: qNorm(split[0]).transposed(axes: swappedTokensAndHeads),
            gate: split[1].reshaped(batch, tokens, -1),
            keys: kNorm(projected[ProjectionPart.keys].reshaped(batch, tokens, kvHeads, -1))
                .transposed(axes: swappedTokensAndHeads),
            values: projected[ProjectionPart.values].reshaped(batch, tokens, kvHeads, -1)
                .transposed(axes: swappedTokensAndHeads),
            indexer: projected[ProjectionPart.indexer])
    }

    /// The attention of the projections over the past in `cache`: RoPE at the positions of the
    /// call, then ``attend(rotated:mask:cache:leftPadding:)``.
    ///
    /// - Parameters:
    ///   - projections: The projections of ``project(_:)``.
    ///   - mask: The attention mask of the call below the budget.
    ///   - cache: The cache of ``makeCache()``, which this call extends, or `nil`.
    ///   - leftPadding: The left padding of each row, shape `[batch]`, or `nil`.
    /// - Returns: The output of the heads, shape `[batch, heads, tokens, headDim]`.
    func attend(
        _ projections: Qwen4ExpAttentionProjections,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: CacheList?,
        leftPadding: MLXArray? = nil
    ) -> MLXArray {
        let positions = Qwen4ExpPositions(
            cacheOffset: cache?[Qwen4ExpAttentionCacheChild.attention].offset ?? 0,
            leftPadding: leftPadding)
        return attend(
            rotated: rotated(projections, offset: positions.ropeOffset), mask: mask,
            cache: cache, leftPadding: leftPadding)
    }

    /// The projections with their queries and keys rotated by RoPE, for a call whose first
    /// token stands at `offset`. A compiled decode trace runs it with the offsets as an
    /// argument, `.batch` of `[batch]` int32, which rotates bit for bit as the scalar offset of
    /// the general path does.
    ///
    /// - Parameters:
    ///   - projections: The projections of ``project(_:)``.
    ///   - offset: The position of the first token of the call.
    /// - Returns: The projections with rotated queries and keys.
    func rotated(_ projections: Qwen4ExpAttentionProjections, offset: RoPEOffset)
        -> Qwen4ExpAttentionProjections
    {
        Qwen4ExpAttentionProjections(
            queries: applyRotaryPosition(rope, to: projections.queries, offset: offset),
            gate: projections.gate,
            keys: applyRotaryPosition(rope, to: projections.keys, offset: offset),
            values: projections.values, indexer: projections.indexer)
    }

    /// The attention of projections that RoPE already rotated over the past in `cache`: the
    /// indexer keys and selection, and the attention with the KV write, the part of the
    /// attention that no compiled trace holds, because the cache grows at each token.
    ///
    /// Past the budget, a call of at most ``Qwen4ExpGatheredAttention/queryLimit`` tokens (a
    /// decode step, a speculative verify) attends over the gathered keys of the blocks each
    /// query picks, see ``Qwen4ExpGatheredAttention``, while ``gathersSparseAttention`` holds
    /// and the attention cache allows it. Any other call takes the sparse mask of the indexer.
    ///
    /// - Parameters:
    ///   - projections: The projections of ``rotated(_:offset:)``.
    ///   - mask: The attention mask of the call below the budget.
    ///   - cache: The cache of ``makeCache()``, which this call extends, or `nil`.
    ///   - leftPadding: The left padding of each row, shape `[batch]`, or `nil`.
    /// - Returns: The output of the heads, shape `[batch, heads, tokens, headDim]`.
    func attend(
        rotated projections: Qwen4ExpAttentionProjections,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: CacheList?,
        leftPadding: MLXArray? = nil
    ) -> MLXArray {
        let attentionCache = cache?[Qwen4ExpAttentionCacheChild.attention]
        let selection = indexer.select(
            projected: projections.indexer, cache: cache?[Qwen4ExpAttentionCacheChild.indexer],
            leftPadding: leftPadding, cachesBlocks: gathersSparseAttention)
        if gathersSparseAttention, let selection, let attentionCache,
            Qwen4ExpGatheredAttention.canRun(
                tokens: projections.queries.dim(Self.tokenAxis), cache: attentionCache)
        {
            return Qwen4ExpGatheredAttention.attention(
                queries: projections.queries, keys: projections.keys,
                values: projections.values, cache: attentionCache, selection: selection,
                scale: scale)
        }
        return PrefillAttentionKernel.attentionWithCacheUpdate(
            queries: projections.queries, keys: projections.keys, values: projections.values,
            cache: attentionCache, scale: scale,
            mask: selection.map { .array($0.mask) } ?? mask)
    }

    /// The merged heads, gated by the sigmoid of `gate`, through the output projection.
    ///
    /// - Parameters:
    ///   - attention: The output of ``attend(_:mask:cache:leftPadding:)``.
    ///   - gate: The output gate of ``project(_:)``.
    /// - Returns: The output, shape `[batch, tokens, hidden]`.
    func mergeHeadsAndProject(_ attention: MLXArray, gate: MLXArray) -> MLXArray {
        let merged = attention.transposed(axes: swappedTokensAndHeads)
            .reshaped(gate.dim(0), gate.dim(1), -1)
        return MultiRowQuantizedMatvec.projection(
            Qwen3NextElementwise.sigmoidMultiply(merged, gate), by: oProj)
    }

    // MARK: - Fused projection

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        try fusedProjection.invalidating(afterUpdating: parameters) {
            try super.update(
                parameters: parameters, verify: verify, path: path, modulePath: modulePath)
        }
    }

    @discardableResult
    override func update(
        modules: ModuleChildren, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        try fusedProjection.invalidating(afterUpdatingModules: modules) {
            try super.update(modules: modules, verify: verify, path: path, modulePath: modulePath)
        }
    }

    override func updateModule(key: String, _ value: Any) throws {
        try fusedProjection.invalidating(afterReplacing: key) {
            try super.updateModule(key: key, value)
        }
    }

    /// Whether the fused projection runs the call of a decode step or of a short verify; see
    /// ``FusedQuantizedProjectionGroup/isEnabled``.
    var fusedProjectionEnabled: Bool {
        get { fusedProjection.isEnabled }
        set { fusedProjection.isEnabled = newValue }
    }

    /// Whether one matmul computes the query, key, value and indexer projections.
    var hasFusedProjection: Bool { fusedProjection.isPrepared }

    /// Fuses the query, key, value and indexer projections; see
    /// ``FusedQuantizedProjectionGroup``. The model loader calls this before it publishes the
    /// model, after any tensor-parallel split; a forward never does.
    ///
    /// - Returns: Whether one matmul computes the four projections.
    @discardableResult
    func prepareFusedProjection() throws -> Bool {
        try fusedProjection.prepare([qProj, kProj, vProj, indexer.indexQKProj], in: self)
    }

    /// The fused projection as compile state of `trace`; see
    /// ``FusedQuantizedProjectionGroup/traceState(of:)``.
    func fusedProjectionTraceState(of trace: any CompiledTraceInvalidating) -> [Module] {
        fusedProjection.traceState(of: trace)
    }
}

/// The projections of a `qwen4_exp` attention call before the cache: those of
/// ``Qwen4ExpAttention/project(_:)`` before RoPE, or those of
/// ``Qwen4ExpAttention/rotated(_:offset:)`` after it.
struct Qwen4ExpAttentionProjections {
    /// The normed queries, shape `[batch, heads, tokens, headDim]`.
    let queries: MLXArray
    /// The output gate, shape `[batch, tokens, heads * headDim]`.
    let gate: MLXArray
    /// The normed keys, shape `[batch, kvHeads, tokens, headDim]`.
    let keys: MLXArray
    /// The values, shape `[batch, kvHeads, tokens, headDim]`.
    let values: MLXArray
    /// The indexer projection, shape `[batch, tokens, (indexerHeads + 1) * indexerHeadDim]`.
    let indexer: MLXArray
}
