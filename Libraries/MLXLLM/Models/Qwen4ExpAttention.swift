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
/// own configuration.
struct Qwen4ExpAttentionConfiguration: Sendable {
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

/// The axis order that swaps the tokens and the heads of a `[batch, tokens, heads, dim]`
/// tensor, and back.
private let swappedTokensAndHeads = [0, 2, 1, 3]

/// The places of the two children of the cache of a qwen4_exp full attention layer.
enum Qwen4ExpAttentionCacheChild {
    /// The attention keys and values.
    static let attention = 0
    /// The indexer keys, beside a one-wide placeholder for the values that nothing reads.
    static let indexer = 1
}

/// The cache of the indexer keys of a qwen4_exp full attention layer: the keys, beside a
/// one-wide placeholder for the values that nothing reads.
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
final class Qwen4ExpIndexerKeyCache: BaseKVCache, AuxiliaryKVCache, PromptCacheRestorable {
    /// The class name of the cache in a prompt cache file.
    override class var serializedClassName: String? { "MLXLLM.Qwen4ExpIndexerKeyCache" }

    /// Registers the type for prompt cache files once, on first use, so that a file saved in
    /// another process loads.
    private static let registration: Void = {
        try! registerKVCacheType(Qwen4ExpIndexerKeyCache.self)
    }()

    /// The meta state of a cache that keeps the keys.
    private static let keysMode = "keys"

    /// The meta state of a cache that counts the tokens only.
    private static let countMode = "count"

    /// The values of the meta state: the mode, then the offset.
    private static let metaStateCount = 2

    /// The place of the mode in the meta state.
    private static let modeIndex = 0

    /// The place of the offset in the meta state.
    private static let offsetIndex = 1

    /// The arrays of the state of a cache that holds keys: the keys and the placeholder.
    private static let keysStateCount = 2

    /// The axis of the tokens in a `[batch, heads, tokens, dim]` key array.
    private static let tokenAxis = 2

    /// Whether the cache keeps the keys: `false` beside a rotating attention window.
    let storesKeys: Bool

    /// The keys and the value placeholder, while ``storesKeys``.
    private var storage = KVCacheSimple()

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

    /// Counts the tokens of one call, whose keys a windowed cache does not keep.
    ///
    /// - Parameter count: The tokens of the call.
    func count(_ count: Int) {
        precondition(!storesKeys, "an indexer cache that keeps keys appends them")
        offset += count
    }

    override func innerState() -> [MLXArray] {
        storage.innerState()
    }

    override var state: [MLXArray] {
        get { storage.state }
        set {
            storage = KVCacheSimple()
            if !newValue.isEmpty {
                storage.state = newValue
            }
            offset = storage.offset
        }
    }

    override var metaState: [String] {
        get { [mode, String(offset)] }
        set {
            guard newValue.count == Self.metaStateCount,
                let offset = Int(newValue[Self.offsetIndex])
            else {
                preconditionFailure("an indexer cache meta state holds its mode and its offset")
            }
            self.offset = offset
        }
    }

    override var isTrimmable: Bool { true }

    @discardableResult
    override func trim(_ n: Int) -> Int {
        let trimmed = min(offset, n)
        if storesKeys {
            storage.trim(trimmed)
        }
        offset -= trimmed
        return trimmed
    }

    override func copy() -> any KVCache {
        let copy = Qwen4ExpIndexerKeyCache(storesKeys: storesKeys)
        copy.storage = storage.copy() as! KVCacheSimple
        copy.offset = offset
        return copy
    }

    // MARK: - Prompt cache files

    /// Checks that the saved values are a cache of the mode of this one: the keys of `offset`
    /// tokens, or no array for a counting cache.
    ///
    /// - Throws: ``KVCacheError`` when the values do not fit.
    func validatePromptCacheRestore(state: [MLXArray], metaState: [String]) throws {
        guard metaState.count == Self.metaStateCount, metaState[Self.modeIndex] == mode,
            let offset = Int(metaState[Self.offsetIndex]), offset >= 0
        else {
            throw KVCacheError(
                message: "The prompt cache holds an indexer cache of another mode or offset.")
        }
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
/// past token fits and it returns `nil`, after only its projection and the key append, so the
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

    /// The width of the value placeholder of the indexer cache: nothing reads the values.
    private static let placeholderValueWidth = 1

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
        let c = configuration
        heads = c.indexerHeads
        headDim = c.indexerHeadDim
        budget = c.indexerBudget
        compressRatio = c.indexerCompressRatio
        blockTopK = c.indexerBudget / c.indexerCompressRatio
        rope = RoPE(dimensions: c.rotaryDimensions, traditional: false, base: c.ropeTheta)
        blockRope = RoPE(
            dimensions: c.rotaryDimensions, traditional: false, base: c.ropeTheta,
            scale: Float(c.indexerCompressRatio))
        _indexQKProj.wrappedValue = Linear(
            c.hiddenSize, (c.indexerHeads + c.indexerKVHeads) * c.indexerHeadDim, bias: false)
        _qLayerNorm.wrappedValue = RMSNorm(dimensions: c.indexerHeadDim, eps: c.rmsNormEps)
        _kLayerNorm.wrappedValue = RMSNorm(dimensions: c.indexerHeadDim, eps: c.rmsNormEps)
        super.init()
    }

    /// Appends the keys of `x` to `cache` and gives the sparse mask of the call.
    ///
    /// - Parameters:
    ///   - x: The hidden states of the call, shape `[batch, tokens, hidden]`.
    ///   - cache: The indexer cache, which this call extends, or `nil` for no past.
    ///   - leftPadding: The left padding of each row, shape `[batch]`, or `nil`.
    /// - Returns: The boolean mask of the kept keys, shape `[batch, 1, tokens, keys]`, causal and
    ///   without padding, or `nil` when every past token fits in the budget or a window bounds
    ///   the past (a ``Qwen4ExpIndexerKeyCache`` that keeps no keys).
    func callAsFunction(_ x: MLXArray, cache: KVCache?, leftPadding: MLXArray? = nil) -> MLXArray? {
        sparseMask(projected: indexQKProj(x), cache: cache, leftPadding: leftPadding)
    }

    /// Appends the keys of a call to `cache` and gives the sparse mask of the call, from the
    /// output of ``indexQKProj``.
    ///
    /// - Parameters:
    ///   - projected: The indexer projection of the call, shape `[batch, tokens, (heads + 1) *
    ///     headDim]`: the queries, then the key.
    ///   - cache: The indexer cache, which this call extends, or `nil` for no past.
    ///   - leftPadding: The left padding of each row, shape `[batch]`, or `nil`.
    /// - Returns: The mask of ``callAsFunction(_:cache:leftPadding:)``.
    func sparseMask(projected: MLXArray, cache: KVCache?, leftPadding: MLXArray?) -> MLXArray? {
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

        let queries = projected[.ellipsis, ..<queryWidth].reshaped(batch, tokens, heads, headDim)
        return sparseMask(queries: queries, keys: keys, positions: positions)
    }

    /// Appends `keys` to `cache` with a one-wide placeholder for the values.
    ///
    /// - Returns: Every key of the cache, shape `[batch, 1, keys, headDim]`, or `keys` without a
    ///   cache.
    private func appendKeys(_ keys: MLXArray, to cache: KVCache?) -> MLXArray {
        guard let cache else { return keys }
        var placeholderShape = keys.shape
        placeholderShape[placeholderShape.count - 1] = Self.placeholderValueWidth
        let placeholder = MLXArray.zeros(placeholderShape, dtype: keys.dtype)
        return cache.update(keys: keys, values: placeholder).0
    }

    /// The mask of the blocks that each query picks, and of its own partial block.
    ///
    /// A call whose block scores pass ``scoreBufferBudgetBytes``, a long prefill step, scores
    /// its rows ``scoredRowsPerChunk`` at a time and evaluates each chunk's mask before the
    /// next, so the float32 block scores of only one chunk are alive. Any other call, a decode
    /// step or a verify among them, is one chunk and evaluates nothing here.
    ///
    /// - Parameters:
    ///   - queries: The queries of the call, shape `[batch, tokens, heads, headDim]`.
    ///   - keys: Every key, shape `[batch, keys, headDim]`.
    ///   - positions: The positions of the call.
    /// - Returns: The boolean mask, shape `[batch, 1, tokens, keys]`.
    private func sparseMask(queries: MLXArray, keys: MLXArray, positions: Qwen4ExpPositions)
        -> MLXArray
    {
        sparseMask(
            queries: queries, keys: keys, positions: positions,
            chunkRows: rowsPerChunk(
                batch: queries.dim(0), tokens: queries.dim(1), keyCount: keys.dim(1)))
    }

    /// The mask of ``sparseMask(queries:keys:positions:)``, scored `chunkRows` query rows at a
    /// time.
    ///
    /// - Parameters:
    ///   - queries: The queries of the call, shape `[batch, tokens, heads, headDim]`.
    ///   - keys: Every key, shape `[batch, keys, headDim]`.
    ///   - positions: The positions of the call.
    ///   - chunkRows: The query rows of each chunk; each chunk of a call of several is
    ///     evaluated before the next.
    /// - Returns: The boolean mask, shape `[batch, 1, tokens, keys]`.
    func sparseMask(
        queries: MLXArray, keys: MLXArray, positions: Qwen4ExpPositions, chunkRows: Int
    ) -> MLXArray {
        let tokens = queries.dim(1)
        let pooled = pooledBlocks(keys, positions: positions)
        let starts = Array(stride(from: 0, to: tokens, by: chunkRows))
        let chunks = starts.map { start in
            let end = min(start + chunkRows, tokens)
            let chunk = chunkMask(
                queries: queries[0..., start ..< end], keys: keys, pooled: pooled,
                positions: positions.advanced(by: start),
                firstQueryColumn: keys.dim(1) - tokens + start)
            // MLX evaluates one graph of every chunk at once, which holds the scores of all of
            // them; each chunk is evaluated before the next is built, so only one is alive.
            if starts.count > 1 {
                eval(chunk)
            }
            return chunk
        }
        let mask = chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 1)
        return mask.expandedDimensions(axis: 1)
    }

    /// The mask of the blocks that each query of one chunk of ``scoredRowsPerChunk`` rows picks,
    /// and of its own partial block.
    ///
    /// - Parameters:
    ///   - queries: The queries of the chunk, shape `[batch, rows, heads, headDim]`.
    ///   - keys: Every key, shape `[batch, keys, headDim]`.
    ///   - pooled: The pooled blocks of ``pooledBlocks(_:positions:)``.
    ///   - positions: The positions of the first row of the chunk.
    ///   - firstQueryColumn: The key column of the first row of the chunk.
    /// - Returns: The boolean mask, shape `[batch, rows, keys]`.
    private func chunkMask(
        queries: MLXArray, keys: MLXArray, pooled: MLXArray, positions: Qwen4ExpPositions,
        firstQueryColumn: Int
    ) -> MLXArray {
        let batch = queries.dim(0)
        let tokens = queries.dim(1)
        let keyCount = keys.dim(1)
        let padding = positions.padding(rows: batch)
        let blockCount = keyCount / compressRatio

        let scores = blockScores(
            queries: queries, pooled: pooled, ropeOffset: positions.ropeOffset)

        // Only blocks fully in the query's past; positions exclude the padding.
        let queryPositions = positions.firstPositions + MLXArray(Int32(0) ..< Int32(tokens))
        let completeBlocks = floorDivide(
            maximum(queryPositions + 1, 0), MLXArray(Int32(compressRatio)))
        let visible = broadcast(
            MLXArray(Int32(0) ..< Int32(blockCount))
                .< completeBlocks.expandedDimensions(axis: Self.blockAxis),
            to: [batch, tokens, blockCount])

        let picked = pickedTokens(
            scores: which(visible, scores, MLXArray(-Float.infinity)), visible: visible,
            padding: padding, keyCount: keyCount)
        let own = ownPartialBlock(
            completeBlocks: completeBlocks, padding: padding, firstQueryColumn: firstQueryColumn,
            tokens: tokens, keyCount: keyCount)
        return picked .|| own
    }

    /// The mean of each block of ``compressRatio`` keys after a row's padding, normalized and
    /// rotated to the position of its first token.
    ///
    /// - Returns: The pooled blocks, shape `[batch, blocks, headDim]`.
    private func pooledBlocks(_ keys: MLXArray, positions: Qwen4ExpPositions) -> MLXArray {
        let batch = keys.dim(0)
        let keyCount = keys.dim(1)
        let blockCount = keyCount / compressRatio
        let blockedCount = blockCount * compressRatio
        let blocks: MLXArray
        if let leftPadding = positions.leftPadding {
            // With left padding, each row's blocks start at its first real token. A block that
            // runs past the buffer is never visible.
            let gathered = minimum(
                leftPadding.asType(.int32).reshaped(-1, 1)
                    + MLXArray(Int32(0) ..< Int32(blockedCount)),
                MLXArray(Int32(keyCount - 1)))
            blocks = takeAlong(keys, gathered.expandedDimensions(axis: -1), axis: 1)
        } else {
            blocks = keys[0..., ..<blockedCount]
        }
        let pooled = blocks.reshaped(batch, blockCount, compressRatio, headDim)
            .asType(.float32).mean(axis: Self.tokensOfBlockAxis).asType(keys.dtype)
        return blockRope(kLayerNorm(pooled), offset: 0)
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

    /// The mask of the tokens of the top ``blockTopK`` visible blocks of each query.
    ///
    /// - Parameters:
    ///   - scores: The block scores, `-inf` where a block is not visible.
    ///   - visible: Whether each block is in the query's past, shape `[batch, tokens, blocks]`.
    ///   - padding: The left padding of each row, shape `[batch]`.
    ///   - keyCount: The keys of the cache.
    /// - Returns: The boolean mask, shape `[batch, tokens, keys]`.
    private func pickedTokens(
        scores: MLXArray, visible: MLXArray, padding: MLXArray, keyCount: Int
    ) -> MLXArray {
        let batch = scores.dim(0)
        let tokens = scores.dim(1)
        let topCount = min(blockTopK, scores.dim(Self.blockAxis))
        let top = argPartition(-scores, kth: topCount - 1, axis: Self.blockAxis)[
            .ellipsis, ..<topCount
        ].asType(.int32)
        let isPicked = takeAlong(visible, top, axis: Self.blockAxis)

        // The tokens of the picked blocks; the others go to a dropped column.
        let blockTokens =
            padding.reshaped(-1, 1, 1, 1) + top.expandedDimensions(axis: -1)
            * Int32(compressRatio) + MLXArray(Int32(0) ..< Int32(compressRatio))
        let columns = which(
            isPicked.expandedDimensions(axis: -1), blockTokens, MLXArray(Int32(keyCount))
        ).reshaped(batch, tokens, -1)
        let empty = MLXArray.zeros([batch, tokens, keyCount + 1], dtype: .bool)
        return putAlong(empty, columns, values: MLXArray(true), axis: -1)[.ellipsis, ..<keyCount]
    }

    /// The mask of each query's own partial block: the tokens after its last complete block, up
    /// to the query itself.
    ///
    /// - Parameters:
    ///   - completeBlocks: The complete blocks before each query, shape `[batch, tokens]`.
    ///   - padding: The left padding of each row, shape `[batch]`.
    ///   - firstQueryColumn: The key column of the first query.
    ///   - tokens: The queries.
    ///   - keyCount: The keys of the cache.
    /// - Returns: The boolean mask, shape `[batch, tokens, keys]`.
    private func ownPartialBlock(
        completeBlocks: MLXArray, padding: MLXArray, firstQueryColumn: Int, tokens: Int,
        keyCount: Int
    ) -> MLXArray {
        let ownStart = completeBlocks * Int32(compressRatio) + padding.reshaped(-1, 1)
        let columns = MLXArray(Int32(0) ..< Int32(keyCount))
        let queryColumns = MLXArray(
            Int32(firstQueryColumn) ..< Int32(firstQueryColumn + tokens)
        ).reshaped(-1, 1)
        return (columns .>= ownStart.expandedDimensions(axis: -1)) .&& (columns .<= queryColumns)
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

    /// The query projection holds the queries, then the output gate: two halves per head.
    private static let queryProjectionParts = 2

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
        let c = configuration
        attentionHeads = c.attentionHeads
        kvHeads = c.kvHeads
        scale = Float(1 / Double(c.headDim).squareRoot())
        rope = RoPE(dimensions: c.rotaryDimensions, traditional: false, base: c.ropeTheta)
        _qProj.wrappedValue = Linear(
            c.hiddenSize, c.attentionHeads * c.headDim * Self.queryProjectionParts, bias: false)
        _kProj.wrappedValue = Linear(c.hiddenSize, c.kvHeads * c.headDim, bias: false)
        _vProj.wrappedValue = Linear(c.hiddenSize, c.kvHeads * c.headDim, bias: false)
        _oProj.wrappedValue = Linear(c.attentionHeads * c.headDim, c.hiddenSize, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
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
    /// ``makeAttentionKVCache(parameters:)``, a ``RotatingKVCache`` under a window, then the
    /// indexer cache, which beside a window counts the tokens and keeps no keys (see
    /// ``Qwen4ExpIndexerKeyCache``).
    ///
    /// KV quantization converts the attention cache later, as the plan of the generation
    /// reaches its start, and never the indexer cache.
    ///
    /// mlx-lm makes `CacheList(KVCache(), KVCache())` whatever the parameters. A window here
    /// replaces the sparse attention of the indexer with the window: each query attends to the
    /// window, at most `maxKVSize` tokens, which is the rule of the indexer (every past token
    /// in the budget needs no mask) for a window no longer than `indexer_budget`.
    ///
    /// - Parameter parameters: The parameters of the generation, or `nil`.
    /// - Throws: ``KVCacheConfigurationError`` when the request is invalid.
    static func makeCache(parameters: GenerateParameters?) throws -> CacheList {
        let attention = try makeAttentionKVCache(parameters: parameters)
        return CacheList(
            attention, Qwen4ExpIndexerKeyCache(storesKeys: !(attention is RotatingKVCache)))
    }

    /// The attention of `x` over the past in `cache`.
    ///
    /// Below the indexer budget the attention keeps `mask` and takes the path of the Qwen3.5
    /// attention through
    /// ``PrefillAttentionKernel/attentionWithCacheUpdate(queries:keys:values:cache:scale:mask:)``.
    /// Past the budget the sparse mask of the indexer, causal and without padding, replaces
    /// `mask`.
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
    /// call, the indexer keys and mask, and the attention with the KV write, the part of the
    /// attention that no compiled trace holds, because the cache grows at each token.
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
        let attentionCache = cache?[Qwen4ExpAttentionCacheChild.attention]
        let positions = Qwen4ExpPositions(
            cacheOffset: attentionCache?.offset ?? 0, leftPadding: leftPadding)
        let queries = applyRotaryPosition(
            rope, to: projections.queries, offset: positions.ropeOffset)
        let keys = applyRotaryPosition(rope, to: projections.keys, offset: positions.ropeOffset)
        let sparse = indexer.sparseMask(
            projected: projections.indexer, cache: cache?[Qwen4ExpAttentionCacheChild.indexer],
            leftPadding: leftPadding)
        return PrefillAttentionKernel.attentionWithCacheUpdate(
            queries: queries, keys: keys, values: projections.values, cache: attentionCache,
            scale: scale, mask: sparse.map { .array($0) } ?? mask)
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

/// The projections of a `qwen4_exp` attention call before RoPE and the cache.
struct Qwen4ExpAttentionProjections {
    /// The normed queries, shape `[batch, heads, tokens, headDim]`, before RoPE.
    let queries: MLXArray
    /// The output gate, shape `[batch, tokens, heads * headDim]`.
    let gate: MLXArray
    /// The normed keys, shape `[batch, kvHeads, tokens, headDim]`, before RoPE.
    let keys: MLXArray
    /// The values, shape `[batch, kvHeads, tokens, headDim]`.
    let values: MLXArray
    /// The indexer projection, shape `[batch, tokens, (indexerHeads + 1) * indexerHeadDim]`.
    let indexer: MLXArray
}
