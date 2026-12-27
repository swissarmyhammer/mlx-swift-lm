// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon
import MLXNN

/// The n-gram tables of a `qwen4_exp` PLE layer, read from the mapped checkpoint.
///
/// The tables of Qwen4-35B-A3B are 10.7 GiB at 4 bits, a third of the checkpoint, and a token
/// reads one row of 72 bytes per head. The checkpoint stores them as one table over all heads in
/// equal row shards, or as one table per head (``Qwen4ExpCheckpoint/NGramStorage``); a lookup
/// needs only the stored table and the row in it of each head.
struct Qwen4ExpMappedNGramTables {
    /// The weight of the tables, then their scales and biases when quantized.
    let table: MappedRowTable

    /// The settings of quantized tables, or `nil` for tables of floating-point rows.
    let quantization: BaseConfiguration.Quantization?

    /// Where a head-local row lies in ``table``.
    private let place: Place

    /// Where the rows of each head lie.
    private enum Place {
        /// In equal shards of one table: the rows of a shard, and the first row of each head.
        case rowShards(rowsPerShard: MLXArray, headOffsets: MLXArray)
        /// In a table of its own: the number of each head.
        case heads(MLXArray)
    }

    /// - Parameters:
    ///   - stored: the tables in the checkpoint files.
    ///   - quantization: their settings, or `nil` for tables of floating-point rows.
    /// - Throws: `MappedRowTableError`.
    init(
        _ stored: Qwen4ExpCheckpoint.StoredNGramTables<CheckpointTensorLocation>,
        quantization: BaseConfiguration.Quantization?
    ) throws {
        table = try MappedRowTable(parts: stored.parts.map(\.shards))
        self.quantization = quantization
        let hasher = stored.hasher
        switch stored.storage {
        case .rowShards:
            let offsets = MLXArray(hasher.headOffsets.map { Int64($0) })
            eval(offsets)
            place = .rowShards(
                rowsPerShard: MLXArray(Int64(stored.shardRows)), headOffsets: offsets)
        case .heads:
            let heads = MLXArray(hasher.headVocabularySizes.indices.map { Int64($0) })
            eval(heads)
            place = .heads(heads)
        }
    }

    /// Reads one row of each head table on the CPU, and dequantizes the rows on the GPU.
    ///
    /// The rows of a prompt pass are read when this returns. A pass reads thousands of pages, and
    /// after a load, or when memory is short, each can wait for the disk. The GPU ends a command
    /// buffer that waits for seconds, so none is submitted before its rows are in memory; the GPU
    /// runs the pass before it in the meantime. A decode step or a verify reads a few rows of
    /// tokens that the GPU may still be computing, so its rows stay part of its graph.
    ///
    /// - Parameter rows: the head-local rows, `[B, S, headCount]`, int64.
    /// - Returns: the concatenated head embeddings, `[B, S, embeddingDimensions]`.
    func lookup(rows: MLXArray) -> MLXArray {
        let parts = storedRows(rows)
        let heads =
            quantization.map {
                dequantized(
                    parts[0], scales: parts[1], biases: parts.count > 2 ? parts[2] : nil,
                    groupSize: $0.groupSize, bits: $0.bits, mode: $0.mode)
            } ?? parts[0]
        return heads.flattened(start: -2)
    }

    /// The parts of the head-local `rows` as stored, read on the CPU: at once for a prompt pass,
    /// and in the graph for a decode step or a verify.
    private func storedRows(_ rows: MLXArray) -> [MLXArray] {
        let (shards, shardRows) = shardRows(of: rows)
        return rows.dim(1) > GatedDeltaDecodeKernel.mostTokens
            ? table.read(shards: shards, rows: shardRows)
            : table(shards: shards, rows: shardRows)
    }

    /// The shard of ``table`` that holds each head-local row, and the row in it.
    private func shardRows(of rows: MLXArray) -> (shards: MLXArray, rows: MLXArray) {
        switch place {
        case .rowShards(let rowsPerShard, let headOffsets):
            Device.withDefaultDevice(.cpu) {
                let tableRows = rows + headOffsets
                let shards = floorDivide(tableRows, rowsPerShard)
                return (shards, tableRows - shards * rowsPerShard)
            }
        case .heads(let heads):
            (heads, rows)
        }
    }
}

extension Qwen4ExpModel: MappedRowTablesProviding {
    /// The model reads the n-gram tables of its PLE layers from the checkpoint.
    public func mapsRows(ofTensor name: String) -> Bool {
        Qwen4ExpCheckpoint.isNGramTable(name)
    }

    /// Replaces the n-gram embedding of each PLE layer with one over the mapped tables.
    ///
    /// - Throws: ``Qwen4ExpCheckpointError`` for tables that do not fit the config, or
    ///   `MappedRowTableError`.
    public func adoptMappedRowTables(of checkpoint: ModelCheckpoint) throws {
        let text = configuration.textConfiguration
        let storedTables = try Qwen4ExpCheckpoint.NGramStorage.allCases.flatMap {
            try Qwen4ExpCheckpoint.storedNGramTables(
                $0, in: checkpoint.mappedTensors, rows: { $0.shape[0] }, hashers: ngramHashers,
                shardCount: text.ngramShardCount,
                paddingMultiple: text.ngramVocabularyPaddingMultiple)
        }
        for stored in storedTables {
            let isQuantized = stored.parts.contains { $0.name == "scales" }
            let table = "\(stored.prefix)0"
            let quantization =
                isQuantized ? checkpoint.perLayerQuantization?.quantization(layer: table) : nil
            guard isQuantized == (quantization != nil) else {
                throw Qwen4ExpCheckpointError.ngramQuantizationMissing(layer: table)
            }
            let tables = try Qwen4ExpMappedNGramTables(stored, quantization: quantization)
            try model.layers[stored.layer].ple?.update(
                modules: ModuleChildren(values: [
                    "ple_embedding": .value(
                        Qwen4ExpNGramEmbedding(hasher: stored.hasher, mappedTables: tables))
                ]), verify: [])
        }
    }

    /// The mapped n-gram tables of each PLE layer.
    public var mappedRowTables: [MappedRowTable] {
        model.layers.compactMap { $0.ple?.pleEmbedding.mappedTables?.table }
    }
}

extension Qwen4ExpModel: CheckpointPlanProviding {
    public static func checkpointPlan(for configuration: Qwen4ExpConfiguration) -> CheckpointPlan {
        var plan = CheckpointPlan()
        plan.unreadNamespaces = Qwen4ExpCheckpoint.excludedNamespaces
        plan.tiedWordEmbeddings = configuration.textConfiguration.tieWordEmbeddings
        plan.mapsRows = Qwen4ExpCheckpoint.isNGramTable
        plan.drops = Qwen4ExpCheckpoint.isCheckedConstant
        plan.prefillStepSize = Qwen35PrefillPolicy.expertsStepSize
        return plan
    }
}
