// Copyright © 2026 Apple Inc.

import Foundation

/// The MTP file of the real 4-bit-mtp checkpoint, as its header describes it.
///
/// The layout is data, in `Resources/Qwen4ExpMTPLayout.json`, read from the safetensors header
/// and `config.json` of mlx-community/Qwen3.8-Flash-Next-4bit-mtp (snapshot 825df623); no
/// tensor data was read.
enum Qwen4ExpMTPCheckpointLayout {
    /// One tensor of the file: its name, safetensors dtype and shape.
    struct Tensor: Decodable {
        /// The name of the tensor.
        let name: String
        /// The safetensors dtype name, such as `BF16`.
        let dtype: String
        /// The shape of the tensor.
        let shape: [Int]
    }

    /// The resource that holds the layout.
    private static let resourceName = "Qwen4ExpMTPLayout"

    /// The extension of the resource.
    private static let resourceExtension = "json"

    /// The parts of the resource that a test reads, other than the config.
    private struct Layout: Decodable {
        let fileName: String
        let tensors: [Tensor]
    }

    /// The bytes of the resource.
    private static func resourceData() throws -> Data {
        guard
            let url = Bundle.module.url(forResource: resourceName, withExtension: resourceExtension)
        else {
            throw CocoaError(.fileNoSuchFile)
        }
        return try Data(contentsOf: url)
    }

    /// The file the drafter reads.
    static let fileName = "model-mtp-00001-of-00001.safetensors"

    /// The `config.json`, reduced to the model type, the text configuration, and the
    /// quantization of the default and of the `mtp.` layers.
    static func configData() throws -> Data {
        let resource = try JSONSerialization.jsonObject(with: resourceData())
        guard let config = (resource as? [String: Any])?["config"] else {
            throw CocoaError(.coderValueNotFound)
        }
        return try JSONSerialization.data(withJSONObject: config)
    }

    /// The tensors of the file.
    static func tensors() throws -> [Tensor] {
        let layout = try JSONDecoder().decode(Layout.self, from: resourceData())
        guard layout.fileName == fileName else { throw CocoaError(.coderInvalidValue) }
        return layout.tensors
    }
}
