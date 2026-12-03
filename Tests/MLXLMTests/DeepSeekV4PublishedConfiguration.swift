// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import MLXLMTestSupport

@testable import MLXLLM

/// The published `config.json` of `mlx-community/DeepSeek-V4-Flash-4bit`, which the test bundle
/// holds as `DeepSeek-V4-Flash-4bit-config.json`: the one decode of it that every DeepSeek V4
/// test reads.
enum DeepSeekV4PublishedConfiguration {
    /// The name of the resource.
    private static let resourceName = "DeepSeek-V4-Flash-4bit-config"

    /// The extension of the resource.
    private static let resourceExtension = "json"

    /// The bytes of the resource.
    private static func data() throws -> Data {
        try TestResource.data(named: resourceName, extension: resourceExtension, in: .module)
    }

    /// The model configuration.
    static func model() throws -> DeepSeekV4Configuration {
        try JSONDecoder().decode(DeepSeekV4Configuration.self, from: data())
    }

    /// The base configuration, with the per-layer quantization.
    static func base() throws -> BaseConfiguration {
        try JSONDecoder().decode(BaseConfiguration.self, from: data())
    }
}
