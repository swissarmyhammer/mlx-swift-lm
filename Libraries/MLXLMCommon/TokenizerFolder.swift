// Copyright © 2026 Apple Inc.

import Foundation

/// Runs `body` with a folder that a tokenizer loader can read.
///
/// The loader of swift-transformers needs the name of a tokenizer class. A checkpoint without a
/// `tokenizer_config.json` states none, and its `tokenizer.json` alone describes the tokenizer.
/// For such a checkpoint, `body` gets a temporary folder that links to its tokenizer files and
/// names the generic class, which reads every rule from `tokenizer.json`.
///
/// - Parameters:
///   - directory: The folder of the checkpoint.
///   - body: Loads the tokenizer from the folder it gets.
/// - Returns: The value of `body`.
/// - Throws: The error of making the folder, or the error of `body`.
public func withTokenizerFolder<Value>(
    of directory: URL, _ body: (URL) async throws -> Value
) async throws -> Value {
    let files = FileManager.default
    let configurationName = "tokenizer_config.json"
    guard !files.fileExists(atPath: directory.appending(component: configurationName).path) else {
        return try await body(directory)
    }
    let folder = files.temporaryDirectory.appending(component: UUID().uuidString)
    try files.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? files.removeItem(at: folder) }
    for name in ["tokenizer.json", "chat_template.jinja", "chat_template.json"] {
        let file = directory.appending(component: name)
        guard files.fileExists(atPath: file.path) else { continue }
        try files.createSymbolicLink(
            at: folder.appending(component: name),
            withDestinationURL: file.resolvingSymlinksInPath())
    }
    try Data(#"{"tokenizer_class": "PreTrainedTokenizer"}"#.utf8)
        .write(to: folder.appending(component: configurationName))
    return try await body(folder)
}
