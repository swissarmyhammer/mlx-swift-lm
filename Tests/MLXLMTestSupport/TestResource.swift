// Copyright © 2026 Apple Inc.

import Foundation

/// The resources a test target ships in its bundle.
public enum TestResource {
    /// The bytes of the resource `name.fileExtension` of `bundle`.
    ///
    /// - Parameters:
    ///   - name: the name of the resource, without its extension.
    ///   - fileExtension: the extension of the resource, such as `json`.
    ///   - bundle: the bundle of the test target, `Bundle.module` at the call site.
    /// - Returns: the bytes of the resource.
    /// - Throws: `CocoaError(.fileReadNoSuchFile)` naming the resource when the bundle does not
    ///   hold it, or the error of the read.
    public static func data(named name: String, extension fileExtension: String, in bundle: Bundle)
        throws -> Data
    {
        guard let url = bundle.url(forResource: name, withExtension: fileExtension) else {
            throw CocoaError(
                .fileReadNoSuchFile,
                userInfo: [NSFilePathErrorKey: "\(name).\(fileExtension)"])
        }
        return try Data(contentsOf: url)
    }
}
