// Copyright © 2026 Apple Inc.

import MLXLMTestSupport
import Metal
import XCTest

/// ``MetalBufferCensus`` counts the buffers of the test that started it, whatever an earlier
/// test of the process left to release.
///
/// A buffer-growth test reads the count twice and compares, and the bundle runs other GPU tests
/// before it. A buffer that an earlier test made, and that its teardown releases late, on a
/// Metal completion thread or the thread of a generation task, must not move the count between
/// the two reads. The census is global to the process, so these are XCTest cases, which run
/// alone.
final class MetalBufferCensusTests: XCTestCase {

    /// The bytes of each buffer the tests make: the smallest page.
    private static let bufferLength = 4096

    /// A buffer the device makes, as the MLX allocator makes its buffers.
    private static func makeBuffer() throws -> MTLBuffer {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        return try XCTUnwrap(device.makeBuffer(length: bufferLength))
    }

    func testABufferMadeBeforeTheLatestStartLeavesTheCountAsItIsWhenItIsReleased() throws {
        MetalBufferCensus.start()
        var earlierTestBuffers = [try Self.makeBuffer()]
        MetalBufferCensus.start()
        let baseline = MetalBufferCensus.liveBufferCount

        autoreleasepool { earlierTestBuffers.removeAll() }

        XCTAssertEqual(MetalBufferCensus.liveBufferCount, baseline)
    }

    func testABufferMadeAfterTheLatestStartIsCountedWhileItLives() throws {
        MetalBufferCensus.start()
        let baseline = MetalBufferCensus.liveBufferCount

        let buffer = try Self.makeBuffer()

        XCTAssertEqual(MetalBufferCensus.liveBufferCount, baseline + 1)
        withExtendedLifetime(buffer) {}
    }
}
