// Copyright © 2026 Apple Inc.

import Foundation
import Metal
import ObjectiveC

/// The count of the Metal buffers alive in the process: the buffers MLX holds for its arrays and
/// those its allocator keeps in its buffer cache.
///
/// The MLX Metal allocator stops a process when it holds as many buffers as the device allows
/// (`[metal::malloc] Resource limit (499000) exceeded`), and it counts the buffers of its cache
/// with the live ones. MLX does not expose that count, so the census counts each buffer that a
/// device or a heap makes with `newBufferWithLength:options:`, the call of the allocator, until
/// the buffer is deallocated. Call `Memory.clearCache()` before a read to count the live buffers
/// alone.
///
/// The count is global to the process, so a test that reads it runs alone: an XCTest case,
/// which runs serially.
public enum MetalBufferCensus {

    /// The buffers made since ``start()`` that are still alive.
    public static var liveBufferCount: Int { counter.value }

    /// Starts the census. A buffer made before the first call is not counted. Later calls do
    /// nothing.
    public static func start() {
        _ = installation
    }

    /// The count, guarded by a lock: Metal deallocates buffers on its completion threads.
    private static let counter = LockedCounter()

    /// The key of the tracker each counted buffer carries: an address no other key shares. The
    /// pointer is a constant, and the runtime only compares it, never writes through it.
    nonisolated(unsafe) private static let trackerKey = UnsafeRawPointer(
        UnsafeMutableRawPointer.allocate(byteCount: 1, alignment: 1))

    /// The size of the heap whose class the census learns: the smallest heap Metal makes.
    private static let probeHeapSize = 1 << 16

    /// The selector of the buffer constructor of a device and of a heap.
    private static let constructorSelector = NSSelectorFromString("newBufferWithLength:options:")

    /// Replaces the buffer constructor of the device and heap classes once.
    private static let installation: Void = {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let descriptor = MTLHeapDescriptor()
        descriptor.size = probeHeapSize
        let heap: AnyObject? = device.makeHeap(descriptor: descriptor)
        let makers: [AnyObject] = [device] + (heap.map { [$0] } ?? [])
        for type in makers.compactMap({ object_getClass($0) }) {
            countBuffers(madeBy: type)
        }
    }()

    /// The signature of `newBufferWithLength:options:`, whose result is retained.
    private typealias Constructor =
        @convention(c) (AnyObject, Selector, Int, UInt) -> Unmanaged<AnyObject>?

    /// Makes `newBufferWithLength:options:` of `type` count each buffer it returns.
    ///
    /// - Parameter type: The class of a device or of a heap.
    private static func countBuffers(madeBy type: AnyClass) {
        guard let method = class_getInstanceMethod(type, constructorSelector) else { return }
        let original = unsafeBitCast(method_getImplementation(method), to: Constructor.self)
        let replacement: @convention(block) (AnyObject, Int, UInt) -> Unmanaged<AnyObject>? = {
            maker, length, options in
            let buffer = original(maker, constructorSelector, length, options)
            if let buffer {
                track(buffer.takeUnretainedValue())
            }
            return buffer
        }
        method_setImplementation(method, imp_implementationWithBlock(replacement))
    }

    /// Counts `buffer` until it is deallocated.
    ///
    /// - Parameter buffer: A buffer a device or a heap made.
    private static func track(_ buffer: AnyObject) {
        counter.add(1)
        objc_setAssociatedObject(
            buffer, trackerKey, Tracker(counter), .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
    }

    /// Takes a buffer off the count when its buffer deallocates it.
    private final class Tracker {
        /// The count the buffer is on.
        private let counter: LockedCounter

        /// A tracker of one buffer on `counter`.
        init(_ counter: LockedCounter) {
            self.counter = counter
        }

        deinit {
            counter.add(-1)
        }
    }

    /// An integer under a lock.
    private final class LockedCounter: @unchecked Sendable {
        /// Guards ``count``.
        private let lock = NSLock()

        /// The integer.
        private var count = 0

        /// The integer, read under the lock.
        var value: Int { lock.withLock { count } }

        /// Adds `delta` to the integer under the lock.
        func add(_ delta: Int) {
            lock.withLock { count += delta }
        }
    }
}
