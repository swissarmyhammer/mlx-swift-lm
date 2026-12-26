// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Metal
import ObjectiveC
import os

/// The count of the Metal buffers alive in the process: the buffers MLX holds for its arrays and
/// those its allocator keeps in its buffer cache.
///
/// The MLX Metal allocator stops a process when it holds as many buffers as the device allows
/// (`[metal::malloc] Resource limit (499000) exceeded`), and it counts the buffers of its cache
/// with the live ones. MLX does not expose that count, so the census counts each buffer that a
/// device or a heap makes with `newBufferWithLength:options:`, the call of the allocator, until
/// the buffer is deallocated. ``countingEveryBuffer(_:)`` keeps that cache empty, so the count is
/// the live buffers alone.
///
/// The count is global to the process, so a test that reads it runs alone: an XCTest case,
/// which runs serially. Each ``start()`` begins a new census, so an earlier test of the process
/// that releases its buffers late, on a Metal completion thread or the thread of a generation
/// task, does not move the count of the test that runs after it.
public enum MetalBufferCensus {

    /// The buffers made since the latest ``start()`` that are still alive.
    public static var liveBufferCount: Int { counter.value }

    /// Starts a census: from now on, counts each buffer made until it is deallocated. A buffer
    /// made before the call is not counted, nor is its deallocation.
    public static func start() {
        _ = installation
        counter.restart()
    }

    /// Runs `body` in a new census that counts the buffer of every array `body` makes, and no
    /// other.
    ///
    /// The buffer cache of MLX is empty and stays empty meanwhile: it would count the buffers it
    /// keeps, and hand `body` buffers made before the census, which the census does not count.
    ///
    /// - Parameter body: The work, which reads ``settledBufferCount``.
    /// - Returns: The result of `body`.
    /// - Throws: The error of `body`.
    public static func countingEveryBuffer<Result>(_ body: () throws -> Result) rethrows -> Result {
        let cacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 0
        defer { Memory.cacheLimit = cacheLimit }
        Memory.clearCache()
        start()
        return try body()
    }

    /// The live buffers of the current census once the GPU finished the work of the default
    /// stream, whose completion releases the temporaries of each kernel.
    public static var settledBufferCount: Int {
        Stream.defaultStream.synchronize()
        return liveBufferCount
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
        objc_setAssociatedObject(
            buffer, trackerKey, Tracker(counter, census: counter.add()),
            .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
    }

    /// Takes a buffer off the count when its buffer deallocates it.
    private final class Tracker {
        /// The count the buffer is on.
        private let counter: LockedCounter

        /// The census that counted the buffer.
        private let census: Int

        /// A tracker of one buffer that `census` of `counter` counted.
        init(_ counter: LockedCounter, census: Int) {
            self.counter = counter
            self.census = census
        }

        deinit {
            counter.remove(countedBy: census)
        }
    }

    /// The live buffers of the current census, under a lock.
    private final class LockedCounter: Sendable {
        /// The census in progress and its live buffers.
        private struct State {
            /// The number of the census in progress; each ``LockedCounter/restart()`` adds one.
            var census = 0

            /// The buffers the census counted that are still alive.
            var count = 0
        }

        /// The state, guarded by its lock.
        private let state = OSAllocatedUnfairLock(initialState: State())

        /// The live buffers of the current census, read under the lock.
        var value: Int { state.withLock { $0.count } }

        /// Begins a new census with no live buffer.
        func restart() {
            state.withLock { $0 = State(census: $0.census + 1) }
        }

        /// Counts one buffer in the current census.
        ///
        /// - Returns: The number of the census that counted it.
        func add() -> Int {
            state.withLock {
                $0.count += 1
                return $0.census
            }
        }

        /// Takes one buffer off the count, if the current census counted it.
        ///
        /// - Parameter census: The number of the census that counted the buffer.
        func remove(countedBy census: Int) {
            state.withLock {
                guard $0.census == census else { return }
                $0.count -= 1
            }
        }
    }
}
