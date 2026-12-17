// Copyright © 2026 Apple Inc.
//
// The peak memory of decoding a long audio file. It came from `MLXLMTests` (`AudioDecodeTests`),
// where an environment variable gated it; here it runs in each run of the `IntegrationTesting`
// scheme. It needs no checkpoint.

#if canImport(AVFoundation)
import AVFoundation
import Darwin
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite(.serialized)
struct AudioDecodeMemoryTests {

    private static func writeTone(
        seconds: Double, sampleRate: Double, channels: AVAudioChannelCount
    ) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("audio-decode-\(UUID().uuidString).wav")
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: sampleRate,
            AVNumberOfChannelsKey: channels,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
        ]
        let file = try AVAudioFile(forWriting: url, settings: settings)
        let format = file.processingFormat
        let frames = AVAudioFrameCount(sampleRate)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        var written = 0
        let total = Int(seconds * sampleRate)
        while written < total {
            let count = min(Int(frames), total - written)
            buffer.frameLength = AVAudioFrameCount(count)
            for channel in 0 ..< Int(channels) {
                let data = buffer.floatChannelData![channel]
                let frequency = 440.0 * Double(channel + 1)
                for i in 0 ..< count {
                    data[i] = Float(
                        0.25 * sin(2 * .pi * frequency * Double(written + i) / sampleRate))
                }
            }
            try file.write(from: buffer)
            written += count
        }
        return url
    }

    private static func footprint() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? info.phys_footprint : 0
    }

    /// Writes a 115 MB file and reads the process footprint.
    @Test
    func peakMemoryStaysNearTheDecodedSize() async throws {
        let url = try Self.writeTone(seconds: 600, sampleRate: 48_000, channels: 2)
        defer { try? FileManager.default.removeItem(at: url) }
        var processing = UserInput.AudioProcessing()
        processing.sampleRate = 16_000
        processing.channels = 1

        let before = Self.footprint()
        let sampler = Task.detached {
            var peak = before
            while !Task.isCancelled {
                peak = max(peak, Self.footprint())
                try? await Task.sleep(nanoseconds: 1_000_000)
            }
            return peak
        }
        let samples = try await UserInput.Audio.url(url).asMLXArray(processing: processing)
        sampler.cancel()
        let growth = Double(max(await sampler.value, Self.footprint()) - before)
        let decodedBytes = Double(samples.size * MemoryLayout<Float>.size)

        print(
            "Audio decode peak growth \(growth / 1_048_576) MB for \(decodedBytes / 1_048_576) MB")
        #expect(growth < 3 * decodedBytes)
    }
}
#endif
