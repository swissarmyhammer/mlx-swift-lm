// Copyright © 2026 Apple Inc.

import Foundation
import MLXLLM
import MLXLMTestSupport
import Testing

@testable import MLXLMCommon

/// ``RemoteCacheStatus/decodeRewindLimit``: how many positions one decode op may append and
/// still rewind all but its first, which a recurrent layer allows through its decode-step
/// checkpoints, and which a reply of a worker older than
/// ``RemoteModelProtocol/decodeRewindVersion`` leaves out.
@Suite("The decode rewind limit of a remote cache status")
struct RemoteCacheStatusDecodeRewindTests {

    /// The key of the field in an encoded status.
    private static let decodeRewindLimitKey = "decodeRewindLimit"

    /// The rewind limit of a status made without a decode rewind limit.
    private static let attentionRewindLimit = RemoteRewindLimit.within(3)

    /// The prefill step of the worker of a capabilities test.
    private static let prefillStepSize = 512

    /// The ranks of the worker of a capabilities test.
    private static let rankCount = 2

    /// A status whose decode rewind limit differs from its rewind limit.
    private static let status = RemoteCacheStatus(
        offset: 9, maxSize: nil, evictedTokenCount: 0, isTrimmable: false, maxTrimCount: 0,
        rewindLimit: .never, canLoseRewind: true, residentByteCount: 4096,
        decodeRewindLimit: .within(MambaCache.mostStepCheckpoints + 1))

    /// The JSON of `status` without ``decodeRewindLimitKey``, as a worker of protocol version 6
    /// encodes it.
    private static func jsonWithoutTheField(_ status: RemoteCacheStatus) throws -> Data {
        let encoded = try JSONEncoder().encode(status)
        var object = try #require(
            try JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        object.removeValue(forKey: decodeRewindLimitKey)
        return try JSONSerialization.data(withJSONObject: object)
    }

    /// The property list of `status` without ``decodeRewindLimitKey``, as a worker of protocol
    /// version 6 encodes it.
    private static func propertyListWithoutTheField(_ status: RemoteCacheStatus) throws -> Data {
        let encoded = try PropertyListEncoder().encode(status)
        var object = try #require(
            try PropertyListSerialization.propertyList(from: encoded, format: nil)
                as? [String: Any])
        object.removeValue(forKey: decodeRewindLimitKey)
        return try PropertyListSerialization.data(
            fromPropertyList: object, format: .binary, options: 0)
    }

    @Test("a hybrid cache rewinds the steps of an op through its checkpoints")
    func aHybridCacheRewindsTheStepsOfAnOpThroughItsCheckpoints() throws {
        let status = RemoteCacheStatus(
            describing: try Qwen35MTPFixture().target.newCache(parameters: nil))

        #expect(status.decodeRewindLimit == .within(MambaCache.mostStepCheckpoints + 1))
    }

    /// The most tokens of a verify pass whose windows a speculative convolution cache keeps:
    /// more than the steps of an op, so a limit that read them would allow too many steps.
    private static let maximumVerifyPositions = 16

    /// The convolutions of the layer of a speculative convolution test.
    private static let convolutionSlotCount = 2

    @Test("a layer of attention and speculative convolutions rewinds the steps of an op")
    func aLayerOfAttentionAndSpeculativeConvolutionsRewindsTheStepsOfAnOp() {
        let status = RemoteCacheStatus(describing: [
            CacheList(
                KVCacheSimple(),
                SpeculativeConvolutionCache(
                    size: Self.convolutionSlotCount,
                    maximumVerifyPositions: Self.maximumVerifyPositions))
        ])

        #expect(status.decodeRewindLimit == .within(MambaCache.mostStepCheckpoints + 1))
    }

    @Test("a recurrent layer inside a cache list does not rewind the steps of an op")
    func aRecurrentLayerInsideACacheListDoesNotRewindTheStepsOfAnOp() {
        let status = RemoteCacheStatus(describing: [CacheList(KVCacheSimple(), MambaCache())])

        #expect(status.decodeRewindLimit == .never)
    }

    @Test("an attention cache rewinds the steps of an op as it rewinds any positions")
    func anAttentionCacheRewindsTheStepsOfAnOpAsItRewindsAnyPositions() throws {
        let status = RemoteCacheStatus(
            describing: try Qwen35AttentionOnlyTarget.make().newCache(parameters: nil))

        #expect(status.decodeRewindLimit == status.rewindLimit)
    }

    @Test("a status made without the limit takes the rewind limit")
    func aStatusMadeWithoutTheLimitTakesTheRewindLimit() {
        let status = RemoteCacheStatus(
            offset: 1, maxSize: nil, evictedTokenCount: 0, isTrimmable: true, maxTrimCount: 1,
            rewindLimit: Self.attentionRewindLimit, canLoseRewind: false, residentByteCount: 0)

        #expect(status.decodeRewindLimit == Self.attentionRewindLimit)
    }

    @Test("the limit survives JSON")
    func theLimitSurvivesJSON() throws {
        let data = try JSONEncoder().encode(Self.status)

        #expect(try JSONDecoder().decode(RemoteCacheStatus.self, from: data) == Self.status)
    }

    @Test("the limit survives a property list")
    func theLimitSurvivesAPropertyList() throws {
        let data = try PropertyListEncoder().encode(Self.status)

        #expect(
            try PropertyListDecoder().decode(RemoteCacheStatus.self, from: data) == Self.status)
    }

    @Test("JSON of an older worker decodes with the rewind limit")
    func jsonOfAnOlderWorkerDecodesWithTheRewindLimit() throws {
        let data = try Self.jsonWithoutTheField(Self.status)

        let decoded = try JSONDecoder().decode(RemoteCacheStatus.self, from: data)

        #expect(decoded.decodeRewindLimit == Self.status.rewindLimit)
    }

    @Test("a property list of an older worker decodes with the rewind limit")
    func aPropertyListOfAnOlderWorkerDecodesWithTheRewindLimit() throws {
        let data = try Self.propertyListWithoutTheField(Self.status)

        let decoded = try PropertyListDecoder().decode(RemoteCacheStatus.self, from: data)

        #expect(decoded.decodeRewindLimit == Self.status.rewindLimit)
    }

    @Test("added resident bytes keep the limit")
    func addedResidentBytesKeepTheLimit() {
        #expect(
            Self.status.addingResidentBytes(1).decodeRewindLimit
                == Self.status.decodeRewindLimit)
    }

    @Test("a worker of the decode rewind version rewinds decode steps")
    func aWorkerOfTheDecodeRewindVersionRewindsDecodeSteps() {
        #expect(Self.capabilities(RemoteModelProtocol.decodeRewindVersion).rewindsDecodeSteps)
    }

    @Test("a worker of the decode version does not rewind decode steps")
    func aWorkerOfTheDecodeVersionDoesNotRewindDecodeSteps() {
        #expect(!Self.capabilities(RemoteModelProtocol.decodeVersion).rewindsDecodeSteps)
    }

    /// The capabilities of a worker of `version`.
    private static func capabilities(_ version: Int32) -> RemoteModelCapabilities {
        RemoteModelCapabilities(
            protocolVersion: version, modelFamilies: ["qwen3_5"], supportsSharding: true,
            rankCount: rankCount, vocabularySize: Qwen35MTPFixture.vocabularySize,
            defaultPrefillStepSize: prefillStepSize, maximumPrefillStepSize: nil,
            preparesEveryPrompt: false,
            modelType: "qwen3_5", quantization: nil, drafter: nil)
    }
}
