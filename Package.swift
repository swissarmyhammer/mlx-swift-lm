// swift-tools-version: 6.2
// The swift-tools-version declares the minimum version of Swift required to build this package.

import CompilerPluginSupport
import Foundation
import PackageDescription

/// The vendored xgrammar tree that the MLXCXGrammar target compiles.
enum VendoredXGrammar {
    /// The MLXCXGrammar target directory, relative to the package root.
    static let targetPath = "Libraries/MLXCXGrammar"

    /// The vendored tree, relative to ``targetPath``.
    static let treePath = "xgrammar"

    /// The file extension of a C++ header in the vendored tree.
    static let headerExtension = "h"

    /// Every C++ header in the vendored tree, as a path relative to
    /// ``targetPath``, in sorted order.
    ///
    /// The target excludes these so the build system sees `include/xgrammar_c.h`
    /// as the target's only header. Swift Build hands every header in a C-family
    /// target to `clang -extract-api -x objective-c-header` when it builds the
    /// symbol graph for DocC, and these C++ headers cannot parse as Objective-C
    /// (`picojson.h` includes `<algorithm>`). Excluding a header removes it from
    /// that header list only: the `.cc` sources still find it through the
    /// target's `headerSearchPath` settings. The list is read from disk so a
    /// refresh by `scripts/sync-xgrammar-source.sh` needs no manifest edit.
    static let headers: [String] = {
        let treeDirectory = URL(fileURLWithPath: Context.packageDirectory)
            .appendingPathComponent(targetPath)
            .appendingPathComponent(treePath)
        let entries = FileManager.default.subpaths(atPath: treeDirectory.path) ?? []
        return
            entries
            .filter { URL(fileURLWithPath: $0).pathExtension == headerExtension }
            .map { "\(treePath)/\($0)" }
            .sorted()
    }()
}

let package = Package(
    name: "mlx-swift-lm",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
        .tvOS(.v17),
        .visionOS(.v1),
    ],
    products: [
        .library(
            name: "MLXLLM",
            targets: ["MLXLLM"]),
        .library(
            name: "MLXVLM",
            targets: ["MLXVLM"]),
        .library(
            name: "MLXLMCommon",
            targets: ["MLXLMCommon"]),
        .library(
            name: "MLXEmbedders",
            targets: ["MLXEmbedders"]),
        .library(
            name: "MLXRerankers",
            targets: ["MLXRerankers"]),
        .library(
            name: "MLXDecisions",
            targets: ["MLXDecisions"]),
        .library(
            name: "MLXHuggingFace",
            targets: ["MLXHuggingFace"]),
        .library(
            name: "MLXFoundationModels",
            targets: ["MLXFoundationModels"]),
        .library(
            name: "MLXGuidedGeneration",
            targets: ["MLXGuidedGeneration"]),
        .library(
            name: "BenchmarkHelpers",
            targets: ["BenchmarkHelpers"]),
        .library(
            name: "IntegrationTestHelpers",
            targets: ["IntegrationTestHelpers"]),
        .library(
            name: "MLXScriptedLM",
            targets: ["MLXScriptedLM"]),
    ],
    traits: [
        // Gates the MLXLanguageModel adapter for Apple's FoundationModels
        // framework. Default-on. Disabling the trait compiles MLXFoundationModels
        // to an empty library: the entire `MLXLanguageModel` / `MLXLanguageModel.Executor`
        // surface requires FoundationModels types that are not available on platforms
        // older than iOS/macOS/visionOS 27.0, and the MLXDownloadProgress observable
        // (whose only producer is that adapter) is gated alongside it. Consumers
        // targeting older OS versions can still use this package for MLXLLM /
        // MLXLMCommon / MLXEmbedders etc. by turning the trait off.
        .trait(
            name: "FoundationModelsIntegration",
            description:
                "Enables the MLXLanguageModel adapter for Apple's FoundationModels framework. Disabling removes the MLXLanguageModel / MLXLanguageModel.Executor types."
        ),
        .trait(
            name: "JACCL",
            description: "Enables the JACCL distributed backend for MLX."
        ),
        // The fork keeps JACCL on by default: the 2-Mac cluster stack runs distributed MLX.
        .default(enabledTraits: ["FoundationModelsIntegration", "JACCL"]),
    ],
    dependencies: [
        // mlx-swift 0.33.1 plus a JACCL fix: fall back to LID addressing when a Thunderbolt port
        // has no IPv4-mapped GID, so RDMA works with no network setup. Return to ml-explore once
        // that lands upstream.
        .package(
            url: "https://github.com/swissarmyhammer/mlx-swift", branch: "stable",
            traits: [.trait(name: "JACCL", condition: .when(traits: ["JACCL"]))]
        ),
        // 602.0.0 floor: swift.org publishes signed prebuilt swift-syntax artifacts only for
        // >= 602 tags on current toolchains; a 600.x/601.x resolution falls back to the full
        // source compile of swift-syntax.
        // The prior <604 cap kept resolution on those signed prebuilt artifacts; widening to
        // 605 intentionally admits the 604 prerelease and force-compiles swift-syntax from
        // source, which the rest of the dependency family already wants (604 or floating up).
        .package(url: "https://github.com/swiftlang/swift-syntax.git", "602.0.0" ..< "605.0.0"),
    ],
    targets: [
        .target(
            name: "MLXLLM",
            dependencies: [
                "MLXLMCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ],
            path: "Libraries/MLXLLM",
            exclude: [
                "README.md"
            ],
            resources: [
                .copy("Documentation.docc")
            ]
        ),
        .target(
            name: "MLXVLM",
            dependencies: [
                "MLXLMCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ],
            path: "Libraries/MLXVLM",
            exclude: [
                "README.md"
            ],
            resources: [.copy("NOTICE_MLXVLM.md")]
        ),
        .target(
            name: "MLXLMCommon",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ],
            path: "Libraries/MLXLMCommon",
            exclude: [
                "README.md"
            ],
            resources: [
                .copy("Documentation.docc")
            ]
        ),
        .target(
            name: "MLXEmbedders",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .target(name: "MLXLMCommon"),
            ],
            path: "Libraries/MLXEmbedders",
            exclude: [
                "README.md"
            ]
        ),
        .target(
            name: "MLXRerankers",
            dependencies: [
                "MLXLMCommon",
                "MLXLLM",
                "MLXEmbedders",
            ],
            path: "Libraries/MLXRerankers"
        ),
        .target(
            name: "MLXDecisions",
            dependencies: [
                "MLXLMCommon",
                "MLXVLM",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            path: "Libraries/MLXDecisions"
        ),
        .target(
            name: "BenchmarkHelpers",
            dependencies: [
                "MLXLMCommon",
                "MLXLLM",
                "MLXVLM",
                "MLXEmbedders",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Libraries/BenchmarkHelpers"
        ),
        .target(
            name: "IntegrationTestHelpers",
            dependencies: [
                "MLXLMCommon",
                "MLXLLM",
                "MLXVLM",
                "MLXEmbedders",
                "MLXRerankers",
                "MLXDecisions",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Libraries/IntegrationTestHelpers",
            exclude: ["README.md"]
        ),
        // Sets MLX_ENABLE_TF32=0 when the MLXLMTests bundle or the
        // MLXFoundationModelsTests bundle loads. On a GPU with neural
        // accelerators (for example the Apple M5), MLX computes float32
        // matrix operations in TF32 for some shapes only. The float32
        // tests compare two paths with float32 tolerances, thus they need
        // float32 arithmetic on all paths. It also sets MLX_ENABLE_INT8_QMM=0:
        // MLX quantizes the input of a quantized matmul to int8 for some
        // output widths only, and the fused projection tests compare a fused
        // and a separate matmul bit for bit. C, because Swift has no
        // load-time constructor.
        .target(
            name: "MLXTestPrecision",
            path: "Tests/MLXTestPrecision"
        ),
        // Test doubles shared by the MLXLMTests bundle and the
        // MLXFoundationModelsTests bundle: the tiny Qwen 3.5 target with its
        // MTP drafter on seeded random weights, its tokenizer stub, and the
        // JSON of the small Qwen 3.5 configurations, and the tiny checkpoint of
        // each shardable family. A test bundle cannot import another test
        // bundle, thus the doubles live in this target. Not a product: only the
        // test bundles of this package and the ShardCheck tool link it.
        .target(
            name: "MLXLMTestSupport",
            dependencies: [
                "MLXLMCommon",
                "MLXLLM",
                "MLXVLM",
                // The pseudo-word tokenizer of PseudoWordTokenizerLoader.
                "MLXScriptedLM",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            path: "Tests/MLXLMTestSupport"
        ),

        // Scripted tokenizers and models
        .target(
            name: "MLXScriptedLM",
            dependencies: [
                "MLXLMCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            path: "Libraries/MLXScriptedLM",
            exclude: ["README.md"]
        ),
        // Compares tensor-parallel logits with unsharded ones; scripts/shard-check.sh runs it.
        // It writes the tiny checkpoints of MLXLMTestSupport for scripts/shard-check.sh --tiny.
        // Not a product, so packages that depend on this one do not get it.
        .executableTarget(
            name: "ShardCheck",
            dependencies: [
                "MLXLMCommon",
                "MLXLLM",
                "MLXVLM",
                "MLXLMTestSupport",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "tools/ShardCheck",
            resources: [.copy("DefaultPrompts.json")]
        ),
        .testTarget(
            name: "MLXLMTests",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
                "MLXLMCommon",
                "MLXLLM",
                "MLXVLM",
                "MLXEmbedders",
                "MLXRerankers",
                "MLXTestPrecision",
                "MLXLMTestSupport",
                "MLXScriptedLM",
                "BenchmarkHelpers",
                // The stepped-versus-verify comparison this bundle shares with IntegrationTesting.
                "IntegrationTestHelpers",
                "MLXDecisions",
            ],
            path: "Tests/MLXLMTests",
            exclude: [
                "README.md"
            ],
            resources: [
                .process("Resources/1080p_30.mov"), .process("Resources/audio_only.mov"),
                .process("Resources/DeepSeek-V4-Flash-4bit-config.json"),
                // The tiny qwen4_exp checkpoint in the real naming, and the goldens of the
                // mlx-lm reference; tools/qwen4exp_model_goldens.py writes both.
                .copy("Resources/Qwen4ExpTiny"),
                .copy("Resources/Qwen4ExpTinyGoldens.safetensors"),
                // The QSA attention goldens of the mlx-lm reference.
                .process("Resources/Qwen4ExpAttentionReference.json"),
                // The MTP file and config.json of the real 4-bit-mtp checkpoint, from their
                // headers.
                .copy("Resources/Qwen4ExpMTPLayout.json"),
            ]
        ),
        .macro(
            name: "MLXHuggingFaceMacros",
            dependencies: [
                .product(name: "SwiftSyntaxMacros", package: "swift-syntax"),
                .product(name: "SwiftCompilerPlugin", package: "swift-syntax"),
            ],
            path: "Libraries/MLXHuggingFaceMacros"
        ),
        .target(
            name: "MLXHuggingFace",
            dependencies: [
                "MLXHuggingFaceMacros",
                "MLXLMCommon",
                .target(
                    name: "MLXFoundationModels",
                    condition: .when(traits: ["FoundationModelsIntegration"])
                ),
            ],
            path: "Libraries/MLXHuggingFace",
            resources: [
                .copy("Documentation.docc")
            ]
        ),
        .testTarget(
            name: "MLXHuggingFaceMacrosTests",
            dependencies: [
                "MLXHuggingFaceMacros",
                .product(name: "SwiftSyntaxMacrosTestSupport", package: "swift-syntax"),
            ],
            path: "Tests/MLXHuggingFaceMacrosTests"
        ),
        // C++ bridge for xgrammar: vendored upstream C++17 source under
        // Libraries/MLXCXGrammar/xgrammar/ compiled directly by SPM, plus our
        // own shim.cc exposing the extern "C" API from xgrammar_c.h.
        //
        // Refresh the vendored tree with scripts/sync-xgrammar-source.sh.
        // The pinned upstream sha lives in Libraries/MLXCXGrammar/xgrammar/VERSION
        // and is mirrored in shim.cc's kXGrammarVersion.
        .target(
            name: "MLXCXGrammar",
            path: VendoredXGrammar.targetPath,
            exclude: [
                // Compiled via Libraries/MLXCXGrammar/grammar_functor_wrapper.cc to
                // provide out-of-class definitions for static const members that
                // clang ODR-uses through variadic templates.
                "xgrammar/cpp/grammar_functor.cc"
            ] + VendoredXGrammar.headers,
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("xgrammar/include"),
                .headerSearchPath("xgrammar/cpp"),
                .headerSearchPath("xgrammar/3rdparty/picojson"),
                .headerSearchPath("xgrammar/3rdparty/dlpack/include"),
                .define("XGRAMMAR_ENABLE_CPPTRACE", to: "0"),
                .define("XGRAMMAR_ENABLE_INTERNAL_CHECK", to: "0"),
                // Rename the vendored C++ namespaces at compile time so this
                // target's symbols cannot collide with another xgrammar in the
                // same binary (e.g. CoreAI's prebuilt copy). Token-level
                // substitution: it rewrites bare `xgrammar` / `picojson`
                // identifiers (namespace decls and `::` uses) but not header
                // names, string literals, `XGRAMMAR_*` macros, or `xg_*` tokens.
                .define("xgrammar", to: "mlx_xgrammar"),
                .define("picojson", to: "mlx_picojson"),
                // Vendored upstream xgrammar/picojson is compiled as-is and is
                // not warning-clean under Xcode's default warning set (e.g.
                // -Wshorten-64-to-32). Suppress all warnings for this target so
                // the unmodified upstream C++ does not spam consumers' builds.
                // `-w` wins over any preceding -W flags. Scoped to this target
                // only; our own shim (shim.cc) is small and stable.
                .unsafeFlags(["-w"], .when(platforms: [.macOS, .iOS, .visionOS, .tvOS])),
            ],
            linkerSettings: [
                // Apple platforms only: on Linux the Swift toolchain links libstdc++,
                // and there is no libc++ to link against.
                .linkedLibrary("c++", .when(platforms: [.macOS, .iOS, .visionOS, .tvOS]))
            ]
        ),
        // Grammar-constrained ("guided") generation engine built on the
        // vendored xgrammar C++ via CXGrammar. Standalone: depends only on
        // CXGrammar + MLXLMCommon + MLX, with no FoundationModels coupling and
        // no @available floor beyond the package's macOS 14 / iOS 17 minimum.
        .target(
            name: "MLXGuidedGeneration",
            dependencies: [
                "MLXLMCommon",
                "MLXCXGrammar",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Libraries/MLXGuidedGeneration",
            exclude: ["README.md"]
        ),
        // Bridges Apple's FoundationModels framework to MLX-powered on-device
        // inference. Public surface is gated by @available(macOS 27 / iOS 27 /
        // visionOS 27, *) and #if canImport(FoundationModels), so the target
        // builds on every Xcode that compiles the rest of mlx-swift-lm. The
        // MLXGuidedGeneration dependency is trait-conditional: it is linked only
        // when FoundationModelsIntegration is enabled, since the adapter
        // references the engine exclusively inside that gate.
        .target(
            name: "MLXFoundationModels",
            dependencies: [
                "MLXLMCommon",
                .target(
                    name: "MLXGuidedGeneration",
                    condition: .when(traits: ["FoundationModelsIntegration"])
                ),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            path: "Libraries/MLXFoundationModels",
            exclude: ["README.md"]
        ),
        .testTarget(
            name: "MLXFoundationModelsTests",
            dependencies: [
                "MLXFoundationModels",
                "MLXLMCommon",
                .target(
                    name: "MLXGuidedGeneration",
                    condition: .when(traits: ["FoundationModelsIntegration"])
                ),
                // MLXLLM is linked here (not by MLXFoundationModels itself) so its
                // module-init registers a factory with MLXLMCommon's
                // ModelFactoryRegistry. Without it, loadModelContainer throws
                // .noModelFactoryAvailable before ever reaching the downloader,
                // which deadlocks AvailabilityTests' in-flight gate. Model-free:
                // the tests inject a stub downloader — no network, no real weights.
                "MLXLLM",
                // Registers the VLM trampoline factory so gemma4 resolves at
                // load time. The MLXFoundationModels product target
                // deliberately does NOT depend on MLXVLM; runtime trampoline
                // discovery is by design and unchanged.
                "MLXVLM",
                .product(name: "MLX", package: "mlx-swift"),
                // Float32 arithmetic for the float32 comparisons of this
                // bundle (for example the cold check of the Qwen file tests).
                "MLXTestPrecision",
                // The Qwen 3.5 + MTP fixture of the executor tests.
                "MLXLMTestSupport",
                // The transcript helpers this bundle shares with IntegrationTesting.
                "IntegrationTestHelpers",
            ],
            path: "Tests/MLXFoundationModelsTests"
        ),
        // FM-independent guided-generation tests. Depends only on the engine
        // and MLXLMCommon. No FoundationModels, no direct CXGrammar.
        .testTarget(
            name: "MLXGuidedGenerationTests",
            dependencies: [
                "MLXGuidedGeneration",
                "MLXLMCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                // The byte tokenizer and the prefill-step model this bundle shares with
                // MLXFoundationModelsTests.
                "MLXLMTestSupport",
            ],
            path: "Tests/MLXGuidedGenerationTests"
        ),
        // Direct C-API tests for the CXGrammar shim. No FoundationModels
        // dependency; exercises the vendored xgrammar C++ library through
        // the shim's public C entry points.
        .testTarget(
            name: "CXGrammarTests",
            dependencies: ["MLXCXGrammar"],
            path: "Tests/CXGrammarTests",
            // tokenizer_gemma3.json is read at runtime via a #filePath-relative
            // path (see goldensDirectory in the test sources), not bundled, so
            // the Fixtures tree is excluded from the build graph.
            exclude: ["Fixtures"]
        ),
    ],
    cxxLanguageStandard: .cxx17
)

if Context.environment["MLX_SWIFT_BUILD_DOC"] == "1"
    || Context.environment["SPI_GENERATE_DOCS"] == "1"
{
    package.dependencies.append(
        .package(url: "https://github.com/apple/swift-docc-plugin", from: "1.3.0")
    )
}
