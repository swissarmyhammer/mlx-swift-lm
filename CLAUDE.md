# mlx-swift-lm

## After you clone

Run `scripts/setup-remotes.sh` once. GitHub records this fork's parent as
`ctymoszek/mlx-swift-lm`, a stale fork, so `gh repo clone` points `upstream`
there. The script points `upstream` at `ml-explore/mlx-swift-lm`, where upstream
merges come from.

## How to run the tests

Do not use `swift test`. It stops the whole test process at the first GPU test
with `MLX error: Failed to load the default metallib`. Both build systems fail
the same way (`--build-system swiftbuild`, the default, and `--build-system
native`).

Build the tests with SwiftPM, but run them with `xctest`.

1. Build the tests:

   ```sh
   swift build --build-tests
   ```

2. Run a test bundle:

   ```sh
   xcrun xctest .build/out/Products/Debug/MLXLMTests.xctest
   ```

One `xctest` command runs the XCTest tests and the Swift Testing tests of that
bundle together. The SwiftPM build products are correct as they are, so neither
a symlink nor a test bootstrap is necessary. (`.build/out/Products/Debug/` is
the product directory of the `swiftbuild` build system, which is the default.)

The two steps that CI uses (see `.github/workflows/pull_request.yml`) also
work, and they put the bundles in DerivedData instead:

```sh
xcodebuild build-for-testing -skipPackagePluginValidation \
    -scheme mlx-swift-lm-Package -destination 'platform=macOS'
D=$(echo ~/Library/Developer/Xcode/DerivedData/mlx-swift-lm*/Build/Products/Debug)
xcrun xctest "$D/MLXLMTests.xctest"
```

### Why `swift test` fails

The cause is the test runner, not the layout of the build products. `swift
test` runs the two test libraries in two different processes:

- The XCTest tests run in the `xctest` tool. That tool opens the bundle with
  `NSBundle`, so `NSBundle.allBundles` contains the bundle. The mlx loader
  finds `mlx-swift_Cmlx.bundle` in the resources of that bundle. These tests
  pass.
- The Swift Testing tests run in `swiftpm-testing-helper` (in the toolchain, at
  `usr/libexec/swift/pm/`). That helper uses `dlopen`, which does not record
  the bundle with `NSBundle`. The bundle probe of the mlx loader
  (`load_swiftpm_library` in `Cmlx/mlx/backend/metal/device.cpp`) thus finds
  nothing. The four other probes look only in
  `<Target>.xctest/Contents/MacOS/` and in the current directory, and the
  metallib is in `<Target>.xctest/Contents/Resources/mlx-swift_Cmlx.bundle/
  Contents/Resources/`. All five probes fail.

The mlx-swift repository does not have this problem, because all of its own
tests use XCTest. A fix must come from upstream: the mlx loader must also look
for the SwiftPM bundle relative to the binary that contains it, and not only
through `NSBundle`.

There are five test bundles:

- `MLXLMTests`
- `MLXGuidedGenerationTests`
- `MLXFoundationModelsTests`
- `CXGrammarTests`
- `MLXHuggingFaceMacrosTests`

CI runs `MLXLMTests` and `MLXFoundationModelsTests`. Run all five before you say
that the tests are green.
A full run is approximately 1520 tests: 1040 with Swift Testing and 480 with
XCTest.

No test is skipped. `Libraries/MLXCXGrammar/xgrammar/VERSION` pins v0.1.34,
which supplies `GrammarMatcher::Fork()`, thus `ConstraintCachingTests` runs.

### Float32 tests and TF32

On a GPU with neural accelerators (NAX, for example the Apple M5), MLX computes
float32 matrix operations in TF32 when `MLX_ENABLE_TF32` is not `0`. It uses
the NAX kernel for some shapes only. Thus two float32 paths that must agree
(for example a warm continuation and a cold prefill) differ by approximately
2e-3, and the float32 tolerances of the tests fail. The `MLXTestPrecision`
target sets `MLX_ENABLE_TF32=0` when a bundle that links it loads, if the
variable is not set. These bundles link it:

- `MLXLMTests`
- `MLXFoundationModelsTests`

The target also sets `MLX_ENABLE_INT8_QMM=0` in the same way. On a NAX GPU,
MLX quantizes the bfloat16 or float16 input of an affine quantized matmul to
int8 for 32 rows or more and some output widths only, thus a fused projection
and its separate projections take different input precisions, and the
bit-exact tests of `Qwen35FusedProjectionTests` would fail. Production keeps
the MLX default.

Each of these bundles has a `Float32PrecisionTests` suite that makes sure that
the settings are in effect. The other bundles do not compare float32 results
(`MLXGuidedGenerationTests`, `CXGrammarTests`, `MLXHuggingFaceMacrosTests`).
Give the target to a bundle when you add a float32 comparison or a bit-exact
quantized comparison to it. Do not set `MLX_ENABLE_TF32=1` or
`MLX_ENABLE_INT8_QMM=1` for a test run.

## How to build

`swift build` is correct for the libraries alone. `swift build --build-tests`
builds the test targets also. Use it to find compile errors and warnings in the
test targets quickly, and to make the bundles that step 2 above runs.

## After an upstream merge

In this fork, `ArraysCache.advance(_:)` also moves `offset` (upstream moves only
`lengths` and `leftPadding`). The prompt cache keeps a cache only when each
cache offset equals the length of its token ledger, thus a recurrent layer must
count its tokens one time. After a merge from `upstream/main`:

1. Search the merged models in `Libraries/MLXLLM/Models` and
   `Libraries/MLXVLM/Models` for `advance(` followed by a manual
   `offset +=` on the same cache. Delete the manual line. Upstream FalconH1 had
   such a line.
2. Add each new model type whose `newCache` makes a `MambaCache` or an
   `ArraysCache` to `HybridRecurrentCacheOffsetTests`.
3. Run `HybridRecurrentCacheOffsetTests` (in `MLXLMTests`) and the three
   Qwen3.8 suites of `IntegrationTesting`: `Qwen35SessionPromptCacheTests`,
   `Qwen35AgenticPromptCacheAssessmentTests` and
   `PromptCacheSpoolCostAssessmentTests`.
4. Search the merged tests in `Tests/` for tests that an environment variable
   gates (`ProcessInfo.processInfo.environment[`, `XCTSkip`, `.enabled(if:`,
   or an early `return` from a `guard` on the environment). Upstream gates
   real-checkpoint tests this way, and such a test is skipped in each run.
   Move each one to `IntegrationTesting`, where it downloads a pinned
   checkpoint through `#hubDownloader()` and runs without a gate. The merge
   6dc1e4e7 brought six LFM2 tests of this kind; they are now in
   `LFM2CheckpointIntegrationTests`. A profile or benchmark that needs no
   checkpoint moves there also, without its gate
   (`VerifyAttentionBlockPassProfileTests`).

## Before you commit

`.pre-commit-config.yaml` runs `swift-format` on every Swift file:

```sh
swift-format format --in-place --configuration .swift-format --recursive .
```
