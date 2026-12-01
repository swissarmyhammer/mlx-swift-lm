# Instructions for MLX Swift LM

## Agent rules

This is the swissarmyhammer fork of ml-explore/mlx-swift-lm. `stable` is our
branch.

- Agents commit and push their work on fork branches, with their own commit
  messages
- After you change code, explain what changed and why
- Do NOT open PRs, issues, or comments on ml-explore repositories; the user
  files those

## Code standards

- Keep code comments concise (usually 1-2 lines)
- Avoid redundant or excessive inline commentary
- Write comments in plain, direct English: short sentences, common words, active
  voice.

### Examples

```swift
  // Good (no comment)

  let cacheKey = "\(modelID):\(kind.rawValue):\(sourceHash)"

  // Bad (excessive comment for explicit code)

  // The constraint cache is keyed on the model, the constraint kind, and a hash
  // of the grammar source. Two requests that share a model but not a grammar
  // must not collide: without the source in the key, the second request would
  // reuse the grammar compiled for the first.

  let cacheKey = "\(modelID):\(kind.rawValue):\(sourceHash)"
```

## Working in this repo

- Read `skills/mlx-swift-lm/SKILL.md` and the files in its `references/`
  directory before you use the public API. `skills/README.md` explains how to
  install the skill.
- `swift test` does not work here. Run unit tests with `xcodebuild test -scheme
  mlx-swift-lm-Package -destination 'platform=macOS' -skipPackagePluginValidation`.
- Format with `pre-commit run --all-files` before you hand work back. CI pins a
  specific swift-format version, set in `.github/workflows/pull_request.yml`.
  Match it locally: another version reformats files the PR does not touch, which
  turns CI red.
- `pre-commit` walks the whole working directory, so it also reports errors from
  `DerivedData/` and `.build/`. Those are vendored dependencies. Ignore them.
- `scripts/verify-docs.sh` runs the DocC check that CI runs for every library
  target.
- See [CONTRIBUTING.md](CONTRIBUTING.md) for integration tests.
