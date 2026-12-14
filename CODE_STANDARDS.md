# Code standards

These standards apply to new and changed code in the TextSlinger runtime
packager. Fix nearby violations when they are part of the same change.

## What is enforced automatically

The [TextSlinger runtime workflow](.github/workflows/textslinger.yml) runs
these checks on Windows x64, Apple Silicon and Intel Macs for every pull
request. The release workflow reuses the same builds.

| Rule | Check |
| --- | --- |
| Each target has Python and package pins. Build tools and sources have hashes. | `scripts/test_textslinger_package.py` |
| The bundled interpreter can run the predictor, including offline neural prediction where supported. | `smoke_test` and `neural_smoke_test` in `scripts/package_textslinger.py` |
| Native libraries resolve inside the runtime or to allowed system dependencies. | `check_native_dependencies` in `scripts/package_textslinger.py` |

Reviewers check the remaining rules. If the same mistake keeps coming up in
review, add a test for it.

## Reuse and readability

- Check `scripts/package_textslinger.py` and its tests for existing helpers
  before adding one. When two targets need the same behaviour, share the
  implementation and keep platform-specific details in the target data or the
  relevant platform function.
- Keep downloaded inputs and their versions in `textslinger/runtime.json` or
  the target's neural requirements file. Read versions and paths from their
  source when generating manifests and notices.
- Name values for what they represent. Use type hints on functions that pass
  data between packaging steps, and keep the types as specific as the inputs
  allow.
- Split a function when it handles several distinct jobs. Extract a helper
  when it gives a packaging step a clear name or removes repeated logic.
- Explain platform quirks and checks that would be easy to remove by mistake.
  Link TODOs to a GitHub issue. Remove dead code when replacing it.

## Packaging

- Keep the archive self-contained. Test with the bundled interpreter and treat
  dependencies on the build machine as packaging failures.
- Verify pinned downloads before use, including cached downloads and mirror
  fallbacks. Update the package hashes, generated model hashes and third-party
  notices when the corresponding inputs change.
- Include the package, file or command in errors so a failed build says what
  needs attention. Retry transient download failures and report input or
  integrity failures to the caller.
- Keep Python packaging logic in the script so local builds, CI and releases
  exercise the same code.
- Treat the archive names, checksum format and manifest fields as a contract
  with Switchify PC. Check the consumer when changing any of them. Preserve
  the n-gram-only runtime and verify offline prediction on neural targets.

## Tests

- Run `python -m unittest discover -s scripts -p "test_textslinger*.py"`.
  Use temporary directories and local fixtures for unit tests. Add a regression
  test when an existing test would miss the failure.
- For packaging changes, run `python scripts/package_textslinger.py` on a
  supported host and check all three builds in CI.

## Review checklist

1. Do targets share packaging logic and test setup where their behaviour matches?
2. Do cached downloads and mirror fallbacks pass the same hash checks as fresh downloads?
3. Can Switchify PC still find, verify and load the archive using its name, checksum and manifest?
4. Does the change preserve prediction on targets without neural support?
5. Are new platform requirements and licence terms documented in the
   [runtime guide](docs/textslinger-runtime.md) or bundled notices as appropriate?

Adapted from the [Switchify PC code standards](https://github.com/switchifyapp/switchify-pc/blob/7368ae3f4b5791d04e792b20d72bdbec2a380e78/CODE_STANDARDS.md).
