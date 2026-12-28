# Contributor guidance

This repository builds and publishes the TextSlinger runtime archives bundled
by Switchify PC. Read [Code standards](CODE_STANDARDS.md) before writing or
reviewing changes. The [runtime documentation](docs/textslinger-runtime.md)
covers the archive layout, supported targets and release workflow.

## Review readiness

Greptile has scored most pull requests here 5/5. The ones that scored lower
shared a few causes. Check each of these before opening a pull request.

- **Test what ships.** The build runs its smoke test on the build folder,
  before the ZIP is written. When a change touches archiving, the archive
  layout or file permissions, also extract the built archive to a new folder
  and run the predictor with its own interpreter. Say in the pull request
  that you did.
- **Assert what callers use.** When output has fields that Switchify PC reads
  (manifest entries, archive names, checksums), a test must check each one, so
  it fails if a field is dropped or renamed.
- **Every failure reaches the retry.** A download can fail in ways that are
  not an `OSError`, such as a connection that ends early. Check that each
  failure a step can raise is caught where the retry and the mirror fallback
  happen, and that an integrity failure is still reported.
- **Every input is pinned.** Each file a build or script reads from outside
  the repository, cached or fresh, is checked against a hash before use.
- **Runs do not share scratch files.** Partial downloads and scratch folders
  have fixed names inside the `--work` folder. Give each build that runs at
  the same time its own `--work` folder, and keep that true in CI.
- **Claims match the code.** Documentation and release notes say only what
  the code does or measures. Check each number and each "includes" against
  the code that produced it.
- **Tests that can fail.** Cover each new branch, with inputs that differ
  from the defaults, so the test fails when the behaviour is removed.

## Greptile review

Aim for 5/5 from Greptile on the latest head. Greptile (`greptile-apps[bot]`)
reviews a pull request when it is opened and again after each push. It may
skip a draft, so make the pull request ready first. Its summary comment gives
a confidence score and names the last commit it reviewed; its findings are
inline comments. Greptile does not decide a merge: the user does.

- Wait for the review of the latest head, but only for as long as a CI run
  normally takes, counted from the push or from making the pull request
  ready, whichever was later. A score for an older commit does not count.
- Fix every valid finding, including those it calls non-blocking.
- Reply on the thread of any finding you reject or leave for another issue,
  and give the reason.
- Push the fixes and wait for the new review.
- Stop when the latest head scores 5/5 and every finding is fixed or
  answered. If the latest head still scores below 5/5 and no finding, inline
  or in the summary, is left unfixed or unanswered, stop and say so in the
  handoff. Do not make a change you believe is wrong to raise the score.
- If Greptile has not reviewed the latest head in that time, or posts that it
  skipped the review or has no credits, do not wait for it. Say so in the
  handoff.
