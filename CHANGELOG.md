# Changelog

All notable changes to `juniper-data-client` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **`util/run_tests.py` runs any subset of the tests locally, with the commands CI runs.** The second of the per-repo
  copies the Overtoad ruled on 2026-11-25: juniper-recurrence's runner (juniper-recurrence#240), itself juniper-ml's
  (juniper-ml#2629), adapted to this repo's workflows. It reads `.github/workflows/` on every run, so its lanes
  cannot drift from CI's, and it installs nothing.
  - **A lane is a workflow job that runs pytest:** `unit-tests`, `integration-tests`, `generator-parity`, `security`
    and `slow-or-integration-tests`. A lane runs its job's test steps as CI does: pytest with CI's options, the coverage
    floor (`coverage report --fail-under=${COVERAGE_FAIL_UNDER}`, expanded from the workflow's `env:`), the per-file
    gate, the integration steps' `rc=$?` rule (exit 5 passes), and each step's own `env:` block. Bandit, pip-audit,
    the Gitleaks scan and the import probe run no test, so they are left out, and `--list` names them.
  - **`all`, the default, is `unit-tests` and `integration-tests`.** `generator-parity` (needs `juniper-data[api]`)
    and `security` (needs the gitleaks binary) re-run one test file with the variable that turns its skip into a
    failure, and `slow-or-integration-tests` runs only nightly in CI: each runs when named, or with `optional`.
  - Coverage data, the `--cov-report` files and the JUnit XML go to the run directory under the primary checkout's
    `tmp/run-tests/`, never into the checkout, whose `reports/` is not gitignored.
  - `tests/test_run_tests.py` (62 tests, collected by `unit-tests`) pins the runner against the real workflows and
    against a fake checkout whose `pytest`, `coverage` and gate are stubs. `docs/REFERENCE.md` § Running Tests
    Locally documents it, and `AGENTS.md` points at it.
  - Measured locally under Python 3.14.7:
    - `all` passed in 1m07s. `unit-tests` had 677 passed and 18 skipped, with both coverage gates (99.68% total);
      `integration-tests` had 695 deselected, so exit 5 passed.
    - `generator-parity` had 38 passed.
    - `security` had 25 passed, with `GITLEAKS_BIN` naming a gitleaks binary.
- **CI runs the unit and integration tests on Python 3.15 as well, as informational legs that block nothing.** Phase 1
  of the ecosystem's Python 3.15 migration (the Overtoad's request of 2026-11-14): 3.15 results are reported, and no
  merge, commit or deployment waits on them.
  - `.github/workflows/ci.yml`: `unit-tests` gains `Unit Tests + Coverage (Python 3.15 on ubuntu-latest)` and
    `integration-tests` gains `Integration Tests (Python 3.15)`, each an `include` entry with `experimental: true`.
    Both jobs gain `continue-on-error: ${{ matrix.experimental == true }}`, true on the 3.15 leg alone (the macOS
    leg leaves the flag unset), so a red 3.15 leg leaves `needs.unit-tests.result` and
    `needs.integration-tests.result` unchanged: the Quality Gate, `build` and, on a push to `main`,
    `notify-downstream` are unaffected. Neither context is in ruleset `data-client-rules`.
  - `.github/workflows/scheduled-tests.yml`: the daily `Slow / Integration Tests` matrix gains the same informational
    3.15 leg. Its job name now spells out the `(<version>)` suffix GitHub used to append, so the three existing legs
    post the same names and the new one is `(3.15)`, not `(3.15, true)`.
  - The pattern was measured on juniper-data#538 (run 43655144734): with the 3.15 leg failed on purpose, its check
    read `failure`, the Quality Gate printed `Unit Tests: success` and passed, and every job that needs
    `unit-tests` ran.
  - `requires-python`, the classifiers, the mypy and black targets, pre-commit (still 3.12-3.14) and the
    single-version jobs are unchanged.
  - `docs/REFERENCE.md` describes the legs.

### Changed

- **Importing `juniper_data_client` adds a `NullHandler` to its top-level logger** (LR-85 of juniper-ml's
  `notes/JUNIPER_2026-12-24_JUNIPER-ECOSYSTEM_LOGGING-REQUIREMENTS.md`; PR 3.5 of
  `notes/JUNIPER_2026-12-26_JUNIPER-ECOSYSTEM_LOGGING-IMPLEMENTATION-PLAN.md`). The package still configures no
  other handler, level or file.
  - **A host that configures no logging no longer gets this package's WARNING and ERROR records on stderr.**
    Until now they reached it through `logging`'s last-resort handler. A host that configures logging, with
    `logging.basicConfig()` or its own handlers, gets every record as before.
  - `tests/test_logging_null_handler.py` imports the package in a fresh interpreter and asserts the one
    `NullHandler`, an unconfigured root logger, and no handler, level or `propagate = False` on any module logger.
- **The run_tests engine pin admits juniper-ci-tools 0.11.x: `juniper-ci-tools>=0.10.0,<0.12.0`** (was `<0.11.0`), in
  the `[test]` extra, `util/run_tests.py`'s `ENGINE_REQUIREMENT`, `ci.yml`'s two later installs and
  `docs/REFERENCE.md`. Pin policy B, which the Overtoad ruled on 2026-11-30 (§ 9.4 of juniper-ml's
  `notes/JUNIPER_2026-11-29_JUNIPER-ECOSYSTEM_RUN-TESTS-ENGINE-0-11-0-DESIGN.md`): a repo already on the shared engine
  widens its ceiling before engine 0.11.0's Release, so one environment can hold the 0.11.x engine that juniper-canopy
  and juniper-deploy will adopt without this repo's runner suite failing its installed-engine range check. The floor
  stays at 0.10.0; it rises only in the pull request whose spec first uses a 0.11.0 field.
- **`util/run_tests.py` is a thin spec over `juniper_ci_tools.run_tests`, the shared engine in juniper-ci-tools 0.10.**
  Step 4 of juniper-ml's `notes/JUNIPER_2026-11-26_JUNIPER-ECOSYSTEM_RUN-TESTS-ENGINE-EXTRACTION-PROPOSAL.md` (option A,
  which the Overtoad ruled on 2026-11-26). The 2,533-line copy becomes a 140-line `RepoSpec`: every workflow job that
  runs pytest is a lane named by its job id (`unit` for `unit-tests`), with the `OPT_IN` table and the `--help` text
  unchanged. Everything that runs is the engine's.
  - The `[test]` extra gains `juniper-ci-tools>=0.10.0,<0.11.0`, the script's `ENGINE_REQUIREMENT`: every job that
    collects `tests/` installs `.[test]`, and `tests/test_run_tests.py` loads the runner. The per-file gate and
    `dependency-docs` in `ci.yml` install the same range after `.[test]`, so neither puts 0.9.x back. Without the
    engine the script prints the `pip install` that adds it and exits 3.
  - What changed, measured against `main`'s copy with juniper-ml's
    `util/ad-hoc/2026-11-26_run_tests_engine_equivalence.py` over 27 cases: every `--dry-run` is identical, and 24 of
    the 27 cases are identical. `--help` describes `--changed` as the engine does, and two messages are reworded.
    The `[test]` extra's new requirement adds one to the preflight's counts. `--list --changed` on this branch
    selects the same jobs as the copy did.
  - `tests/test_run_tests.py` (18 tests, was 62) pins the spec against the real workflows and `docs/REFERENCE.md`
    through the engine's public API only, and checks that every install asks for one range. Its fake-checkout and
    parsing tests moved with the engine to juniper-ml's `juniper-ci-tools/tests/test_run_tests.py`.
  - Measured locally under Python 3.14.4: `all` passed in 1m00s. `unit-tests` had 682 passed and 19 skipped, with both
    coverage gates; `integration-tests` had 701 deselected, so exit 5 passed.
- **`agents-md-touch-up.yml` pins `actions/checkout` to a commit SHA (Overtoad ruling 2026-11-03).** It checked out with
  the `v7.0.1` tag, the only tag-only `actions/checkout` in `.github/workflows/`. It now uses
  `3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1`, the commit that tag resolves to and the pin every other
  workflow here uses, so behaviour is unchanged. A census of the nine Juniper repositories' `main` on 2026-11-01 found
  249 `actions/checkout` uses, 242 pinned to that SHA; the seven tag-only ones were this workflow's copies, one per
  repository. juniper-data#503 pinned juniper-data's, and this change is one of the seven that pin the rest.
- **A failed Bandit SARIF upload, or a missing SARIF, now fails `Security Scans` on a pull request (Overtoad ruling
  2026-10-30).** `.github/workflows/ci.yml`'s upload step is
  `continue-on-error: ${{ github.event_name != 'pull_request' }}`, as in juniper-cascor#735, and on a PR it runs even
  when bandit wrote no SARIF. The required `Bandit` check is created by code scanning from that upload, so before this
  a failed upload, or a bandit that wrote no file (juniper-canopy#780's failure), left the PR waiting for a context
  that never posted while `Security Scans` stayed green. Every other event keeps the old tolerance: the `hashFiles`
  guard skips the step when there is no SARIF, and a failed upload leaves the job green. Found in the 2026-10-08
  flood-3 disposition (juniper-ml `notes/JUNIPER_2026-10-08_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-3-DISPOSITION.md` §8).
- **Temporary files go in the repo's gitignored `tmp/`, never `/tmp` (Overtoad directive, 2026-10-26), and the
  Overtoad's rulings on it are applied.** `/tmp/` is ignored, and `AGENTS.md` § Temporary files carries the rule
  and the rulings, retention included. `juniper-check-doc-links` passes `--exclude tmp` in the pre-commit hook
  and in CI; nothing keeps pytest out of it, and counting scripts are to choose their scope as to `tmp/`
  deliberately (the Overtoad's revised ruling). The repo builds no Docker image. To stay under the memory budget,
  `AGENTS.md`'s Coverage notes moved verbatim to `docs/REFERENCE.md`.

### Fixed

- **`docs/DEVELOPER_CHEATSHEET.md`'s "Data Contract" cross-reference reaches a heading again** (the Overtoad's ruling 51
  of 2026-11-30, "Links, then the checker (Recommended)", in juniper-ml's Cursor flood-4 arc, whose record is
  `notes/JUNIPER_2026-11-06_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-4-DISPOSITION.md` §8). It linked `../CLAUDE.md#data-contract`;
  `CLAUDE.md` is this repository's `AGENTS.md`, which has no such heading, and `juniper-check-doc-links` passed it,
  because it checks a link into another file for the file's existence only. It now links `REFERENCE.md#data-contract`,
  the NPZ contract section of `docs/REFERENCE.md`. A census of the Juniper repositories' cross-file anchors found it on
  2026-11-29. Docs only; `docs/DEVELOPER_CHEATSHEET.md` 1.0.4.

- **The nightly `scheduled-tests.yml` lane runs again under pytest 9.2.0: it selects `-m integration`.** The workflow
  came from juniper-ml's `notes/templates/ci/scheduled-tests.yml` and kept the template's default selector,
  `-m "slow or integration"`, although the template's TODO 2 says a repo without `slow` markers should use just
  `integration`. This repo registers no `slow` marker and runs pytest with `--strict-markers`. From pytest 9.2.0 an
  unregistered marker in a `-m` expression is a usage error under `--strict-markers`, so every leg exited 4
  (`ERROR: Unknown marker(s) in '-m' expression: slow`) on every nightly run from 2026-10-28, the first to install
  9.2.0, through 2026-11-15. pytest 9.1.1 had accepted the same expression (both measured on 2026-11-15 against a
  two-test project).
  - The selector is now `integration`. It selects what the old one did, since `--strict-markers` already refused any
    test marked `slow`.
  - The step's comment says why, and its exit-5 comment and notice no longer mention `slow`. This repo still has no
    `@pytest.mark.integration` test (the last green run, on 2026-10-27, deselected all 531), so each leg ends on that
    notice until it grows one.

- **The informational Python 3.15 legs no longer show as failed checks when they fail** (the Overtoad's report of
  2026-11-15: the 3.15 checks "are supposed to produce an informational message without affecting the ability of
  code to commit, push, PR, or merge"). #261's job-level `continue-on-error` keeps the Quality Gate green, but a
  failing 3.15 leg's own check still concluded `failure`: a red X and "Some checks were not successful" on the pull
  request, a merge state of `UNSTABLE`, and a failure for `gh pr checks` and any tool that reads every check. Here
  the 3.15 unit and integration legs pass, but the daily `Slow / Integration Tests (3.15)` leg fails, as every leg of
  `scheduled-tests.yml` does, on the pre-existing `Unknown marker(s) in '-m' expression: slow` error. The run
  dispatched on #261's head put that red check on the pull request.
  - Every step of `.github/workflows/ci.yml`'s `unit-tests` and `integration-tests` jobs and of
    `.github/workflows/scheduled-tests.yml`'s `slow-or-integration-tests` job now carries an `id` and
    `continue-on-error: ${{ matrix.experimental == true }}`, so on the 3.15 leg a failing step neither stops the
    job nor turns its check red. A last step, `Report the informational Python 3.15 result`, reports each failed step
    as a `::warning` annotation and as a table in the job summary, and emits a `::notice` when every step passed.
  - The blocking legs are unchanged, because the expression is false on them, and no check changes its name. The
    3.12-3.14 legs of `scheduled-tests.yml` stay red until the marker error is fixed, which this change does not do.
  - Measured on juniper-ml#2578 (head `91591864`): its `Regression Tests (Python 3.15)` check concluded `success`
    while two of its steps failed, and carried a warning annotation naming them.
  - Applied with the script juniper-ml#2578 adds, `util/ad-hoc/2026-11-15_py315_informational_green_legs.py`. It
    edits each workflow as text and re-parses it, and refuses unless the job keeps the same steps in the same order
    plus the report step, every step carries the expression, the ids are unique and no other job changed.

- **`lockfile-update.yml` could commit an empty lockfile.** The commit step built its
  `createCommitOnBranch` payload with `--arg contents "$(base64 -w0 requirements.lock)"`. A failure
  inside a command substitution used as a command argument does not trip `set -e`, so a failing or
  silent `base64` handed jq an empty string and the step went on to commit an empty
  `requirements.lock`. The step now encodes on its own line, where `set -e` does stop it, and refuses
  an empty payload (`::error::base64 produced an empty payload -- lockfile NOT committed`) before it
  calls gh. **Latent**: the step runs on `ubuntu-latest`, whose GNU `base64` does not fail this way,
  and this repo tracks no `requirements.lock`, so the step has never committed one.
  `tests/test_lockfile_signed_commit.py` pins both refusals with a failing and a silent `base64`
  stub. Its gh-side cases now reach gh on the macOS unit-test leg through a GNU-shaped stand-in:
  with BSD `base64` the step now stops at the encode, where it used to carry on with an empty
  payload.
  Found by the flood-3 evaluation (juniper-ml
  `notes/JUNIPER_2026-10-08_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-3-DISPOSITION.md` §4).
- **The lockfile regen's own failure message could never print: a GraphQL error ended the step at the
  `gh` line** (`lockfile-update.yml`, banner 0.1.1). `gh api graphql` exits 1, not 0, on a response
  that carries GraphQL `errors` (it writes the body to stdout and `gh: <message>` to stderr; cli/cli
  `pkg/cmd/api/api.go`, `processResponse`), and on an HTTP failure. Called bare under
  `set -euo pipefail`, that exit ended the commit step before its `.errors` check, so
  `createCommitOnBranch failed — lockfile NOT committed:` was unreachable and the log would show only
  gh's line. The step now captures gh's exit status and stderr, prints gh's message with the
  `CROSS_REPO_DISPATCH_TOKEN` value masked, and fails with its own diagnostic: the GraphQL `errors`,
  gh's exit status and what to do, or, when the response carries no `errors`, `gh api graphql failed`
  and the branch to check, because that log cannot show whether the commit landed. A successful run
  prints what it printed before. **Latent**: this repo tracks no `requirements.lock`, so the step has
  never reached gh. `tests/test_lockfile_signed_commit.py`'s stub gh now fails as the real CLI does
  (the body on stdout, then its message on stderr, then the exit status), and eight new cases pin both
  diagnostics, the mask and gh's exit status; all eight fail against the old step, where the nine
  existing cases pass. A port of juniper-canopy#814, under the Overtoad's ruling 26 (2026-11-12) of
  the Cursor flood-4 evaluation.
- **Three workflow headers described behaviour their workflows do not have.** `pr-budget-alarm.yml`
  said a `jq` failure is downgraded to a warning and a green run, as a `gh` failure is. The count
  step runs under `set -euo pipefail`, so a `jq` failure fails the step, which
  `tests/test_pr_budget_alarm.py` pins; the same paragraph said a missing Slack webhook skips the
  Slack step, which annotates the run instead. `claude.yml` said `ANTHROPIC_API_KEY` is set at the
  org level. This repo is user-owned, so no organization secret reaches it; the key is a repository
  secret (added 2026-10-08). `main-verify.yml` said the catch-up base is the most recent SUCCESSFUL
  run. Since #186 the resolver takes the newest of the last 20 completed runs whose `Assert screens
  reached a verdict` step passed, and falls back to the last successful run only after that.
  `docs/REFERENCE.md` already described the budget alarm and the catch-up base correctly; its
  sentence pointing out the budget-alarm header's mismatch is removed. Comment text only:
  `pr-budget-alarm.yml` and `claude.yml` parse identically, and `main-verify.yml` differs only in
  shell comment lines inside its `run:` blocks. The first two are flood-3 §4 rows. The
  `main-verify.yml` header was found by this pass: §4 lists the same defect for other repos, not
  this one.
- **A pull request's Gitleaks scan now covers every commit in its `base..head` range, and what its
  merge commits changed themselves; gitleaks-action stopped at the 30th commit and dropped what
  merges brought in (Overtoad ruling 10, juniper-ml
  `notes/JUNIPER_2026-11-06_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-4-DISPOSITION.md` §8: the port of
  juniper-data#530).** gitleaks-action v3.0.0 lists a pull request's commits with one unpaginated
  `GET /repos/{Overtoad}/{repo}/pulls/{pull_number}/commits` (30 per page, oldest first) and scans
  `--no-merges --first-parent <page[0]>^..<page[-1]>` (`src/gitleaks.js` at `e0c47f4f…`). Commit 31
  onwards is never scanned, and on a pull request of any length `--first-parent` from the page's
  last commit drops every commit a merge brought into the branch: on juniper-ml#1797 (88 commits)
  the action logged `12 commits scanned.`, one commit of the pull request and 11 already on `main`.
  **Latent here**: of the 257 pull requests before this change (#1 to #259, read on 2026-11-12) the largest had 10 commits,
  and each of the 76 merge commits in the 45 that hold one merged base-branch history into the pull
  request, so neither loss cut a scan short (#259, one commit and four such merges, logged
  `1 commits scanned.`). What no pull-request scan here saw is what those merge commits changed
  themselves, such as a conflict resolution: the action passes `--no-merges`.
  - **The fix**, in the `security` job of `.github/workflows/ci.yml`. The action skips
    `pull_request`; `push` and `workflow_dispatch` still run it. `Install Gitleaks (pull request)`
    downloads the same 8.24.3 release tarball and checks it with `sha256sum --check --strict`
    against `GITLEAKS_SHA256` (`9991e0b2…`, the release's `linux_x64` checksum) before unpacking
    it. `Run Gitleaks over the pull request` is juniper-data's step with its shell unchanged: it
    scans `<base>..<head>` from the event payload with the action's detect flags and
    `--remerge-diff`, refuses a base or head the checkout does not hold and a range that holds an
    octopus merge, reads `git log` through a filter that deletes git's `remerge ...` notes, and
    fails the way the action does (a leak with 1, any other gitleaks failure with its own code).
    The redacted report is `gitleaks.sarif` in the `security-reports` artifact; on a pull request
    the action's own `gitleaks-results.sarif` artifact is no longer produced.
  - **The action step now states its engine**, `GITLEAKS_VERSION: "8.24.3"`: the action's default
    at the pinned SHA and the version its log named here, so no engine changes. Unset, a bump of
    the action SHA could move the engine on `push` while pull requests stayed on the installed one.
  - **Pins**, in the new `tests/test_gitleaks_pr_scan.py` (25 cases): six read the workflow, eleven
    run the scan step's own shell under `bash -e` with a stand-in engine, and eight run it with
    the real engine (a token in the 1st and the 35th commit of a 35-commit range, one a merge
    brought in, one that only a merge commit's own changes hold, a finding's commit and path under
    a conflict note that says `commit`, a clean range, and a clean merge of a base branch that
    holds a token). The six also pin what makes a leak fail the required check: the job keeps its
    name and has no `if` and no `continue-on-error`, the install, the scan and the self-test
    carry no `continue-on-error`, and the report upload runs after a failed scan. The `unit-tests`
    job runs the file on all four legs, where the real-engine cases skip without a binary. A new
    `Security Scans` step, `Gitleaks pull-request scan self-test (real engine)`, runs it with
    `GITLEAKS_PARITY_REQUIRED=1`, which turns a missing binary into a failure.
    `util/ad-hoc/2026-11-11_verify_gitleaks_pr_scan_tests_are_not_vacuous.py` makes 61 edits, one
    at a time, each undoing one property, and the tests catch each.
  - **Reproduced** in a scratch repository with gitleaks 8.24.3 and fabricated tokens built at
    runtime (`util/ad-hoc/2026-11-11_reproduce_gitleaks_pr_commit_window.py`). Over 35 commits
    with a token in commit 1 and in commit 35, the action's argv over its first page finds only
    commit 1, and the new step finds both. A token on a side branch merged into a five-commit pull
    request passes the action's argv and fails the new step, and so does a token written into the
    conflict resolution of a merge of the base branch.
  - Not covered on a pull request, as before: a commit a force-push removed before any run scanned
    it, and whatever a `.gitleaks.toml` or `.gitleaksignore` added by the pull request itself
    allows.
  - Docs: `docs/REFERENCE.md` § Secret scan (Gitleaks), new.
- **PyPI now receives the files TestPyPI took: `publish.yml` builds once, and the run checks every upload by sha256
  against TestPyPI** (the Overtoad's directive of 2026-11-15: "deploy to pypi should send the same artifact that was
  already sent to testpypi. an identical hash check, of the artifacts after testpypi deploy and prior to pypi deploy,
  might also be helpful here to prevent this from slipping through the cracks again."). `publish.yml` ran
  `python -m build` in its TestPyPI job and again in its PyPI job, so PyPI served a second build of every release:
  0.6.0's wheel is `bf9028fd…` on PyPI and `b4d134e1…` on TestPyPI, and its sdist `7b951288…` against `0e69a229…`;
  0.5.0's files differ the same way. This ports juniper-cascor's fix (juniper-cascor#763, #767), template verbatim.
  - **Build once.** A new `build` job, `Build and Validate`, runs the same commands once (`pip install build twine`,
    `python -m build`, `twine check dist/*`, Python 3.12), records the files' sha256 in `SHA256SUMS` and uploads
    `dist/` and `SHA256SUMS` as one artifact, `juniper-data-client-dist`, kept 90 days so it outlives the `pypi`
    gate (at most 30 days) and the 30-day re-run window. On a re-run attempt its first step,
    `Reuse an earlier attempt's artifact`, finds that artifact and skips the rest of the job. It carries the guard
    `startsWith(github.event.release.tag_name, 'v')`; every release of this repository is tagged `v<version>`.
  - **TestPyPI.** `Publish to TestPyPI` downloads the artifact, checks it against `SHA256SUMS`, uploads it with
    `attestations` and `verbose` as before, and requires TestPyPI's JSON for the version to list exactly those files
    with those sha256 (polled up to 20 times, 15 s apart, for CDN lag; another sha256 fails at once). The upload no
    longer sets `skip-existing`, which kept an earlier file under the same name, so the install check could test a
    file this run did not build. TestPyPI accepts a re-upload of identical files, so "Re-run failed jobs" still
    passes. Its checkout, setup-python and install check stay (the version still comes from `pyproject.toml`); the
    install check now quotes its requirement, which clears actionlint's SC2086 (info) there.
  - **PyPI.** `Publish to PyPI` keeps its `pypi` environment and gate, no longer checks out or builds anything, and
    uploads the same artifact, with `attestations` as before, after checking it against `SHA256SUMS` and TestPyPI's
    JSON again; PyPI's JSON is checked after the upload.
  - **Only the jobs that upload hold `id-token: write`.** The workflow's `permissions` is `{}`: `Build and Validate`
    gets `contents: read` and `actions: read`, `Publish to TestPyPI` `contents: read` and `id-token: write`, and
    `Publish to PyPI` `id-token: write`.
  - **Recovery, in the Overtoad's order (ruling of 2026-11-15).** A `workflow_dispatch` from the release tag with
    `republish_from_testpypi` runs only `Republish the tested files (dispatch only)`, behind the same `pypi` gate: it
    copies TestPyPI's files for the version to PyPI, each checked against TestPyPI's JSON and, while it exists, the
    release run's `SHA256SUMS`, and builds nothing. It copies those files whatever the release run concluded, so it
    applies only when that run's TestPyPI job succeeded or failed on index lag alone. If that fails, within 30 days
    of the release run use "Re-run failed jobs" on it; otherwise cut a new patch version, which is also the only fix
    for a broken package (a TestPyPI job that failed after its upload for a real reason). Never "Re-run all jobs".
    `docs/REFERENCE.md` § Publishing and Recovery carries the ladder and the dispatch command.
  - Pinned by the new `tests/test_publish_one_artifact.py` (69 cases), ported from juniper-cascor's: the wiring,
    what this workflow kept, each job's exact step list, no `continue-on-error`, the install check's script and the
    uploads' inputs exactly, every template block and the republish job byte-identical to juniper-cascor's, and
    rehearsals that run each template step's own Python against a stand-in index and GitHub API on 127.0.0.1.
- **The republish job copies nothing a release run did not pass, and the install check can mint no credential**
  (rulings 1 and 2 of 2026-11-16, on the one-artifact publish above). This ports juniper-cascor's sweep of the
  template (juniper-cascor#777) to `publish.yml`, template verbatim.
  - **The install check has a job of its own** (ruling 2). `Verify the TestPyPI install` needs `Publish to TestPyPI`,
    and `Publish to PyPI` needs both. It installs the package TestPyPI serves, so it holds `contents: read` alone: no
    environment and no `id-token`. Until now it ran in the TestPyPI job, so pip installed the package TestPyPI serves
    in a job that held `id-token: write` (the check read its metadata alone, so none of its code ran). Its steps
    moved with it: `setup-python` 3.12, a sparse checkout of `pyproject.toml` that keeps no credential
    (`persist-credentials: false`) in place of the full checkout, and the same `--no-deps` install from TestPyPI
    alone, now run from `$RUNNER_TEMP`, with the version read from `${GITHUB_WORKSPACE}/pyproject.toml`. The
    TestPyPI job drops its checkout and `setup-python` and holds `id-token: write` alone, so the job that can mint
    runs only the template steps and the upload. The new job's name holds "TestPyPI", so juniper-ml's release-train
    ceremony reads its failure as `HALT_TESTPYPI`.
  - **The install check makes 5 tries, 10 s apart, then names the lag.** After its 30 s wait it had one try. After
    the fifth failed install it fails with "… is not installable from TestPyPI after 5 tries (index lag?): Re-run
    failed jobs; a real failure repeats". Its post-install check also requires the wheel to hold the
    `juniper_data_client` package (`importlib.util.find_spec`, which finds it without running it), so a wheel that
    lacks the package no longer passes on its metadata alone; it fails through `SystemExit`, which
    `PYTHONOPTIMIZE` keeps. The line it prints before that check is juniper-cascor's neutral one,
    `TestPyPI install <version> package at <origin>`, in place of `TestPyPI OK: v<version>`, so a refusal's log
    says no "OK".
  - **The republish job refuses unless the tag's release run passed its TestPyPI jobs** (ruling 1).
    `Find the release run's artifact` takes the tag's newest release run, whether or not its artifact has expired,
    and refuses unless each of its jobs whose name holds "TestPyPI" concluded success in its latest attempt
    (`GET actions/runs/{id}/jobs?filter=all`, each job's record with the highest attempt). It refuses as well when
    the tag has no release run. Rung 1 of the recovery ladder could otherwise copy files whose install check had
    failed, or never ran.
  - **`PUBLISH_TAG_PREFIX: v`**, the template's third parameter. The republish job takes the version from the tag
    only after it, so `publish.yml` refuses a `juniper-data-client-v<version>` tag before any request. The build
    guard repeats it, since a job-level `if:` cannot read `env`, and its comment notes that a future `rc*` or `hf*`
    tag convention must widen it.
  - **Comments**, the template's: the republish job's no longer says the ceremony never reads a dispatch run (since
    juniper-ml#2592 its monitor reads them and classifies a republish run by the run's own status), and the PyPI
    job's says TestPyPI's record witnesses the files the run built, whose wheel the install check installed.
  - **Docs**: `docs/REFERENCE.md` § Publishing and Recovery (0.5.5) describes the install job and its bounds, and
    when rung 1 refuses: a TestPyPI job that failed on index lag is re-run ("Re-run failed jobs" uploads the same
    bytes, which the index accepts), a failed install check needs a new patch version, a re-cut Release leaves the
    tag with no run rung 1 accepts, a failed `Verify PyPI serves exactly these files` comes after the upload (a
    mismatch needs a new patch version; a check that gave up waiting is index lag, which "Re-run failed jobs"
    repeats), and each rung acts on the workflow file as of the tag.
  - **Pins**, in `tests/test_publish_one_artifact.py` (118 cases, 69 before): the new job's name, `needs`,
    permissions, steps and lack of an environment; the PyPI job needing both TestPyPI jobs; each job's keys, runner
    and exact steps, as (name, action); no `continue-on-error` and no `if:` beyond the listed ones; no `PIP_*`
    variable in any `env`; each build step's command; the install step's exact script and commands, run from
    `$RUNNER_TEMP`; no `skip_existing` and no `attestations: false`; retention of exactly 90 days; the workflow's
    name ending in "to PyPI", which juniper-ml's monitor requires; the tag prefix with its guard; and each action
    pinned to one ref. The template blocks' and the republish job's digests are now taken with each `uses:` line
    reduced to its action's name, so a Dependabot bump of an action's pin needs no re-port; juniper-ml's
    cross-repository check of the ports still compares each `uses:` with the template's exact SHA. The rehearsals
    run the new find step against the stand-in GitHub API (no release run, a failed upload, a failed or unfinished
    install check, a failed build, a job a re-run carried over, a failure a re-run repaired, a "Re-run all jobs"
    whose second attempt failed, each listing order, a listing over two pages, an older run that passed behind a
    newer one that failed, and both tag prefixes), the fetch step against a release run and a TestPyPI that name
    different files, the install step's own shell against stand-in `pip`, `python` and `sleep`, and its
    post-install check against a stand-in installed wheel, with and without the package. A new module,
    `tests/test_publish_docs_bounds.py`, reads the install check's tries, waits and lag error from the workflow and
    requires `docs/REFERENCE.md` to state them, whitespace aside. Each of 38 edits to a copy of the
    workflow or its doc, one at a time, fails the tests, and a Dependabot-style bump of every pin of one action
    passes them.

## [0.6.0] - 2026-10-10

### Changed

- **BREAKING (contract): `validate_npz_contract` closes the W1.4 validator gaps and enforces `float32`** (juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`
  v1.3.0, item W1.4, findings F-P3 and F-S3). The audit found the advertised full-contract gate
  partial: `dt` was checked for shape, sign and a zero first column but not finiteness,
  `target_dt_*` was ignored, and no dtype was enforced. Four rules join it. Each is
  presence-conditional and raises `JuniperDataContractError` with a message naming the key and the
  rule. **`dt_*` must be finite**, checked before the sign test, so `-inf` is reported as non-finite
  rather than as a negative gap and `+inf` / `NaN` no longer pass. **`target_dt_*`**, if present,
  must be `(W,)`, finite and `>= 0`. **`seq_lengths_*`**, if present, must be `(W,)`, an integer
  dtype, and in `[1, L]`, where `L` is the matching `X_*`'s window length. **`X_*` / `y_*` /
  `y_reg_*` must be `float32`** in every partition present, **on the 2-D path too**, so the tabular
  path is no longer "no further checks". The `float32` rule **applies the plan's recommended R2
  pending the Overtoad's ruling (the alternative is documented dtype tolerance)**. It compares the
  scalar type, so a big-endian `>f4` array passes, and it deliberately does not reach `dt`, `t`,
  `target_dt`, the masks, `date`, `window_end_date`, `ticker_code` or `ticker_vocab`, which the
  producer emits in their own dtypes. A legacy `X_full` / `y_full` pair is still neither required
  nor checked. **Stricter, so breaking for any caller that fed it `float64` features or targets.**
  Measured against what the consumers actually feed it
  (`util/ad-hoc/2026-10-05_w1_4_downstream_census_probe.py`: 24 rows, 0 surprises): every offline
  juniper-data generator, the juniper-data e2e test that runs this validator, juniper-canopy's
  fake-vs-real agreement test and juniper-recurrence's `synthetic_npz_arrays` fixture all still
  pass. Pins: `tests/test_contract.py`, with one test per new rejection, conforming three-partition
  sequence and flat artifacts, and each new rule mutation-checked.

### Fixed

- **Two workflow comments still called `Sequence Safety` advisory.** `sequence-safety.yml`'s
  concurrency note and `main-verify.yml`'s header both described the per-PR screen as advisory.
  It is a required context in `data-client-rules`. #198 corrected the workflow header and #230
  the docs, but these two lines were missed. Found by the 2026-10-08 flood-3 follow-up sweep.

- **`ci.yml`'s `notify-downstream` job reported a failed dispatch as success** (#211). Its three
  `repository_dispatch` calls (`data-client-updated` into juniper-data, juniper-cascor and
  juniper-canopy) were bare `curl -X POST`, and curl exits 0 on an HTTP error. A revoked or
  under-scoped `CROSS_REPO_DISPATCH_TOKEN` (401, 403 or 404) therefore showed a green step, and the
  downstream CI the job exists to trigger silently never ran. Each call is now
  `curl --fail-with-body --silent --show-error`, as juniper-data's `notify-consumers.yml` already
  is. The second and third steps run even when an earlier one failed (`!cancelled()`), so one bad
  target does not hide the others, and the job still fails. The token and the sha now reach the
  shell through `env:` instead of being interpolated into the script, and the payload is built
  with `jq`, into a variable first so a jq failure stops the step. It is byte-identical to the
  old literal. **Not closed:** `/dispatches` returns 204 whether or not any workflow in the
  target listens for the event type, so a renamed or missing listener still passes. All three
  receivers declare `repository_dispatch: types: [data-client-updated]` today, and each shows a
  `data-client-updated` run from 2026-09-23. A check that the receiver started a run would catch
  a missing listener (juniper-data#431 adds one to juniper-data's release sender); it is not
  added here, and #213 tracks the receivers. A started run is not a tested client either:
  juniper-data's and juniper-cascor's CI install this client from git `main`, so a dispatch run
  that one of their own later pushes cancels is covered by the push run that cancelled it, while
  juniper-canopy's CI has no git install of this client, so no run there tests the pushed one.

- **`lockfile-update.yml` committed the regenerated lockfile UNSIGNED**, which can block the merge it
  exists to enable. The `required_signatures` ruleset is `~DEFAULT_BRANCH`-scoped, so the plain
  `git commit` + `git push` to `dependabot/pip/**` *succeeded* and left an unsigned commit in the
  branch's history. That is harmless under a squash merge — GitHub authors and signs the squash commit
  itself — but this repo also allows **merge commits and rebase merges**, and both replay the original
  commit onto `main`, where `required_signatures` rejects it. The step now goes through
  `createCommitOnBranch`, which GitHub signs, matching juniper-cascor / juniper-data / juniper-canopy
  and juniper-cascor-worker#180. `CROSS_REPO_DISPATCH_TOKEN` stays the identity so the commit still
  re-triggers CI, and `expectedHeadOid` keeps the compare-and-swap the old push had. The
  no-lockfile-yet guard is preserved. **Latent, never fired**: run 34126070406 (2026-09-07) and every
  earlier run found the lockfile already current and took the "no commit needed" branch.

## [0.5.0] - 2026-09-08

### Removed

- **BREAKING — `"full"` has left `NPZ_SPLITS`; the `*_full` family is no longer part of the NPZ
  contract** (#190; decision 11 of juniper-ml
  `notes/JUNIPER_2026-08-29_JUNIPER-ECOSYSTEM_TRAIN-EVAL-TEST-PARTITION-DESIGN.md` §9.5). `NPZ_SPLITS`
  is `("train", "val", "test")`, and `validate_npz_contract` now dispatches tabular-vs-sequence on
  `X_train` rather than `X_full` — `X_train` is present in every artifact by definition, so the rank
  probe needs no fallback and never consults a key the producer has stopped emitting; the two never
  disagreed about rank, so a legacy artifact classifies identically. **Breaking for anything that
  imported `"full"` from `NPZ_SPLITS`, or read `X_full` / `y_full` off the fakes** — `FakeDataClient`
  and `testing/generators` emit the six contract keys and nothing else. **Tolerate it, never require
  it**: `validate_npz_contract` skips any split `NPZ_SPLITS` does not list, so an `X_full` that a
  pre-2026-09-05 artifact still carries is present-but-unvalidated, and **nothing asserts its
  absence** — an absence assertion would convert "not required" into a requirement pointing the other
  way and would fail against every stored artifact. Re-listing `"full"` to get it validated would
  restore the requirement decision 11 removed, so `tests/test_npz_val_partition.py`'s
  `test_npz_splits_does_not_readmit_full` pins it out, while that module's sequence fixture still
  builds an `X_full` / `dt_full` channel and validates. Two derived surfaces moved with it:
  `FakeDataClient`'s `n_full` metadata is now the partition sum (`n_train + n_val + n_test`) rather
  than `len(X_full)`, which is what `DatasetMeta.n_samples` has been since juniper-data#358, so the
  fake agrees with the real service instead of measuring an array the service no longer emits; and
  `FakeDataClient.get_preview` serves the first `n` rows of `X_train` (design-doc §9.5.4 item 3's
  stated replacement), which shifts the semantics — for a shuffled tabular artifact `train` is
  distributionally the whole set, but for a **sequence** artifact it is the chronologically earliest
  block, so a preview no longer samples the later rows. The producer half landed in juniper-data#369:
  every generator's `generator_version` is now `3.0.0`, and that version is both hashed into and
  prefixed onto the `dataset_id`, so **every `dataset_id` changes** and a cached artifact of the older
  shape cannot be served against the current contract.

### Changed

- **Retry backoff is jittered — `backoff_jitter` is passed to urllib3's `Retry`** (defect-register
  `APD-ECO-002`). Without it, every client instance that tripped the same transient outage retried on
  an *identical* schedule, so a service that was already failing took a synchronised herd on each
  backoff step. urllib3 applies jitter as an **absolute additive term**
  (`backoff_value += random.random() * backoff_jitter`), not a proportional one, so the new
  `DEFAULT_BACKOFF_JITTER` is matched to `DEFAULT_BACKOFF_FACTOR` (0.5) — a full window of spread on
  the first retry, the step that carries the most callers. **No dependency floor moves**:
  `backoff_jitter` arrived in urllib3 2.0.0 and this package already pins `urllib3>=2.0.0`. Retry
  counts, allowed methods and the status forcelist are untouched, so retry *behaviour* is unchanged —
  only its timing is decorrelated. `tests/test_retry_policy.py` pins the constant's presence, its
  positivity (a `0.0` would silently restore the herd while leaving the call site looking correct),
  and — the decisive arm — that 200 sampled backoffs actually differ.

- **`constants.__all__` is complete — all 141 public module constants exported, up from 30** (the
  unfiled finding recorded with the `APD-DCLIENT-005`/`-006` register close). The partial list
  silently narrowed `from juniper_data_client.constants import *`, and on a module WITH
  `__all__`, CodeQL's `py/unused-global-variable` fires on any touched non-exported name —
  data-client#164 sat green-but-blocked on exactly that, which is why this is one pass rather
  than piecemeal. The list is regenerated in file order, grouped by the module's own section
  headers, and a new drift gate (`tests/test_constants_all_drift.py`) pins set-equality in both
  directions (no missing export, no phantom export), no duplicates, and runtime resolvability.

- **`create_dataset`'s `persist` parameter and everything after it are now keyword-only**, on both
  `JuniperDataClient` and `FakeDataClient` (defect-register `APD-DCLIENT-008`). Nine
  positional-or-keyword parameters made `create_dataset("spiral", p, False)` legal and unreadable,
  and any future signature reordering would have silently rebound arguments at every call site.
  Only `generator` / `params` — the universal pair — remain positional. **Breaking only for
  positional calls beyond the second argument**: an ecosystem-wide AST census at change time
  (223 calls across the 7 consuming repos) found zero such calls — every caller already passes
  `persist` onward by keyword. A new signature-pin test holds the real and fake clients to the
  identical convention so neither can drift.

### Fixed

- **A hostless `base_url` now fails at construction with `JuniperDataConfigurationError`** (defect-register `APD-DCLIENT-004`). `_normalize_url` normalised the scheme, trailing slash and `/v1` suffix but never checked that a host survived the parse, so an empty string, a bare `http://`, or a path-only value produced a broken hostless URL that failed opaquely on the *first request* deep inside `requests`. The guard is the one juniper-recurrence-client already carries (the reference implementation in the register's §2.3 sibling table): a missing host after scheme-defaulting raises the typed configuration error naming the offending value. Valid forms — schemeless hosts, trailing slashes, `/v1` suffixes, surrounding whitespace — are untouched, pinned by the pre-existing normalization tests. **Hardened after a confirmed review finding on the cascor-client port of this same guard**: scheme matching is **case-insensitive** (RFC 3986 — a case-sensitive check re-prefixed `HTTPS://host` into `http://HTTPS://host`, a silent TLS downgrade sending the API key over HTTP to hostname `https`), and the guard reads `parsed.hostname` rather than `netloc` (netloc accepts a userinfo-only `http://user:secret@` as truthy; hostname is `None` for it).
- **Exceptions now carry `status_code`, `detail` and `response`** (defect-register `APD-DCLIENT-001` / `APD-DCLIENT-003`). Every exception in the hierarchy previously subclassed `Exception` with a bare `pass`, so a 400 and a 422 raised the *same type with the same text* and the only way to tell them apart was substring-matching the message. The base `JuniperDataClientError.__init__` now accepts keyword-only `status_code` / `detail` / `response`, and `_request` populates them on every response-derived branch (404, 400/422, and the generic fallback). **Backward compatible**: the new parameters are keyword-only, so the single-positional-message construction used everywhere — including this package's own `FakeDataClient` — is unchanged, and locally raised errors (configuration, connection, timeout, retry-exhausted) simply report `status_code=None`.
- **A FastAPI 422 `detail` list is no longer flattened into an unparseable repr** (`APD-DCLIENT-003`). FastAPI answers a validation failure with a *list* of error objects; that list was interpolated straight into an f-string, producing `Validation error: [{'type': 'missing', 'loc': [...], ...}]` — text a caller could not parse and a human could not read. The structure is now attached to `exc.detail` **unmodified**, while the message renders it as `body.seed: Field required; body.n_spirals: Input should be a valid integer` via a new `_render_error_detail` helper. Non-list details and unexpected shapes pass through `str` unchanged.
- **`FakeDataClient` mirrors the real status codes.** The fake is documented as a drop-in replacement, so a double that raised the right type with `status_code=None` would let a consumer's test pass against behaviour production does not have. It now reports 404 for missing resources, 400 for an unknown generator (juniper-data raises an explicit `HTTPException(400)`), and 422 for a `ttl_seconds` violation (a pydantic `Field(ge=1)`, which FastAPI answers 422).
- **Exception context survives `pickle` and `copy`.** `BaseException.__reduce__` returns `(cls, args, self.__dict__)` whenever the instance dict is non-empty, so the keyword-only context is restored automatically — but only while `args` holds exactly the constructor's positional message, which is the invariant `test_context_survives_pickle_and_copy` pins (the failure mode flake8-bugbear's `B042` warns about). An interim `__reduce__` override that reproduced this default byte-for-byte was removed once the same override was mutation-proven redundant in `juniper-service-core` (its stated rationale — that the default rebuilds from `args` alone — was wrong there and here); exceptions cross process boundaries here whenever a worker returns a failure to its parent.
- **`validate_npz_contract` violations now raise `JuniperDataContractError`** (defect-register `APD-DCLIENT-002`). All **nine** raise sites in `contract.py` — the register row anchors only the first — threw bare `ValueError`, so the one error class this package detects *itself* was the one escaping the hierarchy `APD-DCLIENT-001` established: `except JuniperDataClientError` did not cover the client's own contract gate. The new class subclasses **both** `JuniperDataClientError` and `ValueError`, so the validator's original `Raises: ValueError` contract still holds — juniper-recurrence's routers, which catch `(JuniperDataClientError, ValueError)` and re-document the `ValueError`, are unaffected — and every message is byte-identical. Contract violations are local (detected after download), so `status_code` / `detail` / `response` stay `None` per the base-class convention. The existing `pytest.raises(ValueError)` tests are deliberately unchanged as the back-compat pin; a new arm per raise site asserts the concrete type, adding coverage for the `dt`-shape site that previously had none.
- **All nine file-header `Version:` fields now agree with the package version, and a test keeps them agreeing** (defect-register `APD-DCLIENT-005`). The register filed six drifted decorative headers with three distinct values; re-derivation found **nine with four values** — `tests/conftest.py`, `tests/test_fake_client.py` and `tests/test_fake_client_batch.py` sat at `0.3.1`, below the register's own floor. All nine now read `0.4.2`, and `tests/test_file_header_versions.py` scans every `*.py` under the package and `tests/` and fails naming any header that disagrees with `__version__` — with an anti-vacuous floor so a broken scan cannot pass by matching nothing. Deliberate consequence: a release version bump now requires touching the headers, converting silent drift into a loud diff at bump time.

### Added

- **`"val"` joins `NPZ_SPLITS`, and the synthetic generators emit `X_val` / `y_val`** — the client-side half of the three-way `train` / `val` / `test` contract (design decision O-1, juniper-ml `notes/JUNIPER_2026-08-29_JUNIPER-ECOSYSTEM_TRAIN-EVAL-TEST-PARTITION-DESIGN.md`; Chunk 2 of `notes/JUNIPER_2026-08-30_JUNIPER-ECOSYSTEM_PARTITION-IMPLEMENTATION-PLAN.md`, which also closes that plan's **S-3** — extending the constant was owned by no chunk). `NPZ_SPLITS` is `("train", "val", "test")`. #187 added `"val"` alongside a then-retained `"full"`, and **`"full"` left again inside this same unreleased window** — #190 dropped it for decision 11 (see the `### Removed` entry above), so the 4-tuple never reached a release and the 3-tuple is the shipped shape. **Adding `"val"` is not a breaking contract change**: `validate_npz_contract` iterates `NPZ_SPLITS` under an `if x_key in arrays` guard, so a split an artifact does not carry is skipped, and two-partition legacy artifacts validate exactly as before. `_split_dataset` in `juniper_data_client/testing/generators.py` now cuts three contiguous, index-disjoint blocks — the same by-construction disjointness the real generators rely on — sized by each generator's `train_ratio` plus the new `FAKE_VAL_RATIO_DEFAULT` (0.1), with `test` taking the remainder so no row is dropped. `FakeDataClient` metadata gains `n_val`. **Consequence for consumers of the fakes**: at the default 0.8 train ratio a 200-row fake now splits 160 / 20 / 20 rather than 160 / 40, so any assertion pinning `X_test`'s size changes. Two assertions that read `n_full == n_train + n_test` were **correct before and wrong now** — the identity spans three partitions — and both were rewritten to sum all three, each with an explicit `n_val > 0` guard so the sum cannot pass vacuously if `val` ever regresses to empty.
- **7 missing generator-name constants + live-registry parity cross-check (W-9).** `constants.py` gains `GENERATOR_EQUITIES`, `GENERATOR_EQUITIES_SEQ`, `GENERATOR_MULTI_SINE`, `GENERATOR_MACKEY_GLASS`, `GENERATOR_AR_P`, `GENERATOR_IRREGULAR_SINE`, and `GENERATOR_DELAY_PRODUCT` (each with a paired `GENERATOR_DESCRIPTION_*`), covering the equities pair and the five WS-1 sequence generators the client lacked since juniper-data 0.8/0.9. Critically, `tests/test_generator_parity.py`'s `EXPECTED_SERVER_GENERATORS` — previously a stale hand-kept mirror that let the reverse parity assertion pass vacuously — is now cross-checked against the **live** `juniper_data.api.routes.generators.GENERATOR_REGISTRY` whenever juniper-data is importable (skips when it is not), so the mirror can no longer drift silently. CLI experimentation plan §11 register item W-9 (juniper-ml `notes/JUNIPER_2026-07-29_JUNIPER-ECOSYSTEM_CASCOR-RECURRENCE-CLI-TEST-VALIDATION-EXPERIMENTATION-PLAN.md`).
- **Blocking per-file coverage gate — Phase C / C-2 of the ecosystem per-file-coverage rollout.** The `unit-tests` CI job (a required check) now emits `coverage.json` and runs `juniper-coverage-gap-map --coverage-json coverage.json --enforce` (from `juniper-ci-tools>=0.6.0,<0.7.0`), failing the build when any source file drops below 90% statement coverage or any packaged sub-module below 95% pooled coverage. To clear the bar, `client.py` was lifted from 89.56% to 100% with 8 targeted `responses`-based tests in `tests/test_client_coverage_gaps.py` covering the previously-uncovered paths: the `_resolve_api_key_from_env` `*_FILE` failure branches (unreadable file, empty secret), the `_request` non-JSON error-body fallback, the `wait_for_ready` polling loop (ready + timeout), and the optional-argument branches of `create_dataset` / `create_spiral_dataset` / `batch_update_tags`. See juniper-ml `notes/JUNIPER_ECOSYSTEM_PER_FILE_COVERAGE_ROLLOUT_SCOPING_2026-06-30.md`.

### Changed

- **Removed the redundant `pass` statements from the exception subclasses** (defect-register `APD-DCLIENT-007`). The register filed six; `APD-DCLIENT-001`'s fix had already given the base class a real body, so five remained — a docstring is a complete class body on its own, and the trailing `pass` was dead weight in every subclass. No behavioural change; the whole test suite passes untouched.
- **`validate_npz_contract` returns `ContractKind`, a `Literal["tabular", "sequence"]`, instead of bare `str`** (defect-register `APD-DCLIENT-006`). A caller can now exhaustively match on the result and a type checker will flag a misspelled comparison; the constants `CONTRACT_KIND_TABULAR` / `CONTRACT_KIND_SEQUENCE` are annotated `Final[ContractKind]` so their values and the Literal's members cannot drift apart — a mismatch fails type checking. The alias is exported from the package root for consumer annotations. Source-compatible: `Literal[...]` values still assign to `str`.

## [0.4.2] - 2026-06-17

### Added

- **`validate_npz_contract` NPZ data-contract validator** — public helper (`from juniper_data_client import validate_npz_contract`) that classifies an artifact's array bundle as `"tabular"` (2-D `X`) or `"sequence"` (3-D `X` with the WS-1 irregular-Δt keys) and validates the contract invariants (`dt >= 0`, `dt[:, 0] == 0`, mask/shape consistency) with a configurable `dt_atol`. Lets consumers (e.g. the juniper-recurrence app) gate 3-D Δt artifacts up front instead of relying on model-side shape checks. Shipped in the source tree since the WS-1 data foundation but absent from the published 0.4.1 wheel; 12 unit tests in `tests/test_contract.py`.
- **`JUNIPER_DATA_API_KEY_FILE` Docker-secret indirection** (defense-in-depth follow-up to cascor#331): `JuniperDataClient` now resolves its API key from a `JUNIPER_DATA_API_KEY_FILE` env var (a path to a file whose stripped contents are the key, e.g. `/run/secrets/juniper_data_api_keys`) before falling back to the plain `JUNIPER_DATA_API_KEY` env var. An explicit `api_key=` constructor argument still wins over both. This mirrors how the Juniper services resolve their own secrets (cascor `api.secrets.get_secret`) and means a consumer that mounts the key as a Docker secret — and sets only the `_FILE` form — authenticates without an extra wrapper. New `API_KEY_FILE_ENV_VAR` constant and a module-private `_resolve_api_key_from_env()` helper; 3 unit tests pin file-resolution, `_FILE`-over-plain-env precedence, and `api_key=`-over-`_FILE` precedence, plus the existing no-key test hardened to clear both vars.
- **CI lints now run via the `juniper-ci-tools` PyPI package** — the AGENTS.md version-drift lint (`juniper-lint-agents-md-version`) and the workflow script-path lint (`juniper-lint-workflow-paths`) run from the shared `juniper-ci-tools>=0.2.0` console scripts; the former inline `util/test_agents_md_version_drift.py` / `util/test_workflow_script_paths.py` copies were removed. Includes the one-line `AGENTS.md` bump (0.3.2 → 0.4.1) that cleared the drift the version lint surfaces.
- **AGENTS.md header-schema lint + auto-bump workflow** — adopts `juniper-ci-tools` v0.4.0's AGENTS.md header-schema lint (pins the canonical six-field header) plus the companion `agents-md-touch-up` workflow that auto-refreshes the `Last Updated` field on PRs touching `AGENTS.md`.

### Changed

- **README compatibility matrix sync** — refreshed the README compatibility matrix for the cascor / canopy `0.5.0` and cascor-worker `0.4.0` releases.

## [0.4.1] - 2026-05-02

**Summary**: METRICS-MON R4.3 + R4.6 ship the optional `on_request` instrumentation hook and outbound `X-Request-ID` propagation. Also rolls in the previously-accumulated `[Unreleased]` work (constants module, DC-01/03 / XREPO-01/01c/09/11, retry-policy change, GENERATOR_CIRCLE alias).

### Added

- **METRICS-MON R4.3 / seed-13**: optional `on_request(method, url, status, duration_ms, error)` instrumentation hook on `JuniperDataClient.__init__`. Default is a no-op so standalone use pays nothing; consumers (canopy, cascor) supply a closure that emits to their preferred surface (Prometheus, OpenTelemetry, structured logs). Hook fires once per HTTP call on every outcome — success, transport error, 404, 422, 500, timeout. Hook exceptions are caught and logged at WARNING so instrumentation never crashes a production HTTP path. New `RequestHook` type alias exported from the package's public surface so consumers can type their hook closures (mypy in CI catches drift). 11 unit tests pin all 6 outcome paths plus resilience.
- **METRICS-MON R4.6 / R3.6 sweep follow-up**: outbound `X-Request-ID` propagation in `_request()`. Reads `juniper_observability.request_id_var` at call time; when the calling thread has a non-empty value, copies it into the outbound HTTP header so juniper-data can correlate the inbound request back to the caller's chain (canopy/cascor → data-client → data). Best-effort: `ImportError` (lib not installed) and `LookupError` (ContextVar unset) silently no-op. Caller-supplied `X-Request-ID` headers always win. New `[observability]` extra (`pip install juniper-data-client[observability]`) for standalone users; canopy/cascor get propagation transparently via their existing `juniper-observability` deps. 4 unit tests pin set / unset / caller-wins / standalone paths.
- New `juniper_data_client/constants.py` module centralizing every previously inline literal: `API_KEY_*` and `API_VERSION_*` wire-protocol identifiers, the full set of `ENDPOINT_*` paths (including f-string templates for parameterized routes), `DEFAULT_*` constructor defaults, `RETRY_*` tuning, and per-generator parameter defaults (spiral, xor, circles, gaussian, checkerboard) used by `testing/generators.py`.
- **DC-03 / XREPO-01c**: constants for the five server-side generators the client previously lacked -- `GENERATOR_GAUSSIAN`, `GENERATOR_CHECKERBOARD`, `GENERATOR_CSV_IMPORT`, `GENERATOR_MNIST`, `GENERATOR_ARC_AGI` -- with matching `GENERATOR_DESCRIPTION_*` entries. Downstream code should now import these instead of hardcoding string literals.
- `tests/test_generator_parity.py`: parity suite that prevents future drift between client generator constants and the server `GENERATOR_REGISTRY`, and exercises the legacy `"circle"` -> `"circles"` alias through the fake client.
- **XREPO-09 (Phase 4B)**: `create_dataset()` on both `JuniperDataClient` and `FakeDataClient` now accepts `tags: Optional[List[str]]` and `ttl_seconds: Optional[int]`. Both are forwarded to the server's `CreateDatasetRequest` (the client previously dropped them even though the server has accepted them since juniper-data v0.6.0). The fake mirrors the server's `ge=1` Pydantic bound on `ttl_seconds`.
- `tests/test_create_dataset_tags_ttl.py`: regression suite covering POST-body shape (via mocked `_request`), fake-client metadata round-trip, validation of non-positive TTL, and JSON serializability.
- `tests/test_retry_policy.py`: new suite guarding `RETRY_ALLOWED_METHODS` and `RETRYABLE_STATUS_CODES` against regression; asserts the `Retry` adapter mounted on the session reflects these constants end-to-end.

### Changed

- `client.py`, `testing/fake_client.py`, and `testing/generators.py` now import from `juniper_data_client.constants` instead of embedding inline literals (~87 replacements total).
- `API_KEY_HEADER_NAME` and `API_VERSION_PATH_SUFFIX` are bit-identical to the corresponding values exposed by the `juniper-data` server, eliminating literal duplication across the client/server boundary.
- `AGENTS.md` gained a new "Constants" section documenting the categories, server alignment, and contribution rules for the constants module.
- **DC-01 / XREPO-01 (BREAKING, with deprecation alias)**: `GENERATOR_CIRCLE` now resolves to `"circles"` to match the server registry key; the previous value `"circle"` was silently rejected by the server with HTTP 400. Callers passing the legacy string to `FakeDataClient.create_dataset()` or `get_generator_schema()` are transparently routed to the new name and emit a `DeprecationWarning`. A new `GENERATOR_CIRCLE_LEGACY` constant exposes the old value for one release cycle.
- Existing fake-client tests updated to use the canonical `"circles"` name; a dedicated legacy-alias regression lives in `tests/test_generator_parity.py`.
- **XREPO-11 (Phase 4B, BEHAVIOR CHANGE)**: `RETRY_ALLOWED_METHODS` is now `["HEAD", "GET", "PUT"]`. POST, PATCH, and DELETE were previously included, which could cause duplicate dataset creation (on POST) or repeated side-effects (on DELETE) when a transient 5xx retried a request that had already been applied server-side. Callers that need retry for mutations must layer their own idempotency (e.g., use client-supplied dataset names so POST collapses via the existing server-side dedupe path).

### Deprecated

- The legacy generator name `"circle"` (and the `GENERATOR_CIRCLE_LEGACY` constant). Both will be removed after the next release; migrate callers to `GENERATOR_CIRCLE` / `"circles"` now.

### Notes

- No public method signatures change; only the value of `GENERATOR_CIRCLE` and the set of available generator constants.
- Server counterpart (`juniper-data`) is gaining a `MoonGenerator` to match `GENERATOR_MOON` in the same release cycle (XREPO-01b / DC-02).

## [0.4.0] - 2026-04-08

**Summary**: New public API surface -- batch operations, dataset versioning, and extended create_dataset parameters. Includes performance benchmarks and CI dependency updates.

### Added: [0.4.0]

- Batch operation client methods: `batch_delete`, `batch_create`, `batch_update_tags`, `batch_export` on both `JuniperDataClient` and `FakeDataClient` (CAN-DEF-006)
- Dataset versioning methods: `list_versions(name)` and `get_latest(name)` for named dataset version management (CAN-DEF-005 Phase 2)
- Extended `create_dataset()` with optional `name`, `description`, `created_by`, and `parent_dataset_id` parameters for versioning support
- `FakeDataClient` versioning support with auto-incrementing version counters
- Performance benchmark test suite: 14 FakeDataClient benchmarks (always run) + 9 live service benchmarks gated behind `JUNIPER_DATA_BENCHMARK=1` (CAN-DEF-007)
- `util/run_all_tests.bash` test runner script
- Developer cheatsheet documentation (`docs/DEVELOPER_CHEATSHEET.md`)

### Changed: [0.4.0]

- Bumped `github/codeql-action` from 3.28.0 to 4.35.1 (Dependabot)
- Bumped `actions/setup-python` from 5.6.0 to 6.2.0 (Dependabot)
- Bumped `actions/checkout` from 4.2.2 to 6.0.2 (Dependabot)
- Bumped `actions/upload-artifact` from 4.6.0 to 7.0.0 (Dependabot)
- Bumped `actions/cache` from 4.2.3 to 5.0.4 (Dependabot)
- Comprehensive AGENTS.md audit and update to reflect current codebase
- Propagated V2 worktree cleanup procedure (fixes CWD-trap bug)
- Added markdownlint and pre-commit configuration files
- Updated documentation overview with ecosystem links and index fixes

### Fixed: [0.4.0]

- Aligned test assertions with actual service responses
- Fixed test failures in test suite
- Fixed markdown linting issues across documentation files

### Technical Notes: [0.4.0]

- **SemVer impact**: MINOR -- 6 new public API methods (batch_delete, batch_create, batch_update_tags, batch_export, list_versions, get_latest) plus 4 new create_dataset parameters
- **Test count**: 88+ passed (expanded with 17 versioning tests, batch operation tests, and 14+ performance benchmarks)

## [0.3.2] - 2026-03-03

**Summary**: Security hardening — build attestations enabled and scheduled security scanning. Also includes previously unreleased CI/CD improvements.

### Security: [0.3.2]

- Enabled build attestations in publish workflow (`attestations: true`)

### Added: [0.3.2]

- `.github/workflows/security-scan.yml` — Weekly scheduled security scanning (Bandit, pip-audit)
- Dependabot configuration for automated dependency updates
- CODEOWNERS file for PR review routing
- This CHANGELOG

### Changed: [0.3.2]

- Hardened CI pipeline: added security scans (Bandit, pip-audit), build verification, quality gate, Python 3.12/3.13/3.14 matrix
- SHA-pinned all GitHub Actions to immutable commit hashes

### Technical Notes: [0.3.2]

- **SemVer impact**: PATCH — CI/CD and supply chain improvements only; no API changes
- **Test count**: 88 passed, 0 failed
- **Part of**: Cross-ecosystem security audit (7 repos, 24 findings)

## [0.3.1] - 2026-02-23

### Changed

- Bumped Python requirement to `>=3.12` (dropped 3.11)
- Added ecosystem compatibility matrix to README
- Added documentation link validation and dependency docs generation to CI
- Added worktree setup/cleanup procedures

### Fixed

- Enabled verbose logging and disabled attestations in publish workflow

## [0.3.0] - 2026-02-18

### Added

- Initial release of `juniper-data-client`
- `JuniperDataClient` class with full JuniperData API coverage
- Health check, dataset creation, artifact download methods
- `JuniperDataError` exception hierarchy
- Type annotations with `py.typed` marker
- Unit test suite with 80%+ coverage
- CI/CD pipeline with GitHub Actions
- PyPI and TestPyPI trusted publishing
- README with API documentation and examples

[Unreleased]: https://github.com/pcalnon/juniper-data-client/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/pcalnon/juniper-data-client/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/pcalnon/juniper-data-client/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/pcalnon/juniper-data-client/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/pcalnon/juniper-data-client/releases/tag/v0.3.0
