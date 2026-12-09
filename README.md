# aeview

<p align="center">
  <img src="assets/aeview_review_fanout.svg" alt="aeview fans a change across multiple reviewers and agent harnesses, then merges one deduplicated verdict" width="880">
</p>

**Fan code reviewers across multiple AI agent harnesses, then merge one deduplicated verdict.**

aeview runs the *same* change past several reviewers — each a prompt you check into your repo —
across several agent harnesses (Claude Code, Codex, Copilot, pi), in parallel. It collects every
finding, deduplicates them with an LLM judge, and writes a single `report.json` plus an exit code
you can loop on: `0` approve · `1` needs-attention · `2` error.

The bet: a *reviewer* is a versioned artifact (a prompt + the harnesses it runs on), and a panel of
independent models catches what any single model misses.

```sh
# install the aeview-install skill, then run /aeview-install in your agent to set up the CLI:
npx skills add MarlzRana/aeview --skill aeview-install --global
cd your-repo
aeview run          # review your current changes (auto mode); exit 1 if anything needs attention
```

---

## Contents

- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Install](#install)
- [Quickstart](#quickstart)
- [Scopes — what to review](#scopes--what-to-review)
- [Reviewers](#reviewers)
- [Sharing reviewers](#sharing-reviewers)
- [Auto mode, activation & `.aeviewignore`](#auto-mode-activation--aeviewignore)
- [Harnesses](#harnesses)
- [Deduplication](#deduplication)
- [Configuration](#configuration)
- [Commands](#commands)
- [The report & exit codes](#the-report--exit-codes)
- [Runs, lifecycle & output](#runs-lifecycle--output)
- [Development](#development)
- [License](#license)

---

## How it works

A **reviewer** is a prompt (`REVIEWER.md`) plus a set of **harness instances** (an agent + a model).
One `aeview run` does this:

1. **Resolve reviewers** — walk up from your cwd to home collecting `.aeview/reviewers/*`.
2. **Resolve the scope** — turn `--scope` into a concrete git diff (working tree, a branch, a PR, …).
3. **Bundle the diff** — small diffs are frozen inline; large ones hand the agent read-only git to
   self-collect, so nothing is silently truncated.
4. **Fan out** — run every `reviewer × harness` pair concurrently, each in a **read-only** sandbox
   (read anywhere, write nothing). Each emits findings against a fixed schema.
5. **Dedupe & merge** — an LLM judge groups duplicate findings across the panel; survivors are kept
   verbatim with their provenance and an agreement count. See [Deduplication](#deduplication).
6. **Report** — write `report.json` and exit `0` / `1` / `2`.

Everything is persisted under `~/.aeview/runs/<id>/`, so a killed run can be `resume`d.

## Requirements

- **Python 3.14+** (the `uv` installer can fetch one for you).
- **macOS or Linux.**
- **Harness auth.** Claude Code, Codex, and Copilot are driven through their Python SDKs, which
  **bundle a pinned CLI binary** — you don't install those CLIs separately. The `pi` harness is
  PATH-gated: install [`pi`](https://github.com/earendil-works/pi) and
  [`srt`](https://github.com/anthropic-experimental/sandbox-runtime) (`npm i -g @anthropic-ai/sandbox-runtime`)
  yourself. You need to be authenticated with each harness a reviewer uses. Run
  [`aeview doctor`](#commands) to see exactly what's missing for the reviewers you have.
- **`gh`** (GitHub CLI) — for `--scope pr`, for `--post-comments` (posting the review onto the PR),
  and to auto-detect a branch's base from its open PR. Optional otherwise: aeview falls back to
  `origin/HEAD`, then `main`/`master`/`trunk`, when `gh` or a PR isn't available.

## Install

Install the `aeview-install` skill, then run it — it installs the aeview CLI, installs the reviewer
skills, and verifies your setup:

```sh
npx skills add MarlzRana/aeview --skill aeview-install --global
```

Then run `/aeview-install` in your agent (Claude Code, …). Later, run `/aeview-update` to upgrade the
CLI and skills to the latest release.

<details>
<summary>Prefer to install by hand?</summary>

```sh
uv tool install aeview   # recommended; also fetches Python 3.14
# or
pipx install aeview
```

After install, sanity-check your setup:

```sh
aeview doctor
```

</details>

## Quickstart

```sh
cd your-repo

# Review your changes (auto mode: uncommitted work if the tree is dirty, else your branch vs base):
aeview run

# Preview the plan (roster + scope + bundle size) without spending anything:
aeview run --dry-run

# Review a branch against its base, with every reviewer you have:
aeview run --scope branch --reviewers all

# Get machine-readable output and act on the exit code:
aeview run --json && echo "approved" || echo "needs attention (or error)"
```

A run prints a human summary (or `--json`), writes `report.json`, and exits with the verdict code.

## Scopes — what to review

`--scope <type>[:value]`. Omit `--scope` entirely for **`auto`**. Where a type takes a value, the
"bare" form (no `:value`) uses the default shown:

| Scope | Bare default | Reviews |
|---|---|---|
| `working-tree` | — | all uncommitted changes |
| `staged` | — | only the staged changes |
| `branch[:base]` | base = auto | your branch vs `base` |
| `pr[:number]` | current branch's PR | a PR's diff (via `gh`) |
| `effective-pr[:base]` | base = auto | branch commits **+** uncommitted work, vs `base` |
| `commits[:a,b,c]` | `HEAD` | exactly the commits listed, each vs its own parent |
| `range:A..B` | *value required* | the diff between `A` and `B` |
| `patch:file` | *value required* | a diff file (or `-` for stdin) |
| `auto` | — | dirty → `working-tree`, else your branch vs base |

Notes:

- **`commits`** is a *set*, not a range: `--scope commits:a,c,e` reviews exactly those three commits,
  each shown against its own parent (a union of per-commit patches). A single commit is just the
  one-element case; bare `commits` is `HEAD`.
- **`--include-dirty`** folds uncommitted work onto a committed scope — use it with `branch`,
  `auto`, or `staged`; it's a no-op on `working-tree`.
- **`--allow-conflicts`** reviews despite an in-progress merge/rebase (refused by default).
- Base resolution order: explicit value → the PR base → `origin/HEAD` → `main`/`master`/`trunk`.

### Posting the review to a PR

With `--scope pr`, add `--post-comments` to publish the merged review onto the PR on GitHub (via
`gh`). aeview posts **one review per run** — a GitHub *review* with event `COMMENT`, so it never
approves or requests changes and can't gate your merge — made of:

- a **summary** comment (verdict, summary, coverage) with a link from the aeview badge to its
  GitHub repository, and
- one **inline comment** per finding, anchored to its file and line in the PR diff. A finding whose
  line isn't part of the diff (reviewers can read your whole tree) is listed in the summary instead,
  so nothing is dropped.

While the panel runs, a separate **progress comment** on the PR shows the roster and a live
progress bar, updated as each review finishes. Once the review is posted, the progress comment is
deleted. If GitHub refuses the delete, it's hidden as outdated instead. (GitHub can't add inline comments to a review that's already submitted, so the review itself
can't be the live view.) Each run gets its own progress comment, so several `aeview` runs can work the
same PR at once. If a run is interrupted, its comment says so and how to `aeview resume` it, and
resuming picks the same comment back up. When a later `--post-comments` run starts, it deletes
progress comments left on that PR by this machine's runs that are no longer active. It leaves
comments from other machines alone.

Findings on the same line are combined into one comment; each run posts a fresh review, so re-running
across a loop leaves a thread-per-finding audit trail on the PR. A clean run still posts a short
"approved — no findings" note. Every comment is authored by your `gh` account (aeview has no separate
identity), so it carries a visible `aeview (automated review panel)` badge and names the reviewer(s)
behind each finding. `--post-comments` requires an **open** PR and authenticated `gh`, and it's an
error to pass it with any scope other than `pr`.

Already ran `aeview run --scope pr` without `--post-comments`? Publish its merged report without
re-running the panel using **`aeview post-comments [run-id]`** (defaults to the latest run; accepts
`--dry-run`, `--json`, and `--force`). Every real `--scope pr` run waits briefly after a push for
GitHub's PR head to catch up (printing a notice on stderr if local commits are unpushed or GitHub
lags) and records the reviewed PR's head commit and base branch. `aeview post-comments` requires a
finished `--scope pr` run with that pinned head commit, verifies that the PR is still open and
unchanged (same head commit and base branch), and refuses to double-post a run that was already
posted or had an ambiguous post attempt unless `--force` is passed.

## Reviewers

A reviewer lives at `.aeview/reviewers/<name>/REVIEWER.md`: YAML frontmatter + a prompt body.

```markdown
---
name: security
description: Hunts auth, injection, and trust-boundary bugs.
harnesses:
  - { harness: claude-code, model: claude-opus-4-8 }
  - { harness: codex, model: gpt-5.5, thinking: xhigh }
  - { harness: copilot, model: gemini-3.1-pro-preview }
  - { harness: pi, model: xai/grok-4.6 }
auto-activate-paths:
  - "src/api/**"
---

You are a security reviewer. Find the injection, the auth gap, the unsafe
deserialization... (the rest of the prompt)
```

Frontmatter fields:

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Must equal the directory name. |
| `description` | no | One line, shown by `aeview reviewers`. |
| `harnesses` | no | List of `{ harness, model, thinking? }`. **Omit** to use the global `fallbackReviewerHarnesses`. |
| `override-harnesses` | no | Same shape; wins over `harnesses:`. Yours to set on a reviewer you [installed](#overriding-an-installed-reviewers-harnesses) — it survives updates. |
| `auto-activate-paths` | no | Globs that opt this reviewer into [auto mode](#auto-mode-activation--aeviewignore). |
| `custom-schemas` | no | Reshape or drop a finding's descriptive slots. See [Customizing the finding schema](#customizing-the-finding-schema). |

### Resolution (walk-up)

aeview climbs from your cwd through its parent directories up to your home directory, looking for
`<dir>/.aeview/reviewers/<name>/REVIEWER.md`. **First match wins**, so a repo-local reviewer shadows
a personal one of the same name. Your home `~/.aeview/reviewers/` holds reviewers available
everywhere — including the seeded **`default`** reviewer (an adversarial general-purpose reviewer).

### Selecting reviewers

```sh
aeview run --reviewers security              # one
aeview run --reviewers security,tests        # several (comma-separated)
aeview run --reviewers security --reviewers tests   # or repeated
aeview run --reviewers all                   # every reviewer visible here
```

With no `--reviewers`, aeview uses [auto mode](#auto-mode-activation--aeviewignore).

### Resource references

The reviewer's own directory (absolute path) is prepended to its prompt, so you can drop supporting
files beside `REVIEWER.md` (`references/checklist.md`, scripts, …) and reference them with relative
paths. Reviewers can read anywhere, so the links resolve.

### Customizing the finding schema

Every finding has a fixed **skeleton** — `severity`, `confidence`, and `location` — that the merge,
sort, verdict, and dedup logic depend on. Those are never customizable. The four **descriptive
slots** — `title`, `body`, `recommendation`, `category` — are, via `custom-schemas`: point a slot at
a JSON Schema fragment (inline, or a path to a `.json` file relative to the reviewer dir) to reshape
it, or set it to `null` to drop it. It's your reviewer's call whether a drop makes sense.

```yaml
custom-schemas:
  category: { type: string, enum: [perf, a11y, docs] }   # your own taxonomy (inline)
  body: ./schemas/rubric.json                            # body becomes a structured rubric object
  recommendation: null                                   # drop the slot entirely
```

- Each harness's output is **validated against the composed schema** (a real JSON-Schema check),
  including your fragment's inner constraints — a finding that doesn't conform fails the review
  loudly rather than landing malformed in the report. A fragment that isn't a valid JSON Schema is
  rejected up front, when the reviewer resolves.
- **Optional sub-fields** in a fragment are expressed the OpenAI-strict way — nullable and still
  listed in `required` (e.g. `{ "type": ["string", "null"] }`) — so they behave the same across all
  four harnesses. Omitting a field from `required` makes it truly optional on claude/copilot/pi but
  the codex harness will still require it.
- The composed schema is **frozen** with the run, so `aeview resume` validates against the exact
  shape the reviewer started with (never a since-edited `REVIEWER.md`).
- Dedup keeps the **survivor verbatim**: when a reviewer's custom finding merges with another, only
  the survivor's slots are kept — a merged-away finding's custom fields (e.g. its rubric scores) are
  not aggregated. `$ref` is not supported in a fragment (inline the definition).

### Scaffolding

```sh
aeview init security                 # create .aeview/reviewers/security/REVIEWER.md
aeview init security --with-harness  # also scaffold a harnesses: block
```

## Sharing reviewers

A reviewer is a directory, so you can share one through any git repository. `aeview add` installs
reviewers from a repo (or a local directory) and records where each came from in a lock file.
`check`, `update`, `install`, and `remove` work off that lock.

```sh
aeview add MarlzRana/aeview --list                      # what does this repo offer?
aeview add MarlzRana/aeview                             # pick reviewers, then confirm
aeview add MarlzRana/aeview@tests -p -y                 # one reviewer into ./.aeview, no prompts
aeview add https://github.com/o/r/tree/main/catalog/python   # a nested catalog
aeview check                                            # updates or local edits? (exit 1 if so)
aeview update                                           # move to the latest upstream commit
aeview install                                          # restore ./.aeview/reviewers-lock.json
aeview remove tests -p
```

### Sources

| Source | Example |
|---|---|
| GitHub shorthand | `owner/repo`, `owner/repo/sub/dir`, `owner/repo#v1.2.0`, `owner/repo@name` |
| GitHub URL | `https://github.com/owner/repo`, `https://github.com/owner/repo/tree/<ref>/<dir>` |
| GitLab-style URL | `https://gitlab.com/group/repo/-/tree/<ref>/<dir>` |
| Any git URL | `git@host:owner/repo.git`, `ssh://…`, `https://host/owner/repo.git`, `file://…` (`#ref` allowed) |
| Local directory | `./my-reviewers`, `/abs/path`, `~/reviewers` |

`#ref` (or the `/tree/<ref>/` segment) picks a branch or tag — a branch with a slash in its name only
works as `#feat/x` (e.g. `owner/repo/catalog#feat/x`); a full 40-character commit SHA **pins**
the reviewer so `update` never moves it. `@name` always selects a reviewer (it never means a ref).
Private repos use your existing git credential helper or SSH keys — aeview never reads a token, and
a URL carrying credentials or a query string is rejected (it would land in a lock you may commit).
For a GitHub HTTPS source that fails to authenticate, aeview retries once over SSH.

### Discovery

Discovery is **anchored and shallow**: it looks only at the directory the source points to.

- If that directory has a `REVIEWER.md`, it *is* the one reviewer (named by its frontmatter).
- Otherwise its reviewers are the immediate subdirectories of `.aeview/reviewers/`, `reviewers/`, and
  the directory itself, in that priority order (a later same-named one is shadowed, with a warning).

There's no recursive search: reach a nested catalog by pointing the source at it
(`owner/repo/catalog/python` or a `/tree/<ref>/catalog/python` URL). Every discovered reviewer is
validated exactly as `aeview run` would, and anything that links outside the source is skipped.

### Choosing what and where

- `@name`, `-r/--reviewer <name|glob>` (repeatable), or `--all` select reviewers. A source with exactly
  one reviewer needs no selection. In a terminal, aeview shows a numbered list to pick from.
- `-p/--project` installs into `./.aeview/reviewers/` (the current directory — commit it with
  `./.aeview/reviewers-lock.json`); `-g/--global` into `~/.aeview/reviewers/`. There is **no default**:
  without a flag, aeview asks in a terminal and errors otherwise.
- Before installing, aeview shows each reviewer's harnesses, the globs it would **auto-run** on (a
  reviewer with `auto-activate-paths` joins a bare `aeview run`), and its files, then asks to confirm.
  `-y` skips every prompt; without a terminal, `-y` and an explicit selection are required.
- A name already installed from the **same source** is reinstalled. A different source, or a
  hand-written reviewer aeview doesn't manage, is refused unless you pass `--force`.
  `--rename <name>` installs a single reviewer under another name.

> **Only install reviewers from sources you trust.** A reviewer is a prompt that agents run with
> read access to your machine and network access.

### Updating, local edits, and restoring

`aeview check` compares every installed reviewer with its source (both scopes unless `-p`/`-g`): exit
`0` when everything is current, `1` when something has an update, has local edits, is missing, is
gone upstream, or can no longer be installed from upstream, and `2` when a source is unreachable. `--json` gives the same as data.

`aeview update [names…]` installs the latest content from each reviewer's ref, after showing what
changes — including any change to its `harnesses:` or `auto-activate-paths`. A new upstream commit
that doesn't touch a reviewer just moves its recorded commit.

A reviewer whose files no longer match the lock is **modified**: `update` and `install` refuse to
touch it and exit `2` (`--force` resets it to upstream). `update` also reinstalls a reviewer whose
directory is missing. To keep your edits for good, delete the reviewer's entry from
`reviewers-lock.json` — it becomes your own, and aeview leaves it alone.

Every replacement is crash-safe: before a reviewer's directory is swapped, aeview writes a small
transaction record (the lock entry before and after) under `~/.aeview/txn/` — never inside the
reviewers directory you may commit. If a command is interrupted, the next
`add`/`update`/`install`/`remove` checks that record against the lock as written and either
finishes the swap or puts the previous directory back — local edits and hand-written reviewers
included.

`aeview install` restores every reviewer in `./.aeview/reviewers-lock.json` (or the global lock with
`-g`) at its **locked commit** and verifies it against the locked hash — for a fresh clone or CI. It
never changes the lock. `aeview remove <names…>` deletes installed reviewers and their entries; it
refuses reviewers aeview doesn't manage.

### Overriding an installed reviewer's harnesses

An installed reviewer's `harnesses:` belong to its publisher: they're covered by the lock hash, so
an upstream change to them (say, a different model) shows up in `check`/`update` and is never
silently applied. To run it on *your* harnesses, add `override-harnesses:` to its frontmatter:

```yaml
---
name: security
harnesses:                 # the publisher's — part of the hash
  - { harness: codex, model: gpt-5.5 }
override-harnesses:        # yours — not hashed, kept across updates
  - { harness: claude-code, model: claude-opus-4-8 }
---
```

`override-harnesses:` wins over `harnesses:`, which wins over `fallbackReviewerHarnesses`. It's
excluded from the hash (so adding it isn't a local edit), carried into every update, and stripped
from anything a source ships (a publisher can't pre-set yours). It lives in the installed
`REVIEWER.md`, not the lock — so commit `.aeview/reviewers/` to share it; `aeview install` only
recreates a missing reviewer from upstream.

### Publishing reviewers

Put reviewers in `reviewers/<name>/REVIEWER.md` (or `.aeview/reviewers/<name>/`, which is also what
your own repo runs) with any supporting files beside them, and tag releases so people can pin
`owner/repo#v1.0.0`. Keep a reviewer under 200 files and 2 MiB, and write its frontmatter in block
style (one key per line, not `{name: …}`). Don't ship `override-harnesses:` — it's dropped on
install. An update that no longer loads (bad frontmatter, a broken custom schema) is refused and
leaves the installed copy alone.

### Lock file content hash

`reviewers-lock.json` (version 1) records, per reviewer: `source`, `source_type`
(`github`/`git`/`local`), `url`, `ref` (omitted for the default branch), `commit`, `path` (the
reviewer directory in the source), `source_name` (only under `--rename`), and `hash`. Entries are
sorted and timestamp-free so concurrent branches merge cleanly. The `hash` is:

1. Collect every file in the reviewer directory, leaving out `.git/`, `__pycache__/`, and
   `.DS_Store`. A symlink counts as what it points to, but only if that stays inside the source.
2. Give each file its `/`-separated path relative to the reviewer directory.
3. For a text file (no NUL byte), replace each CRLF with LF. For the top-level `REVIEWER.md`, then
   remove its top-level `override-harnesses:` entry (the key line through the last line of its
   value) from the frontmatter.
4. Sort the files by the UTF-8 bytes of their paths.
5. For each file, feed `path`, a NUL byte, the content length in bytes as decimal ASCII, a NUL byte,
   and the content into one SHA-256. The hash is `sha256:` + the lowercase hex digest.

| Files | `hash` |
|---|---|
| none | `sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `REVIEWER.md` = `# hi\n` | `sha256:a56d972628623764d946fad6b2a2fa4f38309a52c77f14683af45b60f7a7a783` |
| `REVIEWER.md` = `a\n`, `refs/b.md` = `b\n` | `sha256:6fb14f14e52b8868abd4d926fbac35343fbc148cc6008ecc4c561cab9eae7c23` |

The last equals `printf 'REVIEWER.md\0002\000a\nrefs/b.md\0002\000b\n' | shasum -a 256`.

## Auto mode, activation & `.aeviewignore`

**Auto mode** (no `--reviewers`) builds the roster as:

> **`default`** (always) **∪** every reviewer whose `auto-activate-paths` matches a changed file.

A reviewer with no `auto-activate-paths` never auto-runs (select it by name or with `all`). Matching
uses **literal globs** (Python's `PurePath.full_match`), anchored at the reviewer's `.aeview` parent
directory: a single `*` stops at `/`, `**` crosses directories, there's no negation, and it's
case-sensitive. So write `backend/**`, not `backend/`.

Auto-activation needs repo-root-relative paths, so `--scope patch` (and running outside a git repo)
runs only `default` — name any extra reviewers explicitly there.

**`.aeviewignore`** filters files **out of the diff before it's reviewed** — handy for lockfiles,
generated code, vendored trees. It uses faithful gitignore semantics (the `pathspec` library):

```gitignore
uv.lock
dist/
**/__snapshots__/
!important.generated.ts
```

Files are collected on the same cwd→home walk (your home file is `~/.aeviewignore`); each file's
patterns anchor at its own directory, nearest rules win, and `!` negation is supported.

Like auto-activation, `.aeviewignore` is skipped for `--scope patch` (its paths aren't
repo-root-relative) — a patch is reviewed exactly as supplied.

## Harnesses

A harness instance is `{ harness, model, thinking? }`. Supported harnesses:

| `harness` | Driven via | Example `model` |
|---|---|---|
| `claude-code` | `claude-agent-sdk` | `claude-opus-4-8` |
| `codex` | `openai-codex` | `gpt-5.5` (e.g. `thinking: xhigh`) |
| `copilot` | `github-copilot-sdk` | a Copilot-served model |
| `pi` | `pi` CLI + `srt` (not bundled) | `xai/grok-4.6` (e.g. `thinking: high`) |

Every harness runs **read-anywhere, write-nowhere**: a reviewer can read any file (to gather
context) but cannot modify your repo. Claude Code and Codex enforce this with their native
read-only sandboxes; Copilot uses a deny-by-default permission handler that only approves reads;
pi wraps the whole process in [Anthropic Sandbox Runtime](https://github.com/anthropic-experimental/sandbox-runtime)
(`srt`), with a write hole only for that review's session file.

Claude / Codex / Copilot run a **pinned binary**, so aeview is insulated from your own CLI
upgrades (Copilot's SDK downloads its pinned runtime into a local cache on first use). `pi` uses
whatever `pi` (and `srt`) are on PATH. To point a harness at a different
binary, set [`overrideHarnessBinaries`](#configuration).
A parent Copilot session can export `COPILOT_CLI_PATH` for its own CLI, which may use a different SDK
protocol version. aeview ignores this variable so reviews use the SDK-matched runtime instead.
Use `overrideHarnessBinaries.copilot` for an explicit binary override.

## Deduplication

A panel of independent reviewers will report the *same* issue more than once. After the fan-out,
aeview pools every finding and hands the pool to a single **dedup judge** — the harness named by
[`deduplicationHarness`](#configuration) — whose job is deliberately narrow: it **only groups**.

- **It never rewrites, re-scores, or summarizes** a finding. Per group it just names one `survivor`
  (kept verbatim) and the `duplicate` ids merged into it; anything it doesn't mention stays as its
  own group of one.
- **Precision over recall.** It's instructed to merge only when confident, because a wrong *merge*
  hides a distinct problem while a wrong *split* only shows two views of one issue — the cheaper
  mistake. When in doubt, findings stay separate.
- **"Same issue" means same root cause at substantially the same location** — not merely the same
  file, category, or severity.

Each survivor becomes one finding in the report carrying its whole group's provenance:
[`agreement`](#the-report--exit-codes) (the group size) and `sources` (one entry per merged finding,
naming the review it came from). Findings are handed to the judge as untrusted **data**, not
instructions, so a crafted finding can't steer it into over-merging (and silently hiding real
issues).

### Customizing the judge

The judge's full instructions live in a **`DEDUPLICATION.md`** prompt file, discovered by the same
walk-up as reviewers: aeview climbs from your cwd to home looking for `<dir>/.aeview/DEDUPLICATION.md`,
and **first match wins**. So a repo can check in `.aeview/DEDUPLICATION.md` to tailor grouping to its
domain — e.g. loosen the code-centric "same root cause at the same location" wording for a docs or
LLM-wiki panel — and it shadows your personal one. Your home **`~/.aeview/DEDUPLICATION.md`** is
seeded on first run (write-if-absent, so edits are never clobbered) and is the always-present
fallback when nothing nearer is found. Any YAML frontmatter is stripped before it's sent to the
harness.

The resolved prompt is **frozen** into the run at start (`dedup/DEDUPLICATION.md`) and read back at
merge time, so a `resume` re-groups against the exact bytes the run began with — never a
since-edited file. `aeview doctor` reports which `DEDUPLICATION.md` resolves from your cwd, and
`aeview run --dry-run` previews it. (Leaving `deduplicationHarness` unset leaves findings ungrouped —
but aeview reports that as a `failed` dedup with a warning, not a silent off-switch; see below.)

### When dedup is skipped or fails

The panel's findings are **never discarded** — if the judge doesn't run or errors, they pass through
as a raw union (one group each). `dedup.status` in the report records what happened:

| `dedup.status` | When | Findings |
|---|---|---|
| `ok` | the judge ran and grouped | merged (deduplicated) |
| `skipped` | only one review contributed, or only one finding total — nothing could be a duplicate | raw union, no billed call |
| `failed` | the judge errored/timed out, or no `deduplicationHarness` is configured | raw union **+** a loud `warning` that duplicates were *not* removed; `resume` re-runs it |

## Configuration

Global settings live in `~/.aeview/settings.json`, seeded (write-if-absent) on first run. Its keys
are camelCase; the JSON run artifacts (`report.json`, `review.json`) use snake_case.

```json
{
  "fallbackReviewerHarnesses": [
    { "harness": "claude-code", "model": "claude-opus-4-8" }
  ],
  "deduplicationHarness": { "harness": "claude-code", "model": "claude-opus-4-8" },
  "retention": { "keepLast": 20, "ttlDays": 14 },
  "reviewTimeoutSeconds": 1200,
  "overrideHarnessBinaries": { "codex": "/usr/local/bin/codex" },
  "harnessSettings": {
    "pi": {
      "extraSandboxAllowedDomains": ["my-proxy.internal"]
    }
  }
}
```

| Key | Meaning |
|---|---|
| `fallbackReviewerHarnesses` | Harnesses a reviewer runs on when its `REVIEWER.md` has no `harnesses:` block. |
| `deduplicationHarness` | The harness used to deduplicate findings across the panel. |
| `retention` | Auto-prune old runs: keep at least the newest `keepLast`, and drop runs that are *also* older than `ttlDays` days. |
| `reviewTimeoutSeconds` | Timeout (seconds) per harness attempt; transient errors retry, so a review's total time can exceed it. A timed-out review fails fast (no retry); `resume` re-runs it. |
| `overrideHarnessBinaries` | Optional per-harness override of the CLI binary, by path. Keys: `claude-code`, `codex`, `copilot`, `pi`. |
| `harnessSettings.pi` | Pi-only sandbox knobs. `extraSandboxAllowedDomains` is unioned onto the built-in model-API allowlist; `onlySandboxAllowedDomains` (when set) *replaces* that list and ignores `extra`. |

## Commands

| Command | What it does |
|---|---|
| `aeview run` | Run reviewers over a scope; print the **gate** (verdict + findings, see below) and exit `0/1/2`. |
| `aeview status [run-id]` | Per-review progress + coverage (defaults to the latest run). `--wait` blocks to a terminal state and adopts its exit code. |
| `aeview result [run-id]` | Print a finished run's **full** report; exit with its `0/1/2` code. |
| `aeview post-comments [run-id]` | Post a finished `--scope pr` run's report to its PR on GitHub (defaults to the latest run). Requires the PR to be open and unchanged; accepts `--dry-run`, `--force`, `--json`. |
| `aeview resume <run-id>` | Re-run a run's non-`done` reviews against its frozen bundle, then re-merge. |
| `aeview list` | Recent runs, newest first: id, time, scope, verdict, coverage. |
| `aeview reviewers [name]` | List the reviewers visible here (walk-up) and where each was installed from, or show one's detail. |
| `aeview init <name>` | Scaffold a repo reviewer. `--with-harness` adds a `harnesses:` block. |
| `aeview add <source>` | Install reviewers from a repo or directory ([Sharing reviewers](#sharing-reviewers)). |
| `aeview check` | Installed reviewers with updates or local edits. Exits `0/1/2`. |
| `aeview update [names]` | Update installed reviewers to their source's latest content. |
| `aeview install` | Restore the reviewers in the lock at their locked commits. |
| `aeview remove <names>` | Remove installed reviewers. |
| `aeview doctor` | Preflight: reviewer config, harness binaries + auth, reviewer lock files, and `gh`. Exits 1 on failure. |
| `aeview version` | Print the version. |

Common `run` flags: `--scope`, `--reviewers`, `--include-dirty`, `--allow-conflicts`,
`--post-comments` (with `--scope pr`), `--dry-run`, `--json`. Most commands accept `--json` for
machine-readable output.

## The report & exit codes

The full merged artifact is `report.json` — what `aeview result` and the on-disk file give you:

```jsonc
{
  "verdict": "needs-attention",          // "approve" | "needs-attention"
  "summary": "...",
  "findings": [
    {
      "id": "f3",                          // stable run-local id assigned during merge
      "title": "Unvalidated path used in file read",
      "body": "...",
      "severity": "high",                // critical | high | medium | low
      "category": "security",            // bug | security | regression | test_gap | maintainability
      "confidence": 0.9,                 // 0.0–1.0
      "location": { "file": "src/api/files.py", "line_start": 42, "line_end": 48 },
      "recommendation": "...",
      "agreement": 2,                    // size of the dedup group (findings merged into this one)
      "sources": [                         // one entry per merged finding, with its originating review
        { "review": "security__codex-gpt-5.5", "severity": "high", "confidence": 0.9 },
        { "review": "security__claude-code-claude-opus-4-8", "severity": "high", "confidence": 0.85 }
      ]
    }
  ],
  "next_steps": [ { "source": "security__...", "steps": ["..."] } ],
  "coverage": { "contributed": 3, "failed": 0 },   // reviews that completed vs. reviews that failed
  "dedup": { "status": "ok", "harness": "...", "reason": null, "warning": null },
  "usage": { "reviews": {...}, "dedup": {...}, "total": { "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0 } }
}
```

The `agreement` count, the `sources` provenance, and the `dedup` block all come from
[Deduplication](#deduplication).

**`aeview run` prints a *gate*, not the full report:** it's `report.json` with a top-level `run_id`
added and the result-only detail omitted — `findings[].id`, `next_steps`, `usage`, and the `dedup`
fields other than `status` (and `dedup` is dropped entirely when the run had a single review —
there's nothing to deduplicate). The kept fields keep their `report.json` names, so a consumer that
reads only the gate's fields works against both `run` and `result`. The dropped detail (token/cost
accounting, per-review next steps, dedup provenance, per-finding ids) lives in `aeview result`.

**Exit codes** (the loop-until-clean contract):

| Code | Meaning |
|---|---|
| `0` | **approve** — no actionable findings |
| `1` | **needs-attention** — at least one finding to act on |
| `2` | **error** — the run couldn't be trusted (e.g. *every* review failed) |

## Runs, lifecycle & output

Each run is a directory under `~/.aeview/runs/<id>/`:

```
runs/<id>/
  run.json                               # the manifest: scope, roster, dedup plan, state, pid
  bundle/                                # the frozen diff under review
  reviewers/<reviewer>/<instance>/
    review.json                          # that review's findings + status + usage
    review.log                           # raw harness-SDK event stream (JSONL)
  dedup/DEDUPLICATION.md                 # the walk-up-resolved judge prompt, frozen at run start
  dedup/<instance>/result.json           # the dedup judge's grouping decision
  report.json                            # the merged verdict
```

- **Timeout & fail-fast.** Each harness attempt is bounded by `reviewTimeoutSeconds`; a timed-out
  review fails fast (timeouts aren't retried). A failed review is recorded — the run continues — and
  `resume` re-runs it.
- **Crash recovery.** Runs record their pid; a crashed run is reconciled to `interrupted` and can be
  `resume`d. `aeview status --wait` blocks until a run reaches a terminal state.
- **Retention.** On each `run`, terminal runs outside the newest `keepLast` *and* older than
  `ttlDays` are pruned (`keepLast` is a guaranteed floor).

## Development

```sh
git clone https://github.com/MarlzRana/aeview
cd aeview
uv sync                    # install deps (incl. dev group)
uv run pytest              # the offline test suite (no model calls)
uv run ruff check          # lint
uv run pyright             # type-check
uv run aeview --help
```

## License

[MIT](LICENSE)
