"""Canonical data models for findings, per-review results, runs, and reports.

These models are the contract that flows through the whole pipeline:
- `ReviewOutput` is the shape every harness must emit (and the JSON Schema we hand
  to harnesses that support structured output).
- `ReviewResult` is what a worker persists to `reviewers/<reviewer>/<instance>/review.json`.
- `Report` is the merged, deduplicated artifact written last to `report.json`.

JSON is snake_case throughout for consistency (user-facing `settings.json` is the
only camelCase surface; see `config.py`).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from pathlib import Path, PurePosixPath
from typing import Literal
from urllib.parse import urlsplit

from jsonschema.validators import validator_for
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Severity = Literal["critical", "high", "medium", "low"]
Category = Literal["bug", "security", "regression", "test_gap", "maintainability"]
Verdict = Literal["approve", "needs-attention"]
ReviewStatus = Literal["pending", "running", "done", "failed"]
RunState = Literal["running", "done", "failed", "interrupted"]
DedupState = Literal["ok", "skipped", "failed"]

# The descriptive slots a reviewer may override (with a JSON Schema fragment) or drop (null) via
# `custom-schemas`. A closed set — everything else in a finding is either internal or the skeleton
# (severity/confidence/location), which is strictly typed and never customizable because every
# merge/report/dedup mechanic (sort, verdict, survivor choice, corroboration, location) reads it.
CUSTOMIZABLE_SLOTS = ("title", "body", "recommendation", "category")


class Location(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str
    line_start: int = Field(ge=0)
    line_end: int = Field(ge=0)


# Strict, private schema-source models: they generate the default JSON schema
# (`compose_review_schema` with no overrides) and strictly post-validate a default reviewer. They
# are NOT carriers — findings are stored in the looser `Finding` below. Their name/docstring becomes
# the model-facing schema `title`/`description`, so both are pinned to the clean pre-custom-schemas
# text (via `title=` + a user-facing docstring) — never implementation notes, which would leak into
# the schema every harness sees. (Only the internal `$defs` key differs from the old schema;
# harnesses resolve `$ref` regardless.)
class _DefaultFinding(BaseModel):
    """A single issue as emitted by a reviewer (no provenance yet)."""

    model_config = ConfigDict(extra="forbid", title="Finding")

    title: str = Field(min_length=1, max_length=140)
    body: str
    severity: Severity
    category: Category
    confidence: float = Field(ge=0.0, le=1.0)
    location: Location
    recommendation: str


class _DefaultReviewOutput(BaseModel):
    """The structured output contract for a single harness invocation."""

    model_config = ConfigDict(extra="forbid", title="ReviewOutput")

    verdict: Verdict
    summary: str
    findings: list[_DefaultFinding] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)


class Finding(BaseModel):
    """A single issue as emitted by a reviewer (no provenance yet).

    The skeleton (severity/confidence/location) is strictly typed — every merge/report/dedup
    mechanic reads only these, so they must always be present and well-formed. The descriptive slots
    (`CUSTOMIZABLE_SLOTS`) and any reviewer-defined fields ride as extra (`extra="allow"`): a
    reviewer's `custom-schemas` reshapes or drops them, and the per-reviewer JSON schema — not this
    model — enforces their real shape at the harness boundary. This is why the pipeline is immune to
    slot customization: the carrier only ever type-checks the skeleton and faithfully carries the
    rest (title/body/recommendation/category live in `model_extra`)."""

    model_config = ConfigDict(extra="allow")

    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    location: Location

    def slot(self, key: str) -> object | None:
        """A descriptive slot's value (title/body/recommendation/category + any custom field ride in
        model_extra on this loose carrier), or None if the reviewer dropped it via custom-schemas.
        The one place that knows slots live in model_extra — used by report + PR rendering."""
        return (self.model_extra or {}).get(key)


class ReviewOutput(BaseModel):
    """The carrier for a single harness invocation's output. Top-level shape is fixed
    (`extra="forbid"`); `findings` are the loose `Finding` above, so a custom-schema reviewer's
    reshaped findings round-trip through here and `ReviewResult` unchanged."""

    model_config = ConfigDict(extra="forbid")

    verdict: Verdict
    summary: str
    findings: list[Finding] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)


class Usage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class ReviewResult(BaseModel):
    """Worker-owned, persisted to reviewers/<reviewer>/<instance>/review.json; holds its status."""

    model_config = ConfigDict(extra="forbid")

    id: str
    reviewer: str
    harness: str
    model: str
    status: ReviewStatus
    started_at: str | None = None
    finished_at: str | None = None
    verdict: Verdict | None = None
    summary: str | None = None
    findings: list[Finding] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    error: str | None = None


class PooledFinding(Finding):
    """A finding tagged with a stable, run-local id for the dedup harness to reference."""

    id: str


class DuplicateGroup(BaseModel):
    """One dedup decision: the survivor id plus the ids it absorbs."""

    model_config = ConfigDict(extra="forbid")

    survivor: str
    duplicates: list[str] = Field(default_factory=list)


class DuplicateGroups(BaseModel):
    """The dedup harness's output contract: id-groups only, never finding content."""

    model_config = ConfigDict(extra="forbid")

    duplicate_groups: list[DuplicateGroup] = Field(default_factory=list)


class Source(BaseModel):
    """One review that raised a (possibly deduplicated) finding."""

    model_config = ConfigDict(extra="forbid")

    review: str
    severity: Severity
    confidence: float


class MergedFinding(Finding):
    """A survivor finding (kept verbatim) plus its run-local id and provenance after merge."""

    id: str
    sources: list[Source] = Field(default_factory=list)
    agreement: int = 1


class NextStepBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    steps: list[str]


class Coverage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contributed: int
    failed: int


class Dedup(BaseModel):
    """The report-level dedup summary. `harness`/`reason`/`warning` carry the failure notice."""

    model_config = ConfigDict(extra="forbid")

    status: DedupState
    harness: str | None = None
    # The DEDUPLICATION.md the walk-up chose (provenance; None when dedup was skipped or the run
    # predates the frozen source and fell back to the home prompt).
    prompt_source: Path | None = None
    reason: str | None = None
    warning: str | None = None


class UsageBreakdown(BaseModel):
    """Run-total cost, with the dedup call kept separate from the review fan-out."""

    model_config = ConfigDict(extra="forbid")

    reviews: Usage = Field(default_factory=Usage)
    dedup: Usage = Field(default_factory=Usage)
    total: Usage = Field(default_factory=Usage)


class DedupResult(BaseModel):
    """Written to dedup/<instance>/result.json: the harness's grouping decision + its own usage."""

    model_config = ConfigDict(extra="forbid")

    harness: str
    status: DedupState
    started_at: str
    finished_at: str
    prompt_source: Path | None = None  # the DEDUPLICATION.md the walk-up chose (provenance)
    groups: list[DuplicateGroup] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    reason: str | None = None
    warning: str | None = None


class Report(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Verdict
    summary: str
    findings: list[MergedFinding] = Field(default_factory=list)
    next_steps: list[NextStepBlock] = Field(default_factory=list)
    coverage: Coverage
    dedup: Dedup
    usage: UsageBreakdown


class ScopeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    base: str | None = None


class Invocation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewers: list[str]
    scope: ScopeSpec
    post_comments: bool = False


class RosterEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    reviewer: str
    harness: str
    model: str
    thinking: str | None = None


class DedupPlan(BaseModel):
    """The dedup harness this run will use. Recorded in run.json only when roster > 1."""

    model_config = ConfigDict(extra="forbid")

    id: str
    harness: str
    model: str
    thinking: str | None = None
    # The DEDUPLICATION.md the walk-up chose at run start; its text is frozen to
    # dedup/DEDUPLICATION.md so resume is byte-identical. None on runs predating the frozen source.
    prompt_source: Path | None = None


# The PR's own repo, parsed from its html_url (fork-safe: `gh api {owner}/{repo}` would resolve the
# local fork, not the upstream the PR lives on). Falls back to gh's placeholders if unparsed.
_PR_URL = re.compile(r"://[^/]+/([^/]+)/([^/]+)/pull/\d+")


class PrTarget(BaseModel):
    """The PR a `--scope pr` run reviewed or posts to. owner/repo are the PR's own repo, parsed
    from its url, so the API is addressed explicitly instead of via gh's cwd-derived
    {owner}/{repo} (which would target a local fork)."""

    model_config = ConfigDict(extra="forbid")

    number: int
    url: str
    owner: str = "{owner}"
    repo: str = "{repo}"

    @classmethod
    def from_url(cls, number: int, url: str) -> PrTarget:
        owner, repo = "{owner}", "{repo}"
        if m := _PR_URL.search(url):
            owner, repo = m.group(1), m.group(2)
        return cls(number=number, url=url, owner=owner, repo=repo)


class ReviewedPr(BaseModel):
    """The PR identity and state captured from `gh pr view`. Recorded on every real `--scope pr`
    run as the single source of PR identity and reviewed head (shared by live `--post-comments`,
    `resume`, and `aeview post-comments`)."""

    model_config = ConfigDict(extra="forbid")

    target: PrTarget
    head_sha: str | None = None
    base_ref: str | None = None

    @classmethod
    def from_gh_record(cls, data: Mapping[str, object]) -> ReviewedPr | None:
        """Parse a `gh pr view --json number,url,headRefOid,baseRefName` record, or return None if
        `number`/`url` are missing or invalid."""
        number, url = data.get("number"), data.get("url")
        if not (
            isinstance(number, int)
            and not isinstance(number, bool)
            and isinstance(url, str)
            and url
        ):
            return None
        raw_head = data.get("headRefOid")
        raw_base = data.get("baseRefName")
        return cls(
            target=PrTarget.from_url(number, url),
            head_sha=raw_head if isinstance(raw_head, str) and raw_head else None,
            base_ref=raw_base if isinstance(raw_base, str) and raw_base else None,
        )


class PrPost(BaseModel):
    """A run's GitHub posting state, in run.json so resume and `post-comments` avoid double-posting
    and finish (or replace) the same progress comment. PR identity and reviewed head live solely on
    `RunManifest.pr`. `review_attempted` is set *before* the review POST and `review_url` once it
    succeeds: a timed-out POST (or a crash after GitHub accepted it) may have created the review,
    so a resume or `post-comments` never re-posts after an attempt."""

    model_config = ConfigDict(extra="forbid")

    progress_comment_id: int | None = None
    review_attempted: bool = False
    review_url: str | None = None


class RunManifest(BaseModel):
    """Orchestrator-owned, written to run.json. Run-level only, no per-review status."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    run_id: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    overall: RunState
    invocation: Invocation
    roster: list[RosterEntry]
    dedup: DedupPlan | None = None
    # The dir the run was launched from (its git repo). resume re-runs from here, not the
    # caller's cwd, so a self-collect harness inspects the right repo. (Pydantic serializes Path
    # to the same JSON string, so run.json is unchanged.)
    cwd: Path | None = None
    pid: int | None = None
    pr: ReviewedPr | None = None
    # Populated by both live `run --post-comments` and manual `aeview post-comments` runs. Its
    # presence alone does NOT mean the run posted live: use `live_post` for live `--post-comments`
    # behavior, and `pr_post` when reading/resetting general posting state (e.g. duplicate guards).
    pr_post: PrPost | None = None

    @property
    def live_post(self) -> tuple[ReviewedPr, PrPost] | None:
        """The `(pr, pr_post)` pair iff this run was launched with `run --post-comments` and both
        records are present. Single predicate for `_finish_pr_post`, `_resume_progress`, and
        `resume`'s post-only path so manual `aeview post-comments` runs never auto-post."""
        if self.invocation.post_comments and self.pr is not None and self.pr_post is not None:
            return self.pr, self.pr_post
        return None

    @model_validator(mode="after")
    def _post_comments_consistent(self) -> RunManifest:
        if self.invocation.post_comments and (self.pr is None or self.pr_post is None):
            raise ValueError("invocation.post_comments requires both `pr` and `pr_post`")
        return self

    @model_validator(mode="before")
    @classmethod
    def _lift_legacy_pr_post(cls, data: object) -> object:
        """Read pre-0.0.16 `--post-comments` manifests that stored `target`/`head_sha` inside
        `pr_post` (without `pr` or `invocation.post_comments`). Without this lift, `PrPost`'s
        `extra="forbid"` would reject those on-disk runs so `list`/`result`/`prune_runs`/progress
        sweeps would silently skip them."""
        if not isinstance(data, Mapping):
            return data
        pr_post = data.get("pr_post")
        if not isinstance(pr_post, Mapping) or (
            "target" not in pr_post and "head_sha" not in pr_post
        ):
            return data
        out = dict(data)
        post = dict(pr_post)
        target = post.pop("target", None)
        head_sha = post.pop("head_sha", None)
        out["pr_post"] = post
        inv = out.get("invocation")
        if out.get("pr") is None and target is not None:
            scope = inv.get("scope") if isinstance(inv, Mapping) else None
            base_ref = scope.get("base") if isinstance(scope, Mapping) else None
            out["pr"] = {"target": target, "head_sha": head_sha, "base_ref": base_ref}
        if isinstance(inv, Mapping) and "post_comments" not in inv and target is not None:
            out["invocation"] = {**inv, "post_comments": True}
        return out


# Names that can't be reviewers because they're CLI keywords. `all` is the bulk-sweep
# keyword for --reviewers, so a reviewer named `all` would be unreachable by name.
RESERVED_REVIEWER_NAMES: frozenset[str] = frozenset({"all"})
# A reviewer name is also a directory name (`init`, `add`), so it's confined to a safe charset.
# fullmatch (not match): re's `$` also matches before a trailing newline, so `match` would let
# a name like "foo\n" through and create a newline-bearing reviewer dir.
SAFE_REVIEWER_NAME = re.compile(r"[A-Za-z0-9_-]+")

LockSourceType = Literal["github", "git", "local"]
# The transports `aeview add` accepts and records for a git source (never `ext::` and friends);
# `sources.parse_source` and the lock validator share this one list.
GIT_URL_PREFIXES = ("https://", "ssh://", "git@", "file://")


def url_carries_secrets(url: str) -> bool:
    """A URL with a password, an https username, or a query string — none of which may be recorded
    in a lock (it's committed) or passed to git (its errors would echo them). `git@host:` and
    `ssh://git@host` usernames are the normal SSH form."""
    if url.startswith("git@"):
        return "?" in url
    parts = urlsplit(url)
    return bool(
        parts.password or parts.query or (parts.username and parts.scheme in ("http", "https"))
    )


def _check_reviewer_name(value: str) -> str:
    if not SAFE_REVIEWER_NAME.fullmatch(value) or value in RESERVED_REVIEWER_NAMES:
        raise ValueError(f"invalid reviewer name {value!r}")
    return value


def _unsafe_relpath(value: str) -> bool:
    return value.startswith("/") or "\\" in value or ".." in PurePosixPath(value).parts


class ReviewerLockEntry(BaseModel):
    """Where one installed reviewer came from and what it hashed to on install. Timestamp-free so
    two branches adding different reviewers produce non-overlapping keys that merge cleanly."""

    model_config = ConfigDict(extra="forbid")

    source: str  # human-readable: owner/repo, the git URL, or the local path as given
    source_type: LockSourceType
    url: str  # credential-free clone URL; a local source's dir (scope-root-relative when inside)
    ref: str | None = None  # None = the default branch
    commit: str | None = None  # None for a local source
    path: str  # the reviewer dir within the source, POSIX ("." = the source root)
    source_name: str | None = None  # the upstream name, when installed under --rename
    hash: str  # contenthash.hash_reviewer_dir of the installed dir

    # A lock is usually committed, so every entry is untrusted input: these rules live on the type
    # (not on one read path), so no entry that reaches a path join or git can violate them.
    @field_validator("source_name")
    @classmethod
    def _safe_source_name(cls, value: str | None) -> str | None:
        return None if value is None else _check_reviewer_name(value)

    @field_validator("path")
    @classmethod
    def _contained_path(cls, value: str) -> str:
        if _unsafe_relpath(value):
            raise ValueError(f"unsafe path {value!r} (must be relative, inside the source)")
        return value

    @model_validator(mode="after")
    def _source_consistent(self) -> ReviewerLockEntry:
        if self.source_type == "local":
            if self.commit is not None:
                raise ValueError("a local source has no `commit`")
            # A relative local url is scope-root-relative; `..` would reach the rest of the
            # machine (an absolute path stays the explicit out-of-scope form).
            if not self.url.startswith("/") and _unsafe_relpath(self.url):
                raise ValueError(f"unsafe local url {self.url!r}")
            return self
        if self.commit is None:
            raise ValueError("a git source needs a `commit`")
        if not self.url.startswith(GIT_URL_PREFIXES):
            raise ValueError(f"unsupported url {self.url!r}")
        if url_carries_secrets(self.url):
            raise ValueError("a lock url must not carry credentials or a query string")
        return self


class ReviewerTxn(BaseModel):
    """The write-ahead record of one reviewer-dir swap (`.<name>.txn-<id>.json`), written before
    the dir moves. Recovery compares the lock as written against `prior` and `intended` to decide
    whether the swap committed — never guessing from content hashes."""

    model_config = ConfigDict(extra="forbid")

    name: str
    prior: ReviewerLockEntry | None  # the lock entry before (None: not locked)
    intended: ReviewerLockEntry | None  # the lock entry once committed (None: removed)
    had_target: bool  # a dir was in place before the swap


class ReviewerLock(BaseModel):
    """`<scope>/.aeview/reviewers-lock.json` — one schema for the project and the global lock."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    reviewers: dict[str, ReviewerLockEntry] = Field(default_factory=dict)

    @field_validator("reviewers")
    @classmethod
    def _safe_names(cls, value: dict[str, ReviewerLockEntry]) -> dict[str, ReviewerLockEntry]:
        for name in value:
            _check_reviewer_name(name)
        return value


def review_output_json_schema() -> dict:
    """The default review JSON Schema handed to harnesses — the shape with the built-in findings
    slots. Equivalent to `compose_review_schema(None)`; kept as a named entry point because it's the
    common case and the dedup/test call sites read it directly."""
    return _DefaultReviewOutput.model_json_schema()


def _finding_def(schema: dict) -> dict:
    """The findings-item object in a review schema, resolved by following
    `properties.findings.items.$ref` into `$defs` — robust to whatever pydantic names the def."""
    ref = schema["properties"]["findings"]["items"]["$ref"]
    return schema["$defs"][ref.rsplit("/", 1)[-1]]


def compose_review_schema(custom_schemas: Mapping[str, dict | None] | None = None) -> dict:
    """The per-reviewer review JSON Schema: the default, with each customized slot overridden (a
    JSON Schema fragment) or dropped (None). The skeleton is never touched — only the
    `CUSTOMIZABLE_SLOTS` — so the merge/report/dedup mechanics keep working across a mixed roster.

    A no-op (None/empty) returns the byte-identical default schema, so a reviewer without
    `custom-schemas` is indistinguishable from the pre-feature behaviour.
    """
    schema = deepcopy(review_output_json_schema())
    if not custom_schemas:
        return schema
    finding = _finding_def(schema)
    props: dict = finding["properties"]
    required: list[str] = finding.get("required", [])
    for slot, fragment in custom_schemas.items():
        if fragment is None:  # drop: the reviewer omits this slot entirely
            props.pop(slot, None)
            if slot in required:
                required.remove(slot)
        else:  # override: the fragment fully replaces this slot's subschema
            props[slot] = deepcopy(fragment)
            if slot not in required:
                required.append(slot)
    finding["required"] = required
    return schema


def build_review_validator(schema: dict) -> Callable[[dict], None]:
    """A post-validator: check a harness's output against the (frozen) review schema with a real
    JSON-Schema engine. Validates every reviewer uniformly — the built-in shape AND a custom-schemas
    reviewer's reshaped/dropped slots, inner fragment constraints (enums, ranges, required
    sub-fields) included — so a drifting harness fails loudly (the base.py post-validation
    invariant). This matters most for the prompt-mode harnesses, which have no provider-side schema
    enforcement. Deriving it purely from the frozen schema keeps resume trivially correct: rebuild
    from the frozen copy, never from live `REVIEWER.md`.

    `validator_for` picks the validator matching the schema's declared JSON Schema draft — the
    latest the library supports when `$schema` is absent (pydantic omits it), currently 2020-12 — so
    this tracks the latest stable draft without hardcoding a version."""
    validator = validator_for(schema)(schema)

    def _validate(payload: dict) -> None:
        validator.validate(payload)  # raises jsonschema.ValidationError on any mismatch

    return _validate


def duplicate_groups_json_schema() -> dict:
    """JSON Schema for the dedup harness's id-group output."""
    return DuplicateGroups.model_json_schema()


def make_strict_schema(base: dict) -> dict:
    """Return an OpenAI strict-mode copy of a JSON Schema for codex's constrained decoding.

    Strict mode requires every object to list *all* its properties in `required` and to set
    `additionalProperties: false`. pydantic omits fields with defaults from `required`, which
    codex rejects — so mark every property required, recursively, on a copy (the lenient base
    is reused as-is by validate-and-reprompt harnesses).
    """
    schema = deepcopy(base)
    _make_strict(schema)
    return schema


def _make_strict(node: object) -> None:
    if isinstance(node, dict):
        if node.get("type") == "object" and isinstance(node.get("properties"), dict):
            node["required"] = list(node["properties"].keys())
            node["additionalProperties"] = False
        for value in node.values():
            _make_strict(value)
    elif isinstance(node, list):
        for item in node:
            _make_strict(item)
