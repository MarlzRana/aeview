"""Resolve reviewer names to prompts + harness instances via a uniform directory walk-up.

For each name, climb from CWD through its ancestors (terminating at home) looking for
`<rung>/.aeview/reviewers/<name>/REVIEWER.md` — first match wins. Home's `.aeview` is the
global config dir `~/.aeview/`, so the same climb reaches `~/.aeview/reviewers/<name>/`
with no special case. `.agents/` is reserved for shared, standardized conventions.

A reviewer's harnesses come from a `harnesses:` block in its REVIEWER.md frontmatter;
absent → the global `fallbackReviewerHarnesses` in settings.json. The dir name must equal
the frontmatter `name`.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .config import HarnessInstance, Settings, ensure_seeded, split_frontmatter
from .schema import CUSTOMIZABLE_SLOTS, RESERVED_REVIEWER_NAMES, RosterEntry

REVIEWER_FILE = "REVIEWER.md"
DEDUP_PROMPT_FILE = "DEDUPLICATION.md"
_AEVIEW_DIR = ".aeview"
_REVIEWERS = "reviewers"

# Bounds on a user-supplied custom-schema fragment. The reviewer is a trusted checked-in artifact,
# but the fragment is fed to make_strict_schema (which recurses) and embedded in every harness
# prompt, so cap its size/depth and forbid $ref (no remote/recursive resolution in this build).
_MAX_FRAGMENT_NODES = 512
_MAX_FRAGMENT_DEPTH = 12
# Cap the serialized fragment too: node-count alone doesn't bound a single huge scalar, and the
# fragment is frozen (json.dumps) and embedded in every harness prompt.
_MAX_FRAGMENT_BYTES = 10_000
_MAX_FRAGMENT_FILE_BYTES = 256 * 1024


HarnessSource = Literal["override-harnesses", "harnesses", "fallback"]


class ResolveError(Exception):
    """Raised when a reviewer cannot be resolved or its config is invalid."""


@dataclass(slots=True)
class HarnessRef:
    """A harness instance plus its collision-resolved id (unique within a reviewer)."""

    instance: HarnessInstance
    id: str


class ReviewerFrontMatter(BaseModel):
    """The validated YAML frontmatter of a REVIEWER.md: the reviewer's harnesses live here, not
    in a separate file. `extra="forbid"` turns a typo'd key (e.g. `harneses:`) into a clear
    error; no `populate_by_name`, so each key has exactly one accepted spelling (the alias for
    auto-activate-paths, the field name otherwise)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = ""
    harnesses: list[HarnessInstance] | None = None
    # The installer's own harness choice. Wins over `harnesses:`, is excluded from an installed
    # reviewer's integrity hash, and is stripped from an upstream source on install — so a
    # publisher owns `harnesses:` and the person running the reviewer owns this. Kebab-case alias.
    override_harnesses: list[HarnessInstance] | None = Field(
        default=None, alias="override-harnesses"
    )
    # Globs that opt this reviewer into auto mode: a bare `aeview run` activates it when a changed
    # file matches (consumed by activate.select_auto_reviewers). Validated here; kebab-case alias.
    auto_activate_paths: list[str] | None = Field(default=None, alias="auto-activate-paths")
    # Per-slot overrides of the finding output schema. Keys are a closed set (CUSTOMIZABLE_SLOTS);
    # each value is an inline JSON Schema object, a path to a `.json` schema file (relative to the
    # reviewer dir), or null to drop the slot. The skeleton is never customizable. Resolved (paths
    # read, bounds checked) in `load_reviewer`; kebab-case alias.
    custom_schemas: dict[str, object] | None = Field(default=None, alias="custom-schemas")

    @model_validator(mode="after")
    def _harnesses_present_means_nonempty(self) -> ReviewerFrontMatter:
        # One boundary check for the whole "harnesses present ⇒ non-empty" rule: a given key
        # (null or []) is almost always a mistake, so reject it; only an *omitted* key (absent
        # from model_fields_set) falls through to the next source downstream.
        for field_name, key, value in (
            ("harnesses", "harnesses", self.harnesses),
            ("override_harnesses", "override-harnesses", self.override_harnesses),
        ):
            if field_name in self.model_fields_set and not value:
                raise ValueError(
                    f"`{key}:` is present but empty; list at least one harness or remove the key"
                )
        return self

    @model_validator(mode="after")
    def _custom_schemas_shape(self) -> ReviewerFrontMatter:
        # Shape-only here (keys ∈ the closed slot set; each value a mapping / path / null); the
        # path read + fragment sanitize happen in load_reviewer, which has the reviewer dir.
        if self.custom_schemas is None:
            return self
        unknown = sorted(set(self.custom_schemas) - set(CUSTOMIZABLE_SLOTS))
        if unknown:
            raise ValueError(
                f"custom-schemas keys must be among {list(CUSTOMIZABLE_SLOTS)}; "
                f"got unsupported {unknown} (the skeleton severity/confidence/location "
                f"is never customizable)"
            )
        for slot, value in self.custom_schemas.items():
            if not (value is None or isinstance(value, dict | str)):
                raise ValueError(
                    f"custom-schemas.{slot} must be a JSON Schema object, a path to one, or null"
                )
        return self


@dataclass(slots=True)
class Reviewer:
    name: str
    description: str
    body: str
    source: Path  # the reviewer directory the prompt was loaded from
    harnesses: list[HarnessRef]
    harness_source: HarnessSource  # which key supplied `harnesses` (shown by `aeview reviewers`)
    # Resolved per-slot finding-schema overrides: slot -> JSON Schema fragment, or slot -> None to
    # drop it. Empty when the reviewer declares no `custom-schemas` (the built-in finding shape).
    custom_schemas: dict[str, dict | None] = field(default_factory=dict)


def parse_reviewer(path: Path) -> tuple[ReviewerFrontMatter, str]:
    """Parse a REVIEWER.md into its validated frontmatter + body."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        # Discovery passed is_file(), but the file can be unreadable at read time (mode 000,
        # removed in the gap, or not UTF-8). Normalize to ResolveError so the sweep + `reviewers`
        # stay resilient.
        raise ResolveError(f"{path} could not be read: {exc}") from exc
    # CRLF -> LF, as the install hash and rewrites do: an editor or `core.autocrlf` must not make
    # a reviewer that `aeview check` calls up-to-date fail to load here.
    front, body = split_frontmatter(text.replace("\r\n", "\n"))
    if front is None:
        raise ResolveError(f"{path} is missing or has malformed YAML frontmatter")
    try:
        meta = yaml.safe_load(front)
    except (yaml.YAMLError, RecursionError) as exc:  # RecursionError: absurdly deep nesting
        # Normalize to ResolveError so --reviewers all leniency catches it uniformly.
        raise ResolveError(f"{path} has invalid YAML frontmatter: {exc}") from exc
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise ResolveError(f"{path} frontmatter must be a mapping")
    try:
        front_matter = ReviewerFrontMatter.model_validate(meta)
    except ValidationError as exc:
        # Covers a missing/empty name (required, min_length=1), a bad harness entry, a
        # present-but-empty harnesses block, and any unknown key (extra="forbid") — one uniform
        # "invalid frontmatter" path.
        raise ResolveError(f"{path} has invalid frontmatter: {exc}") from exc
    return front_matter, body  # body already had its leading newlines stripped


def candidate_rungs(cwd: Path) -> list[Path]:
    """The aeview config walk-up rungs, nearest-first: CWD up to home (or root), then home.
    Shared by reviewer resolution and `.aeviewignore` discovery."""
    home = Path.home().resolve()
    rungs: list[Path] = []
    d = cwd.resolve()
    while True:
        rungs.append(d)
        if d == home or d == d.parent:
            break
        d = d.parent
    if home not in rungs:
        rungs.append(home)
    return rungs


@dataclass(slots=True)
class DedupPromptSource:
    """The resolved dedup prompt: its frontmatter-stripped text plus the file it came from."""

    text: str
    source: Path  # the DEDUPLICATION.md the walk-up chose


def resolve_dedup_prompt(cwd: Path) -> DedupPromptSource:
    """Discover DEDUPLICATION.md by the same walk-up as reviewers: climb from cwd to home and
    take the first `<rung>/.aeview/DEDUPLICATION.md`. Home's `.aeview` is `~/.aeview`, which
    `ensure_seeded()` always populates, so the climb always terminates in a readable file — the
    global fallback with no special case, exactly like the `default` reviewer. A repo can thus
    check in its own dedup prompt (e.g. to make the deduplicator less code-specific). Frontmatter
    is stripped (the dedup prompt requires none)."""
    ensure_seeded()  # guarantees the home rung's ~/.aeview/DEDUPLICATION.md exists as the terminus
    for rung in candidate_rungs(cwd):
        path = rung / _AEVIEW_DIR / DEDUP_PROMPT_FILE
        if path.is_file():
            # is_file() passed, but the read can still fail (mode 000, or invalid UTF-8). Normalize
            # to ResolveError — like parse_reviewer — so `run`/`doctor` surface it cleanly instead
            # of a bare OSError/UnicodeDecodeError traceback.
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, ValueError) as exc:
                raise ResolveError(f"{path} could not be read: {exc}") from exc
            return DedupPromptSource(text=split_frontmatter(text)[1], source=path)
    raise ResolveError(  # unreachable: ensure_seeded guarantees ~/.aeview/DEDUPLICATION.md
        "no DEDUPLICATION.md found on the walk-up and the ~/.aeview fallback is missing"
    )


def _reviewer_dir(rung: Path, name: str) -> Path:
    return rung / _AEVIEW_DIR / _REVIEWERS / name


def reviewer_scope_path(source: Path) -> Path:
    """The directory a reviewer's `auto-activate-paths` are anchored at: the parent of its
    `.aeview` dir (the inverse of `_reviewer_dir`). A repo reviewer at
    `<repo>/.aeview/reviewers/<name>` scopes to `<repo>`; the home reviewer at
    `~/.aeview/reviewers/<name>` scopes to `~`. Auto-activation only considers a changed file
    that lives under this path, matched relative to it."""
    return source.parents[2]  # <scope>/.aeview/reviewers/<name> -> <scope>


def resolve_reviewer(name: str, cwd: Path, settings: Settings) -> Reviewer:
    for rung in candidate_rungs(cwd):
        reviewer_file = _reviewer_dir(rung, name) / REVIEWER_FILE
        if reviewer_file.is_file():
            return load_reviewer(reviewer_file.parent, name, settings)
    raise ResolveError(
        f"reviewer '{name}' not found "
        f"(no .aeview/reviewers/{name}/REVIEWER.md from {cwd} up to ~/.aeview)"
    )


@dataclass(slots=True)
class DiscoveredReviewer:
    """A reviewer name seen via the walk-up: the winning (nearest) dir plus any farther dirs
    that define the same name and are therefore shadowed (surfaced by `aeview reviewers`)."""

    name: str
    source: Path  # nearest rung's reviewer dir — the one that wins
    shadowed: list[Path]  # farther rungs defining the same name (not used)


def discover_reviewer_sources(cwd: Path) -> list[DiscoveredReviewer]:
    """Every reviewer name visible here, nearest-first, with its winning dir + shadowed dirs."""
    found: dict[str, DiscoveredReviewer] = {}  # insertion order = nearest-first discovery order
    for rung in candidate_rungs(cwd):
        parent = rung / _AEVIEW_DIR / _REVIEWERS
        if not parent.is_dir():
            continue
        for child in sorted(parent.iterdir()):
            # Dot-dirs are never reviewers (names can't start with "."): skipping them keeps an
            # in-progress install's `.name.tmp-*` staging dir out of discovery.
            if child.name.startswith(".") or not (child / REVIEWER_FILE).is_file():
                continue
            existing = found.get(child.name)
            if existing is None:
                found[child.name] = DiscoveredReviewer(child.name, child, [])
            else:
                existing.shadowed.append(child)  # a farther rung shadowed by the nearer one
    return list(found.values())


def discover_reviewers(cwd: Path) -> list[str]:
    """All reviewer names visible here via the walk-up, nearest-first, first-match-wins."""
    return [d.name for d in discover_reviewer_sources(cwd)]


def load_reviewer(reviewer_dir: Path, dir_name: str, settings: Settings) -> Reviewer:
    front, body = parse_reviewer(reviewer_dir / REVIEWER_FILE)
    if front.name != dir_name:
        raise ResolveError(
            f"reviewer directory '{dir_name}' does not match its REVIEWER.md name "
            f"'{front.name}' ({reviewer_dir})"
        )
    if front.name in RESERVED_REVIEWER_NAMES:
        raise ResolveError(
            f"'{front.name}' is a reserved reviewer name (it's a --reviewers keyword)"
        )
    harness_source: HarnessSource
    if front.override_harnesses:
        harness_source, chosen = "override-harnesses", front.override_harnesses
    elif front.harnesses:
        harness_source, chosen = "harnesses", front.harnesses
    else:
        harness_source, chosen = "fallback", None
    return Reviewer(
        name=front.name,
        description=front.description,
        body=body,
        source=reviewer_dir,
        harnesses=_resolve_harnesses(chosen, reviewer_dir, settings),
        harness_source=harness_source,
        custom_schemas=_resolve_custom_schemas(front.custom_schemas, reviewer_dir),
    )


def _resolve_custom_schemas(
    raw: dict[str, object] | None, reviewer_dir: Path
) -> dict[str, dict | None]:
    """Turn the validated-shape frontmatter into resolved fragments: read any path values (relative
    to the reviewer dir), keep inline objects as-is, keep null as a drop marker, and sanitize every
    fragment. Keys were already checked against CUSTOMIZABLE_SLOTS by the frontmatter validator."""
    if not raw:
        return {}
    resolved: dict[str, dict | None] = {}
    for slot, value in raw.items():
        if value is None:
            resolved[slot] = None  # drop this slot
            continue
        fragment = _load_fragment(value, reviewer_dir, slot)
        _sanitize_fragment(fragment, slot)
        # The fragment is frozen (json.dumps) and embedded in every harness prompt, so require it to
        # be JSON-serializable and bounded. An inline YAML value like a date or inf/nan parses to a
        # non-JSON object that passes the checks above but would crash the freeze; catch it here.
        try:
            serialized = json.dumps(fragment, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ResolveError(
                f"custom-schemas.{slot}: schema is not JSON-serializable: {exc}"
            ) from exc
        if len(serialized) > _MAX_FRAGMENT_BYTES:
            raise ResolveError(f"custom-schemas.{slot}: schema exceeds {_MAX_FRAGMENT_BYTES} bytes")
        # Fail early with a clear error if the fragment isn't a valid JSON Schema (e.g. a typo'd
        # type), rather than surfacing a cryptic error at review time when the output is validated.
        try:
            validator_for(fragment).check_schema(fragment)
        except SchemaError as exc:
            raise ResolveError(
                f"custom-schemas.{slot}: not a valid JSON Schema: {exc.message}"
            ) from exc
        resolved[slot] = fragment
    return resolved


def _load_fragment(value: object, reviewer_dir: Path, slot: str) -> dict:
    if isinstance(value, dict):
        return value  # inline JSON Schema object
    # A string is a path to a .json schema file, resolved relative to the reviewer dir (the same
    # anchor the reviewer body's relative links use). Confine it to that dir: a value like
    # `../../etc/passwd` (or an absolute path) would otherwise read an arbitrary file into the
    # composed schema — and thus the prompt. The README documents these as reviewer-dir-relative, so
    # escaping is always wrong; reject rather than read outside.
    base = reviewer_dir.resolve()
    path = (reviewer_dir / str(value)).resolve()
    if not path.is_relative_to(base):
        raise ResolveError(
            f"custom-schemas.{slot}: schema path '{value}' escapes the reviewer directory"
        )
    try:
        # Stat before reading: discovery loads reviewers from untrusted sources, and the fragment
        # bounds below only apply after a full read + parse.
        if path.stat().st_size > _MAX_FRAGMENT_FILE_BYTES:
            raise ResolveError(
                f"custom-schemas.{slot}: schema file '{value}' exceeds {_MAX_FRAGMENT_FILE_BYTES} "
                f"bytes"
            )
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ResolveError(
            f"custom-schemas.{slot}: cannot read schema file '{value}': {exc}"
        ) from exc
    try:
        fragment = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ResolveError(f"custom-schemas.{slot}: '{value}' is not valid JSON: {exc}") from exc
    if not isinstance(fragment, dict):
        raise ResolveError(
            f"custom-schemas.{slot}: '{value}' must contain a JSON Schema object (got "
            f"{type(fragment).__name__})"
        )
    return fragment


def _sanitize_fragment(fragment: dict, slot: str) -> None:
    """Reject $ref and bound depth/node-count on a user fragment before it's composed in. The
    recursion's walk state (depth + node count) is internal — callers just pass the fragment."""
    count = 0

    def walk(node: object, depth: int) -> None:
        nonlocal count
        if depth > _MAX_FRAGMENT_DEPTH:
            raise ResolveError(
                f"custom-schemas.{slot}: schema nests deeper than {_MAX_FRAGMENT_DEPTH} levels"
            )
        if isinstance(node, dict):
            if "$ref" in node:
                raise ResolveError(
                    f"custom-schemas.{slot}: $ref is not supported in a custom schema "
                    f"(inline the definition instead)"
                )
            children: Iterable[object] = node.values()
        elif isinstance(node, list):
            children = node
        else:
            return
        for child in children:
            count += 1
            if count > _MAX_FRAGMENT_NODES:
                raise ResolveError(
                    f"custom-schemas.{slot}: schema has more than {_MAX_FRAGMENT_NODES} nodes"
                )
            walk(child, depth + 1)

    walk(fragment, 0)


def _resolve_harnesses(
    harnesses: list[HarnessInstance] | None, reviewer_dir: Path, settings: Settings
) -> list[HarnessRef]:
    # `override-harnesses:` > `harnesses:` > the global fallback. A present key is a deliberate
    # choice (the frontmatter model already rejected a present-but-empty block).
    if harnesses is None:
        if not settings.fallback_reviewer_harnesses:
            raise ResolveError(
                f"{reviewer_dir} has no harnesses: or override-harnesses: in its REVIEWER.md and "
                f"settings.fallbackReviewerHarnesses is empty"
            )
        return _assign_ids(settings.fallback_reviewer_harnesses)
    return _assign_ids(harnesses)


def _assign_ids(instances: list[HarnessInstance]) -> list[HarnessRef]:
    """Derive a unique id per instance: harness-model, escalating to +thinking then -N.

    Every id is uniquified against the ids already assigned, so a non-escalated base id
    (e.g. a model literally named `opus-high`) can never collide with another instance's
    escalated id (`opus` + thinking `high`) — duplicate ids would clobber review files.
    """
    # Use instance_id (not a raw f-string) so provider/model slashes are sanitized the same
    # way as HarnessInstance.instance_id — the id is an on-disk directory name.
    base = [i.instance_id for i in instances]
    base_counts = Counter(base)
    used: set[str] = set()
    refs: list[HarnessRef] = []
    for inst, b in zip(instances, base, strict=True):
        candidate = b if base_counts[b] == 1 else f"{b}-{inst.thinking or 'default'}"
        rid = _uniquify(candidate, used)
        used.add(rid)
        refs.append(HarnessRef(instance=inst, id=rid))
    return refs


def _uniquify(candidate: str, used: set[str]) -> str:
    if candidate not in used:
        return candidate
    n = 2
    while f"{candidate}-{n}" in used:
        n += 1
    return f"{candidate}-{n}"


def build_roster(reviewers: list[Reviewer]) -> list[RosterEntry]:
    """The full cross-product: one roster entry per (reviewer x harness instance)."""
    roster: list[RosterEntry] = []
    for reviewer in reviewers:
        for ref in reviewer.harnesses:
            roster.append(
                RosterEntry(
                    id=f"{reviewer.name}__{ref.id}",
                    reviewer=reviewer.name,
                    harness=ref.instance.harness,
                    model=ref.instance.model,
                    thinking=ref.instance.thinking,
                )
            )
    return roster
