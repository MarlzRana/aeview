"""Global config at ~/.aeview and idempotent self-seeding.

There are no install-time hooks (wheels, brew, uv/pipx all run nothing post-install).
So `ensure_seeded()` runs at the start of every invocation: it writes any *missing*
default into ~/.aeview from bundled package data, never clobbering user edits.
"""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

# Package-data file -> path under ~/.aeview, seeded on first run (write-if-absent).
# REVIEWER.md lands inside reviewers/default/ so the default reviewer resolves through the
# same uniform walk-up as any other reviewer; settings/dedup stay at the ~/.aeview root.
SEED_FILES = {
    "settings.json": "settings.json",
    "DEDUPLICATION.md": "DEDUPLICATION.md",
    "REVIEWER.md": "reviewers/default/REVIEWER.md",
}


def _safe_id_part(value: str) -> str:
    """Make one instance-id segment safe as a single path component.

    Review ids become on-disk dir names (`reviewers/<reviewer>/<instance>/`). A model like
    pi's `xai/grok-4.6` would otherwise nest a directory and break write_review / log_path.
    Slash and other path separators become `-`; the rest of the string is kept so the id
    stays human-readable.
    """
    return value.replace("/", "-").replace("\\", "-")


def _instance_token(*parts: str) -> str:
    return "-".join(_safe_id_part(p) for p in parts)


def aeview_home() -> Path:
    return Path.home() / ".aeview"


def runs_dir() -> Path:
    return aeview_home() / "runs"


class HarnessInstance(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")

    harness: str
    model: str
    thinking: str | None = None

    @property
    def instance_id(self) -> str:
        return _instance_token(self.harness, self.model)

    @property
    def descriptor_id(self) -> str:
        """Like instance_id but always includes thinking when set — used for the single dedup
        instance's on-disk dir and run.json record (no collision-escalation needed there)."""
        if self.thinking and self.thinking != "default":
            return _instance_token(self.harness, self.model, self.thinking)
        return self.instance_id


class SandboxDomainSettings(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")

    # SRT network allowlist overlays shared by SRT-wrapped CLI adapters (antigravity, pi).
    # A set `only` list *replaces* the built-in hosts (and extra is ignored); otherwise extra is
    # unioned onto the built-in list. Empty `only: []` is valid and means no network — reviews
    # then fail closed.
    extra_sandbox_allowed_domains: list[str] = Field(default_factory=list)
    only_sandbox_allowed_domains: list[str] | None = None

    def resolve(self, builtin: tuple[str, ...]) -> list[str]:
        """`only` replaces `builtin` (and extra is ignored); otherwise extra unions onto it."""
        if self.only_sandbox_allowed_domains is not None:
            return list(self.only_sandbox_allowed_domains)
        seen = set(builtin)
        out = list(builtin)
        for host in self.extra_sandbox_allowed_domains:
            if host not in seen:
                seen.add(host)
                out.append(host)
        return out


class HarnessSettings(BaseModel):
    # extra="ignore" so a forward-looking `claude`/`codex`/`copilot` key (the follow-up migration)
    # doesn't break this increment. Per-harness models themselves stay extra="forbid".
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")

    antigravity: SandboxDomainSettings = Field(default_factory=SandboxDomainSettings)
    pi: SandboxDomainSettings = Field(default_factory=SandboxDomainSettings)


class Retention(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")

    # Validated once at the settings.json boundary so prune never clamps. keepLast and ttlDays
    # must both be exceeded: a run is pruned only if it's outside the newest keepLast AND older
    # than ttlDays (see prune_runs), so keepLast is a guaranteed floor. ttlDays >= 1 (0 would
    # expire every run beyond the floor); keepLast 0 removes the floor, leaving ttlDays alone.
    keep_last: int = Field(default=20, ge=0)
    ttl_days: int = Field(default=14, ge=1)


class Settings(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")

    # The harnesses a reviewer runs on when its REVIEWER.md frontmatter omits `harnesses:`.
    fallback_reviewer_harnesses: list[HarnessInstance] = Field(default_factory=list)
    deduplication_harness: HarnessInstance | None = None
    retention: Retention = Field(default_factory=Retention)
    # Bounds each harness invocation. On expiry the harness child is killed and the review is
    # marked failed (fail-fast — a timeout is not retried; `resume` can re-run it). A review that
    # keeps hitting transient errors can still span a few invocations, each bounded by this.
    # Generous by default — model reviews of a large diff are slow.
    review_timeout_seconds: int = Field(default=1200, ge=1)
    # Per-harness binary path override, keyed by harness name
    # (antigravity/claude-code/codex/copilot/pi). SDK harnesses resolve a bundled binary by
    # default; an entry here points them at a specific executable instead (claude `cli_path`,
    # codex/copilot argv[0]). `antigravity` and `pi` are PATH-gated (no bundle); an entry here is
    # their argv[0]. Absent/empty → SDK default / `which("agy" | "pi")`.
    override_harness_binaries: dict[str, str] = Field(default_factory=dict)
    # Per-harness knobs that don't belong on the shared Settings surface. `antigravity` and `pi`
    # live here; claude/codex/copilot migrate here later.
    harness_settings: HarnessSettings = Field(default_factory=HarnessSettings)


def _package_data(name: str) -> str:
    return (files("aeview._data") / name).read_text(encoding="utf-8")


def ensure_seeded() -> Path:
    """Write any missing default files into ~/.aeview. Idempotent, never clobbers."""
    home = aeview_home()
    home.mkdir(parents=True, exist_ok=True)
    runs_dir().mkdir(parents=True, exist_ok=True)
    for src_name, rel_target in SEED_FILES.items():
        target = home / rel_target
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_package_data(src_name), encoding="utf-8")
    return home


def load_settings() -> Settings:
    ensure_seeded()
    raw = json.loads((aeview_home() / "settings.json").read_text(encoding="utf-8"))
    return Settings.model_validate(raw)


def frontmatter_span(text: str) -> tuple[int, int] | None:
    """Offsets [start, end) of exactly the frontmatter `split_frontmatter` returns (`text[end]` is
    the newline before the closing `---`), or None when it would find none. The single definition
    of where frontmatter is — install's text rewrites use it too, so what they strip is exactly
    what the loader reads."""
    if not text.startswith("---"):
        return None
    opening = text.find("---\n")
    if opening == -1:
        return None
    start = opening + len("---\n")
    end = text.find("\n---", start)
    return None if end == -1 else (start, end)


def split_frontmatter(text: str) -> tuple[str | None, str]:
    """Split leading `---\\n...\\n---` YAML frontmatter from the body.

    Returns (front, body). `front` is None when there's no opening `---` or no closing `---`
    — the body is then the full text unchanged. Callers decide whether a missing front is an
    error (reviewers) or fine (the dedup prompt). Keeps the `---` convention in one place."""
    span = frontmatter_span(text)
    if span is None:
        return None, text
    start, end = span
    return text[start:end], text[end + len("\n---") :].lstrip("\n")


def load_dedup_prompt() -> str:
    """The dedup harness instructions: ~/.aeview/DEDUPLICATION.md, frontmatter stripped."""
    ensure_seeded()
    text = (aeview_home() / "DEDUPLICATION.md").read_text(encoding="utf-8")
    return split_frontmatter(text)[1]
