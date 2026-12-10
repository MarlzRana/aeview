"""Preflight checks for `aeview doctor`: harness binaries, no-cost auth, and config validity.

Only harnesses actually referenced by a discoverable reviewer (plus the dedup harness) are
checked — codex's absence isn't a problem if nothing uses it. Auth uses each CLI's no-cost
status command (`claude auth status`, `codex login status`, `gh auth status`); no model calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from shutil import which
from typing import Literal

from .config import Settings
from .harness import AdapterError, get_adapter
from .harness.base import AUTH_PROBE_TIMEOUT
from .installer import local_state
from .lockfile import LockError, read_lock, scope_for
from .process import run_sync
from .resolve import ResolveError, discover_reviewers, resolve_dedup_prompt, resolve_reviewer

CheckStatus = Literal["ok", "warn", "fail"]


@dataclass(slots=True)
class Check:
    name: str
    status: CheckStatus
    detail: str


@dataclass(slots=True)
class DoctorReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.status != "fail" for c in self.checks)


def run_doctor(cwd: Path, settings: Settings) -> DoctorReport:
    checks: list[Check] = []
    harness_types: set[str] = set()

    names = discover_reviewers(cwd)
    if not names:
        checks.append(Check("reviewers", "warn", "no reviewers found via the walk-up"))
    for name in names:
        try:
            reviewer = resolve_reviewer(name, cwd, settings)
        except ResolveError as exc:
            checks.append(Check(f"reviewer:{name}", "fail", str(exc)))
            continue
        harness_types.update(ref.instance.harness for ref in reviewer.harnesses)
        checks.append(Check(f"reviewer:{name}", "ok", f"{len(reviewer.harnesses)} harness(es)"))

    if settings.deduplication_harness:
        harness_types.add(settings.deduplication_harness.harness)
        checks.append(_check_dedup_prompt(cwd))  # which DEDUPLICATION.md the walk-up would use
    elif names:
        checks.append(Check("dedup", "warn", "no deduplicationHarness configured"))

    for harness in sorted(harness_types):
        checks.append(_check_harness(harness, settings.override_harness_binaries.get(harness)))

    checks.extend(_check_locks(cwd))
    checks.append(_check_gh())
    return DoctorReport(checks)


def _check_locks(cwd: Path) -> list[Check]:
    """Each scope's reviewer lock parses, and every locked reviewer is present and unedited.
    Local-only (no network) — `aeview check` is the upstream comparison."""
    checks: list[Check] = []
    for kind in ("project", "global"):
        scope = scope_for(kind, cwd)
        if scope.kind != kind or not scope.lock_path.exists():
            continue  # at home the project scope is the global one; no lock -> nothing to check
        name = f"lock:{scope.kind}"
        try:
            lock = read_lock(scope)
        except LockError as exc:
            checks.append(Check(name, "fail", str(exc)))
            continue
        bad = [
            f"{n} ({state})"
            for n, entry in sorted(lock.reviewers.items())
            if (state := local_state(scope, n, entry)) != "ok"
        ]
        if bad:
            cmd = "aeview install" + (" -g" if scope.kind == "global" else "")
            hint = f"run `{cmd}` to restore, or --force to overwrite edits"
            checks.append(Check(name, "warn", f"{', '.join(bad)}; {hint}"))
        else:
            checks.append(Check(name, "ok", f"{len(lock.reviewers)} installed reviewer(s)"))
    return checks


def _check_harness(harness: str, binary_override: str | None) -> Check:
    name = f"harness:{harness}"
    try:
        adapter = get_adapter(harness, binary_override)
    except AdapterError as exc:
        return Check(name, "fail", str(exc))
    # Each adapter owns its check: claude/codex/copilot verify their SDK-resolved (possibly
    # bundled) binary; antigravity (`agy` + `srt`) and pi (`pi` + `srt`) are PATH-gated. The
    # overrideHarnessBinaries override is already baked into the constructed adapter.
    pf = adapter.preflight()
    return Check(name, pf.status, pf.detail)


def _check_dedup_prompt(cwd: Path) -> Check:
    # The dedup prompt is discovered by the same cwd->home walk-up as reviewers, so which
    # DEDUPLICATION.md wins is no longer obvious — surface the resolved source (and that it reads).
    try:
        source = resolve_dedup_prompt(cwd).source
    except (ResolveError, OSError) as exc:
        return Check("dedup-prompt", "fail", f"could not resolve DEDUPLICATION.md: {exc}")
    return Check("dedup-prompt", "ok", f"using {source}")


def _check_gh() -> Check:
    if which("gh") is None:
        return Check("gh", "warn", "gh not found (needed for --scope pr and --post-comments)")
    if run_sync(["gh", "auth", "status"], timeout=AUTH_PROBE_TIMEOUT).returncode == 0:
        return Check("gh", "ok", "present and authenticated")
    return Check("gh", "warn", "present but not authenticated")
