"""Fetch a reviewer source: resolve a ref to a commit (`ls-remote`) and check that commit out.

One code path for every git source: `ls-remote` pins the commit, then a depth-1 fetch-by-SHA into
a temp dir checks out exactly that commit (GitHub/GitLab and plain bare repos all serve it). Git
runs non-interactive with LFS and the `ext` transport disabled; the user's own credential helper /
SSH setup does the authenticating — aeview never reads or records a token.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .process import TIMED_OUT, run_sync
from .sources import is_commit_sha

GIT_TIMEOUT_S = 300.0
_GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
_GIT = (
    "git",
    "-c",
    "protocol.ext.allow=never",
    "-c",
    "filter.lfs.smudge=",
    "-c",
    "filter.lfs.process=",
    "-c",
    "filter.lfs.required=false",
    "-c",
    "advice.detachedHead=false",
)
_GITHUB_HTTPS = re.compile(r"https://github\.com/([^/]+)/([^/]+)\.git")


class FetchError(Exception):
    """A source couldn't be reached or the requested ref/commit doesn't exist."""


@dataclass(slots=True, frozen=True)
class Remote:
    url: str  # the URL that actually answered (the recorded https URL, or its SSH fallback)
    commit: str


def _git(args: list[str], cwd: Path | None = None) -> str:
    res = run_sync([*_GIT, *args], cwd=cwd, timeout=GIT_TIMEOUT_S, env=_GIT_ENV)
    if res.returncode == TIMED_OUT:
        raise FetchError(f"git {args[0]} timed out after {GIT_TIMEOUT_S:.0f}s")
    if res.returncode != 0:
        raise FetchError(res.stderr.strip() or f"git {args[0]} failed")
    return res.stdout


def candidate_urls(url: str) -> list[str]:
    """The URL to try, plus the SSH form for a GitHub https URL (auth that works over SSH but not
    via a credential helper is common)."""
    m = _GITHUB_HTTPS.fullmatch(url)
    return [url, f"git@github.com:{m[1]}/{m[2]}.git"] if m else [url]


def _pick_commit(listing: str, ref: str | None) -> str | None:
    refs: dict[str, str] = {}
    for line in listing.splitlines():
        sha, _, name = line.partition("\t")
        refs[name] = sha
    if ref is None:
        return refs.get("HEAD")
    # A branch wins over a same-named tag; an annotated tag resolves to its peeled commit.
    for name in (f"refs/heads/{ref}", f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}"):
        if name in refs:
            return refs[name]
    return None


def resolve_remote(url: str, ref: str | None) -> Remote:
    """Resolve `ref` (None = the default branch) to a commit, trying each candidate URL. A full
    commit SHA is a pin: it resolves to itself without asking the remote."""
    errors: list[str] = []
    for candidate in candidate_urls(url):
        if is_commit_sha(ref):
            assert ref is not None
            return Remote(url=candidate, commit=ref)
        patterns = (
            ["HEAD"]
            if ref is None
            else [f"refs/heads/{ref}", f"refs/tags/{ref}", f"refs/tags/{ref}^{{}}"]
        )
        try:
            listing = _git(["ls-remote", "--", candidate, *patterns])
        except FetchError as exc:
            errors.append(f"{candidate}: {exc}")
            continue
        commit = _pick_commit(listing, ref)
        if commit is None:
            raise FetchError(f"{candidate}: no branch or tag named '{ref}'")
        return Remote(url=candidate, commit=commit)
    raise FetchError("; ".join(errors))


@contextmanager
def checkout(url: str, commit: str) -> Iterator[Path]:
    """Check `commit` out of `url` into a temp dir (removed on exit). For a pinned SHA that
    `resolve_remote` didn't verify, the SSH fallback is tried here too."""
    tmp = Path(tempfile.mkdtemp(prefix="aeview-src-"))
    try:
        _git(["init", "-q", str(tmp)])
        errors: list[str] = []
        for candidate in candidate_urls(url):
            try:
                _git(["fetch", "-q", "--depth", "1", "--no-tags", "--", candidate, commit], tmp)
                break
            except FetchError as exc:
                errors.append(f"{candidate}: {exc}")
        else:
            raise FetchError(f"cannot fetch commit {commit[:12]}: {'; '.join(errors)}")
        _git(["checkout", "-q", "FETCH_HEAD"], tmp)
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
