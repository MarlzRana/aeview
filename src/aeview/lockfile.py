"""Install scopes and their reviewer lock files (`<scope>/.aeview/reviewers-lock.json`)."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import ValidationError

from .resolve import RESERVED_REVIEWER_NAMES, SAFE_REVIEWER_NAME
from .runstore import atomic_write_text
from .schema import ReviewerLock

LOCK_FILE = "reviewers-lock.json"
_GIT_URL_PREFIXES = ("https://", "ssh://", "git@", "file://")
ScopeKind = Literal["project", "global"]


class LockError(Exception):
    """The lock file exists but can't be read or doesn't validate."""


@dataclass(slots=True, frozen=True)
class Scope:
    kind: ScopeKind
    root: Path  # the dir holding `.aeview/` (cwd for project, home for global)

    @property
    def aeview_dir(self) -> Path:
        return self.root / ".aeview"

    @property
    def reviewers_dir(self) -> Path:
        return self.aeview_dir / "reviewers"

    @property
    def lock_path(self) -> Path:
        return self.aeview_dir / LOCK_FILE

    @property
    def label(self) -> str:
        return f"{self.kind} ({self.reviewers_dir})"


def scope_for(kind: ScopeKind, cwd: Path) -> Scope:
    home = Path.home().resolve()
    if kind == "global" or cwd.resolve() == home:
        return Scope("global", home)  # at home, the project scope *is* the global one
    return Scope("project", cwd.resolve())


def read_lock(scope: Scope) -> ReviewerLock:
    try:
        text = scope.lock_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ReviewerLock()
    except OSError as exc:
        raise LockError(f"cannot read {scope.lock_path}: {exc}") from exc
    try:
        lock = ReviewerLock.model_validate_json(text)
    except ValidationError as exc:
        raise LockError(f"{scope.lock_path} is not a valid reviewer lock: {exc}") from exc
    # A lock is often committed, so it's untrusted input: every name becomes a path under the
    # reviewers dir (and a rename target), so reject anything that isn't a plain reviewer name
    # before `../../.git/hooks` or an absolute key can steer a restore outside it.
    for name, entry in lock.reviewers.items():
        for value in (name, entry.source_name):
            if value is not None and (
                not SAFE_REVIEWER_NAME.fullmatch(value) or value in RESERVED_REVIEWER_NAMES
            ):
                raise LockError(f"{scope.lock_path} has an invalid reviewer name {value!r}")
        # `path` is joined onto a checkout and `url` handed to git: keep the one relative and
        # inside, and the other on the transports `aeview add` itself records (never `ext::`).
        parts = PurePosixPath(entry.path).parts
        if entry.path.startswith("/") or ".." in parts or "\\" in entry.path:
            raise LockError(f"{scope.lock_path}: '{name}' has an unsafe path {entry.path!r}")
        if entry.source_type != "local" and not entry.url.startswith(_GIT_URL_PREFIXES):
            raise LockError(f"{scope.lock_path}: '{name}' has an unsupported url {entry.url!r}")
        # A local url is relative to the scope root only when `add` found it inside; `..` would
        # point a committed lock at the rest of the machine (absolute stays the explicit form).
        if (
            entry.source_type == "local"
            and not entry.url.startswith("/")
            and (".." in PurePosixPath(entry.url).parts or "\\" in entry.url)
        ):
            raise LockError(f"{scope.lock_path}: '{name}' has an unsafe local url {entry.url!r}")
    return lock


def write_lock(scope: Scope, lock: ReviewerLock) -> None:
    data = lock.model_dump(mode="json", exclude_none=True)
    data["reviewers"] = dict(sorted(data["reviewers"].items()))
    scope.aeview_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(scope.lock_path, json.dumps(data, indent=2) + "\n")


@contextmanager
def locked(scope: Scope) -> Iterator[None]:
    """Serialize mutations of one scope across processes. The flock is taken on the reviewers dir
    itself, so no `.lock` sidecar lands in a committed `.aeview/`."""
    scope.reviewers_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(scope.reviewers_dir, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # closing the fd releases the flock


def local_url_for_lock(path: Path, scope: Scope) -> str:
    """A local source's lock `url`: relative to the scope root when inside it (so a committed
    project lock stays portable), absolute otherwise."""
    try:
        return path.relative_to(scope.root).as_posix() or "."
    except ValueError:
        return str(path)


def local_path_from_lock(url: str, scope: Scope) -> Path:
    path = Path(url)
    return path if path.is_absolute() else scope.root / path
