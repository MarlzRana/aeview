"""Per-PR review worktree for `aeview run --worktree`.

`--scope pr:<n>` takes its diff from `gh`, but reviewers read files from the tree they run in; a
detached worktree on the PR head gives them the PR's real files without touching the user's
checkout. One worktree per (repo, PR), reused and refreshed on every run, never deleted — so a
`resume` (which re-runs from the recorded cwd) still finds it.

Runs of the same PR share that one tree, so a run holds a lease on it (`<worktree>.lock`, beside
the tree so reviewers never see it and `git clean` never touches it) from before the refresh until
it exits: another run can't move the tree under it. The holder renews the lease on a heartbeat; a
lease that has expired (a hung or suspended holder) or whose holder process is gone is free. A run
that finds its lease taken over that way fails instead of saving or posting its review.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import secrets
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from pydantic import ValidationError

from .config import aeview_home
from .process import run_sync
from .runstore import now_iso, pid_alive
from .schema import WorktreeLeaseHolder
from .scope import ScopeError, repo_root

_COMMON_DIR = ("rev-parse", "--path-format=absolute", "--git-common-dir")
# Fetching and checking out the PR must not act on its contents outside the sandbox, or check out
# less than all of it. Hooks off: a relative core.hooksPath resolves inside the worktree (or the
# checkout aeview runs from), so a hook the PR author wrote would run. No submodule recursion: it
# would clone whatever URLs the PR's .gitmodules names. No LFS filters: the PR's .lfsconfig would
# point git-lfs at a server of the author's choosing (LFS files stay pointer files). No sparse
# checkout: a repo's sparse patterns would hide PR files from reviewers while the head check passes.
_SAFE_GIT = (
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "submodule.recurse=false",
    "-c",
    "filter.lfs.smudge=",
    "-c",
    "filter.lfs.process=",
    "-c",
    "filter.lfs.required=false",
    "-c",
    "core.sparseCheckout=false",
    "-c",
    "core.sparseCheckoutCone=false",
)
# Generous on purpose: a killed holder is taken over at once (its pid is gone), so expiry only
# bounds how long a hung-but-alive holder can block the PR; the heartbeat renews well within it.
LEASE_TTL_SECONDS = 600.0
_ACQUIRE_TRIES = 4  # x 50 ms: rides out a renewal, not a checkout


def worktrees_dir() -> Path:
    return aeview_home() / "worktrees"


def pr_worktree_path(cwd: Path, number: str) -> Path:
    """Where PR #n's worktree lives for the repo containing `cwd` (it may not exist yet)."""
    return _locate(cwd, number).wt


def prepare_pr_worktree(cwd: Path, number: str, lease: WorktreeLease) -> tuple[Path, str]:
    """Create or refresh `~/.aeview/worktrees/<repo>-pr-<n>` on PR #n's head under `lease` (this
    worktree's); return its path and the checked-out commit."""
    loc = _locate(cwd, number)
    root, wt = loc.root, loc.wt
    # A PR-private ref, not FETCH_HEAD: a concurrent fetch from this checkout (another PR's run)
    # would overwrite FETCH_HEAD between our fetch and the read of it.
    ref = f"refs/aeview/pr/{number}"
    # --no-write-fetch-head: FETCH_HEAD is the user's (a concurrent `git pull` merges it).
    fetch = run_sync(
        [
            "git",
            *_SAFE_GIT,
            "fetch",
            "--quiet",
            "--no-recurse-submodules",
            "--no-write-fetch-head",
            "origin",
            f"+pull/{number}/head:{ref}",
        ],
        cwd=root,
    )
    if fetch.returncode != 0:
        raise ScopeError(
            f"--worktree couldn't fetch PR #{number}'s head from origin "
            f"({fetch.stderr.strip() or 'git fetch failed'}). It assumes origin hosts the PR."
        )
    sha = _git(["rev-parse", f"{ref}^{{commit}}"], root).strip()
    with lease.fenced(sha):
        if wt.exists():
            _move_to(wt, sha, root=root, common=loc.common)
        else:
            wt.parent.mkdir(parents=True, exist_ok=True)
            # --force replaces a registered-but-deleted copy of this path (and only it; `worktree
            # prune` would also forget the user's other missing worktrees, e.g. on an unmounted
            # volume).
            _git(["worktree", "add", "--quiet", "--force", "--detach", str(wt), sha], root)
    return wt, sha


def repin_worktree(wt: Path, number: str, sha: str, lease: WorktreeLease) -> None:
    """Move PR #n's existing review worktree back to `sha` (a resume's reviewed commit, which a
    later run may have moved it off) under `lease` (this worktree's)."""
    # `wt` comes from run.json, which may be damaged: only ever reset aeview's own path for this
    # PR (the ownership check below can't tell one linked worktree of a repo from another).
    if wt.parent != worktrees_dir() or not wt.name.endswith(f"-pr-{number}"):
        raise ScopeError(f"{wt} isn't aeview's worktree for PR #{number}")
    res = run_sync(["git", *_COMMON_DIR], cwd=wt)
    if res.returncode != 0:
        raise ScopeError(f"{wt} isn't a git worktree any more; re-run the review instead")
    with lease.fenced(sha):
        _move_to(wt, sha, root=wt, common=Path(res.stdout.strip()).resolve())


# --- the lease ---------------------------------------------------------------------------


class WorktreeBusyError(ScopeError):
    pass


@dataclass(slots=True)
class WorktreeLease:
    """A held lease on one review worktree (from `acquire_lease`), renewed by a daemon thread until
    `release()` or the end of a `with` block. `lost` means it lapsed mid-run (a stalled heartbeat,
    so another run may have taken the tree over)."""

    path: Path
    holder: WorktreeLeaseHolder
    lost: bool = False
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def __post_init__(self) -> None:
        self._thread = threading.Thread(
            target=self._heartbeat, name=f"aeview-lease-{self.path.stem}", daemon=True
        )
        self._thread.start()

    def __enter__(self) -> WorktreeLease:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    @contextlib.contextmanager
    def fenced(self, head_sha: str) -> Iterator[None]:
        """Run a change to the tree under the lease file's flock, only while the lease is still
        ours: a run that stalled past expiry must not move the tree under the run that took over.
        Records `head_sha` as what the holder is now reviewing."""
        with _locked(self.path) as fh:
            if not self._is_ours(_read(fh)):
                self._lose()
                raise WorktreeBusyError(
                    "this run stalled past its worktree lease and another run took it over; re-run"
                )
            yield
            self.holder.head_sha = head_sha
            self._extend(fh)

    def still_held(self) -> bool:
        """Whether the lease is still ours now (read under the flock, not just the heartbeat's last
        word): a stalled run checks this before saving or posting what its reviewers found."""
        with _locked(self.path) as fh:
            if not self.lost and self._is_ours(_read(fh)):
                return True
        self._lose()
        return False

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()  # so a renewal in flight can't misread the cleared file as a loss
        with _locked(self.path) as fh:
            if self._is_ours(_read(fh)):
                _write(fh, None)

    def _heartbeat(self) -> None:
        while not self._stop.wait(LEASE_TTL_SECONDS / 3):
            try:
                with _locked(self.path) as fh:
                    if self._stop.is_set():
                        return
                    if not self._is_ours(_read(fh)):
                        self._lose()
                        return
                    self._extend(fh)
            except OSError:
                self._lose()  # can't renew, so the lease will lapse: say so rather than go quiet
                return

    def _extend(self, fh: IO[str]) -> None:
        self.holder.expires_at = time.time() + LEASE_TTL_SECONDS
        _write(fh, self.holder)

    def _lose(self) -> None:
        self.lost = True
        self._stop.set()

    def _is_ours(self, current: WorktreeLeaseHolder | None) -> bool:
        return current is not None and current.token == self.holder.token


def acquire_lease(wt: Path, number: str, run_id: str | None) -> WorktreeLease:
    """Take PR #n's worktree lease, or raise WorktreeBusyError naming the live holder."""
    path = wt.with_name(f"{wt.name}.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    holder = WorktreeLeaseHolder(
        run_id=run_id,
        pid=os.getpid(),
        started_at=now_iso(),
        expires_at=time.time() + LEASE_TTL_SECONDS,
        token=secrets.token_hex(8),
    )
    # Non-blocking, so a second run says the tree is busy rather than hang through the holder's
    # whole (possibly long) checkout; retried briefly so the holder's momentary renewal lock
    # doesn't read as a checkout.
    for _ in range(_ACQUIRE_TRIES):
        if _claim(path, number, holder):
            return WorktreeLease(path, holder)
        time.sleep(0.05)
    raise WorktreeBusyError(
        f"PR #{number}'s worktree is being checked out by another aeview right now; "
        "wait for it to finish, then re-run"
    )


def _claim(path: Path, number: str, holder: WorktreeLeaseHolder) -> bool:
    """Write `holder` as the lease's holder unless a live one has it (WorktreeBusyError); False if
    the lease file's flock is held right now."""
    try:
        with _locked(path, block=False) as fh:
            current = _read(fh)
            if current is not None and current.expires_at > time.time() and pid_alive(current.pid):
                raise WorktreeBusyError(_busy_message(number, current))
            _write(fh, holder)
    except BlockingIOError:
        return False
    return True


def _busy_message(number: str, holder: WorktreeLeaseHolder) -> str:
    what = f"reviewing {holder.head_sha[:12]}" if holder.head_sha else "preparing it"
    if holder.run_id:
        return (
            f"PR #{number}'s worktree is in use by run {holder.run_id[:8]} (pid {holder.pid}, "
            f"{what}); wait with `aeview status {holder.run_id} --wait`, then re-run"
        )
    return (
        f"PR #{number}'s worktree is in use by another aeview (pid {holder.pid}, {what}); "
        "wait for it to finish, then re-run"
    )


@contextlib.contextmanager
def _locked(path: Path, block: bool = True) -> Iterator[IO[str]]:
    # Every read and write of the lease happens under this flock, so the in-place rewrite can't be
    # read half-written. A write torn by SIGKILL parses as no lease, which is right for a dead
    # holder. The file is never unlinked (that would race the flock on a replaced inode).
    with path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX if block else fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield fh
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _read(fh: IO[str]) -> WorktreeLeaseHolder | None:
    fh.seek(0)
    try:
        return WorktreeLeaseHolder.model_validate_json(fh.read())
    except ValidationError:
        return None  # empty (released), torn, or foreign: no live holder


def _write(fh: IO[str], holder: WorktreeLeaseHolder | None) -> None:
    fh.seek(0)
    fh.truncate()
    if holder is not None:
        fh.write(holder.model_dump_json())
    fh.flush()


# --- git ---------------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class _Located:
    root: Path  # the toplevel of the checkout aeview was run from
    common: Path  # the repo's shared git dir
    wt: Path  # PR #n's review worktree


def _locate(cwd: Path, number: str) -> _Located:
    root = repo_root(cwd)
    if root is None:
        raise ScopeError("--worktree needs to run inside a git repository")
    common = Path(_git(_COMMON_DIR, root).strip()).resolve()
    return _Located(root, common, worktrees_dir() / f"{_repo_name(common)}-pr-{number}")


def _move_to(wt: Path, sha: str, *, root: Path, common: Path) -> None:
    _require_own_worktree(wt, root, common)
    # The worktree is aeview-owned and reviewers are read-only, so anything local in it is stray:
    # --force so edits can't block the move, and clean so a leftover untracked .aeviewignore or
    # reviewer can't change the next run's config.
    _git(["checkout", "--quiet", "--force", "--detach", sha], wt)
    _git(["clean", "--quiet", "-ffdx"], wt)


def _repo_name(common: Path) -> str:
    # Named from the shared git dir, not the toplevel: run from any linked worktree of the repo, the
    # toplevel is that worktree's dir, which would split one PR across several review worktrees.
    return common.parent.name if common.name == ".git" else common.name.removesuffix(".git")


def _require_own_worktree(wt: Path, root: Path, common: Path) -> None:
    # About to `checkout --force` here, so wt must be a linked worktree of this repo rooted exactly
    # at wt: not a same-named clone of another repo (the path is keyed on the repo's name), not a
    # symlink to or folder inside the user's checkout, whose edits the checkout would discard.
    error = ScopeError(
        f"{wt} exists but isn't a worktree of {root}; remove it and re-run with --worktree"
    )
    res = run_sync(["git", *_COMMON_DIR, "--git-dir", "--show-toplevel"], cwd=wt)
    paths = [Path(line).resolve() for line in res.stdout.splitlines()]
    if wt.is_symlink() or res.returncode != 0 or len(paths) != 3:
        raise error
    wt_common, git_dir, toplevel = paths
    # git_dir == common means the repo's main checkout, not a linked worktree.
    if wt_common != common or git_dir == common or toplevel != wt.resolve():
        raise error


def _git(args: Sequence[str], cwd: Path) -> str:
    res = run_sync(["git", *_SAFE_GIT, *args], cwd=cwd)
    if res.returncode != 0:
        raise ScopeError(res.stderr.strip() or f"git {' '.join(args)} failed")
    return res.stdout
