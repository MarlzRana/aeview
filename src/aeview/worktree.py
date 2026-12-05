"""Per-PR review worktree for `aeview run --worktree`.

`--scope pr:<n>` takes its diff from `gh`, but reviewers read files from the tree they run in; a
detached worktree on the PR head gives them the PR's real files without touching the user's
checkout. One worktree per (repo, PR), reused and refreshed on every run, never deleted — so a
`resume` (which re-runs from the recorded cwd) still finds it.

Runs of the same PR share that one tree, so a run holds an exclusive lock on it
(`<worktree>.lock`, beside the tree so reviewers never see it and `git clean` never touches it)
from before the refresh until it exits: another run can't move the tree under it. It's an OS file
lock, so the kernel drops it whenever the holder's process ends, however it ends — it can't go
stale.
"""

from __future__ import annotations

import fcntl
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from pydantic import ValidationError

from .config import aeview_home
from .process import run_sync
from .runstore import now_iso
from .schema import WorktreeLockHolder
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


def worktrees_dir() -> Path:
    return aeview_home() / "worktrees"


def pr_worktree_path(cwd: Path, number: str) -> Path:
    """Where PR #n's worktree lives for the repo containing `cwd` (it may not exist yet)."""
    return _locate(cwd, number).wt


def prepare_pr_worktree(cwd: Path, number: str, lock: WorktreeLock) -> tuple[Path, str]:
    """Create or refresh `~/.aeview/worktrees/<repo>-pr-<n>` on PR #n's head, holding `lock` (this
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
    if wt.exists():
        _move_to(wt, sha, root=root, common=loc.common)
    else:
        wt.parent.mkdir(parents=True, exist_ok=True)
        # --force replaces a registered-but-deleted copy of this path (and only it; `worktree
        # prune` would also forget the user's other missing worktrees, e.g. on an unmounted volume).
        _git(["worktree", "add", "--quiet", "--force", "--detach", str(wt), sha], root)
    lock.set_head(sha)
    return wt, sha


def repin_worktree(wt: Path, number: str, sha: str, lock: WorktreeLock) -> None:
    """Move PR #n's existing review worktree back to `sha` (a resume's reviewed commit, which a
    later run may have moved it off), holding `lock` (this worktree's)."""
    # `wt` comes from run.json, which may be damaged: only ever reset aeview's own path for this
    # PR (the ownership check below can't tell one linked worktree of a repo from another).
    if wt.parent != worktrees_dir() or not wt.name.endswith(f"-pr-{number}"):
        raise ScopeError(f"{wt} isn't aeview's worktree for PR #{number}")
    res = run_sync(["git", *_COMMON_DIR], cwd=wt)
    if res.returncode != 0:
        raise ScopeError(f"{wt} isn't a git worktree any more; re-run the review instead")
    _move_to(wt, sha, root=wt, common=Path(res.stdout.strip()).resolve())
    lock.set_head(sha)


# --- the lock ----------------------------------------------------------------------------


class WorktreeBusyError(ScopeError):
    pass


@dataclass(slots=True)
class WorktreeLock:
    """A held exclusive lock on one review worktree (from `acquire_lock`), until `release()` or the
    end of a `with` block. The file also says who holds it, for a second run's error message."""

    holder: WorktreeLockHolder
    _fh: IO[str]

    def set_head(self, sha: str) -> None:
        self.holder.head_sha = sha
        self._record()

    def _record(self) -> None:
        self._fh.seek(0)
        self._fh.truncate()
        self._fh.write(self.holder.model_dump_json())
        self._fh.flush()

    def release(self) -> None:
        if not self._fh.closed:
            self._fh.close()  # closing the file drops the flock

    def __enter__(self) -> WorktreeLock:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def acquire_lock(wt: Path, number: str, run_id: str | None) -> WorktreeLock:
    """Take PR #n's worktree lock, or raise WorktreeBusyError naming the run that holds it. Never
    waits: a second run says the tree is busy rather than hang until the first finishes."""
    path = wt.with_name(f"{wt.name}.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never unlinked: a holder locks the inode it opened, so replacing the file would let a second
    # run lock a different inode at the same path. Not inherited by harness subprocesses (Python
    # opens files non-inheritable), so it can't outlive this process.
    fh = path.open("a+", encoding="utf-8", errors="replace")  # a garbled file is still busy
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        fh.seek(0)
        current = fh.read()
        fh.close()
        raise WorktreeBusyError(_busy_message(number, current)) from exc
    lock = WorktreeLock(
        WorktreeLockHolder(run_id=run_id, pid=os.getpid(), started_at=now_iso()), fh
    )
    lock._record()
    return lock


def _busy_message(number: str, recorded: str) -> str:
    try:
        holder = WorktreeLockHolder.model_validate_json(recorded)
    except ValidationError:  # caught mid-write: still busy, just unnamed
        return f"PR #{number}'s worktree is in use by another aeview; wait for it, then re-run"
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
