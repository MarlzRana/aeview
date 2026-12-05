"""Per-PR review worktree for `aeview run --worktree`.

`--scope pr:<n>` takes its diff from `gh`, but reviewers read files from the tree they run in; a
detached worktree on the PR head gives them the PR's real files without touching the user's
checkout. One worktree per (repo, PR), reused and refreshed on every run, never deleted — so a
`resume` (which re-runs from the recorded cwd) still finds it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .config import aeview_home
from .process import run_sync
from .scope import ScopeError, repo_root

_COMMON_DIR = ("rev-parse", "--path-format=absolute", "--git-common-dir")


def worktrees_dir() -> Path:
    return aeview_home() / "worktrees"


def prepare_pr_worktree(cwd: Path, number: str) -> tuple[Path, str]:
    """Create or refresh `~/.aeview/worktrees/<repo>-pr-<n>` on PR #n's head; return its path and
    the checked-out commit."""
    root = repo_root(cwd)
    if root is None:
        raise ScopeError("--worktree needs to run inside a git repository")
    # A PR-private ref, not FETCH_HEAD: a concurrent fetch from this checkout (another PR's run)
    # would overwrite FETCH_HEAD between our fetch and the read of it.
    ref = f"refs/aeview/pr/{number}"
    fetch = run_sync(
        [
            "git",
            "fetch",
            "--quiet",
            "--no-recurse-submodules",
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
    common = Path(_git(_COMMON_DIR, root).strip()).resolve()
    wt = worktrees_dir() / f"{_repo_name(common)}-pr-{number}"
    if wt.exists():
        _require_own_worktree(wt, root, common)
        # The worktree is aeview-owned and reviewers are read-only, so anything local in it is
        # stray: --force so edits can't block the move, and clean so a leftover untracked
        # .aeviewignore or reviewer can't change the next run's config.
        _git(["checkout", "--quiet", "--force", "--detach", sha], wt)
        _git(["clean", "--quiet", "-ffdx"], wt)
    else:
        wt.parent.mkdir(parents=True, exist_ok=True)
        # --force replaces a registered-but-deleted copy of this path (and only it; `worktree prune`
        # would also forget the user's other missing worktrees, e.g. on an unmounted volume).
        _git(["worktree", "add", "--quiet", "--force", "--detach", str(wt), sha], root)
    return wt, sha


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
    # Checking out the PR must not act on its contents outside the sandbox. Hooks off: a relative
    # core.hooksPath resolves inside the worktree, so a post-checkout hook the PR author wrote would
    # run. No submodule recursion: it would clone whatever URLs the PR's .gitmodules names.
    res = run_sync(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "submodule.recurse=false", *args], cwd=cwd
    )
    if res.returncode != 0:
        raise ScopeError(res.stderr.strip() or f"git {' '.join(args)} failed")
    return res.stdout
