from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from aeview import worktree
from aeview.cli import app
from aeview.config import runs_dir
from aeview.runstore import RunStore
from aeview.schema import WorktreeLeaseHolder
from aeview.scope import ScopeError
from aeview.worktree import (
    WorktreeBusyError,
    acquire_lease,
    pr_worktree_path,
    prepare_pr_worktree,
    worktrees_dir,
)
from conftest import commit, git, make_reviewer


@pytest.fixture
def pr_repo(git_repo, tmp_path):
    """`git_repo` on main with a bare origin that carries PR #7 as `refs/pull/7/head`, whose commit
    adds pr_file.py and a `pronly` reviewer that main doesn't have."""
    remote = tmp_path / "remote.git"
    git(git_repo, "init", "-q", "--bare", str(remote))
    git(git_repo, "remote", "add", "origin", str(remote))
    git(git_repo, "checkout", "-q", "-b", "pr")
    make_reviewer(git_repo, "pronly")
    git(git_repo, "add", ".aeview")
    commit(git_repo, "pr_file.py", "x = 1\n", "pr change")
    push_pr_head(git_repo)
    git(git_repo, "checkout", "-q", "main")
    return git_repo


def push_pr_head(repo: Path) -> str:
    git(repo, "push", "-q", "--force", "origin", "HEAD:refs/pull/7/head")
    return git(repo, "rev-parse", "HEAD").strip()


def prepare(cwd: Path, number: str) -> tuple[Path, str]:
    with acquire_lease(pr_worktree_path(cwd, number), number, None) as lease:
        return prepare_pr_worktree(cwd, number, lease)


def wt_head(wt: Path) -> str:
    return git(wt, "rev-parse", "HEAD").strip()


def test_creates_a_detached_worktree_on_the_pr_head(aeview_home, pr_repo):
    wt, sha = prepare(pr_repo, "7")
    assert wt == worktrees_dir() / "repo-pr-7"
    assert wt_head(wt) == sha == git(pr_repo, "rev-parse", "pr").strip()
    assert git(pr_repo, "rev-parse", "refs/aeview/pr/7").strip() == sha  # pinned, not FETCH_HEAD
    assert (wt / "pr_file.py").read_text() == "x = 1\n"
    assert git(wt, "rev-parse", "--abbrev-ref", "HEAD").strip() == "HEAD"  # detached, no branch
    assert not (pr_repo / "pr_file.py").exists()  # the user's checkout is untouched


def test_works_from_a_subdirectory(aeview_home, pr_repo):
    sub = pr_repo / "sub"
    sub.mkdir()
    wt, _ = prepare(sub, "7")
    assert wt == worktrees_dir() / "repo-pr-7"


def test_linked_worktrees_of_one_repo_share_the_pr_worktree(aeview_home, pr_repo, tmp_path):
    linked = tmp_path / "linked-checkout"
    git(pr_repo, "worktree", "add", "-q", "--detach", str(linked))
    wt, _ = prepare(linked, "7")
    assert wt == worktrees_dir() / "repo-pr-7"  # named for the repo, not the linked dir
    assert prepare(pr_repo, "7")[0] == wt


def test_a_bare_clone_names_the_worktree_without_its_git_suffix(aeview_home, pr_repo, tmp_path):
    bare = tmp_path / "proj.git"
    git(tmp_path, "clone", "-q", "--bare", str(pr_repo), str(bare))
    git(bare, "remote", "set-url", "origin", git(pr_repo, "remote", "get-url", "origin").strip())
    linked = tmp_path / "proj-main"
    git(bare, "worktree", "add", "-q", "--detach", str(linked), "main")
    wt, _ = prepare(linked, "7")
    assert wt == worktrees_dir() / "proj-pr-7"


def test_rerun_reuses_and_refreshes_the_worktree(aeview_home, pr_repo):
    wt, first = prepare(pr_repo, "7")
    (wt / "pr_file.py").write_text("stray edit\n")
    (wt / ".aeviewignore").write_text("*\n")  # untracked: would silently ignore the whole PR
    git(pr_repo, "checkout", "-q", "pr")
    second = commit(pr_repo, "pr_file.py", "x = 2\n", "pr push")
    push_pr_head(pr_repo)
    git(pr_repo, "checkout", "-q", "main")

    again, sha = prepare(pr_repo, "7")
    assert again == wt and sha == second != first
    assert wt_head(wt) == second
    assert (wt / "pr_file.py").read_text() == "x = 2\n"  # the stray edit didn't block the refresh
    assert not (wt / ".aeviewignore").exists()


def test_rerun_follows_a_force_pushed_pr_head(aeview_home, pr_repo):
    wt, first = prepare(pr_repo, "7")
    git(pr_repo, "checkout", "-q", "pr")
    git(pr_repo, "reset", "-q", "--hard", "main")
    rewritten = commit(pr_repo, "pr_file.py", "rewritten\n", "rebased pr")
    push_pr_head(pr_repo)
    git(pr_repo, "checkout", "-q", "main")

    _, sha = prepare(pr_repo, "7")
    assert sha == rewritten != first and wt_head(wt) == rewritten


def test_fetch_runs_no_hooks_and_leaves_fetch_head_alone(aeview_home, pr_repo, tmp_path):
    marker = tmp_path / "hook-ran"
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / "reference-transaction").write_text(f"#!/bin/sh\ntouch {marker}\n")
    (hooks / "reference-transaction").chmod(0o755)
    git(pr_repo, "config", "core.hooksPath", str(hooks))
    fetch_head = pr_repo / ".git" / "FETCH_HEAD"
    fetch_head.write_text("the user's own fetch\n")
    prepare(pr_repo, "7")
    assert not marker.exists()
    assert fetch_head.read_text() == "the user's own fetch\n"  # a `git pull` here merges this


def test_checkout_runs_no_lfs_filter(aeview_home, pr_repo, tmp_path):
    # Stands in for git-lfs: any smudge filter must stay off, so the PR's .lfsconfig can't steer it.
    marker = tmp_path / "smudged"
    git(pr_repo, "config", "filter.lfs.smudge", f"sh -c 'touch {marker}; cat'")
    git(pr_repo, "config", "filter.lfs.clean", "cat")
    git(pr_repo, "config", "filter.lfs.required", "true")
    git(pr_repo, "checkout", "-q", "pr")
    (pr_repo / ".gitattributes").write_text("*.bin filter=lfs\n")
    (pr_repo / "asset.bin").write_text("pointer\n")
    git(pr_repo, "add", ".gitattributes", "asset.bin")
    git(pr_repo, "commit", "-q", "-m", "lfs asset")
    push_pr_head(pr_repo)
    git(pr_repo, "checkout", "-q", "main")
    marker.unlink(missing_ok=True)  # the checkout back to main may have smudged too

    wt, _ = prepare(pr_repo, "7")
    assert (wt / "asset.bin").read_text() == "pointer\n"
    assert not marker.exists()


def test_checkout_runs_no_lfs_process_filter(aeview_home, pr_repo, tmp_path):
    # git-lfs converts through its long-running process filter, not smudge: that must stay off too.
    marker = tmp_path / "processed"
    git(pr_repo, "checkout", "-q", "pr")
    (pr_repo / ".gitattributes").write_text("*.bin filter=lfs\n")
    (pr_repo / "asset.bin").write_text("pointer\n")
    git(pr_repo, "add", ".gitattributes", "asset.bin")
    git(pr_repo, "commit", "-q", "-m", "lfs asset")
    push_pr_head(pr_repo)
    git(pr_repo, "checkout", "-q", "main")
    git(pr_repo, "config", "filter.lfs.process", f"sh -c 'touch {marker}; exit 1'")

    wt, _ = prepare(pr_repo, "7")
    assert (wt / "asset.bin").read_text() == "pointer\n"
    assert not marker.exists()


def test_checkout_ignores_the_repos_sparse_patterns(aeview_home, pr_repo):
    git(pr_repo, "sparse-checkout", "set", "--no-cone", "/app.py")
    wt, _ = prepare(pr_repo, "7")
    assert (wt / "pr_file.py").exists()  # reviewers see every PR file


def test_checkout_never_runs_hooks_from_the_pr(aeview_home, pr_repo, tmp_path):
    # With a relative hooksPath, git would look for hooks in the new worktree — the PR's files.
    marker = tmp_path / "hook-ran"
    git(pr_repo, "config", "core.hooksPath", ".githooks")
    git(pr_repo, "checkout", "-q", "pr")
    hook = pr_repo / ".githooks" / "post-checkout"
    hook.parent.mkdir()
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n")
    hook.chmod(0o755)
    git(pr_repo, "add", ".githooks")
    git(pr_repo, "commit", "-q", "-m", "add hook")
    push_pr_head(pr_repo)
    git(pr_repo, "checkout", "-q", "main")

    wt, _ = prepare(pr_repo, "7")
    prepare(pr_repo, "7")  # the refresh path checks out too
    assert (wt / ".githooks" / "post-checkout").exists()
    assert not marker.exists()


def test_refresh_never_recurses_into_the_prs_submodules(aeview_home, pr_repo, tmp_path):
    # With submodule.recurse on, refreshing onto the PR would clone whatever its .gitmodules names.
    sub = tmp_path / "sub-remote"
    git(tmp_path, "init", "-q", "-b", "main", str(sub))
    commit(sub, "planted.txt", "x\n", "init")
    git(pr_repo, "config", "submodule.recurse", "true")
    git(pr_repo, "config", "protocol.file.allow", "always")
    prepare(pr_repo, "7")
    git(pr_repo, "checkout", "-q", "pr")
    git(pr_repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(sub), "vendor")
    git(pr_repo, "commit", "-q", "-m", "add submodule")
    push_pr_head(pr_repo)
    git(pr_repo, "checkout", "-q", "main")

    wt, _ = prepare(pr_repo, "7")
    assert not (wt / "vendor" / "planted.txt").exists()


def test_recreates_a_worktree_deleted_out_from_under_git(aeview_home, pr_repo):
    wt, sha = prepare(pr_repo, "7")
    shutil.rmtree(wt)  # still registered with git, but gone
    again, again_sha = prepare(pr_repo, "7")
    assert again == wt and again_sha == sha and wt_head(wt) == sha


def test_leaves_the_users_other_missing_worktrees_registered(aeview_home, pr_repo, tmp_path):
    away = tmp_path / "on-unmounted-volume"
    git(pr_repo, "worktree", "add", "-q", "--detach", str(away))
    shutil.rmtree(away)
    prepare(pr_repo, "7")
    assert str(away) in git(pr_repo, "worktree", "list")


def test_unknown_pr_fails_with_the_origin_assumption(aeview_home, pr_repo):
    with pytest.raises(ScopeError, match="couldn't fetch PR #8's head from origin"):
        prepare(pr_repo, "8")


def test_refuses_a_same_named_dir_from_another_repo(aeview_home, pr_repo, tmp_path):
    other = tmp_path / "other"
    git(tmp_path, "init", "-q", str(other))
    worktrees_dir().mkdir(parents=True)
    shutil.move(other, worktrees_dir() / "repo-pr-7")
    with pytest.raises(ScopeError, match="isn't a worktree of"):
        prepare(pr_repo, "7")


def test_refuses_a_plain_dir_at_the_worktree_path(aeview_home, pr_repo):
    (worktrees_dir() / "repo-pr-7").mkdir(parents=True)
    with pytest.raises(ScopeError, match="isn't a worktree of"):
        prepare(pr_repo, "7")


def test_never_force_checks_out_the_users_checkout(aeview_home, pr_repo):
    # A symlink to the user's checkout shares its git dir; checkout --force there would wipe edits.
    (pr_repo / "app.py").write_text("unsaved work\n")
    worktrees_dir().mkdir(parents=True)
    (worktrees_dir() / "repo-pr-7").symlink_to(pr_repo)
    with pytest.raises(ScopeError, match="isn't a worktree of"):
        prepare(pr_repo, "7")
    assert (pr_repo / "app.py").read_text() == "unsaved work\n"


def test_never_force_checks_out_a_repo_containing_the_worktrees_dir(aeview_home, tmp_path):
    # E.g. a dotfiles repo at ~: the worktree path is a plain folder inside the same repo.
    home = aeview_home.parent
    git(home, "init", "-q", "-b", "main")
    commit(home, "dotfile", "keep\n", "init")
    git(home, "remote", "add", "origin", str(home))
    git(home, "update-ref", "refs/pull/7/head", "HEAD")
    (home / "dotfile").write_text("unsaved work\n")
    (worktrees_dir() / "home-pr-7").mkdir(parents=True)
    with pytest.raises(ScopeError, match="isn't a worktree of"):
        prepare(home, "7")
    assert (home / "dotfile").read_text() == "unsaved work\n"


def test_outside_a_repo_errors(aeview_home, tmp_path):
    with pytest.raises(ScopeError, match="inside a git repository"):
        prepare(tmp_path, "7")


# --- aeview run --worktree --------------------------------------------------------------


@pytest.mark.parametrize("scope", ["pr", "working-tree", "branch", "pr:abc", "pr:١٢"])
def test_run_worktree_needs_an_explicit_pr_number(aeview_home, pr_repo, monkeypatch, scope):
    monkeypatch.chdir(pr_repo)
    result = CliRunner().invoke(app, ["run", "--scope", scope, "--worktree", "--dry-run"])
    assert result.exit_code == 2
    assert "--worktree needs an explicit PR number" in result.stderr
    assert not worktrees_dir().exists()


def test_run_worktree_dry_run_resolves_reviewers_from_the_pr(
    aeview_home, pr_repo, stub_gh, monkeypatch
):
    # `pronly` exists only on the PR head, so resolving it proves the run moved into the worktree.
    monkeypatch.chdir(pr_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr:7", "--worktree", "--reviewers", "pronly", "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    wt = worktrees_dir() / "repo-pr-7"
    assert f"reviewing PR #7 from worktree {wt}" in result.stderr
    assert "pronly" in result.stdout
    assert (wt / "pr_file.py").exists()


def test_run_worktree_ignores_the_users_checkout_config(aeview_home, pr_repo, stub_gh, monkeypatch):
    # A reviewer only in the user's checkout doesn't apply, and the PR's .aeviewignore does.
    make_reviewer(pr_repo, "mainonly")
    monkeypatch.chdir(pr_repo)
    args = ["run", "--scope", "pr:7", "--worktree", "--reviewers", "all", "--dry-run"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "pronly" in result.stdout and "mainonly" not in result.stdout

    git(pr_repo, "checkout", "-q", "pr")
    (pr_repo / ".aeviewignore").write_text("pr_file.py\n")  # the stub diff's only file
    git(pr_repo, "add", ".aeviewignore")
    git(pr_repo, "commit", "-q", "-m", "ignore pr_file")
    push_pr_head(pr_repo)
    git(pr_repo, "checkout", "-q", "main")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "all changes matched .aeviewignore" in result.stderr


def test_run_worktree_runs_the_harnesses_in_the_worktree(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch
):
    from aeview.harness import claude_code

    cwds: list[str] = []
    real_query = claude_code.query

    def query(*, prompt, options, transport=None):
        cwds.append(str(options.cwd))
        return real_query(prompt=prompt, options=options, transport=transport)

    monkeypatch.setattr(claude_code, "query", query)
    monkeypatch.setenv("AEVIEW_GH_HEAD_SHA", git(pr_repo, "rev-parse", "pr").strip())
    monkeypatch.chdir(pr_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr:7", "--worktree", "--reviewers", "default", "--json"]
    )
    assert result.exit_code == 1, result.output  # the stub plants a finding
    wt = worktrees_dir() / "repo-pr-7"
    assert cwds and set(cwds) == {str(wt)}  # the process cwd stays the user's checkout
    manifest = RunStore(json.loads(result.stdout)["run_id"]).read_manifest()
    assert manifest.cwd == wt and manifest.invocation.worktree  # resume re-runs from here


def test_run_worktree_posts_when_the_pr_head_matches(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    monkeypatch.setenv("AEVIEW_GH_HEAD_SHA", git(pr_repo, "rev-parse", "pr").strip())
    cap = tmp_path / "review.json"
    monkeypatch.setenv("AEVIEW_GH_CAPTURE", str(cap))
    monkeypatch.chdir(pr_repo)
    result = CliRunner().invoke(
        app,
        ["run", "--scope", "pr:7", "--worktree", "--reviewers", "default", "--post-comments"],
    )
    assert result.exit_code == 1, result.output  # the stub plants a finding
    assert json.loads(cap.read_text())["commit_id"] == git(pr_repo, "rev-parse", "pr").strip()


@pytest.mark.parametrize("post", [True, False])
def test_run_worktree_refuses_when_the_pr_head_moved(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch, tmp_path, post
):
    # The stub's PR head (deadbeefcafe) differs from the fetched one, as after a push mid-setup:
    # reviewers would read other files than the diff, so stop before any review or post.
    gh_log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(gh_log))
    monkeypatch.chdir(pr_repo)
    args = ["run", "--scope", "pr:7", "--worktree", "--reviewers", "default"]
    result = CliRunner().invoke(app, args + (["--post-comments"] if post else []))
    assert result.exit_code == 2
    assert "PR #7's head on GitHub (deadbeefcafe) isn't the commit fetched" in result.stderr
    assert not gh_log.exists()  # no `gh api` call: neither progress comment nor review
    assert not any(runs_dir().iterdir())
    assert lock_path().read_text() == ""  # released on the error exit too


def test_run_worktree_refuses_an_unconfirmed_pr_head(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch
):
    # `gh pr view` failing leaves the diff unpinned: say so, rather than blame a push race.
    monkeypatch.setenv("AEVIEW_GH_NO_PR", "1")
    monkeypatch.chdir(pr_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr:7", "--worktree", "--reviewers", "default"]
    )
    assert result.exit_code == 2
    assert "couldn't confirm PR #7's head with gh" in result.stderr
    assert not any(runs_dir().iterdir())
    assert lock_path().read_text() == ""  # released on the error exit too


def test_run_worktree_normalizes_the_pr_number(aeview_home, pr_repo, stub_gh, monkeypatch):
    monkeypatch.chdir(pr_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr:007", "--worktree", "--reviewers", "default", "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert [p.name for p in worktrees_dir().iterdir() if p.is_dir()] == ["repo-pr-7"]


def test_run_worktree_waits_for_a_push_from_the_users_checkout(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch
):
    # The push wait needs the user's branch, so it must run from the original checkout, before the
    # fetch — inside the detached worktree it could never fire.
    from aeview import cli

    seen: list[Path] = []

    def await_push(cwd, value):
        seen.append(cwd)
        assert not worktrees_dir().exists()  # before the worktree fetch
        return "local HEAD has 1 commit(s) not pushed to the PR"

    monkeypatch.setattr(cli, "await_push_and_notice", await_push)
    monkeypatch.setenv("AEVIEW_GH_HEAD_SHA", git(pr_repo, "rev-parse", "pr").strip())
    monkeypatch.chdir(pr_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr:7", "--worktree", "--reviewers", "default"]
    )
    assert result.exit_code == 1, result.output
    assert seen == [pr_repo]
    assert "local HEAD has 1 commit(s) not pushed to the PR" in result.stderr


def test_resume_of_a_worktree_run_reruns_from_the_worktree(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch
):
    from aeview.harness import claude_code
    from aeview.runstore import RunStore

    monkeypatch.setenv("AEVIEW_GH_HEAD_SHA", git(pr_repo, "rev-parse", "pr").strip())
    monkeypatch.chdir(pr_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr:7", "--worktree", "--reviewers", "default", "--json"]
    )
    store = RunStore(json.loads(result.stdout)["run_id"])
    [review] = store.read_reviews()
    review.status = "failed"
    store.write_review(review)

    cwds: list[str] = []
    real_query = claude_code.query

    def query(*, prompt, options, transport=None):
        cwds.append(str(options.cwd))
        return real_query(prompt=prompt, options=options, transport=transport)

    monkeypatch.setattr(claude_code, "query", query)
    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert resumed.exit_code == 1, resumed.output
    assert cwds and set(cwds) == {str(worktrees_dir() / "repo-pr-7")}


# --- the worktree lease -------------------------------------------------------------------


def lock_path() -> Path:
    return worktrees_dir() / "repo-pr-7.lock"


def plant_lease(
    *,
    pid: int,
    expires_in: float,
    run_id: str | None = "a" * 36,
    head_sha: str | None = "b" * 40,
) -> None:
    lock_path().parent.mkdir(parents=True, exist_ok=True)
    holder = WorktreeLeaseHolder(
        run_id=run_id,
        pid=pid,
        head_sha=head_sha,
        started_at="2026-12-05T00:00:00Z",
        expires_at=time.time() + expires_in,
        token="someone-else",
    )
    lock_path().write_text(holder.model_dump_json())


def dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def run_worktree(*extra: str):
    return CliRunner().invoke(
        app, ["run", "--scope", "pr:7", "--worktree", "--reviewers", "default", *extra]
    )


def test_the_lease_lives_beside_the_worktree_and_is_released(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch
):
    monkeypatch.setenv("AEVIEW_GH_HEAD_SHA", git(pr_repo, "rev-parse", "pr").strip())
    monkeypatch.chdir(pr_repo)
    result = run_worktree("--json")
    assert result.exit_code == 1, result.output
    wt = worktrees_dir() / "repo-pr-7"
    assert git(wt, "status", "--porcelain", "--ignored") == ""  # reviewers never see the lease
    assert lock_path().exists() and lock_path().read_text() == ""  # released, file kept


def test_a_live_lease_refuses_a_second_run_of_the_pr(aeview_home, pr_repo, stub_gh, monkeypatch):
    plant_lease(pid=os.getppid(), expires_in=60)
    monkeypatch.chdir(pr_repo)
    result = run_worktree("--dry-run")
    assert result.exit_code == 2
    assert (
        "PR #7's worktree is in use by run aaaaaaaa (pid "
        f"{os.getppid()}, reviewing bbbbbbbbbbbb); wait with `aeview status {'a' * 36} --wait`"
    ) in result.stderr
    assert not (worktrees_dir() / "repo-pr-7").exists()  # the holder's tree was never touched


def test_a_dry_runs_lease_names_no_run(aeview_home, pr_repo, stub_gh, monkeypatch):
    plant_lease(pid=os.getppid(), expires_in=60, run_id=None, head_sha=None)
    monkeypatch.chdir(pr_repo)
    result = run_worktree("--dry-run")
    assert result.exit_code == 2
    assert f"in use by another aeview (pid {os.getppid()}, preparing it)" in result.stderr


def test_a_tree_mid_checkout_reads_busy_without_waiting(aeview_home, pr_repo):
    lease = acquire_lease(worktrees_dir() / "repo-pr-7", "7", None)
    with lease.fenced("c" * 40):  # the holder is moving the tree right now
        started = time.monotonic()
        with pytest.raises(WorktreeBusyError, match="being checked out by another aeview"):
            acquire_lease(worktrees_dir() / "repo-pr-7", "7", None)
        assert time.monotonic() - started < 1
    lease.release()


def test_a_momentary_renewal_lock_isnt_read_as_busy(aeview_home):
    # The holder's heartbeat takes the lease file's flock for a moment every renewal.
    import fcntl
    import threading

    lock_path().parent.mkdir(parents=True)
    fh = lock_path().open("a+")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    threading.Timer(0.06, lambda: fcntl.flock(fh.fileno(), fcntl.LOCK_UN)).start()
    try:
        acquire_lease(worktrees_dir() / "repo-pr-7", "7", None).release()
    finally:
        fh.close()


def test_a_torn_lease_file_is_taken_over(aeview_home):
    lock_path().parent.mkdir(parents=True)
    lock_path().write_text('{"run_id": "a')  # a write cut short by SIGKILL
    acquire_lease(worktrees_dir() / "repo-pr-7", "7", None).release()


def test_run_worktree_fetch_failure_exits_cleanly(aeview_home, pr_repo, stub_gh, monkeypatch):
    monkeypatch.chdir(pr_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr:8", "--worktree", "--reviewers", "default"]
    )
    assert result.exit_code == 2
    assert "couldn't fetch PR #8's head from origin" in result.stderr
    assert not any(runs_dir().iterdir())
    assert (worktrees_dir() / "repo-pr-8.lock").read_text() == ""


@pytest.mark.parametrize(
    ("pid", "expires_in"),
    [(os.getppid(), -1), (None, 60)],
    ids=["expired-but-alive", "holder-dead"],
)
def test_an_expired_or_orphaned_lease_is_taken_over(
    aeview_home, pr_repo, stub_gh, monkeypatch, pid, expires_in
):
    plant_lease(pid=pid or dead_pid(), expires_in=expires_in)
    monkeypatch.chdir(pr_repo)
    result = run_worktree("--dry-run")
    assert result.exit_code == 0, result.output


def test_the_heartbeat_renews_the_lease(aeview_home, pr_repo, monkeypatch):
    monkeypatch.setattr(worktree, "LEASE_TTL_SECONDS", 0.3)
    lease = acquire_lease(worktrees_dir() / "repo-pr-7", "7", None)
    first = lease.holder.expires_at
    time.sleep(0.5)
    renewed = WorktreeLeaseHolder.model_validate_json(lock_path().read_text())
    assert renewed.token == lease.holder.token and renewed.expires_at > first
    lease.release()
    assert lock_path().read_text() == ""


def test_a_taken_over_lease_cant_move_the_tree_and_is_left_alone(aeview_home, pr_repo):
    lease = acquire_lease(worktrees_dir() / "repo-pr-7", "7", None)
    plant_lease(pid=os.getppid(), expires_in=60)  # another run took it after we stalled
    with pytest.raises(WorktreeBusyError, match="stalled past its worktree lease"):
        prepare_pr_worktree(pr_repo, "7", lease)
    assert lease.lost
    assert not (worktrees_dir() / "repo-pr-7").exists()  # the new holder's tree is untouched
    lease.release()
    assert WorktreeLeaseHolder.model_validate_json(lock_path().read_text()).token == "someone-else"
    with pytest.raises(WorktreeBusyError):
        acquire_lease(worktrees_dir() / "repo-pr-7", "7", None)


def test_a_failing_heartbeat_marks_the_lease_lost(aeview_home, monkeypatch):
    monkeypatch.setattr(worktree, "LEASE_TTL_SECONDS", 0.15)
    lease = acquire_lease(worktrees_dir() / "repo-pr-7", "7", None)

    def broken(path):
        raise OSError("disk gone")

    monkeypatch.setattr(worktree, "_locked", broken)
    time.sleep(0.3)
    assert lease.lost


def test_release_racing_the_heartbeat_isnt_reported_as_lost(aeview_home, monkeypatch):
    monkeypatch.setattr(worktree, "LEASE_TTL_SECONDS", 0.003)  # renewing ~every millisecond
    for _ in range(20):
        lease = acquire_lease(worktrees_dir() / "repo-pr-7", "7", None)
        time.sleep(0.005)
        lease.release()
        assert not lease.lost


def test_a_run_whose_lease_was_taken_over_fails_without_saving_or_posting(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # The run stalls past its lease mid-review and another run takes the worktree over: its findings
    # may be about the other run's files, so it must not save a report or post a review.
    from aeview.harness import claude_code

    real_query = claude_code.query

    def query(*, prompt, options, transport=None):
        plant_lease(pid=os.getppid(), expires_in=600)  # the takeover, while reviewers run
        return real_query(prompt=prompt, options=options, transport=transport)

    monkeypatch.setattr(claude_code, "query", query)
    gh_log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(gh_log))
    monkeypatch.setenv("AEVIEW_GH_HEAD_SHA", git(pr_repo, "rev-parse", "pr").strip())
    monkeypatch.chdir(pr_repo)
    result = run_worktree("--post-comments")
    assert result.exit_code == 2, result.output
    assert "stalled past its worktree lease" in result.stderr
    assert "no report was saved or posted" in result.stderr
    [run_dir] = runs_dir().iterdir()
    store = RunStore(run_dir.name)
    assert store.read_manifest().overall == "failed"
    assert not (run_dir / "report.json").exists()
    posts = [json.loads(line) for line in gh_log.read_text().splitlines()]
    assert not any(p["endpoint"].endswith("/reviews") for p in posts)  # only the progress comment
    # The new holder's lease is left alone.
    assert WorktreeLeaseHolder.model_validate_json(lock_path().read_text()).token == "someone-else"


def _worktree_run_with_a_failed_review(pr_repo, monkeypatch) -> RunStore:
    monkeypatch.setenv("AEVIEW_GH_HEAD_SHA", git(pr_repo, "rev-parse", "pr").strip())
    monkeypatch.chdir(pr_repo)
    result = run_worktree("--json")
    store = RunStore(json.loads(result.stdout)["run_id"])
    [review] = store.read_reviews()
    review.status = "failed"
    store.write_review(review)
    return store


def test_resume_refuses_a_busy_worktree_without_taking_the_run(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch
):
    store = _worktree_run_with_a_failed_review(pr_repo, monkeypatch)
    before = store.read_manifest().overall
    plant_lease(pid=os.getppid(), expires_in=60)
    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert resumed.exit_code == 2
    assert "PR #7's worktree is in use by run" in resumed.stderr
    assert store.read_manifest().overall == before  # never marked running


def test_resume_repins_the_worktree_to_the_reviewed_commit(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch
):
    store = _worktree_run_with_a_failed_review(pr_repo, monkeypatch)
    reviewed = git(pr_repo, "rev-parse", "pr").strip()
    git(pr_repo, "checkout", "-q", "pr")
    commit(pr_repo, "pr_file.py", "x = 3\n", "later push")
    push_pr_head(pr_repo)
    git(pr_repo, "checkout", "-q", "main")
    wt, moved = prepare(pr_repo, "7")  # a later run of the PR moved the worktree
    assert moved != reviewed

    from aeview.harness import claude_code

    held: list[WorktreeLeaseHolder] = []
    real_query = claude_code.query

    def query(*, prompt, options, transport=None):
        held.append(WorktreeLeaseHolder.model_validate_json(lock_path().read_text()))
        return real_query(prompt=prompt, options=options, transport=transport)

    monkeypatch.setattr(claude_code, "query", query)
    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert resumed.exit_code == 1, resumed.output
    assert wt_head(wt) == reviewed
    assert (wt / "pr_file.py").read_text() == "x = 1\n"
    # Held by this resume, on the reviewed commit, while its reviewers run; released after.
    assert held and {(h.run_id, h.head_sha) for h in held} == {(store.run_id, reviewed)}
    assert lock_path().read_text() == ""


def test_resume_only_ever_resets_aeviews_own_worktree_path(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # A damaged run.json pointing at one of the user's own linked worktrees must not get it reset.
    store = _worktree_run_with_a_failed_review(pr_repo, monkeypatch)
    users = tmp_path / "users-worktree"
    git(pr_repo, "worktree", "add", "-q", "--detach", str(users), "pr")
    (users / "work.txt").write_text("keep me\n")
    manifest = store.read_manifest()
    manifest.cwd = users
    store.write_manifest(manifest)

    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert resumed.exit_code == 2
    assert "isn't aeview's worktree for PR #7" in resumed.stderr
    assert (users / "work.txt").read_text() == "keep me\n"


def test_resume_never_resets_a_tree_a_plain_run_started_in(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch
):
    # E.g. an agent working inside the review worktree runs a plain `--scope pr:7` there; resuming
    # that run must not take the tree over (checkout --force + clean) as if it were --worktree's.
    wt, _ = prepare(pr_repo, "7")
    monkeypatch.chdir(wt)
    result = CliRunner().invoke(app, ["run", "--scope", "pr:7", "--reviewers", "default", "--json"])
    store = RunStore(json.loads(result.stdout)["run_id"])
    [review] = store.read_reviews()
    review.status = "failed"
    store.write_review(review)
    (wt / "notes.txt").write_text("the agent's work\n")

    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert resumed.exit_code == 1, resumed.output
    assert (wt / "notes.txt").read_text() == "the agent's work\n"


@pytest.mark.parametrize("drop", ["head_sha", "pr"])
def test_resume_refuses_without_a_recorded_reviewed_commit(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch, drop
):
    store = _worktree_run_with_a_failed_review(pr_repo, monkeypatch)
    manifest = store.read_manifest()
    before = manifest.overall
    assert manifest.pr is not None
    if drop == "pr":
        manifest.pr = None
    else:
        manifest.pr.head_sha = None
    store.write_manifest(manifest)
    wt = worktrees_dir() / "repo-pr-7"
    (wt / "stray.txt").write_text("x\n")

    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert resumed.exit_code == 2
    assert "its PR worktree or reviewed commit is gone" in resumed.stderr
    assert store.read_manifest().overall == before
    assert (wt / "stray.txt").exists()  # nothing was checked out or cleaned


def test_resume_refuses_when_the_worktree_is_gone(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch
):
    store = _worktree_run_with_a_failed_review(pr_repo, monkeypatch)
    before = store.read_manifest().overall
    git(pr_repo, "worktree", "remove", "--force", str(worktrees_dir() / "repo-pr-7"))
    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert resumed.exit_code == 2
    assert "its PR worktree or reviewed commit is gone" in resumed.stderr
    assert store.read_manifest().overall == before


def test_resume_refuses_and_releases_when_the_repin_fails(
    aeview_home, pr_repo, stub_claude, stub_gh, monkeypatch
):
    store = _worktree_run_with_a_failed_review(pr_repo, monkeypatch)
    before = store.read_manifest().overall
    wt = worktrees_dir() / "repo-pr-7"
    git(pr_repo, "worktree", "remove", "--force", str(wt))
    wt.mkdir()  # something that isn't a worktree took its place
    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert resumed.exit_code == 2
    assert f"cannot resume run '{store.run_id}'" in resumed.stderr
    assert store.read_manifest().overall == before
    assert lock_path().read_text() == ""
