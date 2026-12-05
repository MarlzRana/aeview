from __future__ import annotations

import subprocess

import pytest

from aeview import fetch
from aeview.fetch import FetchError, candidate_urls, checkout, resolve_remote

_SHA = "a" * 40


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "commit", "-q", "--allow-empty", "-m", "one")
    return r


def test_candidate_urls_adds_ssh_only_for_github_https():
    assert candidate_urls("https://github.com/o/r.git") == [
        "https://github.com/o/r.git",
        "git@github.com:o/r.git",
    ]
    assert candidate_urls("https://gitlab.com/o/r.git") == ["https://gitlab.com/o/r.git"]
    assert candidate_urls("git@github.com:o/r.git") == ["git@github.com:o/r.git"]


def test_pick_commit_precedence():
    listing = "\n".join(
        [
            "1" * 40 + "\tHEAD",
            "2" * 40 + "\trefs/heads/v1",
            "3" * 40 + "\trefs/tags/v1",
            "4" * 40 + "\trefs/tags/v1^{}",
            "5" * 40 + "\trefs/tags/v2",
            "6" * 40 + "\trefs/tags/v2^{}",
            "7" * 40 + "\trefs/tags/light",
        ]
    )
    pick = fetch._pick_commit
    assert pick(listing, None) == "1" * 40
    assert pick(listing, "v1") == "2" * 40  # a branch beats a same-named tag
    assert pick(listing, "v2") == "6" * 40  # an annotated tag resolves to its peeled commit
    assert pick(listing, "light") == "7" * 40  # a lightweight tag has no peeled line
    assert pick(listing, "nope") is None


def test_sha_pin_never_asks_the_remote(monkeypatch):
    monkeypatch.setattr(fetch, "_git", lambda *a, **k: pytest.fail("git was called"))
    assert resolve_remote("https://github.com/o/r.git", _SHA).commit == _SHA


def test_named_branch_and_annotated_tag_resolve_to_commits(repo):
    tagged = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "-a", "v1.0.0", "-m", "release")
    _git(repo, "checkout", "-q", "-b", "dev")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "two")
    dev = _git(repo, "rev-parse", "HEAD")
    url = f"file://{repo}"
    assert resolve_remote(url, "dev").commit == dev
    assert resolve_remote(url, "v1.0.0").commit == tagged  # not the tag object
    with pytest.raises(FetchError, match="no branch or tag named 'nope'"):
        resolve_remote(url, "nope")
    with checkout(url, tagged) as root:
        assert _git(root, "rev-parse", "HEAD") == tagged


def test_inherited_repo_env_cannot_redirect_git(repo, tmp_path, monkeypatch):
    # Inside a git hook GIT_DIR/GIT_WORK_TREE point at the caller's repo; a checkout must still
    # land in its own temp dir and leave that repo untouched.
    victim = tmp_path / "victim"
    victim.mkdir()
    _git(victim, "init", "-q", "-b", "main")
    _git(victim, "commit", "-q", "--allow-empty", "-m", "mine")
    before = _git(victim, "rev-parse", "HEAD")
    monkeypatch.setenv("GIT_DIR", str(victim / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(victim))
    url = f"file://{repo}"
    commit = resolve_remote(url, None).commit
    with checkout(url, commit) as root:
        assert root != victim
    monkeypatch.delenv("GIT_DIR")
    monkeypatch.delenv("GIT_WORK_TREE")
    assert _git(victim, "rev-parse", "HEAD") == before
    assert _git(victim, "status", "--porcelain") == ""


def test_github_https_failure_falls_back_to_ssh(monkeypatch, tmp_path):
    calls: list[list[str]] = []

    def fake_git(args, cwd=None):
        calls.append(args)
        if any(a.startswith("https://github.com/") for a in args):
            raise FetchError("could not read Username")
        if args[0] == "ls-remote":
            return f"{_SHA}\tHEAD\n"
        return ""

    monkeypatch.setattr(fetch, "_git", fake_git)
    remote = resolve_remote("https://github.com/o/r.git", None)
    assert remote == fetch.Remote(url="git@github.com:o/r.git", commit=_SHA)
    calls.clear()
    with checkout("https://github.com/o/r.git", _SHA):
        pass
    fetched = [c for c in calls if c[0] == "fetch"]
    assert [c[-2] for c in fetched] == ["https://github.com/o/r.git", "git@github.com:o/r.git"]


def test_all_candidates_failing_reports_each(monkeypatch):
    def fake_git(args, cwd=None):
        raise FetchError("denied")

    monkeypatch.setattr(fetch, "_git", fake_git)
    with pytest.raises(FetchError, match="https://github.com/o/r.git: denied; git@github.com"):
        resolve_remote("https://github.com/o/r.git", None)


def test_git_timeouts_become_fetch_errors(monkeypatch):
    from aeview.process import TIMED_OUT, ProcResult

    monkeypatch.setattr(fetch, "run_sync", lambda *a, **k: ProcResult(TIMED_OUT, "", ""))
    with pytest.raises(FetchError, match="timed out"):
        resolve_remote("file:///nowhere", None)


def test_ext_transport_is_refused(tmp_path):
    marker = tmp_path / "pwned"
    with pytest.raises(FetchError):
        resolve_remote(f"ext::sh -c touch% {marker}", None)
    assert not marker.exists()


def test_ssh_runs_in_batch_mode_unless_the_user_configured_ssh(monkeypatch):
    from aeview.process import ProcResult

    fetch._configured_ssh_command.cache_clear()
    monkeypatch.delenv("GIT_SSH_COMMAND", raising=False)
    monkeypatch.delenv("GIT_SSH", raising=False)
    monkeypatch.setattr(fetch, "run_sync", lambda *a, **k: ProcResult(1, "", ""))
    assert fetch._git_env()["GIT_SSH_COMMAND"] == "ssh -o BatchMode=yes"
    monkeypatch.setenv("GIT_SSH_COMMAND", "my-ssh")
    assert fetch._git_env()["GIT_SSH_COMMAND"] == "my-ssh"
    fetch._configured_ssh_command.cache_clear()


def test_a_configured_core_ssh_command_is_carried_into_the_checkout(tmp_path, monkeypatch):
    # A repo-local core.sshCommand, as the caller's git sees it, must reach the temp checkout.
    fetch._configured_ssh_command.cache_clear()
    monkeypatch.delenv("GIT_SSH_COMMAND", raising=False)
    monkeypatch.delenv("GIT_SSH", raising=False)
    repo = tmp_path / "caller"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "core.sshCommand", "ssh -i ~/.ssh/work_key")
    monkeypatch.chdir(repo)
    assert fetch._git_env()["GIT_SSH_COMMAND"] == "ssh -i ~/.ssh/work_key"
    monkeypatch.chdir(tmp_path)  # a different cwd sees its own config, not a cached one
    assert fetch._git_env()["GIT_SSH_COMMAND"] == "ssh -o BatchMode=yes"
    fetch._configured_ssh_command.cache_clear()


def test_a_remote_without_a_default_branch_says_so(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    _git(empty, "init", "-q", "--bare")
    with pytest.raises(FetchError, match="has no default branch"):
        resolve_remote(f"file://{empty}", None)


def test_undecodable_git_output_is_a_fetch_error(monkeypatch):
    def boom(*_a, **_k):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(fetch, "run_sync", boom)
    with pytest.raises(FetchError, match="unreadable output"):
        resolve_remote("file:///x", None)


@pytest.mark.parametrize(
    "var",
    [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_INDEX_FILE",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_CONFIG_PARAMETERS",
        "GIT_COMMON_DIR",
    ],
)
def test_repo_local_env_never_reaches_git(monkeypatch, var):
    monkeypatch.setenv(var, "/victim")
    seen: dict = {}

    def fake_run_sync(args, cwd=None, timeout=None, env=None, **_):
        seen["env"] = env
        from aeview.process import ProcResult

        return ProcResult(0, f"{_SHA}\tHEAD\n", "")

    monkeypatch.setattr(fetch, "run_sync", fake_run_sync)
    fetch._configured_ssh_command.cache_clear()
    resolve_remote("file:///x", None)
    assert var not in seen["env"] and seen["env"] is not None  # a replacement env, filtered
    fetch._configured_ssh_command.cache_clear()


def test_git_ssh_wins_over_carried_and_batch_ssh(monkeypatch):
    monkeypatch.delenv("GIT_SSH_COMMAND", raising=False)
    monkeypatch.setenv("GIT_SSH", "/usr/local/bin/my-ssh")
    assert "GIT_SSH_COMMAND" not in fetch._git_env()
