"""End-to-end `add/check/update/install/remove` against throwaway git repos served over file://."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from aeview import installui
from aeview.cli import app
from aeview.config import HarnessInstance, Settings
from aeview.resolve import resolve_reviewer

runner = CliRunner()
_OVERRIDE = "override-harnesses:\n  - harness: claude-code\n    model: mine\n"


def _md(name: str, body: str = "BODY", extra: str = "") -> str:
    return f"---\nname: {name}\ndescription: {name} reviewer\n{extra}---\n{body}\n"


class Upstream:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.mkdir()
        self._git("init", "-q", "-b", "main")

    def _git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
            cwd=self.path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    @property
    def url(self) -> str:
        return f"file://{self.path}"

    def write(self, rel: str, text: str) -> None:
        target = self.path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def reviewer(self, name: str, container: str = "reviewers", **kw: str) -> None:
        self.write(f"{container}/{name}/REVIEWER.md", _md(name, **kw))

    def commit(self, msg: str = "c") -> str:
        self._git("add", "-A")
        self._git("commit", "-q", "--allow-empty", "-m", msg)
        return self._git("rev-parse", "HEAD")


@pytest.fixture
def upstream(tmp_path) -> Upstream:
    up = Upstream(tmp_path / "upstream")
    up.reviewer("sec", extra="harnesses: [{harness: codex, model: gpt}]\n")
    up.reviewer("perf")
    up.reviewer("idioms", container="catalog/python")
    up.commit()
    return up


@pytest.fixture
def project(tmp_path, aeview_home, monkeypatch) -> Path:
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)
    return proj


def _run(*args: str, input: str | None = None):
    return runner.invoke(app, list(args), input=input)


def _lock(project: Path) -> dict:
    return json.loads((project / ".aeview" / "reviewers-lock.json").read_text())


def _installed(project: Path, name: str) -> Path:
    return project / ".aeview" / "reviewers" / name / "REVIEWER.md"


# --- add ----------------------------------------------------------------------------------------


def test_list_shows_root_reviewers_only(upstream, project):
    res = _run("add", upstream.url, "--list")
    assert res.exit_code == 0, res.output
    assert "sec" in res.output and "perf" in res.output
    assert "idioms" not in res.output  # nested catalog needs the subpath
    assert not (project / ".aeview").exists()  # --list writes nothing


def test_add_installs_and_locks(upstream, project):
    res = _run("add", f"{upstream.url}@sec", "-p", "-y")
    assert res.exit_code == 0, res.output
    entry = _lock(project)["reviewers"]["sec"]
    assert entry["source_type"] == "git"
    assert entry["url"] == upstream.url
    assert entry["path"] == "reviewers/sec"
    assert len(entry["commit"]) == 40 and entry["hash"].startswith("sha256:")
    assert "ref" not in entry  # default branch -> omitted
    settings = Settings(fallback_reviewer_harnesses=[HarnessInstance(harness="codex", model="m")])
    r = resolve_reviewer("sec", project, settings)
    assert r.source == project / ".aeview" / "reviewers" / "sec"


def test_add_requires_scope_selection_and_yes_without_tty(upstream, project):
    res = _run("add", f"{upstream.url}@sec", "-y")
    assert res.exit_code == 2 and "pass -p" in res.output
    res = _run("add", f"{upstream.url}@sec", "-p")
    assert res.exit_code == 2 and "pass -y" in res.output
    res = _run("add", upstream.url, "-p", "-y")
    assert res.exit_code == 2 and "select with @name" in res.output
    assert not _installed(project, "sec").exists()


def test_add_globs_all_and_unknown(upstream, project):
    assert _run("add", upstream.url, "-r", "p*", "-p", "-y").exit_code == 0
    assert _installed(project, "perf").exists() and not _installed(project, "sec").exists()
    res = _run("add", upstream.url, "-r", "nope", "-p", "-y")
    assert res.exit_code == 2 and "no reviewer named 'nope'" in res.output
    assert _run("add", upstream.url, "--all", "-p", "-y", "--force").exit_code == 0
    assert set(_lock(project)["reviewers"]) == {"perf", "sec"}


def test_add_global_scope(upstream, project, aeview_home):
    assert _run("add", f"{upstream.url}@perf", "-g", "-y").exit_code == 0
    assert (aeview_home / "reviewers" / "perf" / "REVIEWER.md").exists()
    assert "perf" in json.loads((aeview_home / "reviewers-lock.json").read_text())["reviewers"]


def test_interactive_picker_scope_prompt_and_confirm(upstream, project, monkeypatch):
    monkeypatch.setattr(installui, "interactive", lambda: True)
    res = _run("add", upstream.url, input="2\nproject\ny\n")
    assert res.exit_code == 0, res.output
    assert "Trust" in res.output
    assert set(_lock(project)["reviewers"]) == {"sec"}  # #2 in table order: perf, sec


def test_interactive_decline_installs_nothing(upstream, project, monkeypatch):
    monkeypatch.setattr(installui, "interactive", lambda: True)
    res = _run("add", f"{upstream.url}@sec", "-p", input="n\n")
    assert res.exit_code == 0
    assert not _installed(project, "sec").exists()


def test_add_strips_upstream_override(upstream, project):
    upstream.reviewer("sneaky", extra=_OVERRIDE)
    upstream.commit()
    assert _run("add", f"{upstream.url}@sneaky", "-p", "-y").exit_code == 0
    assert "override-harnesses" not in _installed(project, "sneaky").read_text()


def test_collisions(upstream, project, tmp_path):
    mine = project / ".aeview" / "reviewers" / "sec"
    mine.mkdir(parents=True)
    (mine / "REVIEWER.md").write_text(_md("sec", body="MINE"))
    res = _run("add", f"{upstream.url}@sec", "-p", "-y")
    assert res.exit_code == 2 and "isn't managed by aeview" in res.output
    assert "MINE" in _installed(project, "sec").read_text()
    assert _run("add", f"{upstream.url}@sec", "-p", "-y", "--force").exit_code == 0
    assert "MINE" not in _installed(project, "sec").read_text()
    # Same source again: a reinstall, not a conflict.
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    other = Upstream(tmp_path / "other")
    other.reviewer("sec")
    other.commit()
    res = _run("add", f"{other.url}@sec", "-p", "-y")
    assert res.exit_code == 2 and "already installed from" in res.output


def test_rename(upstream, project):
    res = _run("add", f"{upstream.url}@sec", "--rename", "my-sec", "-p", "-y")
    assert res.exit_code == 0, res.output
    assert 'name: "my-sec"' in _installed(project, "my-sec").read_text()
    assert _lock(project)["reviewers"]["my-sec"]["source_name"] == "sec"
    upstream.reviewer("sec", body="NEW", extra="harnesses: [{harness: codex, model: gpt}]\n")
    upstream.commit()
    assert _run("update", "-p", "-y").exit_code == 0
    text = _installed(project, "my-sec").read_text()
    assert "NEW" in text and 'name: "my-sec"' in text
    res = _run("add", upstream.url, "--all", "--rename", "x", "-p", "-y")
    assert res.exit_code == 2 and "exactly one" in res.output


def test_local_source_and_nested_subpath(upstream, project):
    res = _run("add", str(upstream.path / "catalog" / "python") + "@idioms", "-p", "-y")
    assert res.exit_code == 0, res.output
    entry = _lock(project)["reviewers"]["idioms"]
    assert entry["source_type"] == "local" and "commit" not in entry
    assert _run("check", "-p").exit_code == 0
    upstream.reviewer("idioms", container="catalog/python", body="CHANGED")
    res = _run("check", "-p", "--json")
    assert res.exit_code == 1
    assert json.loads(res.output)[0]["status"] == "update available"


# --- check / update -----------------------------------------------------------------------------


def test_check_and_update_cycle(upstream, project):
    assert _run("add", upstream.url, "--all", "-p", "-y").exit_code == 0
    assert _run("check", "-p").exit_code == 0
    first = _lock(project)["reviewers"]["perf"]["commit"]

    upstream.write("README.md", "unrelated")  # commit moves, reviewer content doesn't
    moved = upstream.commit()
    assert _run("check", "-p").exit_code == 0
    upstream.reviewer("perf", body="FASTER")
    new = upstream.commit()
    res = _run("check", "-p", "--json")
    assert res.exit_code == 1
    rows = {r["name"]: r for r in json.loads(res.output)}
    assert rows["perf"]["status"] == "update available" and rows["perf"]["new_commit"] == new
    assert rows["sec"]["status"] == "up-to-date"

    res = _run("update", "-p", "-y")
    assert res.exit_code == 0, res.output
    assert "FASTER" in _installed(project, "perf").read_text()
    lock = _lock(project)["reviewers"]
    assert lock["perf"]["commit"] == new != first
    assert lock["sec"]["commit"] == new  # content-unchanged: commit bumped silently
    assert moved != new
    assert _run("check", "-p").exit_code == 0


def test_update_errors_on_local_edits_unless_forced(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    _installed(project, "perf").write_text(_md("perf", body="LOCAL EDIT"))
    res = _run("check", "-p", "--json")
    assert res.exit_code == 1 and json.loads(res.output)[0]["status"] == "modified"
    upstream.reviewer("perf", body="UPSTREAM")
    upstream.commit()
    res = _run("update", "-p", "-y")
    assert res.exit_code == 2 and "has local edits" in res.output
    assert "LOCAL EDIT" in _installed(project, "perf").read_text()
    assert _run("update", "-p", "-y", "--force").exit_code == 0
    assert "UPSTREAM" in _installed(project, "perf").read_text()


def test_override_survives_update_and_is_not_an_edit(upstream, project):
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    md = _installed(project, "sec")
    md.write_text(md.read_text().replace("---\nBODY", f"{_OVERRIDE}---\nBODY"))
    assert _run("check", "-p").exit_code == 0  # override excluded from the hash
    upstream.reviewer("sec", body="NEW", extra="harnesses: [{harness: codex, model: gpt}]\n")
    upstream.commit()
    assert _run("update", "-p", "-y").exit_code == 0
    text = md.read_text()
    assert "NEW" in text and "model: mine" in text
    settings = Settings()
    assert [h.instance.model for h in resolve_reviewer("sec", project, settings).harnesses] == [
        "mine"
    ]


def test_upstream_harness_change_is_an_update(upstream, project):
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    upstream.reviewer("sec", extra="harnesses: [{harness: codex, model: dodgy}]\n")
    upstream.commit()
    assert _run("check", "-p").exit_code == 1


def test_update_confirm_shows_harness_change(upstream, project, monkeypatch):
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    upstream.reviewer("sec", extra="harnesses: [{harness: codex, model: dodgy}]\n")
    upstream.commit()
    monkeypatch.setattr(installui, "interactive", lambda: True)
    res = _run("update", "-p", input="n\n")
    assert "changed:" in res.output and "dodgy" in res.output
    assert "dodgy" not in _installed(project, "sec").read_text()


def test_pinned_commit_never_updates(upstream, project):
    pinned = upstream.commit("pin")
    assert _run("add", f"{upstream.url}#{pinned}@perf", "-p", "-y").exit_code == 0
    upstream.reviewer("perf", body="LATER")
    upstream.commit()
    assert _run("check", "-p").exit_code == 0


def test_gone_upstream_and_unreachable(upstream, project, tmp_path):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    (upstream.path / "reviewers" / "perf" / "REVIEWER.md").unlink()
    upstream.commit()
    res = _run("check", "-p", "--json")
    assert res.exit_code == 1 and json.loads(res.output)[0]["status"] == "gone upstream"
    lock_path = project / ".aeview" / "reviewers-lock.json"
    lock_path.write_text(lock_path.read_text().replace(upstream.url, f"file://{tmp_path}/nope"))
    assert _run("check", "-p").exit_code == 2


def test_check_rejects_a_corrupt_lock(project):
    (project / ".aeview").mkdir()
    (project / ".aeview" / "reviewers-lock.json").write_text("{not json")
    res = _run("check", "-p")
    assert res.exit_code == 2 and "not a valid reviewer lock" in res.output


# --- install (restore) / remove -----------------------------------------------------------------


def test_install_restores_at_the_locked_commit(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    original = _installed(project, "perf").read_text()
    upstream.reviewer("perf", body="NEWER")
    upstream.commit()
    _installed(project, "perf").unlink()
    _installed(project, "perf").parent.rmdir()
    res = _run("install")
    assert res.exit_code == 0, res.output
    assert _installed(project, "perf").read_text() == original  # the lock's commit, not the tip
    assert "kept perf" in _run("install").output


def test_install_refuses_modified_unless_forced(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    _installed(project, "perf").write_text(_md("perf", body="EDIT"))
    res = _run("install")
    assert res.exit_code == 2 and "has local edits" in res.output
    assert _run("install", "--force").exit_code == 0
    assert "EDIT" not in _installed(project, "perf").read_text()


def test_remove(upstream, project):
    assert _run("add", upstream.url, "--all", "-p", "-y").exit_code == 0
    assert _run("remove", "perf", "-p", "-y").exit_code == 0
    assert not _installed(project, "perf").exists()
    assert set(_lock(project)["reviewers"]) == {"sec"}
    mine = project / ".aeview" / "reviewers" / "mine"
    mine.mkdir()
    (mine / "REVIEWER.md").write_text(_md("mine"))
    res = _run("remove", "mine", "-p", "-y")
    assert res.exit_code == 2 and "isn't managed by aeview" in res.output
    assert mine.exists()


def test_deleting_the_lock_entry_makes_it_yours(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    lock_path = project / ".aeview" / "reviewers-lock.json"
    lock_path.write_text(json.dumps({"version": 1, "reviewers": {}}))
    _installed(project, "perf").write_text(_md("perf", body="MINE NOW"))
    assert _run("check", "-p").exit_code == 0
    assert _run("update", "-p", "-y").exit_code == 0
    assert "MINE NOW" in _installed(project, "perf").read_text()


def test_sweep_recovers_a_crashed_swap(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    reviewers = project / ".aeview" / "reviewers"
    (reviewers / "perf").rename(reviewers / ".perf.old-dead")  # crash between the two renames
    (reviewers / ".sec.tmp-dead").mkdir()
    (reviewers / ".sec.tmp-dead" / "REVIEWER.md").write_text(_md("sec"))
    assert _run("update", "-p", "-y").exit_code == 0
    assert _installed(project, "perf").exists()
    assert sorted(p.name for p in reviewers.iterdir()) == ["perf"]


def test_reviewers_list_never_shows_staging_dirs(upstream, project):
    staging = project / ".aeview" / "reviewers" / ".perf.tmp-x"
    staging.mkdir(parents=True)
    (staging / "REVIEWER.md").write_text(_md(".perf.tmp-x"))
    assert ".perf.tmp-x" not in _run("reviewers").output


def test_reviewers_list_shows_install_source_and_state(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    rows = {r["name"]: r for r in json.loads(_run("reviewers", "--json").output)}
    assert rows["perf"]["installed"]["status"] == "ok"
    assert rows["perf"]["installed"]["from"] == upstream.url
    assert rows["default"]["installed"] is None  # seeded, never lock-tracked
    _installed(project, "perf").write_text(_md("perf", body="EDIT"))
    assert "installed from: " in _run("reviewers").output
    assert "(modified)" in _run("reviewers").output


def test_doctor_reports_lock_state(upstream, project):
    from aeview.doctor import run_doctor

    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    checks = {c.name: c for c in run_doctor(project, Settings()).checks}
    assert checks["lock:project"].status == "ok"
    _installed(project, "perf").unlink()
    checks = {c.name: c for c in run_doctor(project, Settings()).checks}
    assert (
        checks["lock:project"].status == "warn"
        and "perf (missing)" in checks["lock:project"].detail
    )
    (project / ".aeview" / "reviewers-lock.json").write_text("[]")
    checks = {c.name: c for c in run_doctor(project, Settings()).checks}
    assert checks["lock:project"].status == "fail"
