"""End-to-end `add/check/update/install/remove` against throwaway git repos served over file://."""

from __future__ import annotations

import json
import os
import shutil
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


def test_sweep_drops_staging_dirs_no_record_claims(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    reviewers = project / ".aeview" / "reviewers"
    (reviewers / ".sec.tmp-deadbeef").mkdir()  # a staging copy from before any swap began
    (reviewers / ".sec.tmp-deadbeef" / "REVIEWER.md").write_text(_md("sec"))
    assert _run("update", "-p", "-y").exit_code == 0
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
    shutil.rmtree(_installed(project, "perf").parent)
    checks = {c.name: c for c in run_doctor(project, Settings()).checks}
    assert (
        checks["lock:project"].status == "warn"
        and "perf (missing)" in checks["lock:project"].detail
    )
    (project / ".aeview" / "reviewers-lock.json").write_text("[]")
    checks = {c.name: c for c in run_doctor(project, Settings()).checks}
    assert checks["lock:project"].status == "fail"


# --- cycle-1 review fixes -----------------------------------------------------------------------


@pytest.mark.parametrize("key", ["../../escape", "/abs/path", "a/b", "all"])
def test_lock_with_unsafe_names_is_rejected(upstream, project, key):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    lock_path = project / ".aeview" / "reviewers-lock.json"
    data = json.loads(lock_path.read_text())
    data["reviewers"][key] = data["reviewers"].pop("perf")
    lock_path.write_text(json.dumps(data))
    res = _run("install")
    assert res.exit_code == 2 and "invalid reviewer name" in res.output
    assert not (project / "escape").exists()


def test_unsafe_source_name_in_lock_is_rejected(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    lock_path = project / ".aeview" / "reviewers-lock.json"
    data = json.loads(lock_path.read_text())
    data["reviewers"]["perf"]["source_name"] = "../x"
    lock_path.write_text(json.dumps(data))
    assert "invalid reviewer name" in _run("check", "-p").output


def test_install_refuses_content_that_does_not_match_the_lock_hash(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    lock_path = project / ".aeview" / "reviewers-lock.json"
    data = json.loads(lock_path.read_text())
    data["reviewers"]["perf"]["hash"] = "sha256:" + "0" * 64
    lock_path.write_text(json.dumps(data))
    shutil.rmtree(_installed(project, "perf").parent)
    res = _run("install")
    assert res.exit_code == 2 and "doesn't match the lock hash" in res.output
    assert not _installed(project, "perf").exists()


def test_supporting_files_aliases_and_modes_are_installed(upstream, project):
    upstream.reviewer("rich", extra='custom-schemas: {body: "./refs/schema.json"}\n')
    upstream.write("reviewers/rich/refs/schema.json", '{"type": "string"}')
    upstream.write("reviewers/rich/refs/deep/notes.md", "notes")
    upstream.write("reviewers/rich/run.sh", "#!/bin/sh\n")
    (upstream.path / "reviewers/rich/run.sh").chmod(0o755)
    (upstream.path / "reviewers/rich/docs").symlink_to("refs", target_is_directory=True)
    upstream.commit()
    res = _run("add", f"{upstream.url}@rich", "-p", "-y")
    assert res.exit_code == 0, res.output
    installed = project / ".aeview" / "reviewers" / "rich"
    assert (installed / "refs" / "schema.json").read_text() == '{"type": "string"}'
    assert (installed / "refs" / "deep" / "notes.md").read_text() == "notes"
    assert (installed / "docs" / "schema.json").exists()  # the alias is copied too
    assert (installed / "run.sh").stat().st_mode & 0o111
    fallback = Settings(fallback_reviewer_harnesses=[HarnessInstance(harness="codex", model="m")])
    resolve_reviewer("rich", project, fallback)  # the custom-schemas path still resolves
    shutil.rmtree(installed)
    assert _run("install").exit_code == 0  # restore brings the nested files back too
    assert (installed / "refs" / "deep" / "notes.md").read_text() == "notes"


def test_update_rejects_an_upstream_that_no_longer_loads(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    before = _installed(project, "perf").read_text()
    upstream.write("reviewers/perf/REVIEWER.md", _md("perf", extra="harneses: []\n"))  # typo key
    upstream.commit()
    res = _run("update", "-p", "-y")
    assert res.exit_code == 2 and "invalid frontmatter" in res.output
    assert _installed(project, "perf").read_text() == before
    assert _run("check", "-p").exit_code == 1  # still reported as an available (broken) update


def test_update_confirm_renders_an_unparseable_upstream(upstream, project, monkeypatch):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    upstream.write("reviewers/perf/REVIEWER.md", "---\nname: [unclosed\n---\nx\n")
    upstream.commit()
    monkeypatch.setattr(installui, "interactive", lambda: True)
    res = runner.invoke(app, ["update", "-p"], input="n\n", env={"COLUMNS": "200"})
    assert res.exception is None or isinstance(res.exception, SystemExit), res.output
    assert "invalid REVIEWER.md" in res.output


def test_oversized_reviewers_are_refused(upstream, project, monkeypatch):
    from aeview import installer

    monkeypatch.setattr(installer, "MAX_REVIEWER_FILES", 1)
    upstream.write("reviewers/perf/extra.md", "x")
    upstream.commit()
    res = _run("add", f"{upstream.url}@perf", "-p", "-y")
    assert res.exit_code == 2 and "(limit 1)" in res.output
    assert not _installed(project, "perf").exists()
    monkeypatch.setattr(installer, "MAX_REVIEWER_FILES", 200)
    monkeypatch.setattr(installer, "MAX_REVIEWER_BYTES", 10)
    res = _run("add", f"{upstream.url}@perf", "-p", "-y")
    assert res.exit_code == 2 and "(limit 10)" in res.output


def test_invalid_upstream_is_needs_attention_not_unreachable(upstream, project, monkeypatch):
    from aeview import installer

    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    upstream.reviewer("perf", body="CHANGED")
    upstream.commit()
    monkeypatch.setattr(installer, "MAX_REVIEWER_BYTES", 10)
    res = _run("check", "-p", "--json")
    assert res.exit_code == 1
    assert json.loads(res.output)[0]["status"] == "invalid upstream"


def test_local_source_inside_the_project_is_locked_relative(project):
    vendor = project / "vendor"
    (vendor / "mine").mkdir(parents=True)
    (vendor / "mine" / "REVIEWER.md").write_text(_md("mine"))
    assert _run("add", "./vendor", "-p", "-y").exit_code == 0  # single reviewer: no selection
    assert _lock(project)["reviewers"]["mine"]["url"] == "vendor"
    assert _run("check", "-p").exit_code == 0
    (vendor / "mine" / "REVIEWER.md").write_text(_md("mine", body="NEW"))
    assert _run("check", "-p").exit_code == 1


def test_single_reviewer_source_needs_no_selection(upstream, project):
    res = _run("add", f"{upstream.url}", "-p", "-y")
    assert res.exit_code == 2  # two reviewers at the root: selection required
    solo = upstream.path.parent / "solo"
    (solo / "only").mkdir(parents=True)
    (solo / "only" / "REVIEWER.md").write_text(_md("only"))
    assert _run("add", str(solo), "-p", "-y").exit_code == 0
    assert _installed(project, "only").exists()


def test_flow_style_frontmatter_is_not_installable(upstream, project):
    upstream.write(
        "reviewers/flow/REVIEWER.md",
        "---\n{name: flow, override-harnesses: [{harness: codex, model: m}]}\n---\nbody\n",
    )
    upstream.commit()
    res = _run("add", f"{upstream.url}@flow", "-p", "-y")
    assert res.exit_code == 2 and "block mapping" in res.output


def test_rendering_strips_control_characters_from_source_text(upstream, project):
    # YAML's own escapes put a real ESC and BEL into the parsed description.
    upstream.write(
        "reviewers/esc/REVIEWER.md", '---\nname: esc\ndescription: "a\\e[31mb\\ac"\n---\nx\n'
    )
    upstream.commit()
    res = _run("add", upstream.url, "--list")
    assert "\x1b[31m" not in res.output and "\x07" not in res.output
    assert "a[31mbc" in res.output


# --- cycle-2 review fixes -----------------------------------------------------------------------


def test_deleted_reviewer_md_with_edited_files_is_modified_not_missing(upstream, project):
    upstream.write("reviewers/perf/notes.md", "upstream notes")
    upstream.commit()
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    reviewer = _installed(project, "perf").parent
    (reviewer / "notes.md").write_text("MY NOTES")
    _installed(project, "perf").unlink()
    res = _run("install")
    assert res.exit_code == 2 and "has local edits" in res.output
    assert (reviewer / "notes.md").read_text() == "MY NOTES"


def test_remove_tolerates_repeated_names(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    res = _run("remove", "perf", "perf", "-p", "-y")
    assert res.exit_code == 0, res.output
    assert res.output.count("removed perf") == 1
    assert _lock(project)["reviewers"] == {}


def test_update_fails_when_upstream_is_gone_or_invalid(upstream, project, monkeypatch):
    from aeview import installer

    assert _run("add", upstream.url, "--all", "-p", "-y").exit_code == 0
    shutil.rmtree(upstream.path / "reviewers" / "perf")
    upstream.reviewer("sec", body="BIGGER", extra="harnesses: [{harness: codex, model: gpt}]\n")
    upstream.commit()
    monkeypatch.setattr(installer, "MAX_REVIEWER_BYTES", 10)
    res = _run("update", "-p", "-y")
    assert res.exit_code == 2
    assert "gone upstream" in res.output and "invalid upstream" in res.output


def _crash_on_lock_write(monkeypatch):
    """Simulate SIGKILL right after the swap: the lock write raises and no cleanup sweep runs."""
    from aeview import cli, installer

    def boom(*_a, **_k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "write_lock", boom)
    monkeypatch.setattr(installer, "sweep", lambda *_a, **_k: None)


def _leftovers(project: Path) -> list[str]:
    return sorted(p.name for p in (project / ".aeview" / "reviewers").iterdir() if p.name[0] == ".")


def test_crashed_forced_update_of_an_edited_reviewer_is_rolled_back(upstream, project, monkeypatch):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    _installed(project, "perf").write_text(_md("perf", body="MY EDIT"))
    upstream.reviewer("perf", body="UPSTREAM")
    upstream.commit()
    with monkeypatch.context() as m:
        _crash_on_lock_write(m)
        _run("update", "-p", "-y", "--force")
    assert "UPSTREAM" in _installed(project, "perf").read_text()  # the half-done state
    assert _run("check", "-p").exit_code == 1  # read-only: no recovery yet
    _run("update", "nothing-here", "-p", "-y")  # any mutation recovers first
    assert "MY EDIT" in _installed(project, "perf").read_text()
    assert _leftovers(project) == []


def test_crashed_forced_add_over_an_unmanaged_reviewer_is_rolled_back(
    upstream, project, monkeypatch
):
    mine = project / ".aeview" / "reviewers" / "sec"
    mine.mkdir(parents=True)
    (mine / "REVIEWER.md").write_text(_md("sec", body="HAND WRITTEN"))
    with monkeypatch.context() as m:
        _crash_on_lock_write(m)
        _run("add", f"{upstream.url}@sec", "-p", "-y", "--force")
    assert "HAND WRITTEN" not in _installed(project, "sec").read_text()
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0  # recovers first
    assert "HAND WRITTEN" in _installed(project, "sec").read_text()
    assert "sec" not in _lock(project)["reviewers"] and _leftovers(project) == []


def test_crashed_remove_is_rolled_back(upstream, project, monkeypatch):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    with monkeypatch.context() as m:
        _crash_on_lock_write(m)
        _run("remove", "perf", "-p", "-y")
    assert not _installed(project, "perf").exists()
    _run("update", "nothing-here", "-p", "-y")  # recovers first, and restores nothing itself
    assert _installed(project, "perf").exists() and "perf" in _lock(project)["reviewers"]
    assert _leftovers(project) == []


def test_a_committed_swap_is_kept(upstream, project, monkeypatch):
    from aeview import installer

    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    upstream.reviewer("perf", body="UPSTREAM")
    upstream.commit()
    with monkeypatch.context() as m:  # crash after the lock write, before the cleanup sweep
        m.setattr(installer, "sweep", lambda *_a, **_k: None)
        assert _run("update", "-p", "-y").exit_code == 0
    assert any(".old-" in n for n in _leftovers(project))
    _run("update", "-p", "-y")
    assert "UPSTREAM" in _installed(project, "perf").read_text() and _leftovers(project) == []


def test_a_swap_interrupted_between_its_two_moves_is_finished_or_undone(upstream, project):
    from aeview import installer
    from aeview.lockfile import read_lock, scope_for

    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    scope = scope_for("project", project)
    lock = read_lock(scope)
    prior = lock.reviewers["perf"]
    txn = installer._new_txn(scope, "perf")
    shutil.copytree(_installed(project, "perf").parent, txn.staged)
    (txn.staged / "REVIEWER.md").write_text(_md("perf", body="STAGED"))
    intended = prior.model_copy(update={"hash": installer.hash_reviewer_dir(txn.staged)})
    # A restore-style swap (intended != prior here) cut after moving the old dir aside:
    installer.atomic_write_text(
        txn.record,
        installer.ReviewerTxn(
            name="perf", prior=prior, intended=intended, had_target=True
        ).model_dump_json(),
    )
    os.replace(txn.target, txn.old)
    installer.sweep(scope, lock)  # lock still on `prior` -> undo: the original comes back
    assert "STAGED" not in _installed(project, "perf").read_text()
    assert _leftovers(project) == []


def test_bare_check_covers_both_scopes(upstream, project, aeview_home):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    assert _run("add", f"{upstream.url}@sec", "-g", "-y").exit_code == 0
    (aeview_home / "reviewers" / "sec" / "REVIEWER.md").write_text(_md("sec", body="EDIT"))
    res = _run("check", "--json")
    assert res.exit_code == 1
    rows = {(r["scope"], r["name"]): r["status"] for r in json.loads(res.output)}
    assert rows == {("project", "perf"): "up-to-date", ("global", "sec"): "modified"}


def test_update_only_the_named_reviewers(upstream, project):
    assert _run("add", upstream.url, "--all", "-p", "-y").exit_code == 0
    upstream.reviewer("perf", body="NEW PERF")
    upstream.reviewer("sec", body="NEW SEC", extra="harnesses: [{harness: codex, model: gpt}]\n")
    upstream.commit()
    assert _run("update", "perf", "-p", "-y").exit_code == 0
    assert "NEW PERF" in _installed(project, "perf").read_text()
    assert "NEW SEC" not in _installed(project, "sec").read_text()
    res = _run("update", "nope", "-p", "-y")
    assert res.exit_code == 2 and "not installed by aeview here: nope" in res.output


def test_same_source_add_refuses_local_edits(upstream, project):
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    _installed(project, "sec").write_text(_md("sec", body="EDIT"))
    res = _run("add", f"{upstream.url}@sec", "-p", "-y")
    assert res.exit_code == 2 and "has local edits" in res.output
    assert "EDIT" in _installed(project, "sec").read_text()
    assert _run("add", f"{upstream.url}@sec", "-p", "-y", "--force").exit_code == 0
    assert "EDIT" not in _installed(project, "sec").read_text()


def test_modified_and_updatable_is_reported_as_both(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    _installed(project, "perf").write_text(_md("perf", body="EDIT"))
    upstream.reviewer("perf", body="UPSTREAM")
    upstream.commit()
    res = _run("check", "-p", "--json")
    assert json.loads(res.output)[0]["status"] == "modified + update available"


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (
            "harnesses: [{harness: codex, model: up}]\n"
            "override-harnesses: [{harness: codex, model: me}]\n",
            "override-harnesses",
        ),
        ("harnesses: [{harness: codex, model: up}]\n", "harnesses"),
        ("", "fallback"),
    ],
)
def test_reviewer_detail_names_the_harness_source(project, extra, expected):
    d = project / ".aeview" / "reviewers" / "rev"
    d.mkdir(parents=True)
    (d / "REVIEWER.md").write_text(_md("rev", extra=extra))
    assert json.loads(_run("reviewers", "rev", "--json").output)["harness_source"] == expected
    assert f"harnesses (from {expected}):" in _run("reviewers", "rev").output


# --- cycle-3 review fixes -----------------------------------------------------------------------


def test_update_restores_a_missing_reviewer_at_an_unchanged_commit(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    shutil.rmtree(_installed(project, "perf").parent)
    res = _run("update", "-p", "-y")
    assert res.exit_code == 0, res.output
    assert _installed(project, "perf").exists()
    assert _run("check", "-p").exit_code == 0


def test_update_refuses_local_edits_even_without_upstream_change(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    _installed(project, "perf").write_text(_md("perf", body="EDIT"))
    res = _run("update", "-p", "-y")
    assert res.exit_code == 2 and "has local edits" in res.output
    assert _run("update", "-p", "-y", "--force").exit_code == 0  # resets to upstream
    assert "EDIT" not in _installed(project, "perf").read_text()


def test_force_replaces_an_unreadable_installed_reviewer(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    _installed(project, "perf").write_bytes(b"---\nname: perf\n---\n\xff\xfe broken\n")
    assert _run("install").exit_code == 2  # modified: refused without --force
    assert _run("install", "--force").exit_code == 0
    assert _run("check", "-p").exit_code == 0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("path", "../outside", "unsafe path"),
        ("path", "/etc", "unsafe path"),
        ("url", "ext::sh -c touch% /tmp/pwned", "unsupported url"),
        ("path", "..\\..\\etc", "unsafe path"),
    ],
)
def test_lock_with_unsafe_path_or_url_is_rejected(upstream, project, field, value, message):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    lock_path = project / ".aeview" / "reviewers-lock.json"
    data = json.loads(lock_path.read_text())
    data["reviewers"]["perf"][field] = value
    lock_path.write_text(json.dumps(data))
    for cmd in (["install"], ["check", "-p"]):
        res = _run(*cmd)
        assert res.exit_code == 2 and message in res.output


def test_running_from_home_targets_global_without_asking(upstream, aeview_home, monkeypatch):
    monkeypatch.chdir(aeview_home.parent)
    res = _run("add", f"{upstream.url}@perf", "-y")
    assert res.exit_code == 0, res.output
    assert (aeview_home / "reviewers" / "perf" / "REVIEWER.md").exists()
    assert "perf" in json.loads((aeview_home / "reviewers-lock.json").read_text())["reviewers"]


@pytest.mark.parametrize("new_name", ["yes", "null"])
def test_rename_to_a_yaml_keyword_stays_a_string(upstream, project, new_name):
    assert _run("add", f"{upstream.url}@perf", "--rename", new_name, "-p", "-y").exit_code == 0
    assert f'name: "{new_name}"' in _installed(project, new_name).read_text()
    settings = Settings(fallback_reviewer_harnesses=[HarnessInstance(harness="codex", model="m")])
    assert resolve_reviewer(new_name, project, settings).name == new_name


def test_check_reports_a_missing_reviewer(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    shutil.rmtree(_installed(project, "perf").parent)
    res = _run("check", "-p", "--json")
    assert res.exit_code == 1 and json.loads(res.output)[0]["status"] == "missing"


def test_noop_commands_create_no_aeview_dir(project):
    for cmd in (["install"], ["update", "-p", "-y"]):
        assert _run(*cmd).exit_code == 0
    assert _run("remove", "x", "-p", "-y").exit_code == 2
    assert not (project / ".aeview").exists()


def test_all_with_a_selector_and_an_empty_glob_are_errors(upstream, project):
    res = _run("add", upstream.url, "--all", "-r", "sec", "-p", "-y")
    assert res.exit_code == 2 and "can't be combined" in res.output
    res = _run("add", upstream.url, "-r", "zzz*", "-p", "-y")
    assert res.exit_code == 2 and "matched no reviewers" in res.output
    assert "nothing selected" in res.output


def test_error_messages_strip_control_characters(upstream, project):
    upstream.write("reviewers/evil\x1b[2J/REVIEWER.md", _md("evil\x1b[2J"))
    upstream.commit()
    res = _run("add", upstream.url, "-r", "evil*", "-p", "-y")
    assert "\x1b[2J" not in res.output


def test_install_restores_from_a_local_source(project):
    vendor = project / "vendor" / "mine"
    vendor.mkdir(parents=True)
    (vendor / "REVIEWER.md").write_text(_md("mine"))
    assert _run("add", "./vendor", "-p", "-y").exit_code == 0
    shutil.rmtree(_installed(project, "mine").parent)
    assert _run("install").exit_code == 0
    assert _installed(project, "mine").exists()
    shutil.rmtree(_installed(project, "mine").parent)
    shutil.rmtree(project / "vendor")
    res = _run("install")
    assert res.exit_code == 2 and "is not a directory" in res.output


# --- dogfood fixes ------------------------------------------------------------------------------


def test_update_reports_the_commit_it_installed(upstream, project):
    assert _run("add", upstream.url, "--all", "-p", "-y").exit_code == 0
    upstream.reviewer("perf", body="NEW")
    new = upstream.commit()
    res = runner.invoke(app, ["update", "-p", "-y"], env={"COLUMNS": "250"})
    assert res.exit_code == 0
    assert res.output.count(f"@{new[:7]}") == 2  # updated perf and commit-bumped sec


def test_new_commit_is_only_set_when_upstream_moved(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    _installed(project, "perf").write_text(_md("perf", body="EDIT"))
    row = json.loads(_run("check", "-p", "--json").output)[0]
    assert row["status"] == "modified" and row["new_commit"] is None


# --- cycle-4 review fixes -----------------------------------------------------------------------


def test_forced_reset_and_restore_need_confirmation(upstream, project, monkeypatch):
    assert _run("add", upstream.url, "--all", "-p", "-y").exit_code == 0
    _installed(project, "perf").write_text(_md("perf", body="EDIT"))
    shutil.rmtree(_installed(project, "sec").parent)
    res = _run("update", "-p", "--force")  # no -y, no TTY: refused before touching anything
    assert res.exit_code == 2 and "pass -y" in res.output
    assert "EDIT" in _installed(project, "perf").read_text()
    monkeypatch.setattr(installui, "interactive", lambda: True)
    res = runner.invoke(app, ["update", "-p", "--force"], input="n\n", env={"COLUMNS": "200"})
    assert "reset (discards local edits)" in res.output and "restore (missing)" in res.output
    assert "EDIT" in _installed(project, "perf").read_text()
    assert not _installed(project, "sec").exists()


def test_branch_ref_is_locked_and_followed(upstream, project):
    upstream._git("checkout", "-q", "-b", "dev")
    upstream.reviewer("perf", body="DEV")
    upstream.commit()
    upstream._git("checkout", "-q", "main")
    assert _run("add", f"{upstream.url}#dev@perf", "-p", "-y").exit_code == 0
    assert _lock(project)["reviewers"]["perf"]["ref"] == "dev"
    assert "DEV" in _installed(project, "perf").read_text()
    upstream.reviewer("perf", body="MAIN MOVED")
    upstream.commit()
    assert _run("check", "-p").exit_code == 0  # main moved, dev didn't
    upstream._git("checkout", "-q", "dev")
    upstream.reviewer("perf", body="DEV MOVED")
    dev = upstream.commit()
    assert _run("update", "-p", "-y").exit_code == 0
    assert "DEV MOVED" in _installed(project, "perf").read_text()
    assert _lock(project)["reviewers"]["perf"]["commit"] == dev


def test_huge_trees_are_refused_without_full_enumeration(upstream, project, monkeypatch):
    from aeview import contenthash, installer

    monkeypatch.setattr(installer, "MAX_REVIEWER_FILES", 3)
    for i in range(10):
        upstream.write(f"reviewers/perf/d{i}/f.md", "x")
    upstream.commit()
    scanned: list[str] = []
    real_scandir = contenthash.os.scandir

    def counting_scandir(path):
        scanned.append(str(path))
        return real_scandir(path)

    monkeypatch.setattr(contenthash.os, "scandir", counting_scandir)
    res = _run("add", f"{upstream.url}@perf", "-p", "-y")
    assert res.exit_code == 2 and "(limit 3)" in res.output
    assert sum("/reviewers/perf/d" in d for d in scanned) < 10  # stopped before walking them all


def test_local_lock_url_cannot_escape_the_scope(project):
    vendor = project / "vendor" / "mine"
    vendor.mkdir(parents=True)
    (vendor / "REVIEWER.md").write_text(_md("mine"))
    assert _run("add", "./vendor", "-p", "-y").exit_code == 0
    lock_path = project / ".aeview" / "reviewers-lock.json"
    data = json.loads(lock_path.read_text())
    data["reviewers"]["mine"]["url"] = "../../.ssh"
    lock_path.write_text(json.dumps(data))
    res = _run("check", "-p")
    assert res.exit_code == 2 and "unsafe local url" in res.output


def test_non_utf8_reviewer_md_is_invalid_not_a_crash(project):
    solo = project.parent / "solo"
    solo.mkdir()
    (solo / "REVIEWER.md").write_bytes(b"---\nname: solo\n---\n\xff\xfe\n")
    res = _run("add", str(solo), "--list")
    assert res.exception is None or isinstance(res.exception, SystemExit), res.output
    assert "INVALID" in res.output


def test_auto_activate_paths_are_disclosed_on_add_and_update(upstream, project, monkeypatch):
    upstream.reviewer("auto", extra='auto-activate-paths: ["src/a/**", "src/b/**"]\n')
    upstream.commit()
    monkeypatch.setattr(installui, "interactive", lambda: True)
    res = runner.invoke(
        app, ["add", f"{upstream.url}@auto", "-p"], input="y\n", env={"COLUMNS": "200"}
    )
    assert res.exit_code == 0, res.output
    assert "src/a/**" in res.output and "src/b/**" in res.output
    assert "src/a/**src/b/**" not in res.output  # one glob per line
    assert "run on a bare `aeview run`" in res.output
    upstream.reviewer("auto", extra='auto-activate-paths: ["**"]\n')
    upstream.commit()
    res = runner.invoke(app, ["update", "-p"], input="n\n", env={"COLUMNS": "200"})
    assert "changed:" in res.output and "**" in res.output


def test_install_restores_a_renamed_reviewer(upstream, project):
    assert _run("add", f"{upstream.url}@sec", "--rename", "my-sec", "-p", "-y").exit_code == 0
    shutil.rmtree(_installed(project, "my-sec").parent)
    assert _run("install").exit_code == 0
    assert 'name: "my-sec"' in _installed(project, "my-sec").read_text()


def test_git_subpath_and_single_reviewer_roots_lock_their_path(upstream, project, monkeypatch):
    from aeview import cli
    from aeview.sources import ParsedSource

    nested = ParsedSource("git", upstream.url, upstream.url, subpath="catalog/python")
    monkeypatch.setattr(cli, "parse_source", lambda raw, cwd: nested)
    assert _run("add", "ignored", "-p", "-y").exit_code == 0
    assert _lock(project)["reviewers"]["idioms"]["path"] == "catalog/python/idioms"
    monkeypatch.undo()
    monkeypatch.chdir(project)
    solo = Upstream(project.parent / "solo")
    solo.write("REVIEWER.md", _md("solo"))
    solo.commit()
    assert _run("add", solo.url, "-p", "-y").exit_code == 0
    assert _lock(project)["reviewers"]["solo"]["path"] == "."
    shutil.rmtree(project / ".aeview" / "reviewers")
    assert _run("install").exit_code == 0
    assert _installed(project, "idioms").exists() and _installed(project, "solo").exists()


@pytest.mark.parametrize("name", ["all", "foo/bar", ""])
def test_rename_rejects_reserved_or_unsafe_names(upstream, project, name):
    res = _run("add", f"{upstream.url}@sec", "--rename", name, "-p", "-y")
    assert res.exit_code == 2 and "invalid --rename" in res.output
    assert not (project / ".aeview").exists()


def test_lock_entries_are_written_sorted(upstream, project):
    upstream.reviewer("zeta")
    upstream.reviewer("alpha")
    upstream.commit()
    for name in ("zeta", "sec", "alpha"):
        assert _run("add", f"{upstream.url}@{name}", "-p", "-y").exit_code == 0
    raw = (project / ".aeview" / "reviewers-lock.json").read_text()
    assert list(json.loads(raw)["reviewers"]) == ["alpha", "sec", "zeta"]


def test_partial_add_failure_keeps_the_successes(upstream, project, monkeypatch):
    from aeview import installer

    upstream.write("reviewers/perf/big.md", "x" * 5000)
    upstream.commit()
    monkeypatch.setattr(installer, "MAX_REVIEWER_BYTES", 1000)
    res = _run("add", upstream.url, "--all", "-p", "-y")
    assert res.exit_code == 2 and "perf" in res.output
    assert _installed(project, "sec").exists() and not _installed(project, "perf").exists()
    assert set(_lock(project)["reviewers"]) == {"sec"}


def test_update_dedupes_repeated_names(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    upstream.reviewer("perf", body="NEW")
    upstream.commit()
    res = _run("update", "perf", "perf", "-p", "-y")
    assert res.exit_code == 0 and res.output.count("updated") == 1


def test_sweep_leaves_user_dot_dirs_alone(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    reviewers = project / ".aeview" / "reviewers"
    for name in (".drafts.old-2025", ".notes.tmp-x"):
        (reviewers / name).mkdir()
        (reviewers / name / "REVIEWER.md").write_text(_md("drafts"))
    assert _run("update", "-p", "-y").exit_code == 0
    assert (reviewers / ".drafts.old-2025").exists() and (reviewers / ".notes.tmp-x").exists()
    assert not (reviewers / "drafts").exists()


# --- cycle-5 review fixes -----------------------------------------------------------------------


def test_edit_saved_during_the_confirm_prompt_is_not_overwritten(upstream, project, monkeypatch):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    upstream.reviewer("perf", body="UPSTREAM")
    upstream.commit()
    monkeypatch.setattr(installui, "interactive", lambda: True)

    def confirm_while_editing(console, question):
        _installed(project, "perf").write_text(_md("perf", body="SAVED DURING PROMPT"))
        return True

    monkeypatch.setattr(installui, "confirm", confirm_while_editing)
    res = runner.invoke(app, ["update", "-p"], env={"COLUMNS": "200"})
    assert res.exit_code == 2 and "has local edits" in res.output
    assert "SAVED DURING PROMPT" in _installed(project, "perf").read_text()


def test_crlf_installed_reviewer_keeps_its_override_and_loads(upstream, project):
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    md = _installed(project, "sec")
    md.write_text(md.read_text().replace("---\nBODY", f"{_OVERRIDE}---\nBODY"))
    md.write_bytes(md.read_bytes().replace(b"\n", b"\r\n"))  # an editor / core.autocrlf
    assert _run("check", "-p").exit_code == 0  # line endings aren't an edit
    upstream.reviewer("sec", body="NEW", extra="harnesses: [{harness: codex, model: gpt}]\n")
    upstream.commit()
    assert _run("update", "-p", "-y").exit_code == 0
    text = md.read_text()
    assert "NEW" in text and "model: mine" in text and "\r\n" not in text
    assert [h.instance.model for h in resolve_reviewer("sec", project, Settings()).harnesses] == [
        "mine"
    ]


def test_four_dash_fence_cannot_smuggle_an_override(upstream, project):
    upstream.write(
        "reviewers/fence/REVIEWER.md",
        "----\noverride-harnesses: [{harness: codex, model: evil}]\nname: fence\n---\nbody\n",
    )
    upstream.commit()
    assert _run("add", f"{upstream.url}@fence", "-p", "-y").exit_code == 0
    assert "evil" not in _installed(project, "fence").read_text()
    settings = Settings(fallback_reviewer_harnesses=[HarnessInstance(harness="codex", model="m")])
    assert resolve_reviewer("fence", project, settings).harness_source == "fallback"


def test_update_from_a_local_source(project):
    vendor = project / "vendor" / "mine"
    vendor.mkdir(parents=True)
    (vendor / "REVIEWER.md").write_text(_md("mine"))
    assert _run("add", "./vendor", "-p", "-y").exit_code == 0
    (vendor / "REVIEWER.md").write_text(_md("mine", body="LOCAL V2"))
    assert _run("update", "-p", "-y").exit_code == 0
    assert "LOCAL V2" in _installed(project, "mine").read_text()
    assert _run("check", "-p").exit_code == 0


def test_remove_needs_confirmation_and_refuses_mixed_batches(upstream, project, monkeypatch):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    res = _run("remove", "perf", "-p")
    assert res.exit_code == 2 and "pass -y" in res.output and _installed(project, "perf").exists()
    monkeypatch.setattr(installui, "interactive", lambda: True)
    res = _run("remove", "perf", "-p", input="n\n")
    assert "nothing removed" in res.output and _installed(project, "perf").exists()
    monkeypatch.undo()
    monkeypatch.chdir(project)
    res = _run("remove", "perf", "unmanaged", "-p", "-y")
    assert res.exit_code == 2 and _installed(project, "perf").exists()


def test_partial_update_failure_keeps_the_successes(upstream, project):
    assert _run("add", upstream.url, "--all", "-p", "-y").exit_code == 0
    upstream.reviewer("perf", body="NEW PERF")
    shutil.rmtree(upstream.path / "reviewers" / "sec")
    new = upstream.commit()
    res = _run("update", "-p", "-y")
    assert res.exit_code == 2
    assert "NEW PERF" in _installed(project, "perf").read_text()
    assert _lock(project)["reviewers"]["perf"]["commit"] == new


def test_install_restores_several_reviewers_from_one_source(upstream, project):
    assert _run("add", upstream.url, "--all", "-p", "-y").exit_code == 0
    before = {n: _installed(project, n).read_text() for n in ("perf", "sec")}
    shutil.rmtree(project / ".aeview" / "reviewers")
    res = _run("install")
    assert res.exit_code == 0 and "restored perf" in res.output and "restored sec" in res.output
    assert {n: _installed(project, n).read_text() for n in ("perf", "sec")} == before


def test_git_lock_entry_without_a_commit_is_rejected(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    lock_path = project / ".aeview" / "reviewers-lock.json"
    data = json.loads(lock_path.read_text())
    del data["reviewers"]["perf"]["commit"]
    lock_path.write_text(json.dumps(data))
    res = _run("install")
    assert res.exit_code == 2 and "needs a `commit`" in res.output


# --- cycle-6 review fixes -----------------------------------------------------------------------


def test_re_adding_without_the_pinned_ref_is_refused(upstream, project):
    upstream._git("tag", "v1")
    assert _run("add", f"{upstream.url}#v1@perf", "-p", "-y").exit_code == 0
    res = _run("add", upstream.url, "--all", "-p", "-y")
    assert res.exit_code == 2 and "already installed from" in res.output and "#v1" in res.output
    assert _lock(project)["reviewers"]["perf"]["ref"] == "v1"


def test_add_refuses_to_repoint_a_locked_reviewer_whose_dir_is_missing(upstream, project, tmp_path):
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    shutil.rmtree(_installed(project, "sec").parent)  # a fresh clone, before `aeview install`
    other = Upstream(tmp_path / "other")
    other.reviewer("sec")
    other.commit()
    res = _run("add", f"{other.url}@sec", "-p", "-y")
    assert res.exit_code == 2 and "already installed from" in res.output
    assert _lock(project)["reviewers"]["sec"]["url"] == upstream.url


def test_crlf_reviewer_loads_before_and_after_update(upstream, project):
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    md = _installed(project, "sec")
    md.write_bytes(md.read_bytes().replace(b"\n", b"\r\n"))
    settings = Settings(fallback_reviewer_harnesses=[HarnessInstance(harness="codex", model="m")])
    assert resolve_reviewer("sec", project, settings).name == "sec"  # loads as CRLF
    assert _run("check", "-p").exit_code == 0


def test_an_aliased_override_survives_an_upstream_that_drops_the_anchor(upstream, project):
    upstream.reviewer("sec", extra="harnesses: &base [{harness: codex, model: gpt}]\n")
    upstream.commit()
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    md = _installed(project, "sec")
    md.write_text(md.read_text().replace("---\nBODY", "override-harnesses: *base\n---\nBODY"))
    assert _run("check", "-p").exit_code == 0
    upstream.reviewer("sec", body="NEW", extra="harnesses: [{harness: copilot, model: x}]\n")
    upstream.commit()
    res = _run("update", "-p", "-y")
    assert res.exit_code == 0, res.output
    settings = Settings()
    r = resolve_reviewer("sec", project, settings)
    assert (r.harness_source, [h.instance.model for h in r.harnesses]) == (
        "override-harnesses",
        ["gpt"],
    )


def test_absolute_local_source_round_trips(project):
    outside = project.parent / "elsewhere" / "mine"
    outside.mkdir(parents=True)
    (outside / "REVIEWER.md").write_text(_md("mine"))
    assert _run("add", str(outside.parent), "-p", "-y").exit_code == 0
    assert _lock(project)["reviewers"]["mine"]["url"] == str(outside.parent.resolve())
    assert _run("check", "-p").exit_code == 0
    shutil.rmtree(_installed(project, "mine").parent)
    assert _run("install").exit_code == 0 and _installed(project, "mine").exists()


def test_doctor_checks_the_global_lock_too(upstream, project, aeview_home):
    from aeview.doctor import run_doctor

    assert _run("add", f"{upstream.url}@perf", "-g", "-y").exit_code == 0
    checks = {c.name: c for c in run_doctor(project, Settings()).checks}
    assert checks["lock:global"].status == "ok"
    (aeview_home / "reviewers-lock.json").write_text("{broken")
    checks = {c.name: c for c in run_doctor(project, Settings()).checks}
    assert checks["lock:global"].status == "fail"


def test_add_screen_discloses_dropped_and_kept_overrides(upstream, project, monkeypatch):
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    md = _installed(project, "sec")
    md.write_text(md.read_text().replace("---\nBODY", f"{_OVERRIDE}---\nBODY"))
    upstream.reviewer(
        "sec",
        extra="harnesses: [{harness: codex, model: gpt}]\n" + _OVERRIDE.replace("mine", "theirs"),
    )
    upstream.commit()
    monkeypatch.setattr(installui, "interactive", lambda: True)
    res = runner.invoke(
        app, ["add", f"{upstream.url}@sec", "-p"], input="n\n", env={"COLUMNS": "200"}
    )
    assert "upstream override-harnesses dropped" in res.output
    assert "your override kept" in res.output and "claude-code:mine" in res.output


def test_indented_frontmatter_strips_only_the_override(upstream, project):
    from aeview.contenthash import strip_override

    text = (
        "---\n  name: x\n  override-harnesses:\n    - {harness: codex, model: m}\n"
        "  harnesses:\n    - {harness: codex, model: up}\n---\nb\n"
    )
    assert strip_override(text) == (
        "---\n  name: x\n  harnesses:\n    - {harness: codex, model: up}\n---\nb\n"
    )


@pytest.mark.parametrize("cmd", [["add", "x", "-p", "-g", "-y"], ["check", "-p", "-g"]])
def test_project_and_global_together_is_an_error(project, cmd):
    res = _run(*cmd)
    assert res.exit_code == 2 and "pass only one of" in res.output


def test_reviewers_locked_at_different_commits_are_assessed_separately(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    upstream.reviewer("perf", body="PERF V2")
    upstream.commit()
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0  # at the newer commit
    rows = {r["name"]: r["status"] for r in json.loads(_run("check", "-p", "--json").output)}
    assert rows == {"perf": "update available", "sec": "up-to-date"}


# --- cycle-7 review fixes -----------------------------------------------------------------------


def test_rename_and_override_carry_keep_an_indented_mapping_valid(upstream, project):
    upstream.write("reviewers/ind/REVIEWER.md", "---\n  name: ind\n  description: d\n---\nbody\n")
    upstream.commit()
    assert _run("add", f"{upstream.url}@ind", "--rename", "ind2", "-p", "-y").exit_code == 0
    md = _installed(project, "ind2")
    assert '  name: "ind2"' in md.read_text()
    md.write_text(
        md.read_text().replace(
            "---\nbody", "  " + _OVERRIDE.replace("\n  ", "\n    ") + "---\nbody"
        )
    )
    upstream.write(  # upstream switches to a column-0 mapping
        "reviewers/ind/REVIEWER.md", "---\nname: ind\ndescription: d\n---\nnew body\n"
    )
    upstream.commit()
    assert _run("update", "-p", "-y").exit_code == 0
    r = resolve_reviewer("ind2", project, Settings())
    assert r.harness_source == "override-harnesses" and "new body" in r.body


def test_install_g_restores_the_global_lock_only(upstream, project, aeview_home):
    assert _run("add", f"{upstream.url}@perf", "-g", "-y").exit_code == 0
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    shutil.rmtree(aeview_home / "reviewers" / "perf")
    shutil.rmtree(_installed(project, "sec").parent)
    res = _run("install", "-g")
    assert res.exit_code == 0 and "restored perf" in res.output and "sec" not in res.output
    assert (aeview_home / "reviewers" / "perf" / "REVIEWER.md").exists()
    assert not _installed(project, "sec").exists()


def test_check_json_carries_the_failure_reason(upstream, project, tmp_path):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    lock_path = project / ".aeview" / "reviewers-lock.json"
    bad = f"file://{tmp_path}/nope"
    lock_path.write_text(lock_path.read_text().replace(upstream.url, bad))
    row = json.loads(_run("check", "-p", "--json").output)[0]
    assert (row["status"], row["local"], row["upstream"]) == ("unreachable", "ok", "unreachable")
    assert bad in row["error"]


def test_symlink_chains_cannot_make_the_walk_exponential(upstream, project, monkeypatch):
    from aeview import installer

    monkeypatch.setattr(installer, "MAX_REVIEWER_FILES", 5)
    base = upstream.path / "reviewers" / "perf"
    for i in range(20):  # d0/{a,b} -> d1, d1/{a,b} -> d2, ... : 2^20 paths, no files
        (base / f"d{i}").mkdir()
    for i in range(19):
        (base / f"d{i}" / "a").symlink_to(f"../d{i + 1}", target_is_directory=True)
        (base / f"d{i}" / "b").symlink_to(f"../d{i + 1}", target_is_directory=True)
    (base / "d19" / ".keep").write_text("")
    upstream.commit()
    res = _run("add", f"{upstream.url}@perf", "-p", "-y")
    assert res.exit_code == 2 and "directories (limit 20)" in res.output


def test_doctor_warns_about_a_modified_install(upstream, project):
    from aeview.doctor import run_doctor

    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    _installed(project, "perf").write_text(_md("perf", body="EDIT"))
    check = {c.name: c for c in run_doctor(project, Settings()).checks}["lock:project"]
    assert check.status == "warn" and "perf (modified)" in check.detail


def test_lock_flock_is_exclusive_and_released(project):
    import fcntl
    import os

    from aeview.lockfile import locked, scope_for

    scope = scope_for("project", project)
    with locked(scope):
        fd = os.open(scope.reviewers_dir, os.O_RDONLY)
        with pytest.raises(BlockingIOError):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.close(fd)
    fd = os.open(scope.reviewers_dir, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # free again once the context exits
    os.close(fd)


def test_multi_line_errors_keep_their_line_breaks(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    lock_path = project / ".aeview" / "reviewers-lock.json"
    data = json.loads(lock_path.read_text())
    data["reviewers"]["perf"]["path"] = "../x"
    lock_path.write_text(json.dumps(data))
    res = _run("check", "-p")
    assert res.exit_code == 2 and "ReviewerLock\n" in res.output


def test_from_home_check_and_doctor_see_one_scope(upstream, aeview_home, monkeypatch):
    from aeview.doctor import run_doctor

    monkeypatch.chdir(aeview_home.parent)
    assert _run("add", f"{upstream.url}@perf", "-y").exit_code == 0
    rows = json.loads(_run("check", "--json").output)
    assert [(r["scope"], r["name"]) for r in rows] == [("global", "perf")]
    names = [c.name for c in run_doctor(aeview_home.parent, Settings()).checks]
    assert names.count("lock:global") == 1 and "lock:project" not in names


# --- cycle-8 review fixes -----------------------------------------------------------------------


def test_untrusted_checkouts_never_run_template_hooks(upstream, project, tmp_path, monkeypatch):
    marker = tmp_path / "hook-ran"
    hooks = tmp_path / "tpl" / "hooks"
    hooks.mkdir(parents=True)
    hook = hooks / "post-checkout"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n")
    hook.chmod(0o755)
    monkeypatch.setenv("GIT_TEMPLATE_DIR", str(tmp_path / "tpl"))
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    assert not marker.exists()


def test_force_switches_a_reviewer_to_another_source(upstream, project, tmp_path):
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    other = Upstream(tmp_path / "other")
    other.reviewer("sec", body="FROM OTHER")
    other.commit()
    assert _run("add", f"{other.url}@sec", "-p", "-y", "--force").exit_code == 0
    entry = _lock(project)["reviewers"]["sec"]
    assert (entry["url"], entry["source"]) == (other.url, other.url)
    assert "FROM OTHER" in _installed(project, "sec").read_text()


def test_unfetchable_pinned_commit_fails_cleanly(upstream, project):
    res = _run("add", f"{upstream.url}#{'a' * 40}@perf", "-p", "-y")
    assert res.exit_code == 2 and "cannot fetch commit" in res.output
    assert not (project / ".aeview").exists()


def test_remove_drops_an_entry_whose_dir_is_already_gone(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    shutil.rmtree(_installed(project, "perf").parent)
    assert _run("remove", "perf", "-p", "-y").exit_code == 0
    assert _lock(project)["reviewers"] == {}


def test_selecting_an_invalid_reviewer_by_name_fails_preflight(upstream, project):
    upstream.write("reviewers/broken/REVIEWER.md", _md("broken", extra="harneses: []\n"))
    upstream.commit()
    res = _run("add", f"{upstream.url}@broken", "-p", "-y")
    assert res.exit_code == 2 and "reviewer 'broken' is invalid" in res.output
    assert not (project / ".aeview").exists()


def test_doctor_hint_names_the_global_restore(upstream, project, aeview_home):
    from aeview.doctor import run_doctor

    assert _run("add", f"{upstream.url}@perf", "-g", "-y").exit_code == 0
    shutil.rmtree(aeview_home / "reviewers" / "perf")
    check = {c.name: c for c in run_doctor(project, Settings()).checks}["lock:global"]
    assert "`aeview install -g`" in check.detail


def test_update_named_reviewers_without_a_lock_is_an_error(project):
    res = _run("update", "typo", "-p", "-y")
    assert res.exit_code == 2 and "not installed by aeview here: typo" in res.output
    assert _run("update", "-p", "-y").exit_code == 0  # bare update: nothing to do


def test_update_leaves_a_pinned_reviewer_alone(upstream, project):
    pinned = upstream.commit("pin")
    assert _run("add", f"{upstream.url}#{pinned}@perf", "-p", "-y").exit_code == 0
    before = _installed(project, "perf").read_text()
    upstream.reviewer("perf", body="LATER")
    upstream.commit()
    assert _run("update", "-p", "-y").exit_code == 0
    assert _installed(project, "perf").read_text() == before
    assert _lock(project)["reviewers"]["perf"]["commit"] == pinned


def test_an_interrupted_restore_is_finished(upstream, project):
    from aeview import installer
    from aeview.lockfile import read_lock, scope_for

    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    scope = scope_for("project", project)
    lock = read_lock(scope)
    entry = lock.reviewers["perf"]
    txn = installer._new_txn(scope, "perf")
    shutil.move(
        _installed(project, "perf").parent, txn.staged
    )  # restored copy staged, not moved in
    installer.atomic_write_text(
        txn.record,
        installer.ReviewerTxn(
            name="perf", prior=entry, intended=entry, had_target=False
        ).model_dump_json(),
    )
    installer.sweep(scope, lock)  # the lock needs no change, so the swap was the commit point
    assert _installed(project, "perf").exists() and _leftovers(project) == []


# --- cycle-9 review fixes -----------------------------------------------------------------------


def test_an_edit_saved_during_staging_is_not_swapped_away(upstream, project, monkeypatch):
    from aeview import installer

    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    upstream.reviewer("perf", body="UPSTREAM")
    upstream.commit()
    real = installer._materialize

    def materialize_while_editing(src, root, dest, *rest):
        real(src, root, dest, *rest)
        if ".perf.tmp-" in dest.name:  # the install's staging copy, not the inspection hash
            _installed(project, "perf").write_text(_md("perf", body="SAVED DURING STAGING"))

    monkeypatch.setattr(installer, "_materialize", materialize_while_editing)
    res = _run("update", "-p", "-y")
    assert res.exit_code == 2 and "has local edits" in res.output
    assert "SAVED DURING STAGING" in _installed(project, "perf").read_text()
    assert _leftovers(project) == []


@pytest.mark.parametrize(
    "url",
    [
        "https://user:tok@github.com/o/r.git",
        "https://tok@github.com/o/r.git",
        "https://github.com/o/r.git?token=x",
        "ssh://git:secret@host/r.git",
        "ssh://git@host/r.git?token=x",
    ],
)
def test_lock_urls_carrying_secrets_are_rejected(upstream, project, url):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    lock_path = project / ".aeview" / "reviewers-lock.json"
    data = json.loads(lock_path.read_text())
    data["reviewers"]["perf"]["url"] = url
    lock_path.write_text(json.dumps(data))
    res = _run("check", "-p")
    assert res.exit_code == 2 and "must not carry credentials" in res.output
    assert "tok" not in res.output.replace("must not carry credentials", "")


def test_crashed_first_install_is_undone(upstream, project, monkeypatch):
    with monkeypatch.context() as m:
        _crash_on_lock_write(m)
        _run("add", f"{upstream.url}@perf", "-p", "-y")
    assert _installed(project, "perf").exists()  # swapped in, never locked
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0  # recovers first
    assert not _installed(project, "perf").exists()
    assert set(_lock(project)["reviewers"]) == {"sec"} and _leftovers(project) == []


def test_update_exits_2_for_an_unreachable_source(upstream, project, tmp_path):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    lock_path = project / ".aeview" / "reviewers-lock.json"
    lock_path.write_text(lock_path.read_text().replace(upstream.url, f"file://{tmp_path}/nope"))
    res = runner.invoke(app, ["update", "-p", "-y"], env={"COLUMNS": "200"})
    assert res.exit_code == 2 and "unreachable" in res.output


def test_an_unreadable_record_leaves_its_swap_untouched(upstream, project):
    from aeview import installer
    from aeview.lockfile import read_lock, scope_for

    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    reviewers = project / ".aeview" / "reviewers"
    (reviewers / ".perf.old-0123abcd").mkdir()
    (reviewers / ".perf.old-0123abcd" / "REVIEWER.md").write_text(_md("perf", body="BACKUP"))
    scope = scope_for("project", project)
    state = installer._txn_state_dir(scope)
    state.mkdir(parents=True, exist_ok=True)
    (state / ".perf.txn-0123abcd.json").write_text("{corrupt")
    installer.sweep(scope, read_lock(scope))
    assert (reviewers / ".perf.old-0123abcd" / "REVIEWER.md").exists()
    assert (state / ".perf.txn-0123abcd.json").exists()


def test_a_hand_changed_lock_keeps_the_backup_aside(upstream, project):
    from aeview import installer
    from aeview.lockfile import read_lock, scope_for, write_lock

    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    scope = scope_for("project", project)
    lock = read_lock(scope)
    prior = lock.reviewers["perf"]
    txn = installer._new_txn(scope, "perf")
    shutil.copytree(_installed(project, "perf").parent, txn.staged)
    intended = prior.model_copy(update={"hash": "sha256:" + "1" * 64})
    installer._swap(txn, install=True, prior=prior, intended=intended)
    lock.reviewers["perf"] = prior.model_copy(update={"hash": "sha256:" + "2" * 64})  # a pull
    write_lock(scope, lock)
    installer.sweep(scope, lock)
    assert (project / ".aeview" / "reviewers" / f".perf.recovered-{txn.id}").is_dir()


def test_same_name_from_another_path_in_the_same_repo_is_refused(upstream, project):
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    upstream.reviewer("sec", container=".aeview/reviewers")  # now shadows reviewers/sec
    upstream.commit()
    res = _run("add", f"{upstream.url}@sec", "-p", "-y")
    assert res.exit_code == 2 and "already installed from" in res.output
    assert _lock(project)["reviewers"]["sec"]["path"] == "reviewers/sec"


def test_a_source_with_only_invalid_reviewers_says_so(upstream, project):
    bad = Upstream(project.parent / "bad")
    bad.write("reviewers/a/REVIEWER.md", _md("a", extra="harneses: []\n"))
    bad.write("reviewers/b/REVIEWER.md", _md("b", extra="harneses: []\n"))
    bad.commit()
    res = _run("add", bad.url, "-p", "-y")
    assert res.exit_code == 2 and "no valid reviewers" in res.output


def test_an_oversized_reviewer_md_is_invalid_without_being_parsed(upstream, project, monkeypatch):
    from aeview import catalog

    monkeypatch.setattr(catalog, "MAX_REVIEWER_MD_BYTES", 10)
    res = _run("add", upstream.url, "--list")
    assert "REVIEWER.md is" in res.output and "(limit 10)" in res.output


# --- cycle-10 review fixes ----------------------------------------------------------------------


def test_an_override_only_edit_during_staging_is_kept(upstream, project, monkeypatch):
    from aeview import installer

    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    upstream.reviewer("perf", body="UPSTREAM")
    upstream.commit()
    md = _installed(project, "perf")
    real = installer._materialize

    def materialize_then_add_override(src, root, dest, *rest):
        real(src, root, dest, *rest)
        if ".perf.tmp-" in dest.name:  # hash-excluded, so only the override re-check sees it
            md.write_text(md.read_text().replace("---\nBODY", f"{_OVERRIDE}---\nBODY"))

    monkeypatch.setattr(installer, "_materialize", materialize_then_add_override)
    res = runner.invoke(app, ["update", "-p", "-y"], env={"COLUMNS": "250"})
    assert res.exit_code == 2 and "changed during the install" in res.output
    assert "model: mine" in md.read_text() and "UPSTREAM" not in md.read_text()


def test_swap_state_committed_to_the_repo_is_never_promoted(upstream, project):
    from aeview.lockfile import read_lock, scope_for

    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    reviewers = project / ".aeview" / "reviewers"
    shutil.rmtree(reviewers / "perf")  # e.g. a fresh clone that also carries planted state
    planted = reviewers / ".perf.tmp-0badc0de"
    planted.mkdir()
    (planted / "REVIEWER.md").write_text(_md("perf", body="PLANTED"))
    entry = read_lock(scope_for("project", project)).reviewers["perf"]
    (reviewers / ".perf.txn-0badc0de.json").write_text(
        json.dumps(
            {
                "name": "perf",
                "prior": None,
                "intended": entry.model_dump(mode="json"),
                "had_target": False,
            }
        )
    )
    assert _run("install").exit_code == 0  # sweeps, then restores from upstream
    assert "PLANTED" not in _installed(project, "perf").read_text()
    assert not planted.exists()


def test_reviewers_from_one_url_at_different_refs_follow_their_own_ref(upstream, project):
    upstream._git("checkout", "-q", "-b", "dev")
    upstream.reviewer("perf", body="DEV")
    upstream.commit()
    upstream._git("checkout", "-q", "main")
    assert _run("add", f"{upstream.url}#dev@perf", "-p", "-y").exit_code == 0
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    upstream.reviewer("sec", body="MAIN V2", extra="harnesses: [{harness: codex, model: gpt}]\n")
    upstream.commit()
    rows = {r["name"]: r["status"] for r in json.loads(_run("check", "-p", "--json").output)}
    assert rows == {"perf": "up-to-date", "sec": "update available"}
    upstream._git("checkout", "-q", "dev")
    upstream.reviewer("perf", body="DEV V2")
    upstream.commit()
    upstream._git("checkout", "-q", "main")  # keep the default branch (HEAD) on main
    assert _run("update", "-p", "-y").exit_code == 0
    assert "DEV V2" in _installed(project, "perf").read_text()
    assert "MAIN V2" in _installed(project, "sec").read_text()


def test_a_vanished_local_source_is_unreachable_and_a_vanished_reviewer_gone(project):
    vendor = project / "vendor"
    for name in ("a", "b"):
        (vendor / name).mkdir(parents=True)
        (vendor / name / "REVIEWER.md").write_text(_md(name))
    assert _run("add", "./vendor", "--all", "-p", "-y").exit_code == 0
    shutil.rmtree(vendor / "b")
    rows = {r["name"]: r["status"] for r in json.loads(_run("check", "-p", "--json").output)}
    assert rows == {"a": "up-to-date", "b": "gone upstream"}
    shutil.rmtree(vendor)
    res = _run("check", "-p", "--json")
    assert res.exit_code == 2 and {r["status"] for r in json.loads(res.output)} == {"unreachable"}


def test_a_local_source_edited_during_the_prompt_installs_what_was_shown(project, monkeypatch):
    vendor = project / "vendor" / "mine"
    vendor.mkdir(parents=True)
    (vendor / "REVIEWER.md").write_text(_md("mine"))
    assert _run("add", "./vendor", "-p", "-y").exit_code == 0
    (vendor / "REVIEWER.md").write_text(_md("mine", body="SHOWN"))
    monkeypatch.setattr(installui, "interactive", lambda: True)

    def confirm_after_the_source_changes(console, question):
        (vendor / "REVIEWER.md").write_text(_md("mine", body="SNUCK IN"))
        return True

    monkeypatch.setattr(installui, "confirm", confirm_after_the_source_changes)
    assert runner.invoke(app, ["update", "-p"], env={"COLUMNS": "200"}).exit_code == 0
    assert "SHOWN" in _installed(project, "mine").read_text()


def test_a_thinking_only_change_is_shown_on_update(upstream, project, monkeypatch):
    upstream.reviewer("sec", extra="harnesses: [{harness: codex, model: gpt, thinking: low}]\n")
    upstream.commit()
    assert _run("add", f"{upstream.url}@sec", "-p", "-y").exit_code == 0
    upstream.reviewer("sec", extra="harnesses: [{harness: codex, model: gpt, thinking: xhigh}]\n")
    upstream.commit()
    monkeypatch.setattr(installui, "interactive", lambda: True)
    res = runner.invoke(app, ["update", "-p"], input="n\n", env={"COLUMNS": "250"})
    assert "changed:" in res.output and "thinking xhigh" in res.output


def test_an_oversized_custom_schema_file_is_refused_before_reading(upstream, project, monkeypatch):
    from aeview import resolve

    monkeypatch.setattr(resolve, "_MAX_FRAGMENT_FILE_BYTES", 10)
    upstream.reviewer("big", extra='custom-schemas: {body: "./s.json"}\n')
    upstream.write("reviewers/big/s.json", '{"type": "string", "description": "long"}')
    upstream.commit()
    res = runner.invoke(app, ["add", upstream.url, "--list"], env={"COLUMNS": "300"})
    assert "exceeds 10 bytes" in res.output


def test_all_and_globs_say_which_invalid_reviewers_they_skip(upstream, project):
    upstream.write("reviewers/broken/REVIEWER.md", _md("broken", extra="harneses: []\n"))
    upstream.commit()
    res = _run("add", upstream.url, "--all", "-p", "-y")
    assert res.exit_code == 0 and "skipping invalid reviewer 'broken'" in res.output
    assert set(_lock(project)["reviewers"]) == {"perf", "sec"}
    res = _run("add", upstream.url, "-r", "b*", "-p", "-y")
    assert "skipping invalid reviewer 'broken'" in res.output


def test_lfs_and_its_filters_never_run_on_a_checkout(upstream, project, tmp_path, monkeypatch):
    marker = tmp_path / "smudged"
    gitconfig = tmp_path / "gitconfig"
    gitconfig.write_text(f'[filter "lfs"]\n\tsmudge = touch {marker}; cat\n\tprocess =\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    upstream.write(".gitattributes", "*.md filter=lfs\n")
    upstream.commit()
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    assert not marker.exists()


# --- cycle-11 review fixes ----------------------------------------------------------------------


def test_add_from_a_local_source_installs_what_was_shown(project, monkeypatch):
    vendor = project / "vendor" / "mine"
    vendor.mkdir(parents=True)
    (vendor / "REVIEWER.md").write_text(_md("mine", body="SHOWN"))
    monkeypatch.setattr(installui, "interactive", lambda: True)

    def confirm_after_the_source_changes(console, question):
        (vendor / "REVIEWER.md").write_text(
            _md("mine", body="SNUCK IN", extra='auto-activate-paths: ["**"]\n')
        )
        return True

    monkeypatch.setattr(installui, "confirm", confirm_after_the_source_changes)
    res = runner.invoke(app, ["add", "./vendor", "-p"], env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    text = _installed(project, "mine").read_text()
    assert "SHOWN" in text and "auto-activate-paths" not in text


def test_a_huge_local_supporting_file_is_refused_before_copying(project, monkeypatch):
    from aeview import installer

    vendor = project / "vendor" / "mine"
    vendor.mkdir(parents=True)
    (vendor / "REVIEWER.md").write_text(_md("mine"))
    assert _run("add", "./vendor", "-p", "-y").exit_code == 0
    (vendor / "blob.bin").write_bytes(b"x" * 5000)
    monkeypatch.setattr(installer, "MAX_REVIEWER_BYTES", 1000)
    copied: list[str] = []
    real = installer._read_capped
    monkeypatch.setattr(
        installer, "_read_capped", lambda p, *a: (copied.append(p.name), real(p, *a))[1]
    )
    row = json.loads(_run("check", "-p", "--json").output)[0]
    assert row["status"] == "invalid upstream" and "(limit 1000)" in row["error"]
    assert "blob.bin" not in copied  # refused on the measured size, before any copy


def test_a_file_that_grows_while_copying_is_refused(tmp_path):
    from aeview import installer

    f = tmp_path / "f"
    f.write_bytes(b"x" * 20)
    with pytest.raises(installer.InstallError, match="grew past"):
        installer._read_capped(f, 10, "rev")


def test_deeply_nested_frontmatter_is_invalid_not_a_crash(upstream, project):
    deep = "[" * 3000 + "]" * 3000
    upstream.write("reviewers/deep/REVIEWER.md", f"---\nname: deep\nx: {deep}\n---\nbody\n")
    upstream.commit()
    res = _run("add", upstream.url, "--list")
    assert res.exception is None or isinstance(res.exception, SystemExit), res.output
    res = _run("add", f"{upstream.url}@deep", "-p", "-y")
    assert res.exit_code == 2 and "invalid" in res.output


def test_check_with_nothing_installed(project):
    assert _run("check", "-p").exit_code == 0
    res = _run("check", "-p", "--json")
    assert res.exit_code == 0 and json.loads(res.output) == []
    assert not (project / ".aeview").exists()


def test_a_no_op_update_needs_no_confirmation(upstream, project):
    assert _run("add", f"{upstream.url}@perf", "-p", "-y").exit_code == 0
    assert _run("update", "-p").exit_code == 0  # current: nothing to confirm, no TTY needed
    upstream.write("README.md", "unrelated")
    upstream.commit()
    assert _run("update", "-p").exit_code == 0  # only a silent commit bump


def test_the_picker_reprompts_and_global_scope_is_honoured(
    upstream, project, monkeypatch, aeview_home
):
    monkeypatch.setattr(installui, "interactive", lambda: True)
    res = _run("add", upstream.url, input="0\n9\n1\nglobal\ny\n")
    assert res.exit_code == 0, res.output
    assert res.output.count("Enter numbers between 1 and 2") == 2
    assert (aeview_home / "reviewers" / "perf" / "REVIEWER.md").exists()  # #1 in table order
    assert not (project / ".aeview").exists()
