from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from aeview import __version__
from aeview.bundle import Bundle
from aeview.cli import (
    _dedup_plan,
    _display_path,
    _Plan,
    _PlannedDedup,
    _render_dry_run,
    _resolve_all_lenient,
    _split_reviewers,
    app,
)
from aeview.config import HarnessInstance, Settings, runs_dir
from aeview.github import PrTarget
from aeview.resolve import DedupPromptSource, ResolveError
from aeview.runstore import RunStore
from aeview.schema import DedupPlan, Invocation, RosterEntry, RunManifest, ScopeSpec
from conftest import commit, make_reviewer

_HARNESS = [{"harness": "claude-code", "model": "opus"}]


def _roster(n: int) -> list[RosterEntry]:
    return [
        RosterEntry(
            id=f"r{i}__claude-code-opus", reviewer=f"r{i}", harness="claude-code", model="opus"
        )
        for i in range(n)
    ]


def _settings_with_dedup() -> Settings:
    return Settings(
        deduplication_harness=HarnessInstance(harness="claude-code", model="opus", thinking="high")
    )


def test_dedup_plan_pinned_when_roster_gt_1():
    plan = _dedup_plan(_roster(2), _settings_with_dedup())
    assert plan is not None
    assert plan.id == "claude-code-opus-high"  # descriptor includes thinking
    assert plan.harness == "claude-code" and plan.model == "opus" and plan.thinking == "high"


def test_dedup_plan_none_for_single_review_roster():
    assert _dedup_plan(_roster(1), _settings_with_dedup()) is None


def test_dedup_plan_none_when_unconfigured():
    assert _dedup_plan(_roster(3), Settings(deduplication_harness=None)) is None


def test_none_signals_auto_mode():
    # Omitting --reviewers returns None: the auto-mode signal (default + path-activated reviewers),
    # distinct from an explicit `--reviewers default` which runs only the default.
    assert _split_reviewers(None) is None


def test_comma_separated_single_flag():
    assert _split_reviewers(["default,concurrency,tests"]) == ["default", "concurrency", "tests"]


def test_repeated_flag():
    assert _split_reviewers(["default", "concurrency"]) == ["default", "concurrency"]


def test_mixed_and_whitespace():
    assert _split_reviewers(["a, b", "c"]) == ["a", "b", "c"]


def test_all_passthrough():
    assert _split_reviewers(["all"]) == ["all"]


def test_blank_value_errors():
    # --reviewers given but empty (e.g. an empty shell var) is a mistake, not a default.
    with pytest.raises(ResolveError, match="empty"):
        _split_reviewers([""])
    with pytest.raises(ResolveError, match="empty"):
        _split_reviewers([" , "])


def test_run_blank_reviewers_exits_error(aeview_home, tmp_path, monkeypatch):
    # End-to-end: the blank-reviewers error surfaces through run() as exit 2 with guidance.
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["run", "--reviewers", "", "--scope", "working-tree"])
    assert result.exit_code == 2
    assert "empty" in result.output


def test_doctor_command_exit_codes(aeview_home, monkeypatch):
    from aeview import cli
    from aeview.doctor import Check, DoctorReport

    ok = DoctorReport([Check("harness:claude-code", "ok", "present")])
    monkeypatch.setattr(cli, "run_doctor", lambda cwd, settings: ok)
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "harness:claude-code" in result.output

    bad = DoctorReport([Check("harness:codex", "fail", "codex not found on PATH")])
    monkeypatch.setattr(cli, "run_doctor", lambda cwd, settings: bad)
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 1


def _settings():
    return Settings(fallback_reviewer_harnesses=[HarnessInstance(harness="claude-code", model="m")])


def test_resolve_all_lenient_skips_bad_reviewer(tmp_path, capsys):
    make_reviewer(tmp_path, "good", harnesses=[{"harness": "claude-code", "model": "m"}])
    make_reviewer(tmp_path, "bad", harnesses=[{"harness": "claude-code"}])  # missing model
    resolved = _resolve_all_lenient(["good", "bad"], tmp_path, _settings())
    assert [r.name for r in resolved] == ["good"]  # bad one skipped
    assert "skipping reviewer 'bad'" in capsys.readouterr().err


def test_resolve_all_lenient_all_bad_returns_empty(tmp_path, capsys):
    make_reviewer(tmp_path, "bad", harnesses=[{"harness": "claude-code"}])  # missing model
    # The only discovered reviewer is broken -> empty list (the run's hard-error guard).
    assert _resolve_all_lenient(["bad"], tmp_path, _settings()) == []
    assert "skipping reviewer 'bad'" in capsys.readouterr().err


def test_resolve_all_lenient_skips_bad_yaml_frontmatter(tmp_path, capsys):
    # End-to-end leniency: a YAMLError in frontmatter (normalized to ResolveError) is skipped.
    make_reviewer(tmp_path, "good", harnesses=[{"harness": "claude-code", "model": "m"}])
    bad = tmp_path / ".aeview" / "reviewers" / "bad"
    bad.mkdir(parents=True)
    (bad / "REVIEWER.md").write_text("---\nname: [unclosed\n---\nbody\n")  # invalid YAML
    resolved = _resolve_all_lenient(["bad", "good"], tmp_path, _settings())
    assert [r.name for r in resolved] == ["good"]
    assert "skipping reviewer 'bad'" in capsys.readouterr().err


def test_resolve_all_lenient_skips_reserved_name_in_sweep(tmp_path, capsys):
    make_reviewer(tmp_path, "good", harnesses=[{"harness": "claude-code", "model": "m"}])
    make_reviewer(tmp_path, "all", harnesses=[{"harness": "claude-code", "model": "m"}])
    # A reviewer dir literally named `all` is reserved -> skipped (loudly), not run.
    resolved = _resolve_all_lenient(["all", "good"], tmp_path, _settings())
    assert [r.name for r in resolved] == ["good"]
    assert "skipping reviewer 'all'" in capsys.readouterr().err


def test_version_flag(aeview_home):
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_dry_run_persists_nothing(aeview_home, git_repo, monkeypatch):
    monkeypatch.chdir(git_repo)
    (git_repo / "app.py").write_text("def add(a, b):\n    return a - b\n")
    result = CliRunner().invoke(app, ["run", "--scope", "working-tree", "--dry-run"])
    assert result.exit_code == 0
    assert "dry run" in result.output
    assert "roster" in result.output
    assert not any(runs_dir().iterdir())  # zero model calls AND no run dir written


def _stale_run(run_id: str = "stale-run") -> None:
    RunStore.create(run_id).write_manifest(
        RunManifest(
            run_id=run_id,
            created_at="2000-01-01T00:00:00Z",
            overall="done",
            invocation=Invocation(reviewers=["default"], scope=ScopeSpec(type="working-tree")),
            roster=[],
        )
    )


def test_run_prunes_stale_terminal_runs(aeview_home, git_repo, stub_claude, monkeypatch):
    # A real `run` triggers retention prune. keepLast=0 (no floor) so the aged stale run is the
    # outside-floor-AND-too-old case the pruner deletes.
    import json

    monkeypatch.chdir(git_repo)
    aeview_home.mkdir(parents=True, exist_ok=True)
    settings = {"retention": {"keepLast": 0, "ttlDays": 14}}
    (aeview_home / "settings.json").write_text(json.dumps(settings))
    _stale_run()
    (git_repo / "app.py").write_text("def add(a, b):\n    return a - b\n")
    CliRunner().invoke(app, ["run", "--scope", "working-tree"])
    assert "stale-run" not in {p.name for p in runs_dir().iterdir()}


def test_run_reconciles_and_prunes_crashed_running_run(
    aeview_home, git_repo, stub_claude, monkeypatch
):
    # A crashed run stuck 'running' (dead pid) is reconciled to 'interrupted' at the start of a
    # real run, which makes it a prune candidate (keepLast=0 + old) -> the stuck-running leak is
    # collected instead of lingering forever.
    import json

    monkeypatch.chdir(git_repo)
    aeview_home.mkdir(parents=True, exist_ok=True)
    settings = {"retention": {"keepLast": 0, "ttlDays": 14}}
    (aeview_home / "settings.json").write_text(json.dumps(settings))
    RunStore.create("crashed").write_manifest(
        RunManifest(
            run_id="crashed",
            created_at="2000-01-01T00:00:00Z",
            overall="running",
            invocation=Invocation(reviewers=["default"], scope=ScopeSpec(type="working-tree")),
            roster=[],
            pid=999_999,  # dead
        )
    )
    (git_repo / "app.py").write_text("def add(a, b):\n    return a - b\n")
    CliRunner().invoke(app, ["run", "--scope", "working-tree"])
    assert "crashed" not in {p.name for p in runs_dir().iterdir()}


def test_dry_run_does_not_prune_existing_runs(aeview_home, git_repo, monkeypatch):
    # --dry-run persists nothing AND has no side effects: an old terminal run is NOT pruned.
    monkeypatch.chdir(git_repo)
    _stale_run()
    (git_repo / "app.py").write_text("def add(a, b):\n    return a - b\n")
    result = CliRunner().invoke(app, ["run", "--scope", "working-tree", "--dry-run"])
    assert result.exit_code == 0
    assert (runs_dir() / "stale-run").exists()  # preview must not delete history


def test_run_passes_configured_timeout_to_fan_out(aeview_home, git_repo, stub_claude, monkeypatch):
    # The `run` path threads settings.reviewTimeoutSeconds into fan_out (resume has its own test).
    import json

    from aeview import cli

    monkeypatch.chdir(git_repo)
    aeview_home.mkdir(parents=True, exist_ok=True)
    (aeview_home / "settings.json").write_text(
        json.dumps(
            {"reviewTimeoutSeconds": 555, "overrideHarnessBinaries": {"claude-code": "/x/claude"}}
        )
    )
    captured: dict = {}

    async def fake_fan_out(
        store,
        roster,
        prompts,
        cwd,
        timeout=None,
        override_harness_binaries=None,
        schema_by_reviewer=None,
        on_update=None,
    ):
        captured["timeout"] = timeout
        captured["override_harness_binaries"] = override_harness_binaries
        return []

    monkeypatch.setattr(cli, "fan_out", fake_fan_out)
    (git_repo / "app.py").write_text("def add(a, b):\n    return a - b\n")
    CliRunner().invoke(app, ["run", "--scope", "working-tree"])
    assert captured["timeout"] == 555
    # settings.overrideHarnessBinaries also threads to fan_out (the per-harness binary override).
    assert captured["override_harness_binaries"] == {"claude-code": "/x/claude"}


def test_run_surfaces_ignored_files_on_stderr(aeview_home, git_repo, stub_claude, monkeypatch):
    # The "never silently" contract: a real run reports what .aeviewignore excluded.
    commit(git_repo, ".aeviewignore", "*.lock\n", "add ignore")
    (git_repo / "app.py").write_text("def add(a, b):\n    return a - b\n")
    (git_repo / "uv.lock").write_text("lock\n")
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(app, ["run", "--scope", "working-tree"])
    # On stderr specifically, so it never pollutes the report/--json on stdout.
    assert "excluded 1 file(s) via .aeviewignore" in result.stderr
    # The inverse half of "never silently": no reviewer matched, so no auto-activated notice fires.
    assert "auto-activated" not in result.stderr


def test_run_surfaces_auto_activated_on_stderr(aeview_home, git_repo, stub_claude, monkeypatch):
    # The "never silently" contract for auto mode: a bare run reports which reviewers its changed
    # paths pulled in, on stderr (mirrors the .aeviewignore notice).
    make_reviewer(git_repo, "py", harnesses=_HARNESS, auto_activate_paths=["*.py"])
    (git_repo / "feature.py").write_text("x = 1\n")
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(app, ["run", "--scope", "working-tree"])  # no --reviewers = auto
    assert "auto-activated 1 reviewer(s): py" in result.stderr


def test_bare_run_uses_auto_scope_and_auto_reviewers(
    aeview_home, git_repo, stub_claude, monkeypatch
):
    # The headline command: `aeview run` with no flags = auto scope (a dirty tree -> working-tree)
    # + auto reviewers (default + path-activated). Nothing else exercises the fully-default path.
    make_reviewer(git_repo, "py", harnesses=_HARNESS, auto_activate_paths=["*.py"])
    (git_repo / "feature.py").write_text("x = 1\n")  # untracked -> dirty -> auto picks working-tree
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(app, ["run"])
    assert "auto-activated 1 reviewer(s): py" in result.stderr
    assert result.exit_code in (0, 1)  # a real review verdict, not a resolution/scope error (2)
    # ...and the activated reviewer actually executed via the true default path (scope=auto).
    run = next(iter(runs_dir().iterdir()))
    manifest = json.loads((run / "run.json").read_text())
    assert "py" in {e["reviewer"] for e in manifest["roster"]}


def test_run_json_stdout_unpolluted_by_ignore_notice(
    aeview_home, git_repo, stub_claude, monkeypatch
):
    # --json: stdout must be the parseable report only; the exclusion notice goes to stderr.
    commit(git_repo, ".aeviewignore", "*.lock\n", "add ignore")
    (git_repo / "app.py").write_text("def add(a, b):\n    return a - b\n")
    (git_repo / "uv.lock").write_text("lock\n")
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(app, ["run", "--scope", "working-tree", "--json"])
    json.loads(result.stdout)  # stdout parses as the report JSON
    assert ".aeviewignore" not in result.stdout
    assert "excluded 1 file(s) via .aeviewignore" in result.stderr


def test_run_json_stdout_unpolluted_by_auto_activated_notice(
    aeview_home, git_repo, stub_claude, monkeypatch
):
    # The auto-activated notice must also stay on stderr so `run --json` stdout is valid JSON.
    make_reviewer(git_repo, "py", harnesses=_HARNESS, auto_activate_paths=["*.py"])
    (git_repo / "feature.py").write_text("x = 1\n")
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(app, ["run", "--scope", "working-tree", "--json"])
    json.loads(result.stdout)  # stdout parses as the report JSON
    assert "auto-activated" not in result.stdout
    assert "auto-activated 1 reviewer(s): py" in result.stderr


def test_run_surfaces_the_scope_notice_on_stderr_only(
    aeview_home, git_repo, stub_claude, monkeypatch
):
    # The scope's heads-up (e.g. "local HEAD has commits not pushed to the PR") reaches the user on
    # stderr, never polluting --json stdout.
    from aeview import cli

    real_resolve = cli.resolve_scope

    def resolve_with_notice(*args, **kwargs):
        resolved = real_resolve(*args, **kwargs)
        resolved.notice = "local HEAD has 1 commit(s) not pushed to the PR"
        return resolved

    monkeypatch.setattr(cli, "resolve_scope", resolve_with_notice)
    (git_repo / "app.py").write_text("def add(a, b):\n    return a - b\n")
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(app, ["run", "--scope", "working-tree", "--json"])
    json.loads(result.stdout)
    assert "not pushed" not in result.stdout
    assert "aeview: local HEAD has 1 commit(s) not pushed to the PR" in result.stderr


def test_run_json_is_the_gate_while_result_stays_full(
    aeview_home, git_repo, stub_claude, monkeypatch
):
    # `run --json` emits the gate (full findings minus the result-only fields, plus run_id); the
    # persisted report.json (what `result` reads) stays the full report.
    monkeypatch.chdir(git_repo)
    (git_repo / "app.py").write_text("def add(a, b):\n    return a - b\n")
    result = CliRunner().invoke(app, ["run", "--scope", "working-tree", "--json"])
    gate = json.loads(result.stdout)
    assert result.exit_code == 1  # the stub plants a bug -> needs-attention -> exit 1
    assert gate["run_id"]  # exposed so a caller can fetch the exact result
    assert "usage" not in gate and "next_steps" not in gate
    # the seeded default reviewer is a single-review roster, so the gate omits dedup entirely
    # (nothing to deduplicate); the full dedup block still lives in report.json / result, below
    assert "dedup" not in gate
    assert gate["findings"], "the stub plants a finding"
    f = gate["findings"][0]
    assert "id" not in f  # per-finding id is result-only
    assert f["body"] and f["recommendation"] and f["sources"]  # agent-facing detail stays in run
    # the on-disk report.json (what `result` reads) is the FULL report — fetched via the gate's
    # own run_id, so the assertion is tied to the exact run this command created.
    full = json.loads((runs_dir() / gate["run_id"] / "report.json").read_text())
    assert "usage" in full and "next_steps" in full
    assert "id" in full["findings"][0]
    assert {"harness", "reason", "warning"} <= set(full["dedup"])
    # and `aeview result --json` (the command, not just the on-disk file) emits that full report
    result_out = CliRunner().invoke(app, ["result", gate["run_id"], "--json"])
    result_full = json.loads(result_out.stdout)
    assert result_out.exit_code == 1  # result exits the run's verdict too
    assert "usage" in result_full and "next_steps" in result_full
    assert "id" in result_full["findings"][0]
    # the kept fields match across the two commands by value, not just by name (the "reads against
    # both" contract), end-to-end through both serializers
    assert gate["verdict"] == result_full["verdict"]
    assert gate["summary"] == result_full["summary"]
    assert gate["coverage"] == result_full["coverage"]
    assert gate["findings"][0] == {k: v for k, v in result_full["findings"][0].items() if k != "id"}


def test_run_json_gate_keeps_dedup_for_multi_review_roster(
    aeview_home, git_repo, stub_claude, monkeypatch
):
    # A multi-review roster's gate carries dedup status (run_gate_dict's keep-branch), exercised
    # end-to-end through run -> merge -> coverage -> gate; report.json keeps the full dedup block.
    # (The single-review omit-branch is covered by the test above.)
    make_reviewer(
        git_repo,
        "multi",
        harnesses=[
            {"harness": "claude-code", "model": "opus"},
            {"harness": "claude-code", "model": "sonnet"},
        ],
    )
    (git_repo / "app.py").write_text("def add(a, b):\n    return a - b\n")
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(
        app, ["run", "--reviewers", "multi", "--scope", "working-tree", "--json"]
    )
    gate = json.loads(result.stdout)
    assert result.exit_code == 1  # the stub plants a bug -> needs-attention, a real verdict path
    assert gate["dedup"] == {"status": "ok"}  # stub dedup groups nothing -> ok, and it IS reported
    full = json.loads((runs_dir() / gate["run_id"] / "report.json").read_text())
    assert {"harness", "reason", "warning"} <= set(full["dedup"])  # result keeps the full block


def test_run_human_gate_omits_cost(aeview_home, git_repo, stub_claude, monkeypatch):
    # The human `run` gate suppresses the cost line (usage is result-only). The stub emits a nonzero
    # cost, so a regression that flips this path back to render_human's default (gate=False, full)
    # would leak `cost:` into stdout and fail here.
    monkeypatch.chdir(git_repo)
    (git_repo / "app.py").write_text("def add(a, b):\n    return a - b\n")
    result = CliRunner().invoke(app, ["run", "--scope", "working-tree"])
    assert result.exit_code in (0, 1)  # a real verdict, not a resolution/scope error
    assert "cost:" not in result.stdout
    # self-validating: the same run's `result` (human) DOES show a cost line, so the negative
    # assertion above can't pass vacuously when the total is zero (run hides cost, result shows it).
    run_id = next(iter(runs_dir().iterdir())).name
    result_human = CliRunner().invoke(app, ["result", run_id])
    assert "cost:" in result_human.stdout


def test_run_rejects_removed_output_flag(aeview_home, tmp_path):
    # --output was removed (use `run --json > file` + `result`); pin it's gone so a silent revival
    # (e.g. re-adding a full-report file write) fails loudly. aeview_home isolates the callback's
    # config seeding; Click rejects the unknown option at parse time, before any run planning.
    out = tmp_path / "report.json"
    result = CliRunner().invoke(app, ["run", "--scope", "working-tree", "--output", str(out)])
    assert result.exit_code == 2  # usage error
    assert "No such option" in result.output  # rejected at parse, not a later validation exit 2
    assert not out.exists()


def _dry_plan(
    n_reviews: int = 1,
    *,
    mode: str = "inline",
    thinking: str | None = None,
    ignored: list[str] | None = None,
    auto_activated: list[str] | None = None,
    dedup: _PlannedDedup | None = None,
) -> _Plan:
    roster = [
        RosterEntry(
            id=f"r__h{i}", reviewer="r", harness="claude-code", model=f"m{i}", thinking=thinking
        )
        for i in range(n_reviews)
    ]
    bundle = Bundle(
        mode=mode,
        scope=ScopeSpec(type="branch", base="main"),
        diff="x",
        summary="s",
        diff_bytes=123,
    )
    return _Plan(
        names=["r"],
        reviewers=[],
        roster=roster,
        bundle=bundle,
        ignored=ignored or [],
        auto_activated=auto_activated or [],
        dedup=dedup,
    )


def test_dry_run_render_single_review_skips_dedup():
    out = _render_dry_run(_dry_plan(1))
    assert "scope: branch (base main)" in out
    assert "bundle: inline, 123 bytes" in out
    assert "roster (1 review):" in out  # singular
    assert "dedup: skipped (single review)" in out


def test_dry_run_render_lists_ignored_files():
    out = _render_dry_run(_dry_plan(1, ignored=["dist/x.js", "uv.lock"]))
    assert "ignored (2 via .aeviewignore): dist/x.js, uv.lock" in out


def test_dry_run_render_no_ignored_shows_dash():
    out = _render_dry_run(_dry_plan(1))  # the common case: nothing ignored
    assert "ignored (0 via .aeviewignore): —" in out


def test_dry_run_render_lists_auto_activated():
    out = _render_dry_run(_dry_plan(1, auto_activated=["py", "docs"]))
    assert "auto-activated (2 via auto-activate-paths): py, docs" in out


def test_dry_run_render_no_auto_activated_shows_dash():
    out = _render_dry_run(_dry_plan(1))  # explicit/no-match: nothing auto-activated
    assert "auto-activated (0 via auto-activate-paths): —" in out


def test_dry_run_render_multi_with_dedup_harness():
    planned = _PlannedDedup(
        plan=DedupPlan(id="claude-code-opus", harness="claude-code", model="opus"),
        source=DedupPromptSource(text="x", source=Path("/repo/.aeview/DEDUPLICATION.md")),
    )
    out = _render_dry_run(_dry_plan(2, dedup=planned))
    assert "roster (2 reviews):" in out  # plural
    assert "dedup: claude-code opus" in out
    assert "dedup prompt: /repo/.aeview/DEDUPLICATION.md" in out


def test_dry_run_render_multi_without_dedup_harness():
    out = _render_dry_run(_dry_plan(2))  # roster > 1 but no planned dedup -> not configured
    assert "dedup: not configured" in out


def test_dry_run_render_lists_roster_entries():
    # The per-entry roster preview is the point of --dry-run; pin one entry line + thinking suffix.
    out = _render_dry_run(_dry_plan(1, thinking="high"))
    assert "  - r__h0  (claude-code m0 thinking=high)" in out


def test_dry_run_render_self_collect_mode_label():
    out = _render_dry_run(_dry_plan(1, mode="self-collect"))
    assert "bundle: self-collect, 123 bytes" in out


def test_failed_planning_does_not_prune(aeview_home, tmp_path, monkeypatch):
    # prune runs only after planning succeeds: an erroring command must not delete history.
    monkeypatch.chdir(tmp_path)
    _stale_run()
    result = CliRunner().invoke(app, ["run", "--reviewers", "nope", "--scope", "working-tree"])
    assert result.exit_code == 2  # unknown reviewer -> planning fails before prune
    assert (runs_dir() / "stale-run").exists()


# --- --post-comments ------------------------------------------------------------------


def test_dry_run_render_includes_post_comments_target():
    target = PrTarget(number=7, url="https://github.com/o/r/pull/7")
    out = _render_dry_run(_dry_plan(1), pr_target=target)
    assert "will post a live progress comment, then a review, to PR #7" in out


def test_post_comments_requires_pr_scope(aeview_home, git_repo, monkeypatch):
    # The flag is meaningless off --scope pr; reject it loudly before any work (exit 2).
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(app, ["run", "--scope", "working-tree", "--post-comments"])
    assert result.exit_code == 2
    assert "--post-comments only works with --scope pr" in result.stderr


def test_post_comments_no_open_pr_errors(aeview_home, git_repo, stub_claude, stub_gh, monkeypatch):
    # No PR for the branch -> fail fast before the fan-out, with an actionable message.
    monkeypatch.setenv("AEVIEW_GH_NO_PR", "1")
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"]
    )
    assert result.exit_code == 2
    assert "found none" in result.stderr and "gh pr create" in result.stderr


def test_post_comments_dry_run_reports_target(aeview_home, git_repo, stub_gh, monkeypatch):
    # --dry-run resolves (and requires) the PR and previews the post, but posts nothing.
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments", "--dry-run"]
    )
    assert result.exit_code == 0
    assert "will post a live progress comment, then a review, to PR #7" in result.stdout


def test_post_comments_posts_review_to_pr(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # End-to-end: a real run posts one COMMENT review to the PR. The stub finding (app.py:2) isn't
    # in the canned pr diff (pr_file.py), so it lands in the summary, not as an inline comment.
    cap = tmp_path / "review.json"
    monkeypatch.setenv("AEVIEW_GH_CAPTURE", str(cap))
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments", "--json"]
    )
    assert result.exit_code == 1  # the stub plants a finding -> needs-attention
    json.loads(result.stdout)  # the --json gate stays valid JSON on stdout (post line is on stderr)
    assert "posted a review to the PR (0 inline, 1 in the summary)" in result.stderr
    posted = json.loads(cap.read_text())
    assert posted["event"] == "COMMENT"
    assert posted["commit_id"] == "deadbeefcafe"  # the stub PR head sha, anchoring the review
    assert "comments" not in posted  # the unanchored finding is summarised, not inline
    assert "<!-- aeview:review run=" in posted["body"]
    # The reviewers table from the progress comment carries over with the final status.
    assert "#### Reviewers" in posted["body"]
    assert "| default | claude-code |" in posted["body"]
    assert "✅ done · 1 finding |" in posted["body"]


def test_post_comments_skips_post_when_no_reviews_contributed(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # Every review fails -> contributed == 0 -> verdict is `error`, not a real review. Don't post a
    # content-free "error" note to the PR.
    stub_claude("error")
    cap = tmp_path / "review.json"
    monkeypatch.setenv("AEVIEW_GH_CAPTURE", str(cap))
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"]
    )
    assert result.exit_code == 2  # error verdict (no reviews contributed)
    assert "not posting to the PR" in result.stderr
    assert not cap.exists()  # nothing was posted to GitHub


def test_posted_review_table_shows_each_reviews_final_status(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # A mixed run: one instance contributes, the other fails — the posted table says which.
    from aeview.harness import claude_code

    real_query = claude_code.query

    async def query(*, prompt, options, transport=None):
        if options.model == "broken":
            raise RuntimeError("model unavailable")
        async for message in real_query(prompt=prompt, options=options, transport=transport):
            yield message

    monkeypatch.setattr(claude_code, "query", query)
    make_reviewer(
        git_repo,
        "mix",
        harnesses=[
            {"harness": "claude-code", "model": "opus"},
            {"harness": "claude-code", "model": "broken"},
        ],
    )
    cap = tmp_path / "review.json"
    monkeypatch.setenv("AEVIEW_GH_CAPTURE", str(cap))
    monkeypatch.chdir(git_repo)
    CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "mix", "--post-comments"])
    body = json.loads(cap.read_text())["body"]
    assert "| mix | claude-code | opus | ✅ done · 1 finding |" in body
    assert "| mix | claude-code | broken | ❌ failed |" in body


def _gh_calls(log: Path) -> list[tuple[str, str]]:
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    return [(c["method"], c["endpoint"]) for c in calls]


def _only_run() -> RunStore:
    [run_dir] = [d for d in runs_dir().iterdir() if d.is_dir()]
    return RunStore(run_dir.name)


def test_post_comments_progress_comment_lifecycle(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # The progress comment is posted before the fan-out, edited live, and deleted only after the
    # review is posted; run.json records the review and that the comment is gone.
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"]
    )
    assert result.exit_code == 1
    assert "posted a live progress comment to PR #7" in result.stderr
    calls = _gh_calls(log)
    assert calls[0] == ("POST", "repos/o/r/issues/7/comments")
    assert calls[-2] == ("POST", "repos/o/r/pulls/7/reviews")
    assert calls[-1] == ("DELETE", "repos/o/r/issues/comments/9001")
    assert ("PATCH", "repos/o/r/issues/comments/9001") in calls[1:-2]
    manifest = _only_run().read_manifest()
    assert manifest.pr is not None and manifest.pr.head_sha == "deadbeefcafe"
    assert manifest.pr_post is not None and manifest.pr_post.review_url
    assert manifest.pr_post.progress_comment_id is None


def test_pr_scope_without_post_comments_never_calls_the_github_api(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # No progress comment, no sweep (even with a stale local run on this PR), no review: only
    # --post-comments touches `gh api`; plain --scope pr reads diff + PR metadata via `gh pr`.
    _stale_pr_run("dead-run", 555)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default"])
    assert result.exit_code == 1
    assert not log.exists()
    live_runs = [d.name for d in runs_dir().iterdir() if d.is_dir() and d.name != "dead-run"]
    assert len(live_runs) == 1
    m = RunStore(live_runs[0]).read_manifest()
    assert m.pr is not None and m.pr.head_sha == "deadbeefcafe" and m.pr.base_ref == "main"
    assert m.pr_post is None and not m.invocation.post_comments


def test_post_comments_progress_post_failure_aborts_before_the_run(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    monkeypatch.setenv("AEVIEW_GH_COMMENT_FAIL", "post")
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"]
    )
    assert result.exit_code == 2
    assert "could not post the progress comment" in result.stderr
    assert not any(d.is_dir() for d in runs_dir().iterdir())  # no panel was spent
    assert _gh_calls(log) == [("POST", "repos/o/r/issues/7/comments")]


def _stale_pr_run(run_id: str, comment_id: int, *, number=7, live=False) -> None:
    import os

    from aeview.schema import PrPost, ReviewedPr

    store = RunStore.create(run_id)
    store.write_manifest(
        RunManifest(
            run_id=run_id,
            created_at="2026-01-01T00:00:00.000000Z",
            overall="running" if live else "interrupted",
            invocation=Invocation(
                reviewers=["default"], scope=ScopeSpec(type="pr"), post_comments=True
            ),
            roster=[],
            pid=os.getpid() if live else None,
            pr=ReviewedPr(
                target=PrTarget(
                    number=number, url=f"https://github.com/o/r/pull/{number}", owner="o", repo="r"
                )
            ),
            pr_post=PrPost(progress_comment_id=comment_id),
        )
    )


def test_post_comments_sweeps_only_this_prs_dead_local_progress_comments(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    _stale_pr_run("dead-run", 555)
    _stale_pr_run("live-run", 556, live=True)  # another run still driving its comment
    _stale_pr_run("other-pr", 557, number=8)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    monkeypatch.chdir(git_repo)
    CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"])
    deletes = [e for m, e in _gh_calls(log) if m == "DELETE"]
    assert "repos/o/r/issues/comments/555" in deletes
    assert not any(e.endswith(("/556", "/557")) for e in deletes)
    swept = RunStore("dead-run").read_manifest().pr_post
    assert swept is not None and swept.progress_comment_id is None  # later sweeps skip it


def test_resume_finishes_the_progress_comment_and_posts_the_review(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # A run whose every review failed leaves a "failed" progress comment and posts nothing; resuming
    # it takes the same comment back, then posts the review and deletes the comment.
    stub_claude("error")
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    monkeypatch.chdir(git_repo)
    first = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"]
    )
    assert first.exit_code == 2 and "not posting to the PR" in first.stderr
    last_body = json.loads(json.loads(log.read_text().splitlines()[-1])["body"])["body"]
    assert "❌ **failed**" in last_body and "no review was posted" in last_body
    assert not any(m == "DELETE" for m, _ in _gh_calls(log))  # left for a resume / the sweep

    stub_claude("ok")
    log.unlink()
    store = _only_run()
    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert resumed.exit_code == 1
    calls = _gh_calls(log)
    assert calls[0] == ("PATCH", "repos/o/r/issues/comments/9001")  # same comment, not a new one
    assert ("POST", "repos/o/r/pulls/7/reviews") in calls
    assert calls[-1] == ("DELETE", "repos/o/r/issues/comments/9001")
    pr_post = store.read_manifest().pr_post
    assert pr_post is not None and pr_post.review_url and pr_post.progress_comment_id is None


def test_post_comments_marks_the_comment_interrupted_on_ctrl_c(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    from aeview import cli

    async def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run_reviews_and_merge", interrupted)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"]
    )
    assert result.exit_code != 0  # the interrupt still propagates
    last = json.loads(log.read_text().splitlines()[-1])
    assert (last["method"], last["endpoint"]) == ("PATCH", "repos/o/r/issues/comments/9001")
    body = json.loads(last["body"])["body"]
    assert "⚠️ **interrupted**" in body
    assert f"aeview resume {_only_run().run_id}" in body


def test_post_comments_marks_the_comment_failed_on_an_unexpected_error(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    from aeview import cli

    async def crash(*args, **kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cli, "_run_reviews_and_merge", crash)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    monkeypatch.chdir(git_repo)
    result = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"]
    )
    assert isinstance(result.exception, RuntimeError)
    body = json.loads(json.loads(log.read_text().splitlines()[-1])["body"])["body"]
    assert "❌ **failed**" in body and "unexpected error" in body


def test_post_comments_posts_while_the_run_still_reads_live(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch
):
    # Terminal only after posting: a concurrent sweep/resume must not treat a posting run as dead.
    from aeview import cli

    seen: list[str] = []
    real_post = cli.post_review

    def spy(target, report, run_id, *rest, **kwargs):
        seen.append(RunStore(run_id).read_manifest().overall)
        return real_post(target, report, run_id, *rest, **kwargs)

    monkeypatch.setattr(cli, "post_review", spy)
    monkeypatch.chdir(git_repo)
    CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"])
    assert seen == ["running"]
    assert _only_run().read_manifest().overall == "done"


def test_post_comments_sweeps_before_pruning(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # Pruning first would rmtree a stale run (and its recorded comment id) before the sweep saw it.
    from aeview import cli

    _stale_pr_run("dead-run", 555)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    swept_at_prune: list[bool] = []
    monkeypatch.setattr(
        cli,
        "prune_runs",
        lambda retention: swept_at_prune.append(
            ("DELETE", "repos/o/r/issues/comments/555") in _gh_calls(log)
        ),
    )
    monkeypatch.chdir(git_repo)
    CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"])
    assert swept_at_prune == [True]


def test_resume_does_not_repost_after_an_ambiguous_post(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # A timed-out reviews POST may have created the review; resume must not post it again.
    monkeypatch.setenv("AEVIEW_GH_API_FAIL", "timeout")
    monkeypatch.chdir(git_repo)
    first = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"]
    )
    assert "failed ambiguously" in first.stderr
    store = _only_run()
    pr_post = store.read_manifest().pr_post
    assert pr_post is not None and pr_post.review_attempted and pr_post.review_url is None

    monkeypatch.delenv("AEVIEW_GH_API_FAIL")
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert "may have succeeded; not re-posting" in resumed.stderr
    assert not log.exists()  # no review POST (nor any other API call)


def test_resume_that_reruns_reviews_posts_the_new_report(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # The first post covered the earlier report; a resume that re-runs a review makes a new one.
    monkeypatch.chdir(git_repo)
    CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"])
    store = _only_run()
    [review] = store.read_reviews()
    review.status = "failed"  # as if it had failed (e.g. a usage limit) and been posted without it
    store.write_review(review)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert resumed.exit_code == 1
    calls = _gh_calls(log)
    assert calls[0] == ("POST", "repos/o/r/issues/7/comments")  # the old comment was deleted
    assert ("POST", "repos/o/r/pulls/7/reviews") in calls


def test_definite_post_failure_lets_resume_retry(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # GitHub definitely rejected it (nothing posted), so unlike an ambiguous failure, a resume of
    # the all-done run retries the post.
    from aeview import cli
    from aeview.github import GitHubError

    real_post = cli.post_review
    reject = [True]
    overall_at_post: list[str] = []

    def post(target, report, run_id, *rest, **kwargs):
        if reject[0]:
            raise GitHubError("HTTP 422 and the fallback comment also failed")
        overall_at_post.append(RunStore(run_id).read_manifest().overall)
        return real_post(target, report, run_id, *rest, **kwargs)

    monkeypatch.setattr(cli, "post_review", post)
    monkeypatch.chdir(git_repo)
    CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"])
    store = _only_run()
    pr_post = store.read_manifest().pr_post
    assert pr_post is not None and not pr_post.review_attempted and pr_post.review_url is None

    reject[0] = False
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    CliRunner().invoke(app, ["resume", store.run_id])
    assert ("POST", "repos/o/r/pulls/7/reviews") in _gh_calls(log)
    assert overall_at_post == ["running"]  # the post-only resume owns the run while posting
    assert store.read_manifest().overall == "done"


def test_sweep_rechecks_liveness_before_deleting(aeview_home, stub_gh, monkeypatch, tmp_path):
    # The snapshot says interrupted, but a resume has since taken the run over: don't delete.
    from aeview import cli

    _stale_pr_run("resumed-run", 555, live=True)
    snapshot = RunStore("resumed-run").read_manifest()
    snapshot.overall, snapshot.pid = "interrupted", None
    monkeypatch.setattr(cli, "list_manifests", lambda: [snapshot])
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    target = PrTarget(number=7, url="https://github.com/o/r/pull/7", owner="o", repo="r")
    cli._sweep_stale_progress(target, tmp_path)
    assert not log.exists()


def test_merge_settings_carries_the_pinned_dedup_plan():
    # run/resume re-merge with the harness frozen in run.json, never current settings.json.
    from aeview.cli import _merge_settings

    plan = DedupPlan(id="x", harness="codex", model="gpt-5.5", thinking="high")
    settings = _merge_settings(plan, {"codex": "/x/codex"})
    pinned = settings.deduplication_harness
    assert pinned is not None
    assert (pinned.harness, pinned.model, pinned.thinking) == ("codex", "gpt-5.5", "high")
    # live overrides ride alongside the pinned dedup harness
    assert settings.override_harness_binaries == {"codex": "/x/codex"}
    assert _merge_settings(None, {}).deduplication_harness is None


def test_display_path_collapses_home_with_boundary_guard(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    assert _display_path(home / ".aeview" / "x") == "~/.aeview/x"
    assert _display_path(home) == "~"
    # a sibling that merely shares the home string as a prefix must NOT be collapsed
    assert _display_path(tmp_path / "homework") == str(tmp_path / "homework")


# --- aeview post-comments (posting a historic run) ------------------------------------


def _run_pr_without_posting(git_repo, monkeypatch) -> RunStore:
    monkeypatch.chdir(git_repo)
    res = CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default"])
    assert res.exit_code == 1
    return _only_run()


def test_post_comments_cmd_posts_historic_pr_run(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    before = store.read_manifest()
    assert before.pr is not None
    assert before.pr.head_sha == "deadbeefcafe"
    assert before.pr.base_ref == "main"
    assert before.pr.target == PrTarget(
        number=7, url="https://github.com/o/r/pull/7", owner="o", repo="r"
    )
    assert before.pr_post is None

    cap = tmp_path / "review.json"
    monkeypatch.setenv("AEVIEW_GH_CAPTURE", str(cap))
    posted = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert posted.exit_code == 0  # posting succeeds even when report verdict is needs-attention
    assert "posted a review to the PR (0 inline, 1 in the summary)" in posted.stdout
    body = json.loads(cap.read_text())
    assert body["event"] == "COMMENT"
    assert body["commit_id"] == "deadbeefcafe"
    assert f"<!-- aeview:review run={store.run_id} -->" in body["body"]
    assert "#### Reviewers" in body["body"]
    assert "| default | claude-code |" in body["body"]

    after_manifest = store.read_manifest()
    assert after_manifest.pr_post is not None
    assert after_manifest.pr_post.review_url and after_manifest.pr_post.review_attempted
    assert not after_manifest.invocation.post_comments


def test_post_comments_cmd_defaults_to_latest_run_and_supports_json(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    cap = tmp_path / "review.json"
    monkeypatch.setenv("AEVIEW_GH_CAPTURE", str(cap))
    posted = CliRunner().invoke(app, ["post-comments", "--json"])
    assert posted.exit_code == 0
    data = json.loads(posted.stdout)
    assert data["run_id"] == store.run_id
    assert data["pr"]["number"] == 7
    assert data["head_sha"] == "deadbeefcafe"
    assert data["inline"] == 0 and data["in_body"] == 1
    assert data["fallback_reason"] is None
    assert "pullrequestreview" in data["url"]


def test_post_comments_cmd_works_when_original_cwd_was_deleted(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    manifest = store.read_manifest()
    manifest.cwd = tmp_path / "deleted-worktree"
    store.write_manifest(manifest)

    cap = tmp_path / "review.json"
    monkeypatch.setenv("AEVIEW_GH_CAPTURE", str(cap))
    monkeypatch.chdir(tmp_path)
    posted = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert posted.exit_code == 0
    assert cap.exists()


def test_post_comments_cmd_rejects_non_pr_scope(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch
):
    (git_repo / "app.py").write_text("x = 1\n")
    monkeypatch.chdir(git_repo)
    assert (
        CliRunner()
        .invoke(app, ["run", "--scope", "working-tree", "--reviewers", "default"])
        .exit_code
        == 1
    )
    res = CliRunner().invoke(app, ["post-comments", _only_run().run_id])
    assert res.exit_code == 2
    assert "only works for runs with --scope pr" in res.stderr


def test_post_comments_cmd_rejects_running_run(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    import os

    store = _run_pr_without_posting(git_repo, monkeypatch)
    manifest = store.read_manifest()
    manifest.overall = "running"
    manifest.pid = os.getpid()
    store.write_manifest(manifest)

    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    res = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res.exit_code == 2
    assert "still running" in res.stderr

    # `--force` bypasses only the duplicate-post guard, never the live-run check.
    forced = CliRunner().invoke(app, ["post-comments", store.run_id, "--force"])
    assert forced.exit_code == 2
    assert "still running" in forced.stderr
    assert not log.exists()
    assert store.read_manifest().pr_post is None


def test_post_comments_cmd_rejects_unreadable_frozen_diff(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    (store.bundle_dir / "inline_bundle.diff").unlink()
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    res = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res.exit_code == 2
    assert "frozen diff is unreadable" in res.stderr
    assert not log.exists()


def test_post_comments_cmd_rejects_missing_report_and_error_verdict(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    store.clear_report()
    res = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res.exit_code == 2
    assert "has no report yet" in res.stderr

    stub_claude("error")
    monkeypatch.chdir(git_repo)
    err_run = CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default"])
    assert err_run.exit_code == 2
    res = CliRunner().invoke(app, ["post-comments"])
    assert res.exit_code == 2
    assert "no reviews contributed" in res.stderr


def test_post_comments_cmd_rejects_missing_recorded_head_sha(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))

    # Mid-fetch pin drop: manifest.pr keeps target/base_ref, but head_sha is None.
    manifest = store.read_manifest()
    assert manifest.pr is not None
    manifest.pr.head_sha = None
    store.write_manifest(manifest)
    res_unpinned = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res_unpinned.exit_code == 2
    assert "no recorded PR head commit" in res_unpinned.stderr
    assert not log.exists()

    # Legacy run without manifest.pr at all.
    manifest.pr = None
    store.write_manifest(manifest)
    res_missing = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res_missing.exit_code == 2
    assert "no recorded PR head commit" in res_missing.stderr
    assert not log.exists()


def test_post_comments_cmd_rejects_unreadable_live_head_and_base(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))

    monkeypatch.setenv("AEVIEW_GH_HEAD_SHA", "")
    res_head = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res_head.exit_code == 2
    assert "could not read the current head commit" in res_head.stderr
    assert not log.exists()

    monkeypatch.delenv("AEVIEW_GH_HEAD_SHA")
    monkeypatch.setenv("AEVIEW_GH_BASE", "")
    res_base = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res_base.exit_code == 2
    assert "could not read the current base branch" in res_base.stderr
    assert not log.exists()


def test_post_comments_cmd_targets_recorded_pr_not_current_branch(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # Even if the caller switched branches (so a bare `gh pr view` would resolve another PR),
    # `post-comments` must query and post to the recorded PR URL from `manifest.pr`.
    from aeview import cli
    from aeview.schema import ReviewedPr

    store = _run_pr_without_posting(git_repo, monkeypatch)
    seen_values: list[str | None] = []

    def fake_resolve(cwd, value, **kwargs):
        seen_values.append(value)
        if value == "https://github.com/o/r/pull/7":
            return ReviewedPr(
                target=PrTarget(number=7, url="https://github.com/o/r/pull/7", owner="o", repo="r"),
                head_sha="deadbeefcafe",
                base_ref="main",
            )
        return ReviewedPr(
            target=PrTarget(number=99, url="https://github.com/o/r/pull/99", owner="o", repo="r"),
            head_sha="othercommit99",
            base_ref="main",
        )

    monkeypatch.setattr(cli, "resolve_pr_state", fake_resolve)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    posted = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert posted.exit_code == 0
    assert seen_values == ["https://github.com/o/r/pull/7"]
    assert _gh_calls(log) == [("POST", "repos/o/r/pulls/7/reviews")]


def test_post_comments_cmd_rejects_stale_pr_head(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    monkeypatch.setenv("AEVIEW_GH_HEAD_SHA", "999999999999")
    res = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res.exit_code == 2
    assert "has moved since run" in res.stderr
    assert not log.exists()


def test_post_comments_cmd_rejects_stale_pr_base(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    monkeypatch.setenv("AEVIEW_GH_BASE", "release")
    res = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res.exit_code == 2
    assert "base branch changed" in res.stderr
    assert not log.exists()


def test_post_comments_cmd_rejects_closed_pr(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    monkeypatch.setenv("AEVIEW_GH_PR_STATE", "MERGED")
    res = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res.exit_code == 2
    assert "only posts to an open PR" in res.stderr
    assert not log.exists()


def test_post_comments_cmd_refuses_duplicate_unless_forced(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    assert CliRunner().invoke(app, ["post-comments", store.run_id]).exit_code == 0
    assert len(_gh_calls(log)) == 1

    # Second call without --force refuses without hitting gh api.
    dup = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert dup.exit_code == 2
    assert "already posted" in dup.stderr and "--force" in dup.stderr
    assert len(_gh_calls(log)) == 1

    # --force posts again.
    forced = CliRunner().invoke(app, ["post-comments", store.run_id, "--force"])
    assert forced.exit_code == 0
    assert len(_gh_calls(log)) == 2


def test_post_comments_cmd_tracks_ambiguous_vs_definite_failures_and_restores_on_force(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    from aeview import cli
    from aeview.github import GitHubError

    store = _run_pr_without_posting(git_repo, monkeypatch)

    # Definite failure on a fresh run leaves manifest.pr_post clean so retry needs no --force.
    real_post = cli.post_review
    monkeypatch.setattr(
        cli, "post_review", lambda *a, **k: (_ for _ in ()).throw(GitHubError("HTTP 422"))
    )
    definite = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert definite.exit_code == 2
    assert store.read_manifest().pr_post is None

    # Ambiguous failure records review_attempted=True so retry is blocked unless --force.
    monkeypatch.setattr(cli, "post_review", real_post)
    monkeypatch.setenv("AEVIEW_GH_API_FAIL", "timeout")
    ambig = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert ambig.exit_code == 2
    pr_post = store.read_manifest().pr_post
    assert pr_post is not None and pr_post.review_attempted and pr_post.review_url is None

    monkeypatch.delenv("AEVIEW_GH_API_FAIL")
    blocked = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert blocked.exit_code == 2
    assert "may have succeeded" in blocked.stderr and "--force" in blocked.stderr

    # Forced retry succeeds and records review_url.
    assert CliRunner().invoke(app, ["post-comments", store.run_id, "--force"]).exit_code == 0
    first_url = store.read_manifest().pr_post.review_url  # type: ignore[union-attr]
    assert first_url

    # A definite failure under --force restores the earlier review_url instead of erasing it.
    monkeypatch.setattr(
        cli, "post_review", lambda *a, **k: (_ for _ in ()).throw(GitHubError("HTTP 422"))
    )
    forced_fail = CliRunner().invoke(app, ["post-comments", store.run_id, "--force"])
    assert forced_fail.exit_code == 2
    restored = store.read_manifest().pr_post
    assert restored is not None and restored.review_url == first_url and restored.review_attempted

    # An ambiguous failure under --force also preserves the earlier review_url (while keeping
    # review_attempted=True so non-forced calls stay blocked).
    monkeypatch.setattr(cli, "post_review", real_post)
    monkeypatch.setenv("AEVIEW_GH_API_FAIL", "timeout")
    forced_ambig = CliRunner().invoke(app, ["post-comments", store.run_id, "--force"])
    assert forced_ambig.exit_code == 2
    kept = store.read_manifest().pr_post
    assert kept is not None and kept.review_url == first_url and kept.review_attempted


def test_post_comments_cmd_force_still_rejects_stale_pr(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    assert CliRunner().invoke(app, ["post-comments", store.run_id]).exit_code == 0
    assert len(_gh_calls(log)) == 1

    # `--force` bypasses only the duplicate-post guard, never the unchanged-PR check.
    monkeypatch.setenv("AEVIEW_GH_HEAD_SHA", "999999999999")
    stale = CliRunner().invoke(app, ["post-comments", store.run_id, "--force"])
    assert stale.exit_code == 2
    assert "has moved since run" in stale.stderr
    assert len(_gh_calls(log)) == 1


def test_post_comments_cmd_dry_run_previews_without_mutating(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))

    dry = CliRunner().invoke(app, ["post-comments", store.run_id, "--dry-run"])
    assert dry.exit_code == 0
    assert "dry run" in dry.stdout and "pr: #7" in dry.stdout and "deadbeefcafe" in dry.stdout
    assert "0 inline, 1 in the summary" in dry.stdout
    assert not log.exists()
    assert store.read_manifest().pr_post is None

    dry_json = CliRunner().invoke(app, ["post-comments", store.run_id, "--dry-run", "--json"])
    assert dry_json.exit_code == 0
    payload = json.loads(dry_json.stdout)
    assert payload["dry_run"] is True and payload["inline"] == 0 and payload["in_body"] == 1
    assert not log.exists()


def test_post_comments_cmd_dry_run_approval_note(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    stub_claude("approve")
    monkeypatch.chdir(git_repo)
    assert (
        CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default"]).exit_code == 0
    )
    store = _only_run()
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))

    dry = CliRunner().invoke(app, ["post-comments", store.run_id, "--dry-run"])
    assert dry.exit_code == 0
    assert "0 (will post an approval note)" in dry.stdout
    dry_json = CliRunner().invoke(app, ["post-comments", store.run_id, "--dry-run", "--json"])
    assert dry_json.exit_code == 0
    payload = json.loads(dry_json.stdout)
    assert payload["dry_run"] is True and payload["inline"] == 0 and payload["in_body"] == 0
    assert not log.exists()


def test_post_comments_cmd_dry_run_rejects_moved_and_closed_pr(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))

    monkeypatch.setenv("AEVIEW_GH_HEAD_SHA", "999999999999")
    moved = CliRunner().invoke(app, ["post-comments", store.run_id, "--dry-run"])
    assert moved.exit_code == 2
    assert "has moved since run" in moved.stderr
    assert not log.exists()

    monkeypatch.delenv("AEVIEW_GH_HEAD_SHA")
    monkeypatch.setenv("AEVIEW_GH_PR_STATE", "MERGED")
    closed = CliRunner().invoke(app, ["post-comments", store.run_id, "--dry-run"])
    assert closed.exit_code == 2
    assert "only posts to an open PR" in closed.stderr
    assert not log.exists()


def test_post_comments_cmd_deletes_orphaned_progress_comment(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    from aeview import cli
    from aeview.github import GitHubError

    real_post = cli.post_review
    monkeypatch.setattr(
        cli, "post_review", lambda *a, **k: (_ for _ in ()).throw(GitHubError("HTTP 422"))
    )
    monkeypatch.chdir(git_repo)
    CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"])
    store = _only_run()
    before = store.read_manifest().pr_post
    assert before is not None and before.progress_comment_id == 9001 and before.review_url is None

    monkeypatch.setattr(cli, "post_review", real_post)
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    posted = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert posted.exit_code == 0
    assert _gh_calls(log) == [
        ("POST", "repos/o/r/pulls/7/reviews"),
        ("DELETE", "repos/o/r/issues/comments/9001"),
    ]
    after = store.read_manifest().pr_post
    assert after is not None and after.review_url and after.progress_comment_id is None


def test_resume_after_manual_post_comments_does_not_auto_post(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    store = _run_pr_without_posting(git_repo, monkeypatch)
    assert CliRunner().invoke(app, ["post-comments", store.run_id]).exit_code == 0
    finished_at = store.read_manifest().finished_at

    # Resuming an all-done run touches neither GitHub nor finished_at.
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    res = CliRunner().invoke(app, ["resume", store.run_id])
    assert res.exit_code == 1
    assert not log.exists()
    assert store.read_manifest().finished_at == finished_at

    # Resuming after a failed review re-runs without opening a progress comment or auto-posting,
    # and clears review_url so the newly merged report can be posted without --force.
    [review] = store.read_reviews()
    review.status = "failed"
    store.write_review(review)
    res2 = CliRunner().invoke(app, ["resume", store.run_id])
    assert res2.exit_code == 1
    assert not log.exists()
    pr_post = store.read_manifest().pr_post
    assert pr_post is not None and pr_post.review_url is None and not pr_post.review_attempted
    assert CliRunner().invoke(app, ["post-comments", store.run_id]).exit_code == 0
    assert _gh_calls(log) == [("POST", "repos/o/r/pulls/7/reviews")]


def test_post_comments_cmd_marks_run_live_while_posting(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch
):
    # Mirrors test_post_comments_posts_while_the_run_still_reads_live: a concurrent resume,
    # prune_runs, or progress sweep must see `running` while posting and deleting the comment,
    # and the original terminal state + finished_at must be restored afterward (even on failure).
    from aeview import cli
    from aeview.github import GitHubError

    real_post = cli.post_review
    real_delete = cli.delete_comment
    monkeypatch.setattr(
        cli, "post_review", lambda *a, **k: (_ for _ in ()).throw(GitHubError("HTTP 422"))
    )
    monkeypatch.chdir(git_repo)
    CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"])
    store = _only_run()
    orig_finished = store.read_manifest().finished_at

    seen: list[tuple[str, str]] = []

    def spy_post(target, report, run_id, *rest, **kwargs):
        seen.append(("post", RunStore(run_id).read_manifest().overall))
        return real_post(target, report, run_id, *rest, **kwargs)

    def spy_delete(target, comment_id, cwd):
        seen.append(("delete", store.read_manifest().overall))
        return real_delete(target, comment_id, cwd)

    monkeypatch.setattr(cli, "post_review", spy_post)
    monkeypatch.setattr(cli, "delete_comment", spy_delete)
    assert CliRunner().invoke(app, ["post-comments", store.run_id]).exit_code == 0
    assert seen == [("post", "running"), ("delete", "running")]
    after = store.read_manifest()
    assert after.overall == "done" and after.finished_at == orig_finished

    # Also restores terminal state when posting fails.
    def fail_post(target, report, run_id, *rest, **kwargs):
        assert RunStore(run_id).read_manifest().overall == "running"
        raise GitHubError("HTTP 422")

    monkeypatch.setattr(cli, "post_review", fail_post)
    assert CliRunner().invoke(app, ["post-comments", store.run_id, "--force"]).exit_code == 2
    after_fail = store.read_manifest()
    assert after_fail.overall == "done" and after_fail.finished_at == orig_finished


def test_post_comments_cmd_rereads_manifest_after_pr_state_check(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # If another process posts (or resumes) the run while `gh pr view` is in flight, the fresh
    # re-read before taking ownership must catch it instead of double-posting or clobbering.
    import os

    from aeview import cli
    from aeview.schema import PrPost

    store = _run_pr_without_posting(git_repo, monkeypatch)
    real_resolve = cli.resolve_pr_state
    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))

    # Case 1: concurrent `post-comments` finishes while our `gh pr view` is in flight.
    def race_posted(cwd, value, **kwargs):
        res = real_resolve(cwd, value, **kwargs)
        m = store.read_manifest()
        m.pr_post = PrPost(
            review_attempted=True,
            review_url="https://github.com/o/r/pull/7#pullrequestreview-99",
        )
        store.write_manifest(m)
        return res

    monkeypatch.setattr(cli, "resolve_pr_state", race_posted)
    r1 = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert r1.exit_code == 2 and "already posted" in r1.stderr
    assert not log.exists()

    # Case 2: concurrent `resume` starts while our `gh pr view` is in flight.
    m = store.read_manifest()
    m.pr_post = None
    store.write_manifest(m)

    def race_running(cwd, value, **kwargs):
        res = real_resolve(cwd, value, **kwargs)
        live = store.read_manifest()
        live.overall = "running"
        live.pid = os.getpid()
        store.write_manifest(live)
        return res

    monkeypatch.setattr(cli, "resolve_pr_state", race_running)
    r2 = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert r2.exit_code == 2 and "still running" in r2.stderr
    assert not log.exists()
    assert store.read_manifest().overall == "running"  # did not clobber the active resume


def test_post_comments_cmd_concurrent_lock_prevents_double_post(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # Two concurrent invocations both pass `resolve_pr_state` at the same instant via a barrier;
    # the per-run flock must ensure only one proceeds to `post_review`.
    import threading
    import time

    import typer

    from aeview import cli

    store = _run_pr_without_posting(git_repo, monkeypatch)
    real_resolve = cli.resolve_pr_state
    real_post = cli.post_review
    barrier = threading.Barrier(2, timeout=5)
    post_count = 0
    post_lock = threading.Lock()

    def synced_resolve(cwd, value, **kwargs):
        res = real_resolve(cwd, value, **kwargs)
        barrier.wait()
        return res

    def slow_post(*args, **kwargs):
        nonlocal post_count
        with post_lock:
            post_count += 1
        time.sleep(0.15)
        return real_post(*args, **kwargs)

    monkeypatch.setattr(cli, "resolve_pr_state", synced_resolve)
    monkeypatch.setattr(cli, "post_review", slow_post)

    codes: list[int] = []

    def invoke() -> None:
        try:
            cli.post_comments_cmd(run_id=store.run_id, force=False, dry_run=False, json_out=False)
            codes.append(0)
        except typer.Exit as exc:
            codes.append(exc.exit_code)

    threads = [threading.Thread(target=invoke), threading.Thread(target=invoke)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert sorted(codes) == [0, 2]
    assert post_count == 1
    after = store.read_manifest()
    assert after.overall == "done" and after.pr_post is not None and after.pr_post.review_url


def test_legacy_pre_0_0_16_pr_post_manifest_works_with_list_result_sweep_and_post(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # A pre-0.0.16 `--post-comments` run.json stored target/head_sha inside pr_post with no `pr`
    # field or `invocation.post_comments`; it must stay visible to list/result, sweepable, and
    # postable without silently disappearing.
    from aeview import cli

    store = _run_pr_without_posting(git_repo, monkeypatch)
    raw = json.loads((store.dir / "run.json").read_text("utf-8"))
    raw.pop("pr", None)
    raw["invocation"].pop("post_comments", None)
    raw["pr_post"] = {
        "target": {
            "number": 7,
            "url": "https://github.com/o/r/pull/7",
            "owner": "o",
            "repo": "r",
        },
        "head_sha": "deadbeefcafe",
        "progress_comment_id": 9001,
        "review_attempted": False,
        "review_url": None,
    }
    (store.dir / "run.json").write_text(json.dumps(raw), encoding="utf-8")

    listed = CliRunner().invoke(app, ["list"])
    assert listed.exit_code == 0 and store.run_id in listed.stdout
    res = CliRunner().invoke(app, ["result", store.run_id])
    assert res.exit_code == 1

    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    posted = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert posted.exit_code == 0
    assert _gh_calls(log) == [
        ("POST", "repos/o/r/pulls/7/reviews"),
        ("DELETE", "repos/o/r/issues/comments/9001"),
    ]

    # Also verify `_sweep_stale_progress` still sweeps a legacy manifest's progress comment and
    # `resume` can still load and complete a legacy manifest's post-only path.
    raw["pr_post"]["progress_comment_id"] = 9002
    (store.dir / "run.json").write_text(json.dumps(raw), encoding="utf-8")
    log.unlink()
    cli._sweep_stale_progress(
        PrTarget(number=7, url="https://github.com/o/r/pull/7", owner="o", repo="r"), git_repo
    )
    assert _gh_calls(log) == [("DELETE", "repos/o/r/issues/comments/9002")]

    raw["pr_post"]["progress_comment_id"] = None
    (store.dir / "run.json").write_text(json.dumps(raw), encoding="utf-8")
    log.unlink()
    resumed = CliRunner().invoke(app, ["resume", store.run_id])
    assert resumed.exit_code == 1
    assert _gh_calls(log) == [("POST", "repos/o/r/pulls/7/reviews")]


def test_resume_coordinates_lock_with_post_comments(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch
):
    # A `--post-comments` run whose initial post failed with 422 can be posted by either
    # `resume` (post-only path) or `post-comments`. When both race after their initial reads,
    # the shared per-run lock must ensure only one submits a GitHub review.
    import contextlib
    import threading

    import typer

    from aeview import cli
    from aeview.github import GitHubError
    from aeview.runstore import RunLockedError

    real_post = cli.post_review
    monkeypatch.setattr(
        cli, "post_review", lambda *a, **k: (_ for _ in ()).throw(GitHubError("HTTP 422"))
    )
    monkeypatch.chdir(git_repo)
    CliRunner().invoke(app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"])
    store = _only_run()

    real_load = cli._load_manifest_or_exit
    real_lock = RunStore.lock
    post_started = threading.Event()
    resume_may_lock = threading.Event()
    resume_hit_lock = threading.Event()
    post_count = 0
    post_lock = threading.Lock()

    def pause_resume_after_initial_read(run_id):
        res = real_load(run_id)
        if threading.current_thread().name == "resume-thread":
            resume_may_lock.wait(timeout=5)
        return res

    @contextlib.contextmanager
    def spy_lock(self):
        try:
            with real_lock(self):
                yield
        except RunLockedError:
            if threading.current_thread().name == "resume-thread":
                resume_hit_lock.set()
            raise

    def slow_post(*args, **kwargs):
        nonlocal post_count
        with post_lock:
            post_count += 1
        post_started.set()
        resume_may_lock.set()
        # Hold the lock deterministically until `resume-thread` actually collides with it.
        assert resume_hit_lock.wait(timeout=5)
        return real_post(*args, **kwargs)

    monkeypatch.setattr(cli, "_load_manifest_or_exit", pause_resume_after_initial_read)
    monkeypatch.setattr(RunStore, "lock", spy_lock)
    monkeypatch.setattr(cli, "post_review", slow_post)

    results: dict[str, int] = {}

    def run_post() -> None:
        try:
            cli.post_comments_cmd(run_id=store.run_id, force=False, dry_run=False, json_out=False)
            results["post"] = 0
        except typer.Exit as exc:
            results["post"] = exc.exit_code

    def run_resume() -> None:
        try:
            cli.resume(run_id=store.run_id, json_out=False)
            results["resume"] = 0
        except typer.Exit as exc:
            results["resume"] = exc.exit_code

    t_resume = threading.Thread(target=run_resume, name="resume-thread")
    t_post = threading.Thread(target=run_post, name="post-thread")
    t_resume.start()
    t_post.start()
    t_post.join(timeout=10)
    resume_may_lock.set()
    t_resume.join(timeout=10)

    assert post_started.is_set()
    assert results == {"post": 0, "resume": 2}
    assert post_count == 1
    after = store.read_manifest()
    assert after.overall == "done" and after.pr_post is not None and after.pr_post.review_url


def test_prune_runs_does_not_delete_run_during_post_comments(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch
):
    # An old terminal run being posted by `post-comments` holds `store.lock()`, so a concurrent
    # `prune_runs` must skip it rather than deleting the run dir mid-post.
    from aeview import cli
    from aeview.config import Retention
    from aeview.runstore import prune_runs

    store = _run_pr_without_posting(git_repo, monkeypatch)
    m = store.read_manifest()
    m.created_at = "2020-01-01T00:00:00.000000Z"
    store.write_manifest(m)

    real_post = cli.post_review
    pruned: list[str] = []

    def post_while_pruning(*args, **kwargs):
        pruned.extend(prune_runs(Retention(keep_last=0, ttl_days=1)))
        return real_post(*args, **kwargs)

    monkeypatch.setattr(cli, "post_review", post_while_pruning)
    res = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res.exit_code == 0
    assert pruned == []
    after = store.read_manifest()
    assert after.overall == "done" and after.pr_post is not None and after.pr_post.review_url


def test_resume_repairs_interrupted_completed_non_post_comments_run(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # If SIGKILL hits during manual `post-comments`, reconcile_interrupted marks a completed run
    # `interrupted`; `resume` must restore it to `done` without posting to GitHub.
    store = _run_pr_without_posting(git_repo, monkeypatch)
    m = store.read_manifest()
    m.overall = "interrupted"
    m.finished_at = None
    store.write_manifest(m)

    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    res = CliRunner().invoke(app, ["resume", store.run_id])
    assert res.exit_code == 1
    assert not log.exists()
    repaired = store.read_manifest()
    assert repaired.overall == "done" and repaired.finished_at is not None


def test_post_comments_cmd_repairs_reconciled_interrupted_run(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch
):
    # If a previous `post-comments` crashed and `reconcile_interrupted` marked the completed run
    # `interrupted`, retrying `post-comments --force` must restore `overall` to `done` with a
    # `finished_at` timestamp (not write `interrupted` back).
    from aeview.schema import PrPost

    store = _run_pr_without_posting(git_repo, monkeypatch)
    m = store.read_manifest()
    m.overall = "interrupted"
    m.finished_at = None
    m.pr_post = PrPost(review_attempted=True)
    store.write_manifest(m)

    res = CliRunner().invoke(app, ["post-comments", store.run_id, "--force"])
    assert res.exit_code == 0
    repaired = store.read_manifest()
    assert repaired.overall == "done" and repaired.finished_at is not None
    assert repaired.pr_post is not None and repaired.pr_post.review_url


def test_run_post_comments_rejects_mismatched_pr_target(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch
):
    # If `resolve_pr_target` returns a different PR than the reviewed diff's snapshot, fail fast
    # instead of silently overwriting the snapshot's target.
    from aeview import cli

    other = PrTarget(number=99, url="https://github.com/o/r/pull/99", owner="o", repo="r")
    monkeypatch.setattr(cli, "resolve_pr_target", lambda cwd, value: other)
    monkeypatch.chdir(git_repo)
    res = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"]
    )
    assert res.exit_code == 2
    assert "PR #99" in res.stderr and "PR #7" in res.stderr


def test_run_post_comments_snapshot_failure_posts_summary_only(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # If scope `_pr_snapshot` fails transiently (`bundle.pr` is None) while `resolve_pr_target`
    # succeeds, `run --post-comments` reconstructs `ReviewedPr(target=pr_target)` so manifest
    # validation passes and the review posts summary-only (no `commit_id` or inline comments).
    from aeview import scope
    from aeview.schema import ReviewedPr

    cap = tmp_path / "review.json"
    monkeypatch.setenv("AEVIEW_GH_CAPTURE", str(cap))
    monkeypatch.setattr(scope, "_pr_snapshot", lambda cwd, value: None)
    monkeypatch.chdir(git_repo)
    res = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"]
    )
    assert res.exit_code == 1
    posted = json.loads(cap.read_text(encoding="utf-8"))
    assert "commit_id" not in posted
    assert not posted.get("comments")
    assert "couldn't pin the exact reviewed commit" in posted["body"]
    manifest = _only_run().read_manifest()
    assert manifest.pr == ReviewedPr(
        target=PrTarget(number=7, url="https://github.com/o/r/pull/7", owner="o", repo="r"),
        head_sha=None,
        base_ref=None,
    )
    assert manifest.pr_post is not None and manifest.pr_post.review_url


def test_run_post_comments_unpinned_head_posts_summary_only(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # When a push moves the PR head mid-fetch, `bundle.pr.head_sha` is dropped to None; live
    # `--post-comments` must still publish a summary-only review with no `commit_id` or inline
    # comments rather than aborting or substituting a live SHA.
    from aeview import scope
    from aeview.schema import ReviewedPr

    target = PrTarget(number=7, url="https://github.com/o/r/pull/7", owner="o", repo="r")
    snaps = iter(
        [
            ReviewedPr(target=target, head_sha="sha_before", base_ref="main"),
            ReviewedPr(target=target, head_sha="sha_after", base_ref="main"),
        ]
    )
    cap = tmp_path / "review.json"
    monkeypatch.setenv("AEVIEW_GH_CAPTURE", str(cap))
    monkeypatch.setattr(scope, "_pr_snapshot", lambda cwd, value: next(snaps))
    monkeypatch.chdir(git_repo)
    res = CliRunner().invoke(
        app, ["run", "--scope", "pr", "--reviewers", "default", "--post-comments"]
    )
    assert res.exit_code == 1
    posted = json.loads(cap.read_text(encoding="utf-8"))
    assert "commit_id" not in posted
    assert not posted.get("comments")
    assert "couldn't pin the exact reviewed commit" in posted["body"]
    manifest = _only_run().read_manifest()
    assert manifest.pr == ReviewedPr(target=target, head_sha=None, base_ref="main")
    assert manifest.pr_post is not None and manifest.pr_post.review_url


def test_post_comments_cmd_rejects_missing_recorded_base_ref(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch, tmp_path
):
    # A run without a recorded base branch (e.g. a migrated pre-0.0.16 explicit-number PR run
    # whose `scope.base` was None) cannot prove the PR wasn't retargeted, so `post-comments`
    # refuses to post even when `head_sha` matches.
    store = _run_pr_without_posting(git_repo, monkeypatch)
    raw = json.loads((store.dir / "run.json").read_text(encoding="utf-8"))
    raw["invocation"]["scope"]["base"] = None
    raw["invocation"].pop("post_comments", None)
    raw.pop("pr", None)
    raw["pr_post"] = {
        "target": {
            "number": 7,
            "url": "https://github.com/o/r/pull/7",
            "owner": "o",
            "repo": "r",
        },
        "head_sha": "deadbeefcafe",
        "progress_comment_id": None,
        "review_attempted": False,
        "review_url": None,
    }
    (store.dir / "run.json").write_text(json.dumps(raw), encoding="utf-8")

    log = tmp_path / "gh.jsonl"
    monkeypatch.setenv("AEVIEW_GH_LOG", str(log))
    res = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res.exit_code == 2
    assert "no recorded PR base branch" in res.stderr
    assert "re-run" in res.stderr
    assert not log.exists()


def test_locked_manifest_propagates_body_errors(aeview_home):
    # `_locked_manifest` must only translate lock/read errors; exceptions raised inside the
    # caller's `with` body must propagate unchanged rather than turning into exit-2 messages.
    from aeview import cli
    from aeview.runstore import RunGoneError, RunLockedError, new_run_id

    store = RunStore.create(new_run_id())
    store.write_manifest(
        RunManifest(
            run_id=store.run_id,
            created_at="2026-01-01T00:00:00.000000Z",
            overall="done",
            invocation=Invocation(reviewers=["default"], scope=ScopeSpec(type="pr")),
            roster=[],
        )
    )
    for exc_cls in (RunLockedError, RunGoneError):
        with (
            pytest.raises(exc_cls, match="body boom"),
            cli._locked_manifest(store, store.run_id, locked="locked", gone="gone"),
        ):
            raise exc_cls("body boom")


def test_post_comments_cmd_reports_vanished_run_during_lock(
    aeview_home, git_repo, stub_claude, stub_gh, monkeypatch
):
    # If the run directory is pruned after `_load_manifest_or_exit` and before `_locked_manifest`
    # acquires the lock, `_locked_manifest` translates `RunGoneError` to a clean exit-2 error with
    # the exception detail rather than surfacing a raw traceback.
    import shutil

    from aeview import cli

    store = _run_pr_without_posting(git_repo, monkeypatch)
    real_resolve = cli.resolve_pr_state

    def prune_during_pr_check(cwd, value, **kwargs):
        res = real_resolve(cwd, value, **kwargs)
        shutil.rmtree(store.dir)
        return res

    monkeypatch.setattr(cli, "resolve_pr_state", prune_during_pr_check)
    res = CliRunner().invoke(app, ["post-comments", store.run_id])
    assert res.exit_code == 2
    assert "changed or vanished while checking PR state:" in res.stderr
    assert "disappeared" in res.stderr
