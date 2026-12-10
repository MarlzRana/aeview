from __future__ import annotations

import shutil

import pytest

from aeview import fanout
from aeview.config import Retention
from aeview.harness.base import HarnessOutput
from aeview.runstore import RunGoneError, RunStore, new_run_id, prune_runs
from aeview.schema import (
    Invocation,
    ReviewOutput,
    ReviewResult,
    RosterEntry,
    RunManifest,
    ScopeSpec,
    Usage,
)


def _result(review_id: str, reviewer: str) -> ReviewResult:
    return ReviewResult(
        id=review_id, reviewer=reviewer, harness="claude-code", model="opus", status="done"
    )


# --- path derivation (pure, independent of write_review) -------------------------------


def test_review_and_log_paths_derive_instance_from_id(aeview_home):
    store = RunStore(new_run_id())
    review = store.review_path("python", "python__codex-gpt-5.5")
    assert review == store.reviewers_dir / "python" / "codex-gpt-5.5" / "review.json"
    assert store.log_path("python", "python__codex-gpt-5.5") == review.with_name("review.log")


def test_instance_segment_keeps_dashes_and_does_not_split_on_them(aeview_home):
    # The instance id can contain '-' (model names, escalated thinking); removeprefix must
    # strip only the "<reviewer>__" prefix, not split on '-'.
    store = RunStore(new_run_id())
    path = store.review_path("default", "default__claude-code-opus-4-8-high")
    assert path.parent.name == "claude-code-opus-4-8-high"


# --- read_reviews ordering -------------------------------------------------------------


def test_read_reviews_orders_by_id_not_glob_path(aeview_home):
    # read_reviews must return canonical id order. Two regressions to catch:
    #  - reverting to a path sort: 'test'/'test2' order on "/" (0x2F) as [test, test2] but on
    #    the id "__" (0x5F) as [test2, test], so the pair pins the separator.
    #  - dropping the sort entirely: the result would fall back to glob/scandir order, which is
    #    filesystem-nondeterministic — so we write several ids in a deliberately non-sorted
    #    order and assert the full output equals its own id-sorted form, making an unsorted
    #    fallback fail rather than pass by luck.
    written = [
        "zeta__codex-gpt-5.5",
        "test__claude-code-opus",
        "test2__claude-code-opus",
        "alpha__codex-gpt-5.5",
        "alpha__claude-code-opus",
    ]
    store = RunStore.create(new_run_id())
    for review_id in written:
        store.write_review(_result(review_id, review_id.split("__", 1)[0]))

    got = [r.id for r in store.read_reviews()]
    assert got == sorted(written)  # canonical id order, regardless of write/glob order
    assert got.index("test2__claude-code-opus") < got.index("test__claude-code-opus")


# --- multi-instance layout through the fan-out -----------------------------------------


class _OkAdapter:
    """Writes its log (as the real adapters do) and returns an approve review."""

    async def run(self, prompt, model, cwd, log_path, thinking=None, timeout=None, schema=None):
        log_path.write_text("stub log", encoding="utf-8")
        return HarnessOutput(
            review=ReviewOutput(verdict="approve", summary="ok", findings=[], next_steps=[]),
            usage=Usage(),
            raw="{}",
        )


async def test_one_reviewer_two_harnesses_writes_distinct_instance_dirs(aeview_home, monkeypatch):
    monkeypatch.setattr(fanout, "get_adapter", lambda h, override=None: _OkAdapter())
    store = RunStore.create(new_run_id())
    store.write_prompt("tests", "SHARED PROMPT")
    roster = [
        RosterEntry(id="tests__codex-gpt-5.5", reviewer="tests", harness="codex", model="gpt-5.5"),
        RosterEntry(
            id="tests__claude-code-opus", reviewer="tests", harness="claude-code", model="opus"
        ),
    ]

    results = await fanout.fan_out(store, roster, {"tests": "SHARED PROMPT"}, aeview_home)

    assert {r.status for r in results} == {"done"}
    reviewer_dir = store.reviewers_dir / "tests"
    # One shared prompt, two instance subdirs, each self-contained (review.json + review.log).
    assert (reviewer_dir / "prompt.md").read_text() == "SHARED PROMPT"
    for instance in ("codex-gpt-5.5", "claude-code-opus"):
        assert (reviewer_dir / instance / "review.json").exists()
        assert (reviewer_dir / instance / "review.log").exists()
    # read_reviews aggregates both instances of the one reviewer.
    assert [r.id for r in store.read_reviews()] == [
        "tests__claude-code-opus",
        "tests__codex-gpt-5.5",
    ]


def test_run_store_lock_raises_run_gone_without_recreating_dir(aeview_home):
    store = RunStore.create(new_run_id())
    shutil.rmtree(store.dir)
    with pytest.raises(RunGoneError), store.lock():
        pass
    assert not store.dir.exists()


def test_prune_runs_skips_locked_run_and_prunes_once_unlocked(aeview_home):
    store = RunStore.create(new_run_id())
    store.write_manifest(
        RunManifest(
            run_id=store.run_id,
            created_at="2020-01-01T00:00:00.000000Z",
            overall="done",
            invocation=Invocation(reviewers=["default"], scope=ScopeSpec(type="pr")),
            roster=[],
        )
    )
    retention = Retention(keep_last=0, ttl_days=1)
    with store.lock():
        assert prune_runs(retention) == []
        assert store.dir.exists()
    assert prune_runs(retention) == [store.run_id]
    assert not store.dir.exists()


def test_run_store_lock_rejects_unlinked_or_replaced_lock_inode(aeview_home, monkeypatch):
    # If `prune_runs` renames the run dir between `open()` and `flock()`, the post-flock inode
    # check must raise RunGoneError instead of locking a stale inode.
    import fcntl as fcntl_mod

    store = RunStore.create(new_run_id())
    staged = store.dir.with_name(f".pruning-test-{store.run_id}")
    real_flock = fcntl_mod.flock

    def rename_during_flock(fd, op):
        if op & fcntl_mod.LOCK_EX and store.dir.exists():
            store.dir.rename(staged)
        return real_flock(fd, op)

    monkeypatch.setattr("aeview.runstore.fcntl.flock", rename_during_flock)
    with pytest.raises(RunGoneError), store.lock():
        pass
    assert not store.dir.exists()
    shutil.rmtree(staged)


def test_prune_runs_renames_dir_before_rmtree(aeview_home, monkeypatch):
    # While `shutil.rmtree` runs, the original run dir path must already be gone (staged under a
    # dot-prefixed name), so a concurrent `store.lock()` immediately sees RunGoneError.
    store = RunStore.create(new_run_id())
    store.write_manifest(
        RunManifest(
            run_id=store.run_id,
            created_at="2020-01-01T00:00:00.000000Z",
            overall="done",
            invocation=Invocation(reviewers=["default"], scope=ScopeSpec(type="pr")),
            roster=[],
        )
    )
    real_rmtree = shutil.rmtree
    seen_gone: list[bool] = []

    def spy_rmtree(path):
        seen_gone.append(not store.dir.exists() and path.name.startswith(".pruning-"))
        with pytest.raises(RunGoneError), store.lock():
            pass
        return real_rmtree(path)

    monkeypatch.setattr("aeview.runstore.shutil.rmtree", spy_rmtree)
    assert prune_runs(Retention(keep_last=0, ttl_days=1)) == [store.run_id]
    assert seen_gone == [True]


def test_iter_run_dirs_skips_dot_prefixed_dirs(aeview_home):
    # Dot-prefixed directories (including `.pruning-*` staging dirs that still hold a valid
    # `run.json`) must never surface as runs in list/latest queries, and non-pruning dot-dirs
    # must be ignored by `prune_runs`.
    from aeview.runstore import latest_run_id, list_manifests

    real = RunStore.create(new_run_id())
    real.write_manifest(
        RunManifest(
            run_id=real.run_id,
            created_at="2026-01-01T00:00:00.000000Z",
            overall="done",
            invocation=Invocation(reviewers=["default"], scope=ScopeSpec(type="pr")),
            roster=[],
        )
    )
    hidden_run = RunStore.create(".hidden-run")
    hidden_run.write_manifest(
        RunManifest(
            run_id=hidden_run.run_id,
            created_at="2027-01-01T00:00:00.000000Z",
            overall="done",
            invocation=Invocation(reviewers=["default"], scope=ScopeSpec(type="pr")),
            roster=[],
        )
    )
    staged_run = RunStore.create(f".pruning-99999999-{new_run_id()}")
    staged_run.write_manifest(
        RunManifest(
            run_id=staged_run.run_id,
            created_at="2028-01-01T00:00:00.000000Z",
            overall="done",
            invocation=Invocation(reviewers=["default"], scope=ScopeSpec(type="pr")),
            roster=[],
        )
    )

    assert [m.run_id for m in list_manifests()] == [real.run_id]
    assert latest_run_id() == real.run_id
    assert prune_runs(Retention(keep_last=1, ttl_days=1)) == []
    assert hidden_run.dir.exists()


def test_prune_runs_recovers_abandoned_pruning_dirs(aeview_home):
    # Staged `.pruning-<pid>-<run-id>` directories left behind after an interrupted prune must be
    # recovered on the next `prune_runs` without exposing them as runs, while actively locked (or
    # live-pid post-lock-unlink) staging directories are left untouched.
    import fcntl as fcntl_mod
    import os

    from aeview.runstore import list_manifests

    # 1. Abandoned staging dir with its `.lock` still present (killed after rename, before rmtree).
    abandoned_with_lock = RunStore.create(f".pruning-99999999-{new_run_id()}")
    (abandoned_with_lock.dir / ".lock").write_text("", encoding="utf-8")

    # 2. Abandoned staging dir whose `.lock` was already unlinked by a now-dead pid.
    abandoned_no_lock = RunStore.create(f".pruning-99999999-{new_run_id()}")

    # 3. Active staging dir whose `.lock` is currently held by a live pruner -> must be skipped.
    active_locked = RunStore.create(f".pruning-{os.getpid()}-{new_run_id()}")
    active_lock_path = active_locked.dir / ".lock"
    active_lock_path.write_text("", encoding="utf-8")

    # 4. Active staging dir whose `.lock` was just unlinked by a live pid mid-rmtree -> skipped.
    active_no_lock = RunStore.create(f".pruning-{os.getpid()}-{new_run_id()}")

    with active_lock_path.open("r+") as fh:
        fcntl_mod.flock(fh.fileno(), fcntl_mod.LOCK_EX | fcntl_mod.LOCK_NB)
        try:
            assert list_manifests() == []
            assert prune_runs(Retention(keep_last=10, ttl_days=30)) == []
            assert not abandoned_with_lock.dir.exists()
            assert not abandoned_no_lock.dir.exists()
            assert active_locked.dir.exists()
            assert active_no_lock.dir.exists()
        finally:
            fcntl_mod.flock(fh.fileno(), fcntl_mod.LOCK_UN)

    # Once unlocked, the previously locked staging dir is recovered on the next prune.
    assert prune_runs(Retention(keep_last=10, ttl_days=30)) == []
    assert not active_locked.dir.exists()
    assert active_no_lock.dir.exists()


def test_prune_runs_restores_dir_when_rmtree_fails(aeview_home, monkeypatch):
    # If `shutil.rmtree` raises `OSError` after the staging rename, `prune_runs` must restore the
    # original run dir, omit it from `removed`, and keep it visible to `list_manifests()`.
    from aeview.runstore import list_manifests

    store = RunStore.create(new_run_id())
    store.write_manifest(
        RunManifest(
            run_id=store.run_id,
            created_at="2020-01-01T00:00:00.000000Z",
            overall="done",
            invocation=Invocation(reviewers=["default"], scope=ScopeSpec(type="pr")),
            roster=[],
        )
    )

    def fail_rmtree(path):
        assert path.name.startswith(".pruning-")
        raise OSError("simulated delete failure")

    monkeypatch.setattr("aeview.runstore.shutil.rmtree", fail_rmtree)
    assert prune_runs(Retention(keep_last=0, ttl_days=1)) == []
    assert store.dir.exists()
    assert [m.run_id for m in list_manifests()] == [store.run_id]
