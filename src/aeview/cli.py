"""aeview command-line interface.

Increment 1 wires the vertical slice: `aeview run --scope working-tree` resolves the
default reviewer, bundles the working-tree diff, fans it across the configured harness,
merges, and writes report.json with a 0/1/2 exit code. `version` reports the build.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from . import __version__, installer, installui
from .activate import select_auto_reviewers
from .bundle import Bundle, build_bundle
from .catalog import Candidate, Catalog, CatalogError, discover
from .config import HarnessInstance, Settings, ensure_seeded, load_settings
from .doctor import run_doctor
from .fanout import fan_out
from .fetch import FetchError
from .github import (
    AmbiguousPostError,
    GitHubError,
    PostResult,
    ProgressComment,
    build_review,
    delete_comment,
    open_progress,
    post_review,
    resolve_pr_state,
    resolve_pr_target,
    roster_status,
)
from .ignore import filter_resolved
from .installer import InstallError, SourceTree
from .lockfile import LockError, Scope, locked, read_lock, scope_for, write_lock
from .merge import merge_reviews
from .prompt import compose_prompt
from .report import (
    EXIT_APPROVE,
    EXIT_ERROR,
    EXIT_NEEDS_ATTENTION,
    exit_code,
    render_human,
    report_verdict_label,
    run_gate_dict,
)
from .resolve import (
    DedupPromptSource,
    DiscoveredReviewer,
    ResolveError,
    Reviewer,
    build_roster,
    discover_reviewer_sources,
    discover_reviewers,
    resolve_dedup_prompt,
    resolve_reviewer,
)
from .runstore import (
    RunGoneError,
    RunLockedError,
    RunStore,
    atomic_write_text,
    effective_overall,
    latest_run_id,
    list_manifests,
    new_run_id,
    now_iso,
    prune_runs,
    reconcile_interrupted,
)
from .schema import (
    RESERVED_REVIEWER_NAMES,
    SAFE_REVIEWER_NAME,
    DedupPlan,
    Invocation,
    PrPost,
    PrTarget,
    Report,
    ReviewedPr,
    ReviewerLock,
    RosterEntry,
    RunManifest,
    ScopeSpec,
    compose_review_schema,
)
from .scope import ResolvedScope, ScopeError, parse_scope, repo_root
from .scope import resolve as resolve_scope
from .sources import ParsedSource, SourceError, parse_source

app = typer.Typer(
    name="aeview",
    help="Fan code reviewers across agent harnesses and merge one verdict.",
    no_args_is_help=True,
    add_completion=False,
    # Plain Click help (no rich boxes/color) — terse `claude`-style output that's easy to parse,
    # for the agents that mostly drive this CLI. --json (explicit) controls report format.
    rich_markup_mode=None,
)


def _version_callback(value: bool) -> None:
    # Eager so `aeview --version` prints and exits before any subcommand is required.
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def _main(
    _version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_version_callback, is_eager=True, help="Print the version."
        ),
    ] = False,
) -> None:
    """Seed ~/.aeview if needed, then dispatch the subcommand."""
    ensure_seeded()


@app.command()
def version() -> None:
    """Print the aeview version."""
    typer.echo(__version__)


_DOCTOR_MARK = {"ok": "OK", "warn": "--", "fail": "XX"}


@app.command()
def doctor() -> None:
    """Preflight: reviewer config, harness binaries + auth, and gh. Exits 1 if anything fails."""
    report = run_doctor(Path.cwd(), load_settings())
    for check in report.checks:
        typer.echo(f"[{_DOCTOR_MARK[check.status]}] {check.name}: {check.detail}")
    raise typer.Exit(0 if report.ok else 1)


@app.command()
def run(
    scope: Annotated[
        str,
        typer.Option(
            "--scope",
            # \b keeps this block verbatim (Click won't re-wrap it), so the scope legend stays
            # aligned in the option column instead of being reflowed into a paragraph.
            help=(
                "\b\n"
                "What to review (<type>[:value]; omit --scope for auto).\n"
                "'bare =' is the default when no :value is given:\n"
                "working-tree         all uncommitted changes\n"
                "staged               only the staged changes\n"
                "branch[:base]        your branch vs base (bare = auto)\n"
                "pr[:number]          a PR's diff (bare = current branch)\n"
                "effective-pr[:base]  branch + dirty vs base (bare = auto)\n"
                "commits[:a,b,c]      the commits listed (bare = HEAD)\n"
                "range:A..B           between A and B (value required)\n"
                "patch:file           a diff file, or - (value required)\n"
                "auto                 dirty -> working-tree, else branch"
            ),
            show_default=False,  # the help text already states "default auto"
        ),
    ] = "auto",
    reviewers: Annotated[
        list[str] | None,
        typer.Option(
            "--reviewers",
            help="Reviewer names: comma-separated (--reviewers a,b) or repeated "
            "(--reviewers a --reviewers b). Use 'all' for every reviewer found here.",
        ),
    ] = None,
    include_dirty: Annotated[
        bool,
        typer.Option("--include-dirty", help="Fold uncommitted work onto a committed scope."),
    ] = False,
    allow_conflicts: Annotated[
        bool,
        typer.Option("--allow-conflicts", help="Review despite an in-progress merge/rebase."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview roster, scope, and bundle size; make no model calls, persist nothing.",
        ),
    ] = False,
    post_comments: Annotated[
        bool,
        typer.Option(
            "--post-comments",
            help="Only with --scope pr: post the merged review onto the PR on GitHub (one review "
            "per run, via `gh`). Needs an open PR and authenticated `gh`.",
        ),
    ] = False,
    json_out: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print the run gate as JSON (verdict + findings + run_id); "
            "`aeview result` has the full report.",
        ),
    ] = False,
) -> None:
    """Run reviewers over a scope and emit a merged report."""
    cwd = Path.cwd()
    settings = load_settings()
    try:
        names = _split_reviewers(reviewers)
        stype, value = parse_scope(scope)
        _validate_post_comments(post_comments, stype)
        patch_text = _read_patch(value) if stype == "patch" else None
        plan = _plan_run(
            names,
            stype,
            value,
            cwd,
            include_dirty,
            allow_conflicts,
            patch_text,
            settings,
            # Capture PR identity + head SHA on every real `--scope pr` run (not dry-run) so
            # `aeview post-comments` can publish a historic run if the PR hasn't moved.
            capture_head=not dry_run,
        )
        # Resolve (and require an open) PR before the fan-out, so --post-comments fails fast instead
        # of spending a whole panel only to find nowhere to post.
        pr_target = resolve_pr_target(cwd, value) if post_comments else None
        if (
            pr_target is not None
            and plan.bundle.pr is not None
            and plan.bundle.pr.target != pr_target
        ):
            raise GitHubError(
                f"--post-comments resolved PR #{pr_target.number}, "
                f"but the reviewed diff came from PR #{plan.bundle.pr.target.number}"
            )
    except (ScopeError, ResolveError, GitHubError) as exc:
        typer.echo(f"aeview: {exc}", err=True)
        raise typer.Exit(EXIT_ERROR) from exc

    if dry_run:
        typer.echo(_render_dry_run(plan, pr_target))
        raise typer.Exit(EXIT_APPROVE)

    if plan.notice:
        typer.echo(f"aeview: {plan.notice}", err=True)
    if plan.ignored:  # surface what .aeviewignore dropped — never silently
        typer.echo(f"aeview: excluded {len(plan.ignored)} file(s) via .aeviewignore", err=True)
    if plan.auto_activated:  # surface which reviewers the changed paths pulled in — never silently
        joined = ", ".join(plan.auto_activated)
        typer.echo(
            f"aeview: auto-activated {len(plan.auto_activated)} reviewer(s): {joined}", err=True
        )

    reconcile_interrupted()  # crashed 'running' runs -> 'interrupted' so prune can collect them
    if pr_target is not None:
        _sweep_stale_progress(pr_target, cwd)  # before prune: a pruned run's comment id is lost
    prune_runs(settings.retention)  # keep ~/.aeview/runs bounded — only ever on a real `run`
    run_id = new_run_id()
    pr_post: PrPost | None = None
    progress: ProgressComment | None = None
    if pr_target is not None:
        # Posted before the run dir exists: if GitHub won't take a comment, fail fast (like a
        # missing PR) rather than spend a whole panel with nowhere to post.
        pr = plan.bundle.pr or ReviewedPr(target=pr_target)
        if plan.bundle.pr is None:
            # `_pr_snapshot` failed transiently while `resolve_pr_target` succeeded: record the
            # target with `head_sha=None` so live `--post-comments` still posts summary-only.
            plan = replace(plan, bundle=replace(plan.bundle, pr=pr))
        try:
            progress = open_progress(pr_target, run_id, plan.roster, pr.head_sha, cwd)
        except GitHubError as exc:
            typer.echo(f"aeview: {exc}", err=True)
            raise typer.Exit(EXIT_ERROR) from exc
        typer.echo(f"aeview: posted a live progress comment to PR #{pr_target.number}", err=True)
        pr_post = PrPost(progress_comment_id=progress.comment_id)
    try:
        report = asyncio.run(_execute(plan, settings, cwd, run_id, pr_post, progress))
    except BaseException as exc:
        _abandon_progress(progress, exc)
        raise

    # `run` emits the gate (full findings minus the result-only fields); the full report is
    # persisted to the run dir (read it via `aeview result`). The human form is the gate too
    # (gate=True drops cost + the dedup failure detail).
    rendered = (
        json.dumps(run_gate_dict(report, run_id), indent=2)
        if json_out
        else render_human(report, gate=True)
    )
    typer.echo(rendered)
    raise typer.Exit(exit_code(report))


def _split_reviewers(values: list[str] | None) -> list[str] | None:
    """Flatten --reviewers: comma-separated (a,b) and/or repeated (--reviewers a --reviewers b).

    Returns None when --reviewers is omitted entirely — the signal for auto mode (run `default`
    plus every reviewer whose auto-activate-paths match). Any explicit value disables auto mode,
    so `--reviewers default` runs only the default. Passing it *blank* (e.g. `--reviewers ""`,
    usually an empty shell variable) is a mistake and errors rather than silently defaulting.
    """
    if values is None:
        return None
    names = [n.strip() for item in values for n in item.split(",") if n.strip()]
    if not names:
        raise ResolveError(
            "--reviewers was given but empty; omit it for auto mode "
            "(default + path-activated reviewers)"
        )
    return names


def _resolve_all_lenient(names: list[str], cwd: Path, settings: Settings) -> list[Reviewer]:
    """Resolve discovered reviewers for `--reviewers all`, skipping (with a warning) any that
    have invalid config, so one broken reviewer doesn't abort the whole bulk run."""
    resolved: list[Reviewer] = []
    for name in names:
        try:
            resolved.append(resolve_reviewer(name, cwd, settings))
        except ResolveError as exc:
            typer.echo(f"aeview: skipping reviewer '{name}': {exc}", err=True)
    return resolved


def _read_patch(value: str | None) -> str:
    if value == "-":
        return sys.stdin.read()
    if not value:
        raise ScopeError("patch scope requires --scope patch:<file> or patch:-")
    path = Path(value)
    if not path.is_file():
        raise ScopeError(f"patch file not found: {value}")
    return path.read_text(encoding="utf-8")


def _validate_post_comments(post_comments: bool, stype: str) -> None:
    """--post-comments only has meaning for --scope pr (it posts onto that PR). Reject the
    combination loudly and early, with a fix the agent driving the CLI can act on."""
    if post_comments and stype != "pr":
        raise ScopeError(
            f"--post-comments only works with --scope pr, but the scope is '{stype}'. "
            "Re-run with --scope pr to post the panel's review to that PR on GitHub, "
            "or drop --post-comments."
        )


def _sweep_stale_progress(target: PrTarget, cwd: Path) -> None:
    """Best-effort: delete progress comments this machine's runs left on the PR and no longer drive
    (interrupted/crashed runs, or a finished run whose own delete failed). Only comments a local
    run.json recorded as its own are touched — a run on another machine is invisible here, so its
    (possibly live) comment is left alone."""
    pr_key = (target.owner, target.repo, target.number)
    for m in list_manifests():
        pr_post = m.pr_post
        if (
            m.pr is None
            or pr_post is None
            or pr_post.progress_comment_id is None
            or effective_overall(m) == "running"
        ):
            continue
        pr_target = m.pr.target
        if (pr_target.owner, pr_target.repo, pr_target.number) != pr_key:
            continue
        # Re-read right before deleting (as reconcile_interrupted does): a resume may have taken
        # the run over since the snapshot and be driving this very comment again.
        store = RunStore(m.run_id)
        comment_id = pr_post.progress_comment_id
        fresh = _sweepable_manifest(store, comment_id)
        if fresh is None or not delete_comment(pr_target, comment_id, cwd):
            continue
        # Record it so later sweeps skip it (re-read again: the delete took a round trip).
        if (fresh := _sweepable_manifest(store, comment_id)) is not None:
            assert fresh.pr_post is not None
            fresh.pr_post.progress_comment_id = None
            with contextlib.suppress(OSError):
                store.write_manifest(fresh)


def _sweepable_manifest(store: RunStore, comment_id: int) -> RunManifest | None:
    """The run's manifest iff it's still not running and still records `comment_id` as its own."""
    try:
        fresh = store.read_manifest()
    except OSError, ValueError:
        return None
    if effective_overall(fresh) == "running" or fresh.pr is None or fresh.pr_post is None:
        return None
    return fresh if fresh.pr_post.progress_comment_id == comment_id else None


def _finish_pr_post(
    store: RunStore, manifest: RunManifest, report: Report, progress: ProgressComment | None
) -> None:
    """Post the merged review, then delete the progress comment it replaces (shared by run and
    resume). The review already ran, so a GitHub failure is surfaced on stderr, never fatal; the
    progress comment then says what happened and is left for the next run's sweep."""
    if (lp := manifest.live_post) is None:
        return
    pr_info, pr_post = lp
    cwd = manifest.cwd or Path.cwd()
    if progress is not None and progress.error:
        typer.echo(f"aeview: couldn't update the progress comment ({progress.error})", err=True)
    # Gate on report.py's verdict (the single owner of the contributed==0 -> error rule) rather
    # than re-deriving the threshold: an `error` verdict means no real review to post.
    if report_verdict_label(report) == "error":
        typer.echo(
            "aeview: not posting to the PR — no reviews contributed (nothing to review)", err=True
        )
        if progress is not None:
            progress.finish("failed", "No reviews contributed, so no review was posted.")
        return
    if pr_post.review_url is None and pr_post.review_attempted:
        typer.echo(
            "aeview: an earlier attempt to post this review may have succeeded; not re-posting — "
            f"check the PR ({pr_info.target.url})",
            err=True,
        )
        if progress is not None:
            progress.finish("failed", "An earlier attempt to post this review may have succeeded.")
        return
    if pr_post.review_url is None:
        try:
            diff = store.read_bundle_diff()
        except OSError as exc:
            typer.echo(
                f"aeview: can't post the review — the frozen diff is unreadable: {exc}", err=True
            )
            if progress is not None:
                progress.finish("failed", "Posting the review to this PR failed.")
            return
        pr_post.review_attempted = True
        store.write_manifest(manifest)
        reviews = {r.id: r for r in store.read_reviews()}
        try:
            posted = post_review(
                pr_info.target,
                report,
                store.run_id,
                diff,
                pr_info.head_sha,
                cwd,
                roster=roster_status(manifest.roster, reviews),
            )
        except GitHubError as exc:
            typer.echo(f"aeview: review completed but posting to the PR failed: {exc}", err=True)
            if not isinstance(exc, AmbiguousPostError):
                # GitHub definitely rejected it, so nothing was posted: let a resume retry.
                pr_post.review_attempted = False
                store.write_manifest(manifest)
            if progress is not None:
                progress.finish("failed", "Posting the review to this PR failed.")
            return
        typer.echo(_posted_summary(posted), err=True)
        pr_post.review_url = posted.url
        store.write_manifest(manifest)
    comment_id = progress.comment_id if progress is not None else pr_post.progress_comment_id
    if comment_id is not None and delete_comment(pr_info.target, comment_id, cwd):
        pr_post.progress_comment_id = None
        store.write_manifest(manifest)


def _posted_summary(p: PostResult) -> str:
    if p.fallback_reason:
        return (
            f"aeview: GitHub rejected the inline review ({p.fallback_reason}); posted all "
            f"{p.in_body} finding(s) as one summary comment: {p.url}"
        )
    if p.inline + p.in_body == 0:
        return f"aeview: posted an approval note to the PR: {p.url}"
    return (
        f"aeview: posted a review to the PR "
        f"({p.inline} inline, {p.in_body} in the summary): {p.url}"
    )


def _dedup_plan(roster: list[RosterEntry], settings: Settings) -> DedupPlan | None:
    """Pin the dedup harness in run.json when the roster will need it (>1 review).

    Recording it freezes which harness this run used against later settings.json edits — the
    same reason the roster and bundle are frozen. Null when roster=1 (dedup can't run) or no
    harness is configured (the run then surfaces that as dedup.status=failed at merge time)."""
    instance = settings.deduplication_harness
    if len(roster) <= 1 or instance is None:
        return None
    return DedupPlan(
        id=instance.descriptor_id,
        harness=instance.harness,
        model=instance.model,
        thinking=instance.thinking,
    )


@dataclass(slots=True)
class _PlannedDedup:
    """The dedup this run will perform: the harness plan pinned in run.json plus the walk-up-
    resolved prompt frozen beside it. One nullable value on the plan (present iff the roster can
    dedup) — so "will we dedup, and with what" can't drift out of sync across call sites."""

    plan: DedupPlan  # harness identity recorded in run.json (its prompt_source already set)
    source: DedupPromptSource  # the frozen prompt text + the file the walk-up chose


@dataclass(slots=True)
class _Plan:
    """The resolved, side-effect-free run plan shared by a real run and `--dry-run`."""

    names: list[str]
    reviewers: list[Reviewer]
    roster: list[RosterEntry]
    bundle: Bundle
    ignored: list[str]  # paths excluded by .aeviewignore (surfaced; never silently dropped)
    auto_activated: list[str]  # reviewers auto mode added beyond default (empty otherwise)
    # The planned dedup (harness plan + walk-up-resolved prompt), or None when this roster can't
    # dedup (<=1 review or no deduplicationHarness). Resolved here in the plan phase so a prompt
    # read error surfaces as a clean ResolveError (caught by `run`), and so `--dry-run` previews the
    # same file a real run freezes.
    dedup: _PlannedDedup | None
    notice: str | None = None  # the scope's heads-up about what was (not) reviewed


def _plan_run(
    names: list[str] | None,
    stype: str,
    value: str | None,
    cwd: Path,
    include_dirty: bool,
    allow_conflicts: bool,
    patch_text: str | None,
    settings: Settings,
    capture_head: bool = False,
) -> _Plan:
    """Resolve reviewers + scope and build the bundle — the sync front half shared by `run` and
    `--dry-run`. Raises ScopeError/ResolveError; makes no model calls and writes no run dir.

    Scope is resolved + .aeviewignore-filtered first because auto mode (names is None) selects
    reviewers from the changed files; the same order means a scope error surfaces ahead of a
    reviewer error in every mode. `capture_head` (set when posting) pins the pr scope's reviewed
    head SHA onto the bundle.
    """
    resolved = resolve_scope(
        stype, value, cwd, include_dirty, allow_conflicts, patch_text, capture_head=capture_head
    )
    if resolved.is_empty:
        raise ScopeError(f"nothing to review for scope '{stype}'")
    # Drop .aeviewignore'd files before measuring/bundling, so the byte count, the prompt, and
    # auto-activation only see what's actually under review.
    resolved, ignored = filter_resolved(resolved, cwd)
    if resolved.is_empty:
        raise ScopeError(
            f"nothing to review for scope '{stype}' (all changes matched .aeviewignore)"
        )

    reviewers, auto_activated = _select_reviewers(names, resolved, cwd, settings)
    roster = build_roster(reviewers)
    if not roster:
        raise ResolveError(
            "no harnesses resolved (check frontmatter harnesses / fallbackReviewerHarnesses)"
        )
    # Resolve the dedup plan + its prompt once, only when the roster can actually dedup; bundle them
    # so downstream never recomputes the harness plan or juggles two coupled optionals.
    dedup_plan = _dedup_plan(roster, settings)
    dedup: _PlannedDedup | None = None
    if dedup_plan is not None:
        source = resolve_dedup_prompt(cwd)
        dedup_plan.prompt_source = source.source
        dedup = _PlannedDedup(plan=dedup_plan, source=source)
    return _Plan(
        names=[r.name for r in reviewers],  # resolve_reviewer pins name == dir == frontmatter name
        reviewers=reviewers,
        roster=roster,
        bundle=build_bundle(resolved),
        ignored=ignored,
        auto_activated=auto_activated,
        dedup=dedup,
        notice=resolved.notice,
    )


def _select_reviewers(
    names: list[str] | None, resolved: ResolvedScope, cwd: Path, settings: Settings
) -> tuple[list[Reviewer], list[str]]:
    """Pick the reviewer set + the auto-activated subset. None = auto mode; `all` = every discovered
    reviewer; otherwise the explicit names, resolved fail-fast (you asked for these specific ones).
    Only auto mode auto-activates; the other modes report an empty auto-activated list."""
    if names is None:
        return _select_auto(resolved, cwd, settings)
    if "all" in names:
        discovered = discover_reviewers(cwd)
        if not discovered:
            raise ResolveError("no reviewers found via the walk-up from this directory")
        # `all` is a bulk request: one mis-configured reviewer shouldn't abort the rest.
        reviewers = _resolve_all_lenient(discovered, cwd, settings)
        if not reviewers:
            raise ResolveError("every discovered reviewer had invalid config")
        return reviewers, []
    names = list(dict.fromkeys(names))  # de-dupe, preserve order
    return [resolve_reviewer(name, cwd, settings) for name in names], []


def _select_auto(
    resolved: ResolvedScope, cwd: Path, settings: Settings
) -> tuple[list[Reviewer], list[str]]:
    """Auto mode: always run `default` (fail-fast — the package-seeded baseline; a broken default
    is a real problem), plus every reviewer whose auto-activate-paths match a changed file (lenient
    skip-with-warning, like `all`). Returns (reviewers, auto-activated names) — the names are only
    the path-matched extras that actually resolved and run."""
    default = resolve_reviewer("default", cwd, settings)
    if resolved.spec.type == "patch":
        return [default], []  # patch paths aren't repo-root-relative; nothing to anchor against
    root = repo_root(cwd)
    if root is None:
        return [default], []  # not a git work tree; no root to anchor the changed paths against
    # Drop `default` from the matches: it's already resolved unconditionally, and resolving it a
    # second time would build a duplicate roster entry with the same id -> clobbered review files.
    matched = [n for n in select_auto_reviewers(cwd, root, resolved.diff) if n != "default"]
    extra_reviewers = _resolve_all_lenient(matched, cwd, settings)
    return [default, *extra_reviewers], [r.name for r in extra_reviewers]


async def _execute(
    plan: _Plan,
    settings: Settings,
    cwd: Path,
    run_id: str,
    pr_post: PrPost | None,
    progress: ProgressComment | None,
) -> Report:
    store = RunStore.create(run_id)
    typer.echo(f"run {store.run_id}", err=True)

    # Freeze the walk-up-resolved dedup prompt (present iff this roster can dedup) BEFORE the
    # manifest that references it, so a crash can never leave a manifest pinning dedup without the
    # frozen prompt beside it — the byte-identical-resume invariant depends on that copy existing.
    if plan.dedup is not None:
        store.write_dedup_prompt_source(plan.dedup.source.text)

    manifest = RunManifest(
        run_id=store.run_id,
        created_at=now_iso(),
        started_at=now_iso(),
        overall="running",
        invocation=Invocation(
            reviewers=plan.names,
            scope=plan.bundle.scope,
            post_comments=pr_post is not None,
        ),
        roster=plan.roster,
        dedup=plan.dedup.plan if plan.dedup is not None else None,
        cwd=cwd,  # resume re-runs from here, not the caller's cwd
        pid=os.getpid(),  # recorded so liveness can tell a live run from a crash
        pr=plan.bundle.pr,
        pr_post=pr_post,
    )
    store.write_manifest(manifest)
    full_diff_path = store.write_bundle(plan.bundle)

    prompt_by_reviewer = {
        r.name: compose_prompt(r, plan.bundle, full_diff_path) for r in plan.reviewers
    }
    schema_by_reviewer = {r.name: compose_review_schema(r.custom_schemas) for r in plan.reviewers}
    # Freeze each reviewer's schema BEFORE its prompt: resume keys on prompt.md, so writing
    # schema.json first makes prompt-present ⟹ schema-present. A crash between the two atomic
    # writes then never leaves a review to be resumed against the wrong (default) schema. Both are
    # frozen so resume validates against byte-identical structure (not recomposed from REVIEWER.md).
    for r in plan.reviewers:
        store.write_review_schema(r.name, schema_by_reviewer[r.name])
        store.write_prompt(r.name, prompt_by_reviewer[r.name])

    report = await _run_reviews_and_merge(
        store,
        manifest,
        plan.roster,
        prompt_by_reviewer,
        schema_by_reviewer,
        cwd,
        settings.review_timeout_seconds,
        settings.override_harness_binaries,
        progress,
    )
    return report


def _merge_settings(dedup: DedupPlan | None, override_harness_binaries: dict[str, str]) -> Settings:
    """Settings carrying the run's *pinned* dedup harness (so a re-merge uses the harness frozen in
    run.json, never whatever settings.json says now) plus the live binary-path overrides — a
    binary path is an install/env concern read live, not part of the pinned review identity."""
    if dedup is None:
        return Settings(
            deduplication_harness=None, override_harness_binaries=override_harness_binaries
        )
    instance = HarnessInstance(harness=dedup.harness, model=dedup.model, thinking=dedup.thinking)
    return Settings(
        deduplication_harness=instance, override_harness_binaries=override_harness_binaries
    )


async def _run_reviews_and_merge(
    store: RunStore,
    manifest: RunManifest,
    entries: list[RosterEntry],
    prompt_by_reviewer: dict[str, str],
    schema_by_reviewer: dict[str, dict],
    cwd: Path,
    timeout: float | None,
    override_harness_binaries: dict[str, str],
    progress: ProgressComment | None = None,
) -> Report:
    """Run the given roster entries (fresh run = all; resume = the non-done subset), then merge
    *all* on-disk reviews. The shared core of `run` and `resume`: it reads the persisted prompts +
    frozen schemas + frozen bundle and re-merges via the run.json-pinned dedup plan, so completion
    truth comes from the run dir, not the in-memory plan. The live binary overrides feed both the
    review fan-out and the dedup harness. A `--post-comments` run also posts its review here, after
    the progress comment has caught up."""
    if entries:
        await fan_out(
            store,
            entries,
            prompt_by_reviewer,
            cwd,
            timeout,
            override_harness_binaries,
            schema_by_reviewer,
            progress.record if progress is not None else None,
        )
    if progress is not None:
        progress.set_phase("merging")
    # Read back the run-start-frozen dedup prompt (dedup/DEDUPLICATION.md) only when a dedup plan is
    # pinned — otherwise dedup can't run and the file was never written. Reading the frozen bytes
    # (not re-discovering) is what keeps a re-merge on resume byte-identical. Report prompt_source
    # provenance ONLY on a successful read: if the frozen copy is absent/corrupt (a run predating
    # the frozen source, or on-disk damage) dedup falls back to the live home prompt, so claiming
    # the pinned source would be false. OSError = missing/unreadable, ValueError = bad UTF-8.
    dedup_prompt: str | None = None
    dedup_prompt_source: Path | None = None
    if manifest.dedup is not None:
        try:
            dedup_prompt = store.read_dedup_prompt_source()
            dedup_prompt_source = manifest.dedup.prompt_source  # only when frozen bytes were read
        except OSError, ValueError:
            dedup_prompt = None  # frozen copy gone/corrupt -> live fallback, no source claim
    report = await merge_reviews(
        store.read_reviews(),
        _merge_settings(manifest.dedup, override_harness_binaries),
        store,
        cwd,
        dedup_prompt,
        dedup_prompt_source,
    )
    store.write_report(report)
    if progress is not None:
        await progress.drain()  # no in-flight edit may land after the comment is deleted
    # Post before going terminal: until then the run reads as live, so a concurrent run's sweep
    # won't delete its comment and a resume won't race it into posting a duplicate review.
    _finish_pr_post(store, manifest, report, progress)
    _mark_terminal(store, manifest, report)
    return report


def _mark_terminal(store: RunStore, manifest: RunManifest, report: Report) -> None:
    manifest.overall = "failed" if report.coverage.contributed == 0 else "done"
    manifest.finished_at = now_iso()
    store.write_manifest(manifest)


def _render_dry_run(plan: _Plan, pr_target: PrTarget | None = None) -> str:
    bundle = plan.bundle
    mode = "inline" if bundle.is_inline else "self-collect"
    ignored_display = ", ".join(plan.ignored) or "—"
    activated_display = ", ".join(plan.auto_activated) or "—"
    lines = [
        "dry run — no model calls, nothing persisted",
        f"scope: {_scope_label(bundle.scope)}",
        f"bundle: {mode}, {bundle.diff_bytes} bytes",
        f"ignored ({len(plan.ignored)} via .aeviewignore): {ignored_display}",
        f"auto-activated ({len(plan.auto_activated)} via auto-activate-paths): {activated_display}",
        f"reviewers: {', '.join(plan.names)}",
        f"roster ({len(plan.roster)} review{'' if len(plan.roster) == 1 else 's'}):",
    ]
    for entry in plan.roster:
        thinking = f" thinking={entry.thinking}" if entry.thinking else ""
        lines.append(f"  - {entry.id}  ({entry.harness} {entry.model}{thinking})")
    if plan.dedup is not None:
        lines.append(f"dedup: {plan.dedup.plan.harness} {plan.dedup.plan.model}")
        lines.append(f"dedup prompt: {plan.dedup.source.source}")
    elif len(plan.roster) <= 1:
        lines.append("dedup: skipped (single review)")
    else:
        lines.append("dedup: not configured (findings pass through as a raw union)")
    if pr_target is not None:
        lines.append(
            f"post-comments: will post a live progress comment, then a review, to PR "
            f"#{pr_target.number} ({pr_target.url})"
        )
    return "\n".join(lines)


# --- query commands (read the run dir; never mutate it) ---

_REVIEW_STATUS_ORDER = ("done", "running", "pending", "failed")


def _scope_label(scope: ScopeSpec) -> str:
    return f"{scope.type} (base {scope.base})" if scope.base else scope.type


def _load_manifest_or_exit(run_id: str | None) -> tuple[str, RunManifest]:
    """Resolve a run-id (or the latest run) to (dir-id, manifest), or exit 2 with a clear message.

    Returns the run *directory* name as the authoritative id; callers read all of a run's files
    via this id, never via the manifest's self-declared run_id (which a corrupt run.json could
    point elsewhere). A user-supplied id is rejected if it isn't a plain run-dir name, so a read
    command can't escape ~/.aeview/runs — the same dir-is-authoritative invariant prune relies on.
    """
    # Distinguish "omitted" (None -> latest) from "given but empty" ('' -> a mistake, not the
    # latest run): otherwise `aeview result "$RUN_ID"` with an empty var silently reads the
    # latest run and returns its verdict, which automation would trust.
    if run_id is None:
        rid = latest_run_id()
        if rid is None:
            typer.echo("aeview: no runs found", err=True)
            raise typer.Exit(EXIT_ERROR)
    else:
        rid = run_id
    if rid in {"", ".", ".."} or "/" in rid or "\\" in rid:
        typer.echo(f"aeview: run '{rid}' not found", err=True)
        raise typer.Exit(EXIT_ERROR)
    try:
        return rid, RunStore(rid).read_manifest()
    except (OSError, ValueError) as exc:
        typer.echo(f"aeview: run '{rid}' not found", err=True)
        raise typer.Exit(EXIT_ERROR) from exc


_WAIT_POLL_S = 1.0


def _terminal_exit_code(rid: str) -> int:
    # A finished run carries its verdict in report.json; a run that ended without one
    # (interrupted/failed before merge) is an error.
    try:
        return exit_code(RunStore(rid).read_report())
    except OSError, ValueError:
        return EXIT_ERROR


def _render_status(rid: str, manifest: RunManifest, json_out: bool) -> None:
    reviews = {r.id: r for r in RunStore(rid).read_reviews()}
    rows = [
        {"id": e.id, "status": reviews[e.id].status if e.id in reviews else "pending"}
        for e in manifest.roster
    ]
    counts = Counter(r["status"] for r in rows)
    state = effective_overall(manifest)  # crashed 'running' (dead pid) shows as 'interrupted'
    if json_out:
        typer.echo(
            json.dumps(
                {
                    "run_id": rid,
                    "overall": state,
                    "created_at": manifest.created_at,
                    "started_at": manifest.started_at,
                    "finished_at": manifest.finished_at,
                    "scope": manifest.invocation.scope.model_dump(),
                    "counts": dict(counts),
                    "reviews": rows,
                },
                indent=2,
            )
        )
        return
    typer.echo(f"run {rid}")
    typer.echo(f"state: {state}")
    typer.echo(f"scope: {_scope_label(manifest.invocation.scope)}")
    parts = [f"{counts[s]} {s}" for s in _REVIEW_STATUS_ORDER if counts.get(s)]
    typer.echo(f"reviews: {', '.join(parts) or '0'} (of {len(rows)})")
    for r in rows:
        typer.echo(f"  [{r['status']}] {r['id']}")


@app.command()
def status(
    run_id: Annotated[
        str | None, typer.Argument(help="Run id; defaults to the latest run.")
    ] = None,
    wait: Annotated[
        bool,
        typer.Option(
            "--wait",
            help="Block until the run reaches a terminal state, then exit with its 0/1/2 verdict.",
        ),
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON instead of text.")] = False,
) -> None:
    """Show a run's progress: per-review state + coverage (defaults to the latest run)."""
    rid, manifest = _load_manifest_or_exit(run_id)
    if not wait:
        _render_status(rid, manifest, json_out)
        return
    # Poll to a terminal state. effective_overall folds in liveness, so a crashed 'running' run
    # (dead pid) reads terminal and we stop instead of polling forever.
    while effective_overall(manifest) == "running":
        time.sleep(_WAIT_POLL_S)
        try:
            manifest = RunStore(rid).read_manifest()
        except (OSError, ValueError) as exc:
            # The run dir vanished mid-wait (a concurrent prune, or the user deleted it).
            typer.echo(f"aeview: run '{rid}' is gone", err=True)
            raise typer.Exit(EXIT_ERROR) from exc
    _render_status(rid, manifest, json_out)
    raise typer.Exit(_terminal_exit_code(rid))


@app.command()
def result(
    run_id: Annotated[
        str | None, typer.Argument(help="Run id; defaults to the latest run.")
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON instead of text.")] = False,
) -> None:
    """Print the merged report for a finished run; exits with that run's 0/1/2 verdict code."""
    rid, manifest = _load_manifest_or_exit(run_id)
    try:
        report = RunStore(rid).read_report()
    except (OSError, ValueError) as exc:
        typer.echo(
            f"aeview: run '{rid}' has no report yet (state: {effective_overall(manifest)}); "
            f"see `aeview status {rid}`",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR) from exc
    _emit_report(report, json_out)


def _emit_report(report: Report, json_out: bool) -> NoReturn:
    """Print a report (human or JSON) and exit with its 0/1/2 verdict code — the shared tail of
    `result` and `resume`."""
    # Pydantic's JSON serializer (not json.dumps(model_dump())) so non-native fields like the
    # Path-typed dedup.prompt_source render as strings instead of crashing the dump.
    rendered = report.model_dump_json(indent=2) if json_out else render_human(report)
    typer.echo(rendered)
    raise typer.Exit(exit_code(report))


@contextlib.contextmanager
def _locked_manifest(
    store: RunStore,
    rid: str,
    *,
    locked: str,
    gone: str,
    gone_detail: bool = False,
) -> Iterator[RunManifest]:
    """Acquire a run's exclusive lock and yield its freshly read manifest (with dir-authoritative
    `run_id`), translating lock contention and vanished/corrupt manifests to clean exit-2 errors.
    Exceptions raised inside the caller's `with` body propagate unchanged."""
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(store.lock())
            manifest = store.read_manifest()
        except RunLockedError as exc:
            typer.echo(locked, err=True)
            raise typer.Exit(EXIT_ERROR) from exc
        except (RunGoneError, OSError, ValueError) as exc:
            detail = f": {exc}" if gone_detail and str(exc) else ""
            typer.echo(f"{gone}{detail}", err=True)
            raise typer.Exit(EXIT_ERROR) from exc
        manifest.run_id = rid
        yield manifest


def _finish_complete_run_on_resume(
    store: RunStore, manifest: RunManifest, report: Report, rid: str
) -> None:
    """Handle an all-done run that already has a report on `resume`: finish any pending
    `--post-comments` post/cleanup, or repair a non-terminal state left by a crashed manual
    `post-comments` invocation."""
    typer.echo(f"aeview: run '{rid}' already complete; nothing to resume", err=True)
    if manifest.live_post is not None:
        manifest.overall, manifest.finished_at = "running", None
        manifest.pid = os.getpid()
        store.write_manifest(manifest)
        try:
            _finish_pr_post(store, manifest, report, None)
        finally:
            _mark_terminal(store, manifest, report)
    elif manifest.overall not in ("done", "failed"):
        _mark_terminal(store, manifest, report)


@dataclass(slots=True)
class _ResumeClaim:
    manifest: RunManifest
    pending: list[RosterEntry]
    prompts: dict[str, str]
    schemas: dict[str, dict[str, object]]
    cwd: Path


def _claim_for_resume(store: RunStore, rid: str, json_out: bool) -> _ResumeClaim:
    """Acquire the per-run lock, verify not running, handle the already-complete fast path, or
    load frozen prompts/schemas and claim ownership for a resume fan-out."""
    with _locked_manifest(
        store,
        rid,
        locked=(
            f"aeview: run '{rid}' is being modified by another aeview process "
            "(resume/post-comments/prune); try again shortly"
        ),
        gone=f"aeview: run '{rid}' not found",
    ) as manifest:
        if effective_overall(manifest) == "running":
            typer.echo(
                f"aeview: run '{rid}' is still running; wait for it or kill it before resuming",
                err=True,
            )
            raise typer.Exit(EXIT_ERROR)

        done_ids = {r.id for r in store.read_reviews() if r.status == "done"}
        pending = [e for e in manifest.roster if e.id not in done_ids]
        if not pending:
            # All reviews are done. If the run already merged, finish/repair and emit;
            # otherwise (crashed before merge) fall through to a merge-only resume.
            try:
                report = store.read_report()
            except OSError, ValueError:
                pass
            else:
                _finish_complete_run_on_resume(store, manifest, report, rid)
                _emit_report(report, json_out)

        # Read each reviewer's frozen prompt once (a reviewer may have several pending instances).
        reviewer_names = list(dict.fromkeys(e.reviewer for e in pending))
        try:
            prompts = {r: store.read_prompt(r) for r in reviewer_names}
        except OSError as exc:
            typer.echo(f"aeview: cannot resume run '{rid}': {exc}", err=True)
            raise typer.Exit(EXIT_ERROR) from exc
        # Reuse each reviewer's frozen finding schema. A run created before custom-schemas has no
        # schema.json; a missing (or unreadable/corrupt) one falls back to the built-in default.
        schemas: dict[str, dict[str, object]] = {}
        for r in reviewer_names:
            try:
                schemas[r] = store.read_review_schema(r)
            except OSError, ValueError:
                continue

        # Take ownership: mark running under this process so liveness tracks it; clear the old
        # finish. Drop the stale report so a crash mid-resume can't leave `result`/`status --wait`
        # returning the old run's verdict.
        cwd = manifest.cwd or Path.cwd()
        store.clear_report()
        manifest.overall = "running"
        manifest.finished_at = None
        manifest.pid = os.getpid()
        if manifest.pr_post is not None and pending:
            # Re-running reviews produces a new report, so it gets its own review; the old one
            # (if any) stays on the PR as that earlier report's record.
            manifest.pr_post.review_attempted = False
            manifest.pr_post.review_url = None
        store.write_manifest(manifest)
        return _ResumeClaim(
            manifest=manifest,
            pending=pending,
            prompts=prompts,
            schemas=schemas,
            cwd=cwd,
        )


@app.command()
def resume(
    run_id: Annotated[str, typer.Argument(help="Run id to resume.")],
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON instead of text.")] = False,
) -> None:
    """Re-run a run's non-`done` reviews against its frozen bundle, then re-merge."""
    rid, _ = _load_manifest_or_exit(run_id)
    store = RunStore(rid)
    claim = _claim_for_resume(store, rid, json_out)

    progress = _resume_progress(store, claim.manifest, claim.cwd)
    settings = load_settings()
    try:
        report = asyncio.run(
            _run_reviews_and_merge(
                store,
                claim.manifest,
                claim.pending,
                claim.prompts,
                claim.schemas,
                claim.cwd,
                settings.review_timeout_seconds,
                settings.override_harness_binaries,
                progress,
            )
        )
    except BaseException as exc:
        _abandon_progress(progress, exc)
        raise
    _emit_report(report, json_out)


def _abandon_progress(progress: ProgressComment | None, exc: BaseException) -> None:
    """Don't leave the comment claiming the run is still going: Ctrl-C reads as resumable, any
    other crash as failed. Typer's Exit is a normal exit, already handled by the run itself."""
    if progress is None or isinstance(exc, typer.Exit):
        return
    if isinstance(exc, KeyboardInterrupt):
        progress.finish("interrupted")
    else:
        progress.finish("failed", "aeview stopped with an unexpected error.")


def _resume_progress(store: RunStore, manifest: RunManifest, cwd: Path) -> ProgressComment | None:
    """Bring a `--post-comments` run's progress comment back to life for the resume (or post a new
    one if it was swept). Skipped once this report's review was posted (or attempted). Unlike
    `run`, a failure here only costs the live view, so it warns instead of aborting."""
    if (lp := manifest.live_post) is None:
        return None
    pr_info, pr_post = lp
    if pr_post.review_url is not None or pr_post.review_attempted:
        return None
    done = {r.id: r for r in store.read_reviews() if r.status == "done"}
    try:
        progress = open_progress(
            pr_info.target,
            store.run_id,
            manifest.roster,
            pr_info.head_sha,
            cwd,
            done,
            pr_post.progress_comment_id,
        )
    except GitHubError as exc:
        typer.echo(f"aeview: {exc}; resuming without live progress", err=True)
        return None
    pr_post.progress_comment_id = progress.comment_id
    store.write_manifest(manifest)
    return progress


def _render_post_dry_run(
    rid: str, target: PrTarget, head_sha: str, inline: int, in_body: int
) -> str:
    findings = (
        "0 (will post an approval note)"
        if inline + in_body == 0
        else f"{inline} inline, {in_body} in the summary"
    )
    return "\n".join(
        [
            "dry run — nothing posted, run.json unchanged",
            f"run: {rid}",
            f"pr: #{target.number} ({target.url})",
            f"commit: {head_sha[:12]}",
            f"findings: {findings}",
        ]
    )


def _check_not_running_or_duplicate(rid: str, manifest: RunManifest, *, force: bool) -> None:
    """Reject a live run or an already-posted/ambiguous run (unless `--force`). Called both before
    the `gh pr view` network call (fail fast) and again under the per-run lock right before taking
    ownership."""
    if effective_overall(manifest) == "running":
        typer.echo(
            f"aeview: run '{rid}' is still running; wait for it to finish before posting",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR)
    if force:
        return
    existing_post = manifest.pr_post
    if existing_post is None:
        return
    pr = manifest.pr
    pr_label = f"PR #{pr.target.number}" if pr is not None else "the PR"
    if existing_post.review_url is not None:
        typer.echo(
            f"aeview: run '{rid}' was already posted to {pr_label} "
            f"({existing_post.review_url}); pass --force to post again",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR)
    if existing_post.review_attempted:
        where = f" ({pr.target.url})" if pr is not None else ""
        typer.echo(
            f"aeview: an earlier attempt to post run '{rid}' to {pr_label} "
            f"may have succeeded — check the PR{where}; pass --force to post anyway",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR)


def _load_postable_report(store: RunStore, rid: str, manifest: RunManifest) -> Report:
    """Read a run's report and ensure at least one review contributed, or exit 2."""
    try:
        report = store.read_report()
    except (OSError, ValueError) as exc:
        typer.echo(
            f"aeview: run '{rid}' has no report yet (state: {effective_overall(manifest)}); "
            f"see `aeview status {rid}`",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR) from exc
    if report_verdict_label(report) == "error":
        typer.echo(
            "aeview: not posting to the PR — no reviews contributed (nothing to review)",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR)
    return report


def _require_unchanged_pr(
    live: ReviewedPr, reviewed_head: str, reviewed_base: str, rid: str
) -> None:
    """Verify the live PR still matches the exact head commit and base branch that were reviewed."""
    if live.head_sha is None:
        typer.echo(
            f"aeview: could not read the current head commit for PR #{live.target.number}",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR)
    if live.head_sha != reviewed_head:
        typer.echo(
            f"aeview: PR #{live.target.number} has moved since run '{rid}' "
            f"(reviewed {reviewed_head[:12]}, PR is now {live.head_sha[:12]}); "
            "re-run `aeview run --scope pr` to review the current PR state",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR)
    if live.base_ref is None:
        typer.echo(
            f"aeview: could not read the current base branch for PR #{live.target.number}",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR)
    if live.base_ref != reviewed_base:
        typer.echo(
            f"aeview: PR #{live.target.number} base branch changed since run '{rid}' "
            f"(reviewed '{reviewed_base}', PR base is now '{live.base_ref}'); "
            "re-run `aeview run --scope pr` to review the current PR state",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR)


def _claim_and_post(
    store: RunStore,
    rid: str,
    live: ReviewedPr,
    reviewed_head: str,
    diff: str,
    cwd: Path,
    *,
    force: bool,
) -> PostResult:
    """Acquire the per-run lock, re-validate the fresh manifest, claim liveness, post the review,
    clean up any leftover progress comment, and restore terminal state."""
    with _locked_manifest(
        store,
        rid,
        locked=f"aeview: run '{rid}' is already being posted by another process",
        gone=f"aeview: run '{rid}' changed or vanished while checking PR state",
        gone_detail=True,
    ) as manifest:
        _check_not_running_or_duplicate(rid, manifest, force=force)
        report = _load_postable_report(store, rid, manifest)
        reviews = {r.id: r for r in store.read_reviews()}
        roster = roster_status(manifest.roster, reviews)

        prev_overall = manifest.overall
        prev_finished_at = manifest.finished_at
        original_post = manifest.pr_post.model_copy() if manifest.pr_post is not None else None
        pr_post = manifest.pr_post if manifest.pr_post is not None else PrPost()
        # Keep any prior review_url intact until post_review succeeds, so a `--force` attempt
        # that hits an ambiguous failure never erases the URL of the review that already landed.
        pr_post.review_attempted = True
        manifest.pr_post = pr_post
        # Own the run while posting and cleaning up its progress comment, matching
        # `_run_reviews_and_merge` and the post-only path in `resume`: a concurrent `resume`,
        # `prune_runs`, or progress sweep sees a live run and won't delete or clobber it.
        manifest.overall = "running"
        manifest.finished_at = None
        manifest.pid = os.getpid()
        store.write_manifest(manifest)

        try:
            try:
                posted = post_review(
                    live.target,
                    report,
                    rid,
                    diff,
                    reviewed_head,
                    cwd,
                    roster=roster,
                )
            except AmbiguousPostError as exc:
                typer.echo(f"aeview: {exc}", err=True)
                raise typer.Exit(EXIT_ERROR) from exc
            except GitHubError as exc:
                # Definite rejection: nothing was posted. Restore the exact prior PrPost
                # snapshot so a retry isn't blocked (and --force keeps any earlier review_url).
                manifest.pr_post = original_post
                typer.echo(f"aeview: {exc}", err=True)
                raise typer.Exit(EXIT_ERROR) from exc

            pr_post.review_url = posted.url
            store.write_manifest(manifest)
            if pr_post.progress_comment_id is not None and delete_comment(
                live.target, pr_post.progress_comment_id, cwd
            ):
                pr_post.progress_comment_id = None
        finally:
            if prev_overall not in ("done", "failed"):
                _mark_terminal(store, manifest, report)
            else:
                manifest.overall = prev_overall
                manifest.finished_at = prev_finished_at
                store.write_manifest(manifest)
        return posted


@app.command("post-comments")
def post_comments_cmd(
    run_id: Annotated[
        str | None, typer.Argument(help="Run id; defaults to the latest run.")
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Post even if this run was already posted or had an ambiguous post attempt.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate the run and live PR state and preview the post; write nothing.",
        ),
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit the post result as JSON.")] = False,
) -> None:
    """Post a finished `--scope pr` run's report onto its PR on GitHub (if the PR is unchanged)."""
    rid, manifest = _load_manifest_or_exit(run_id)
    store = RunStore(rid)
    _check_not_running_or_duplicate(rid, manifest, force=force)
    if manifest.invocation.scope.type != "pr":
        typer.echo(
            f"aeview: post-comments only works for runs with --scope pr, "
            f"but run '{rid}' has scope '{manifest.invocation.scope.type}'",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR)
    report = _load_postable_report(store, rid, manifest)

    recorded_pr = manifest.pr
    if recorded_pr is None or recorded_pr.head_sha is None:
        typer.echo(
            f"aeview: run '{rid}' has no recorded PR head commit (cannot anchor comments safely); "
            "re-run with `aeview run --scope pr`",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR)
    if recorded_pr.base_ref is None:
        typer.echo(
            f"aeview: run '{rid}' has no recorded PR base branch (cannot verify PR is unchanged); "
            "re-run with `aeview run --scope pr`",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR)
    reviewed_head = recorded_pr.head_sha
    reviewed_base = recorded_pr.base_ref

    try:
        diff = store.read_bundle_diff()
    except OSError as exc:
        typer.echo(
            f"aeview: can't post the review — the frozen diff is unreadable: {exc}",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR) from exc

    # Prefer the run's original cwd, but fall back to the caller's cwd if that dir was deleted
    # (e.g. a temporary PR worktree removed after the review finished).
    cwd = manifest.cwd if manifest.cwd is not None and manifest.cwd.is_dir() else Path.cwd()
    try:
        live = resolve_pr_state(cwd, recorded_pr.target.url, needed_by="post-comments")
    except GitHubError as exc:
        typer.echo(f"aeview: {exc}", err=True)
        raise typer.Exit(EXIT_ERROR) from exc
    _require_unchanged_pr(live, reviewed_head, reviewed_base, rid)

    if dry_run:
        reviews = {r.id: r for r in store.read_reviews()}
        roster = roster_status(manifest.roster, reviews)
        built = build_review(report, rid, diff, reviewed_head, roster=roster)
        if json_out:
            typer.echo(
                json.dumps(
                    {
                        "dry_run": True,
                        "run_id": rid,
                        "pr": live.target.model_dump(),
                        "head_sha": reviewed_head,
                        "inline": built.inline_findings,
                        "in_body": built.body_findings,
                    },
                    indent=2,
                )
            )
        else:
            typer.echo(
                _render_post_dry_run(
                    rid,
                    live.target,
                    reviewed_head,
                    built.inline_findings,
                    built.body_findings,
                )
            )
        raise typer.Exit(EXIT_APPROVE)

    posted = _claim_and_post(store, rid, live, reviewed_head, diff, cwd, force=force)

    if json_out:
        typer.echo(
            json.dumps(
                {
                    "run_id": rid,
                    "pr": live.target.model_dump(),
                    "head_sha": reviewed_head,
                    "url": posted.url,
                    "inline": posted.inline,
                    "in_body": posted.in_body,
                    "fallback_reason": posted.fallback_reason,
                },
                indent=2,
            )
        )
    else:
        typer.echo(_posted_summary(posted))


def _run_row(manifest: RunManifest) -> dict:
    """One `list` row: verdict + coverage come from report.json when the run has one; a
    still-running or report-less run shows its run-state (liveness-adjusted) instead."""
    state = effective_overall(manifest)  # a crashed 'running' run shows as 'interrupted'
    verdict: str = state
    coverage: dict | None = None
    if state != "running":
        try:
            report = RunStore(manifest.run_id).read_report()
        except OSError, ValueError:
            report = None
        if report is not None:
            verdict = report_verdict_label(report)  # shares the contributed==0 rule with result
            coverage = {
                "contributed": report.coverage.contributed,
                "failed": report.coverage.failed,
            }
    return {
        "run_id": manifest.run_id,
        "created_at": manifest.created_at,
        "scope": _scope_label(manifest.invocation.scope),
        "verdict": verdict,
        "coverage": coverage,
    }


@app.command("list")
def list_runs(
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON instead of text.")] = False,
) -> None:
    """List recent runs newest-first: id, time, scope, verdict, coverage."""
    rows = [_run_row(m) for m in list_manifests()]
    if json_out:
        typer.echo(json.dumps(rows, indent=2))
        return
    if not rows:
        typer.echo("no runs")
        return
    for r in rows:
        cov = r["coverage"]
        cov_str = (
            "-" if cov is None else f"{cov['contributed']} contributed, {cov['failed']} failed"
        )
        typer.echo(f"{r['run_id']}  {r['created_at']}  {r['scope']}  {r['verdict']}  {cov_str}")


# --- reviewers (introspect the walk-up) ---


def _display_path(path: Path) -> str:
    """Show a reviewer dir with the home prefix collapsed to `~` (repo paths stay absolute),
    so the source reads as repo-vs-global at a glance. Uses path semantics (not a string prefix)
    so a sibling like /home/foobar isn't mis-collapsed under home /home/foo."""
    home = Path.home()
    if path == home:
        return "~"
    try:
        return f"~/{path.relative_to(home).as_posix()}"
    except ValueError:
        return str(path)


def _reviewer_row(discovered: DiscoveredReviewer, cwd: Path, settings: Settings) -> dict:
    installed = None
    if (info := installer.install_info(discovered.source)) is not None:
        installed = {"from": info.entry.source, "commit": info.entry.commit, "status": info.state}
    row: dict = {
        "name": discovered.name,
        "source": _display_path(discovered.source),
        "shadows": [_display_path(p) for p in discovered.shadowed],
        "installed": installed,
    }
    try:
        reviewer = resolve_reviewer(discovered.name, cwd, settings)
    except ResolveError as exc:
        row.update(ok=False, error=str(exc), description="", harnesses=[])
        return row
    row.update(
        ok=True,
        error=None,
        description=reviewer.description,
        harnesses=[ref.id for ref in reviewer.harnesses],
    )
    return row


def _reviewer_detail(reviewer: Reviewer) -> dict:
    return {
        "name": reviewer.name,
        "source": _display_path(reviewer.source),
        "description": reviewer.description,
        "harness_source": reviewer.harness_source,
        "harnesses": [
            {
                "id": ref.id,
                "harness": ref.instance.harness,
                "model": ref.instance.model,
                "thinking": ref.instance.thinking,
            }
            for ref in reviewer.harnesses
        ],
    }


def _render_reviewer_detail(detail: dict) -> str:
    lines = [
        f"reviewer: {detail['name']}",
        f"source: {detail['source']}",
        f"description: {detail['description']}",
        f"harnesses (from {detail['harness_source']}):",
    ]
    for h in detail["harnesses"]:
        thinking = f" thinking={h['thinking']}" if h["thinking"] else ""
        lines.append(f"  - {h['id']}  ({h['harness']} {h['model']}{thinking})")
    return "\n".join(lines)


@app.command()
def reviewers(
    name: Annotated[
        str | None, typer.Argument(help="Show detail for one reviewer instead of listing all.")
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON instead of text.")] = False,
) -> None:
    """List the reviewers available here (walk-up, first-match-wins) or show one's detail."""
    cwd = Path.cwd()
    settings = load_settings()
    if name is not None:
        try:
            reviewer = resolve_reviewer(name, cwd, settings)
        except ResolveError as exc:
            typer.echo(f"aeview: {exc}", err=True)
            raise typer.Exit(EXIT_ERROR) from exc
        detail = _reviewer_detail(reviewer)
        typer.echo(json.dumps(detail, indent=2) if json_out else _render_reviewer_detail(detail))
        return

    rows = [_reviewer_row(d, cwd, settings) for d in discover_reviewer_sources(cwd)]
    if json_out:
        typer.echo(json.dumps(rows, indent=2))
        return
    if not rows:
        typer.echo("no reviewers found")
        return
    for r in rows:
        header = f"{r['name']} — {r['description']}" if r["description"] else r["name"]
        typer.echo(header)
        typer.echo(f"  source: {r['source']}")
        if r["installed"]:
            inst = r["installed"]
            commit = f"@{inst['commit'][:7]}" if inst["commit"] else ""
            state = "" if inst["status"] == "ok" else f" ({inst['status']})"
            typer.echo(f"  installed from: {installui.plain(inst['from'])}{commit}{state}")
        if r["ok"]:
            typer.echo(f"  harnesses: {', '.join(r['harnesses']) or '(none)'}")
        else:
            typer.echo(f"  INVALID: {r['error']}")
        if r["shadows"]:
            typer.echo(f"  shadows: {', '.join(r['shadows'])}")


# --- init (scaffold a repo reviewer) ---

_STARTER_HARNESS_BLOCK = "harnesses:\n  - { harness: claude-code, model: claude-opus-4-8 }\n"


def _starter_reviewer(name: str, with_harness: bool) -> str:
    return (
        f"---\n"
        # Quote the name: an unquoted YAML 1.1 scalar like `yes`/`no`/`null` parses as a
        # bool/None, so `init yes` would scaffold a reviewer whose frontmatter name isn't "yes".
        f'name: "{name}"\n'
        f"description: TODO one-line summary of what this reviewer checks.\n"
        f"{_STARTER_HARNESS_BLOCK if with_harness else ''}"
        f"---\n\n"
        f"You are a focused code reviewer. TODO: describe the specific class of problems this\n"
        f"reviewer should hunt for in the change under review.\n\n"
        f"## Focus\n\n"
        f"- TODO: the concrete things to look for.\n\n"
        f"## Grounding\n\n"
        f"- Every finding cites a real file and line range from the change under review.\n"
        f"- `recommendation` is a concrete, specific fix; do not invent code not in the diff.\n"
        f"- Set `confidence` honestly: 1.0 only when you can point at the failing line.\n\n"
        f"## Verdict\n\n"
        f"- `needs-attention` if any finding is worth acting on; otherwise `approve`.\n"
    )


@app.command()
def init(
    name: Annotated[str, typer.Argument(help="Reviewer name (the dir + frontmatter name).")],
    with_harness: Annotated[
        bool,
        typer.Option(
            "--with-harness",
            help="Scaffold a harnesses: block (claude-code/opus) in the frontmatter.",
        ),
    ] = False,
) -> None:
    """Scaffold a repo reviewer (REVIEWER.md with its harnesses in the frontmatter)."""
    if name in RESERVED_REVIEWER_NAMES:
        typer.echo(f"aeview: '{name}' is reserved (it's a --reviewers keyword)", err=True)
        raise typer.Exit(EXIT_ERROR)
    if not SAFE_REVIEWER_NAME.fullmatch(name):
        typer.echo(
            f"aeview: invalid reviewer name '{name}' (use letters, digits, '-' or '_')", err=True
        )
        raise typer.Exit(EXIT_ERROR)
    target = Path.cwd() / ".aeview" / "reviewers" / name
    # Claim the reviewer dir atomically (exclusive create) — the real guard against a concurrent
    # init and against adopting a crashed init's leftover dir (a marker-only check would race).
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        typer.echo(f"aeview: reviewer '{name}' already exists at {target}", err=True)
        raise typer.Exit(EXIT_ERROR) from exc
    # REVIEWER.md is the visibility marker — discovery keys on it — written atomically so a
    # concurrent reader never sees a half-written marker. Harnesses live in its frontmatter now,
    # so there's a single file to create (--with-harness just adds the block).
    reviewer_md = target / "REVIEWER.md"
    atomic_write_text(reviewer_md, _starter_reviewer(name, with_harness))
    typer.echo(f"created reviewer '{name}':")
    typer.echo(f"  {reviewer_md}")


# --- reviewer distribution: add / check / update / install / remove ---

_ProjectOpt = Annotated[
    bool, typer.Option("-p", "--project", help="Use ./.aeview (the current directory).")
]
_GlobalOpt = Annotated[bool, typer.Option("-g", "--global", help="Use ~/.aeview.")]
_YesOpt = Annotated[
    bool, typer.Option("-y", "--yes", help="Skip confirmation prompts (required without a TTY).")
]
_ForceOpt = Annotated[
    bool, typer.Option("--force", help="Overwrite local edits / reviewers aeview doesn't manage.")
]


def _fail(message: str) -> NoReturn:
    _warn(message)
    raise typer.Exit(EXIT_ERROR)


def _warn(message: str) -> None:
    # Messages here can carry source/lock-controlled text (dir names, frontmatter values quoted
    # in validation errors), so control characters are stripped like on the rich screens.
    # Per line, so multi-line git/pydantic errors keep their line breaks.
    safe_text = "\n".join(installui.plain(line) for line in message.splitlines())
    typer.echo(f"aeview: {safe_text}", err=True)


def _flagged_scope(project: bool, global_: bool, cwd: Path) -> Scope | None:
    if project and global_:
        _fail("pass only one of -p/--project and -g/--global")
    if project or global_:
        return scope_for("global" if global_ else "project", cwd)
    return None


def _mutation_scope(project: bool, global_: bool, cwd: Path, verb: str) -> Scope:
    """The one scope a mutating command acts on. No default: a flag, else (TTY) a prompt, else an
    error — an agent never writes reviewers somewhere it didn't ask for."""
    if (scope := _flagged_scope(project, global_, cwd)) is not None:
        return scope
    if cwd.resolve() == Path.home().resolve():
        return scope_for("global", cwd)
    if not installui.interactive():
        _fail(f"pass -p (./.aeview, this directory) or -g (~/.aeview) to choose where to {verb}")
    return scope_for(installui.ask_scope(installui.err(), verb), cwd)


def _query_scopes(project: bool, global_: bool, cwd: Path) -> list[Scope]:
    if (scope := _flagged_scope(project, global_, cwd)) is not None:
        return [scope]
    project_scope, global_scope = scope_for("project", cwd), scope_for("global", cwd)
    return [global_scope] if project_scope == global_scope else [project_scope, global_scope]


def _read_lock(scope: Scope) -> ReviewerLock:
    try:
        return read_lock(scope)
    except LockError as exc:
        _fail(str(exc))


@contextlib.contextmanager
def _mutating(scope: Scope) -> Iterator[ReviewerLock]:
    """Hold `scope` for one mutation: settle a crashed earlier one first, then — however this one
    ends — settle its swapped-aside dirs against the lock as actually written."""
    with locked(scope):
        lock = _read_lock(scope)
        installer.sweep(scope, lock)
        try:
            yield lock
        finally:
            with contextlib.suppress(LockError):
                installer.sweep(scope, read_lock(scope))


def _needs_confirm(yes: bool, verb: str) -> bool:
    """Whether to show a confirm prompt: never with -y, and without a TTY -y is required."""
    if yes:
        return False
    if not installui.interactive():
        _fail(f"pass -y to {verb} without the confirmation prompt")
    return True


def _warn_skipped_invalid(candidates: list[Candidate]) -> None:
    for c in candidates:
        if c.reviewer is None:
            _warn(f"warning: skipping invalid reviewer '{c.name}': {c.error}")


def _resolve_selectors(catalog: Catalog, selectors: list[str], display: str) -> list[Candidate]:
    """`@name` / `-r <name|glob>` selectors -> the candidates they pick, in order, deduped."""
    by_name = {c.name: c for c in catalog.candidates}
    chosen: list[Candidate] = []
    for sel in selectors:
        if any(ch in sel for ch in "*?["):
            matching = [c for c in catalog.candidates if fnmatch.fnmatchcase(c.name, sel)]
            _warn_skipped_invalid(matching)
            valid = [c for c in matching if c.reviewer is not None]
            if not valid:
                _warn(f"warning: '{sel}' matched no reviewers")
            chosen += valid
            continue
        candidate = by_name.get(sel)
        if candidate is None:
            names = ", ".join(c.name for c in catalog.valid) or "none"
            _fail(f"no reviewer named '{sel}' in {display} (available: {names})")
        if candidate.reviewer is None:
            _fail(f"reviewer '{sel}' is invalid: {candidate.error}")
        chosen.append(candidate)
    chosen = list({c.name: c for c in chosen}.values())
    if not chosen:
        _fail("nothing selected")
    return chosen


def _select_candidates(
    catalog: Catalog, parsed: ParsedSource, tree: SourceTree, reviewer: list[str], all_: bool
) -> list[Candidate]:
    selectors = [s for s in (parsed.selector, *reviewer) if s]
    if all_ and selectors:
        _fail("--all can't be combined with @name or --reviewer")
    if selectors:
        return _resolve_selectors(catalog, selectors, parsed.display)
    valid = catalog.valid
    if not valid:
        _fail(f"no valid reviewers in {parsed.display}")
    if all_:
        _warn_skipped_invalid(catalog.candidates)
    if all_ or len(valid) == 1:
        return valid
    if not installui.interactive():
        _fail(
            f"{parsed.display} has {len(valid)} reviewers; select with @name, "
            f"--reviewer <name|glob>, or --all (see --list)"
        )
    console = installui.err()
    installui.render_catalog(console, tree, catalog)
    return installui.pick(console, valid)


@app.command()
def add(
    source: Annotated[
        str,
        typer.Argument(
            help="owner/repo[/path][#ref][@reviewer], a git URL (GitHub/GitLab /tree/ URLs "
            "point discovery at a subdirectory), or a ./local path."
        ),
    ],
    reviewer: Annotated[
        list[str] | None,
        typer.Option("-r", "--reviewer", help="Reviewer to install (name or glob; repeatable)."),
    ] = None,
    all_: Annotated[bool, typer.Option("--all", help="Install every reviewer in the source.")] = (
        False
    ),
    list_: Annotated[
        bool, typer.Option("-l", "--list", help="List the source's reviewers; install nothing.")
    ] = False,
    rename: Annotated[
        str | None, typer.Option("--rename", help="Install the one selected reviewer as this name.")
    ] = None,
    force: _ForceOpt = False,
    yes: _YesOpt = False,
    project: _ProjectOpt = False,
    global_: _GlobalOpt = False,
) -> None:
    """Install reviewers from a git repository or local directory, recording them in the lock."""
    cwd = Path.cwd()
    settings = load_settings()
    _flagged_scope(project, global_, cwd)  # contradictory flags fail before any fetch
    if rename is not None and (
        not SAFE_REVIEWER_NAME.fullmatch(rename) or rename in RESERVED_REVIEWER_NAMES
    ):
        _fail(f"invalid --rename '{rename}' (use letters, digits, '-' or '_'; not 'all')")
    try:
        parsed = parse_source(source, cwd)
        with installer.open_source(parsed) as tree:
            catalog = discover(tree.root, parsed.subpath, settings)
            if list_:
                installui.render_catalog(installui.out(), tree, catalog)
                return
            for warning in catalog.warnings:
                _warn(f"warning: {warning}")
            selected = _select_candidates(catalog, parsed, tree, reviewer or [], all_)
            if rename is not None and len(selected) != 1:
                _fail("--rename needs exactly one selected reviewer")
            scope = _mutation_scope(project, global_, cwd, "install")
            with installer.snapshot_local(tree, selected) as (frozen_tree, frozen):
                _add_into(scope, frozen_tree, frozen, rename, force, yes, settings)
    except (SourceError, FetchError, CatalogError, *installer.INSTALL_ERRORS) as exc:
        _fail(str(exc))


def _add_into(
    scope: Scope,
    tree: SourceTree,
    selected: list[Candidate],
    rename: str | None,
    force: bool,
    yes: bool,
    settings: Settings,
) -> None:
    with _mutating(scope) as lock:
        items = installer.plan_add(scope, lock, tree, selected, rename, force)
        conflicts = [i.conflict for i in items if i.conflict]
        if conflicts:
            for conflict in conflicts:
                _warn(conflict)
            raise typer.Exit(EXIT_ERROR)
        if _needs_confirm(yes, "install"):
            console = installui.err()
            installui.render_add_summary(console, items, tree, scope)
            if not installui.confirm(console, f"Install {len(items)} reviewer(s)?"):
                typer.echo("nothing installed", err=True)
                return
        failed = False
        for item in items:
            try:
                installer.add_one(scope, lock, tree, item, settings, force=force)
            except installer.INSTALL_ERRORS as exc:
                failed = True
                _warn(f"{item.name}: {exc}")
                continue
            write_lock(scope, lock)
            typer.echo(f"installed {item.name} -> {_display_path(scope.reviewers_dir / item.name)}")
    if failed:
        raise typer.Exit(EXIT_ERROR)


def _status_dict(scope: Scope, st: installer.EntryStatus) -> dict:
    return {
        "name": st.name,
        "scope": scope.kind,
        "source": st.entry.source,
        "commit": st.entry.commit,
        "status": installui.status_label(st),
        "local": st.local,
        "upstream": st.upstream,
        "new_commit": st.new_commit,
        "error": st.detail,
    }


def _status_exit(statuses: list[installer.EntryStatus]) -> int:
    if any(st.upstream == "unreachable" for st in statuses):
        return EXIT_ERROR
    return EXIT_NEEDS_ATTENTION if any(st.needs_attention for st in statuses) else EXIT_APPROVE


@app.command()
def check(
    project: _ProjectOpt = False,
    global_: _GlobalOpt = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON instead of a table.")] = False,
) -> None:
    """Check installed reviewers for upstream updates and local edits (read-only).

    Exit 0 when everything is current, 1 when anything is updatable/modified/missing/gone/invalid,
    2 when a source is unreachable. Checks both scopes unless -p/-g is given."""
    rows: list[tuple[Scope, installer.EntryStatus]] = []
    for scope in _query_scopes(project, global_, Path.cwd()):
        lock = _read_lock(scope)
        with installer.inspected(scope, lock, sorted(lock.reviewers)) as statuses:
            rows += [(scope, st) for st in statuses]
    if json_out:
        typer.echo(json.dumps([_status_dict(scope, st) for scope, st in rows], indent=2))
    elif rows:
        installui.render_statuses(installui.out(), rows)
    else:
        typer.echo("no installed reviewers")
    raise typer.Exit(_status_exit([st for _, st in rows]))


@app.command()
def update(
    names: Annotated[
        list[str] | None, typer.Argument(help="Reviewers to update (default: all installed).")
    ] = None,
    force: _ForceOpt = False,
    yes: _YesOpt = False,
    project: _ProjectOpt = False,
    global_: _GlobalOpt = False,
) -> None:
    """Update installed reviewers to their source's latest commit (a pinned SHA never moves).

    Exits 2 when any requested reviewer couldn't be updated (local edits without --force, or an
    upstream that's unreachable, gone, or no longer installable)."""
    scope = _mutation_scope(project, global_, Path.cwd(), "update")
    settings = load_settings()
    if not scope.lock_path.exists() and not scope.reviewers_dir.exists():  # nothing at all
        if names:
            _fail(f"not installed by aeview here: {', '.join(names)}")
        typer.echo(f"no installed reviewers in {scope.label}")
        return
    with _mutating(scope) as lock:
        try:
            selected = installer.select_entries(lock, names)
        except InstallError as exc:
            _fail(str(exc))
        if not selected:
            typer.echo(f"no installed reviewers in {scope.label}")
            return
        with installer.inspected(scope, lock, selected) as statuses:
            replacing = [st for st in statuses if installer.update_action(st, force=force)]
            if replacing and _needs_confirm(yes, "update"):
                console = installui.err()
                installui.render_update_summary(console, replacing, scope, force=force)
                if not installui.confirm(console, f"Replace {len(replacing)} reviewer(s)?"):
                    typer.echo("nothing updated", err=True)
                    return
            for st in statuses:
                installer.apply_update(scope, lock, st, settings, force=force)
            write_lock(scope, lock)
    installui.render_statuses(installui.out(), [(scope, st) for st in statuses])
    if any(st.failed for st in statuses):
        raise typer.Exit(EXIT_ERROR)


@app.command()
def install(
    force: _ForceOpt = False,
    global_: _GlobalOpt = False,
) -> None:
    """Restore the reviewers recorded in ./.aeview/reviewers-lock.json (or the global lock with -g)
    at their locked commits, verifying each against its locked hash. Never changes the lock."""
    scope = scope_for("global" if global_ else "project", Path.cwd())
    if not scope.lock_path.exists() and not scope.reviewers_dir.exists():  # nothing at all
        typer.echo(f"no reviewers in {_display_path(scope.lock_path)}")
        return
    with _mutating(scope) as lock:
        if not lock.reviewers:
            typer.echo(f"no reviewers in {_display_path(scope.lock_path)}")
            return
        results = installer.restore(scope, lock, load_settings(), force=force)
    for result in results:
        if result.action == "failed":
            _warn(f"{result.name}: {result.error}")
        else:
            typer.echo(f"{result.action} {result.name}")
    if any(r.action == "failed" for r in results):
        raise typer.Exit(EXIT_ERROR)


@app.command()
def remove(
    names: Annotated[list[str], typer.Argument(help="Installed reviewers to remove.")],
    yes: _YesOpt = False,
    project: _ProjectOpt = False,
    global_: _GlobalOpt = False,
) -> None:
    """Remove installed reviewers (dir + lock entry); unmanaged reviewers are refused."""
    scope = _mutation_scope(project, global_, Path.cwd(), "remove from")
    if not scope.lock_path.exists() and not scope.reviewers_dir.exists():  # nothing at all
        _fail(f"nothing is installed in {scope.reviewers_dir}")
    with _mutating(scope) as lock:
        plan = installer.plan_remove(scope, lock, names)
        if plan.errors:
            for error in plan.errors:
                _warn(error)
            raise typer.Exit(EXIT_ERROR)
        if _needs_confirm(yes, "remove"):
            question = f"Remove {', '.join(plan.names)} from {scope.label}?"
            if not installui.confirm(installui.err(), question):
                typer.echo("nothing removed", err=True)
                return
        for name in plan.names:
            installer.remove_one(scope, lock, name)
            write_lock(scope, lock)
            typer.echo(f"removed {name}")
