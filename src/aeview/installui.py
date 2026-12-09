"""Rich rendering + prompts for `add/check/update/install/remove`. No install logic lives here.

Everything a source controls (names, descriptions, globs) is untrusted: it's rendered as `Text`
(never markup) with control characters stripped, so a crafted description can't inject rich
markup or terminal escape sequences into the confirm screen.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from .catalog import Candidate, Catalog
from .config import HarnessInstance
from .contenthash import ReviewerFilesError, reviewer_files
from .installer import (
    MAX_REVIEWER_FILES,
    AddItem,
    EntryStatus,
    SourceTree,
    UpdateAction,
    update_action,
)
from .lockfile import Scope, ScopeKind
from .resolve import REVIEWER_FILE, ResolveError, ReviewerFrontMatter, parse_reviewer

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
TRUST_WARNING = (
    "Reviewers are prompts that agents run with read access to your machine and network "
    "access. Only install reviewers from sources you trust."
)


def out() -> Console:
    return Console(highlight=False)


def err() -> Console:
    return Console(stderr=True, highlight=False)


def interactive() -> bool:
    return sys.stdin.isatty() and sys.stderr.isatty()


def plain(value: object) -> str:
    """`value` as a string with control characters stripped (for plain echoes of untrusted text)."""
    return _CONTROL.sub("", str(value))


def safe(value: object) -> Text:
    return Text(plain(value))


def source_label(tree: SourceTree) -> Text:
    parsed = tree.parsed
    label = parsed.display
    if parsed.ref:
        label += f" #{parsed.ref}"
    if parsed.subpath:
        label += f" /{parsed.subpath}"
    if tree.commit:
        label += f" ({tree.commit[:7]})"
    return safe(label)


def render_catalog(console: Console, tree: SourceTree, catalog: Catalog) -> None:
    table = Table(title=source_label(tree), title_justify="left")
    table.add_column("#", justify="right")
    table.add_column("Reviewer")
    table.add_column("Description")
    index = 0
    for c in catalog.candidates:
        if c.reviewer is None:
            table.add_row("", safe(c.name), Text.assemble(("INVALID: ", "red"), safe(c.error)))
            continue
        index += 1
        table.add_row(str(index), safe(c.name), safe(c.reviewer.description))
    console.print(table)
    for warning in catalog.warnings:
        console.print(Text.assemble(("warning: ", "yellow"), safe(warning)))


def parse_selection(raw: str, count: int) -> list[int] | None:
    """`1,3` / `1 3` / `all` -> zero-based indices; None when the input isn't a valid selection."""
    text = raw.strip().lower()
    if text == "all":
        return list(range(count))
    parts = [p for p in re.split(r"[,\s]+", text) if p]
    if not parts or not all(p.isdigit() and 1 <= int(p) <= count for p in parts):
        return None
    return sorted({int(p) - 1 for p in parts})


def pick(console: Console, valid: list[Candidate]) -> list[Candidate]:
    while True:
        raw = Prompt.ask("Select reviewers (e.g. 1,3 or all)", console=console)
        indices = parse_selection(raw, len(valid))
        if indices is not None:
            return [valid[i] for i in indices]
        console.print(f"[red]Enter numbers between 1 and {len(valid)}, or 'all'.[/red]")


def ask_scope(console: Console, verb: str) -> ScopeKind:
    choice = Prompt.ask(
        f"Where to {verb}: [bold]project[/bold] (./.aeview) or [bold]global[/bold] (~/.aeview)",
        choices=["project", "global"],
        console=console,
    )
    return "global" if choice == "global" else "project"


def confirm(console: Console, question: str) -> bool:
    return Confirm.ask(question, default=False, console=console)


def _front(path: Path) -> ReviewerFrontMatter | None:
    """A REVIEWER.md's frontmatter, or None when it doesn't parse — an upstream commit or a local
    edit can break it, and the confirm screens must render that, not crash on it."""
    try:
        return parse_reviewer(path)[0]
    except ResolveError:
        return None


def _invalid() -> Text:
    return Text("invalid REVIEWER.md", style="red")


def _harness_list(harnesses: list[HarnessInstance] | None) -> str:
    """Every field a harness instance runs with (thinking included), so an upstream change to any
    of them shows up as a change on the confirm screens."""
    if not harnesses:
        return "(fallbackReviewerHarnesses)"
    return ", ".join(
        f"{h.harness}:{h.model}" + (f" (thinking {h.thinking})" if h.thinking else "")
        for h in harnesses
    )


def _harness_cell(item: AddItem, scope: Scope, front: ReviewerFrontMatter) -> Text:
    cell = safe(_harness_list(front.harnesses))
    if not front.harnesses:
        cell.stylize("dim")
    if front.override_harnesses:
        cell.append("\nupstream override-harnesses dropped", style="yellow")
    mine = _front(scope.reviewers_dir / item.name / REVIEWER_FILE) if item.replaces else None
    if mine is not None and mine.override_harnesses:
        cell.append("\nyour override kept: ", style="green")
        cell.append_text(safe(_harness_list(mine.override_harnesses)))
    return cell


def _lines(values: list[str]) -> Text:
    """One sanitized line per value — `safe` strips newlines, so join *after* sanitizing."""
    return Text("\n").join(safe(v) for v in values) if values else Text("—", style="dim")


def _auto_cell(globs: list[str] | None) -> Text:
    cell = _lines(globs or [])
    if globs:
        cell.stylize("yellow")
    return cell


def _files_cell(item: AddItem, tree: SourceTree) -> Text:
    try:
        files = reviewer_files(item.candidate.path, tree.root, max_files=MAX_REVIEWER_FILES)
        size = sum(path.stat().st_size for _, path in files)
    except ReviewerFilesError, OSError:
        # Too many files, or unreadable; the install step reports the cause per reviewer.
        return Text("too many / unreadable", style="red")
    return Text(f"{len(files)} ({size / 1024:.1f} KB)")


def render_add_summary(
    console: Console, items: list[AddItem], tree: SourceTree, scope: Scope
) -> None:
    table = Table(title=Text.assemble("Install from ", source_label(tree)), title_justify="left")
    table.add_column("Reviewer")
    table.add_column("Harnesses")
    table.add_column("Auto-runs on")
    table.add_column("Files")
    table.add_column("Action")
    auto_runs = False
    for item in items:
        name = safe(item.name)
        if item.name != item.candidate.name:
            name.append_text(Text("\n(was ", style="dim"))
            name.append_text(safe(item.candidate.name))
            name.append(")", style="dim")
        front = _front(item.candidate.path / REVIEWER_FILE)
        if front is None:
            harnesses, auto = _invalid(), _invalid()
        else:
            harnesses = _harness_cell(item, scope, front)
            auto = _auto_cell(front.auto_activate_paths)
            auto_runs = auto_runs or bool(front.auto_activate_paths)
        action = "replace" if item.replaces else "new"
        table.add_row(name, harnesses, auto, _files_cell(item, tree), action)
    console.print(table)
    if auto_runs:
        console.print(
            Text(
                "Auto-runs on: these reviewers run on a bare `aeview run` when matching files "
                "change.",
                style="yellow",
            )
        )
    console.print(Panel(TRUST_WARNING, title="⚠ Trust", border_style="yellow", expand=False))
    console.print(f"Target: {scope.label}")


def _changed(old: Text, new: Text) -> Text:
    return Text.assemble(("changed: ", "bold yellow"), old, " -> ", new)


_ACTION_LABEL: dict[UpdateAction, Text] = {
    "update": Text("update"),
    "restore": Text("restore (missing)"),
    "reset": Text("reset (discards local edits)", style="red"),
}


def render_update_summary(
    console: Console, replacing: list[EntryStatus], scope: Scope, *, force: bool
) -> None:
    """Every reviewer an update will replace, and how — above all any `harnesses:`/auto-run
    change, since an upstream swapping the model a reviewer runs on is exactly what the user must
    get to see."""
    table = Table(title=f"Updates for {scope.label}", title_justify="left")
    table.add_column("Reviewer")
    table.add_column("Action")
    table.add_column("Commit")
    table.add_column("Harnesses")
    table.add_column("Auto-runs on")
    for st in replacing:
        action = update_action(st, force=force)
        old_commit = (st.entry.commit or "")[:7] or "local"
        new_commit = (st.new_commit or st.entry.commit or "")[:7] or "local"
        new = _front(st.upstream_src.src / REVIEWER_FILE) if st.upstream_src else None
        old = _front(scope.reviewers_dir / st.name / REVIEWER_FILE)
        if new is None:
            harnesses, auto = _invalid(), _invalid()
        else:
            new_h, new_paths = _harness_list(new.harnesses), new.auto_activate_paths or []
            harnesses, auto = safe(new_h), _auto_cell(new_paths)
            if old is not None:
                old_h, old_paths = _harness_list(old.harnesses), old.auto_activate_paths or []
                if old_h != new_h:
                    harnesses = _changed(safe(old_h), safe(new_h))
                if old_paths != new_paths:
                    auto = _changed(_lines(old_paths), _lines(new_paths))
        commit = old_commit if old_commit == new_commit else f"{old_commit} -> {new_commit}"
        label = _ACTION_LABEL[action] if action else Text("—", style="dim")
        table.add_row(safe(st.name), label, commit, harnesses, auto)
    console.print(table)


# The `status` of `check --json` (a machine-facing contract) and the table's label.
StatusLabel = Literal[
    "updated",
    "error",
    "unreachable",
    "invalid upstream",
    "gone upstream",
    "missing",
    "modified",
    "modified + update available",
    "update available",
    "up-to-date",
]
_STATUS_STYLE: dict[StatusLabel, str] = {
    "updated": "green",
    "error": "red",
    "unreachable": "red",
    "invalid upstream": "red",
    "gone upstream": "red",
    "missing": "red",
    "modified": "red",
    "modified + update available": "red",
    "update available": "yellow",
    "up-to-date": "green",
}


def status_label(st: EntryStatus) -> StatusLabel:
    """One label per entry. An apply outcome (updated / error) wins, then why upstream couldn't
    be compared, then the local state, then whether there's an update."""
    if st.updated:
        return "updated"
    if st.apply_error:
        return "error"
    if st.upstream == "unreachable":
        return "unreachable"
    if st.upstream == "invalid":
        return "invalid upstream"
    if st.upstream == "gone":
        return "gone upstream"
    if st.local == "missing":
        return "missing"
    if st.local == "modified":
        if st.upstream == "changed":
            return "modified + update available"
        return "modified"
    if st.upstream == "changed":
        return "update available"
    return "up-to-date"


def render_statuses(console: Console, rows: list[tuple[Scope, EntryStatus]]) -> None:
    table = Table()
    table.add_column("Reviewer")
    table.add_column("Scope")
    table.add_column("Source")
    table.add_column("Status")
    for scope, st in rows:
        label = status_label(st)
        style = _STATUS_STYLE[label]
        source = st.entry.source + (f"@{st.entry.commit[:7]}" if st.entry.commit else "")
        status = Text(label, style=style)
        if st.detail:
            status.append("\n")
            status.append_text(safe(st.detail))
        table.add_row(safe(st.name), scope.kind, safe(source), status)
    console.print(table)
