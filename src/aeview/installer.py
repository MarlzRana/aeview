"""Install, check, update, restore and remove distributed reviewers. No printing — returns results.

Every install goes through `_materialize` (copy the source dir's contained files, drop upstream's
`override-harnesses:`, carry the user's own, apply `--rename`) and lands by an atomic whole-dir
swap, so a crash leaves the old reviewer or the new one, never a mix. A lock entry records where a
reviewer came from and the hash it installed as; a reviewer whose files no longer match is
*modified*, and nothing overwrites it without `--force`. Deleting its lock entry by hand makes it
the user's own (untracked), which aeview then never touches.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NamedTuple

from .catalog import Candidate
from .config import Settings
from .contenthash import (
    FrontmatterLayoutError,
    ReviewerFilesError,
    extract_override,
    hash_reviewer_dir,
    reviewer_files,
    set_name,
    splice_override,
)
from .fetch import FetchError, checkout, resolve_remote
from .lockfile import (
    LockError,
    Scope,
    local_path_from_lock,
    local_url_for_lock,
    read_lock,
    scope_for,
)
from .resolve import REVIEWER_FILE, ResolveError, load_reviewer
from .runstore import atomic_write_text
from .schema import (
    SAFE_REVIEWER_NAME,
    LockSourceType,
    ReviewerLock,
    ReviewerLockEntry,
    ReviewerTxn,
)
from .sources import ParsedSource

MAX_REVIEWER_BYTES = 2 * 1024 * 1024
MAX_REVIEWER_FILES = 200

LocalState = Literal["ok", "modified", "missing"]
# `invalid`: the source was reached but its reviewer can't be installed (too big, unreadable).
UpstreamState = Literal["current", "changed", "gone", "unreachable", "invalid"]


class InstallError(Exception):
    """One reviewer couldn't be installed/updated/restored/removed."""


# Everything a single reviewer's install can raise; callers report it per reviewer and go on.
INSTALL_ERRORS = (
    InstallError,
    ReviewerFilesError,
    ResolveError,
    FrontmatterLayoutError,
    OSError,
    UnicodeDecodeError,
)
# The only dot-entries aeview creates in a reviewers dir — a swap's staged copy, the dir it
# replaced, and its record (`_Txn`) — matched exactly, so `sweep` leaves a user's own
# `.drafts.old-2025` alone.
_TXN_DIR = re.compile(r"\.(?P<name>[A-Za-z0-9_-]+)\.(?P<kind>tmp|old)-(?P<id>[0-9a-f]{8})")
_TXN_RECORD = re.compile(r"\.(?P<name>[A-Za-z0-9_-]+)\.txn-(?P<id>[0-9a-f]{8})\.json")


@dataclass(slots=True, frozen=True)
class _Txn:
    """One reviewer-dir swap's paths: the staged copy and the replaced dir beside the target (an
    atomic rename needs the same filesystem), and the record — kept out of the reviewers dir."""

    scope: Scope
    name: str
    id: str

    def _path(self, kind: str) -> Path:
        return self.scope.reviewers_dir / f".{self.name}.{kind}-{self.id}"

    @property
    def target(self) -> Path:
        return self.scope.reviewers_dir / self.name

    @property
    def staged(self) -> Path:
        return self._path("tmp")

    @property
    def old(self) -> Path:
        return self._path("old")

    @property
    def record(self) -> Path:
        return _txn_state_dir(self.scope) / f".{self.name}.txn-{self.id}.json"


def _txn_state_dir(scope: Scope) -> Path:
    """Where `scope`'s swap records live: `~/.aeview/txn/<scope key>/`. Never inside the
    reviewers dir — that's often committed, and a record (plus a staged dir) pulled from a repo
    must never be able to make `sweep` promote someone else's content into place."""
    key = hashlib.sha256(str(scope.reviewers_dir.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path.home() / ".aeview" / "txn" / key


def _new_txn(scope: Scope, name: str) -> _Txn:
    _target(scope, name)  # validates the name before it's used in a path
    return _Txn(scope, name, uuid.uuid4().hex[:8])


def _target(scope: Scope, name: str) -> Path:
    """`scope.reviewers_dir / name`, refusing a name that could step outside it. Lock keys are
    validated on read; this is the second guard at the point a path is actually built."""
    if not SAFE_REVIEWER_NAME.fullmatch(name):
        raise InstallError(f"refusing unsafe reviewer name {name!r}")
    return scope.reviewers_dir / name


# --- sources ---------------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class SourceTree:
    root: Path  # the checkout (or the local dir) discovery and copies run against
    parsed: ParsedSource
    commit: str | None  # None for a local source


@contextmanager
def open_source(parsed: ParsedSource) -> Iterator[SourceTree]:
    if parsed.type == "local":
        root = Path(parsed.url)
        if not root.is_dir():
            raise InstallError(f"local source {parsed.display} is not a directory")
        yield SourceTree(root, parsed, None)
        return
    remote = resolve_remote(parsed.url, parsed.ref)
    with checkout(remote.url, remote.commit) as root:
        yield SourceTree(root, parsed, remote.commit)


# --- materialize + swap ----------------------------------------------------------------------


def _bounded_files(src: Path, root: Path, label: str) -> list[tuple[str, Path]]:
    files = reviewer_files(src, root, max_files=MAX_REVIEWER_FILES)
    total = sum(path.stat().st_size for _, path in files)
    if total > MAX_REVIEWER_BYTES:
        raise InstallError(f"{label} is {total} bytes (limit {MAX_REVIEWER_BYTES})")
    return files


def _read_capped(path: Path, budget: int, label: str) -> bytes:
    """`path`'s bytes, refusing more than `budget` — a file can grow after it was measured, and
    the size limit has to bound what's actually copied, not just what was stat'ed."""
    with path.open("rb") as f:
        data = f.read(budget + 1)
    if len(data) > budget:
        raise InstallError(f"{label} grew past {MAX_REVIEWER_BYTES} bytes while being copied")
    return data


def _materialize(
    src: Path, root: Path, dest: Path, name: str, source_name: str, override: str | None
) -> None:
    """Write reviewer `src` (contained in `root`) into the new dir `dest`, within the file/byte
    limits. With `override` set (an install), REVIEWER.md gets its installed form — upstream's
    override dropped, ours carried, `--rename` applied; with None, files are copied verbatim (a
    snapshot)."""
    budget = MAX_REVIEWER_BYTES
    files = _bounded_files(src, root, source_name)
    dest.mkdir(parents=True)
    for rel, path in files:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        data = _read_capped(path, budget, source_name)
        budget -= len(data)
        if rel == REVIEWER_FILE and override is not None:
            text = splice_override(data.decode("utf-8"), override)
            if name != source_name:
                text = set_name(text, name)
            data = text.encode("utf-8")
        target.write_bytes(data)
        shutil.copymode(path, target)


def _swap(
    txn: _Txn,
    *,
    install: bool,
    prior: ReviewerLockEntry | None,
    intended: ReviewerLockEntry | None,
) -> None:
    """Write-ahead record, then move the current dir aside and (`install`) the staged copy into
    place. The replaced dir is kept until `sweep` sees whether the lock write that follows landed,
    so an interrupted add/update/install/remove is rolled back or finished, never left half-done —
    whatever the replaced dir held (edits, an unmanaged reviewer, nothing)."""
    had_target = txn.target.exists()
    record = ReviewerTxn(name=txn.name, prior=prior, intended=intended, had_target=had_target)
    txn.record.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(txn.record, record.model_dump_json())
    if had_target:
        os.replace(txn.target, txn.old)
    if install:
        os.replace(txn.staged, txn.target)


def _discard(path: Path) -> None:
    """Delete a dir by first moving it out of discovery's sight, so a crash mid-delete can't
    leave a half-deleted reviewer in place."""
    if path.exists():
        aside = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex[:8]}")
        os.replace(path, aside)
        shutil.rmtree(aside, ignore_errors=True)


def _hash_or_none(path: Path) -> str | None:
    try:
        return hash_reviewer_dir(path)
    except ReviewerFilesError, FrontmatterLayoutError, OSError:
        return None


def sweep(scope: Scope, lock: ReviewerLock) -> None:
    """Settle every swap an earlier (or this) mutation left behind, against the lock as written.
    For each record: the lock holds `intended` -> committed (finish a half-done swap, drop the old
    dir); it still holds `prior` -> the lock write never landed (put the old dir back). Then drop
    any staging dir no record claims. Runs before a mutation (crash recovery) and after its last
    lock write (cleanup)."""
    if not scope.reviewers_dir.is_dir():
        return
    keep: set[str] = set()
    state = _txn_state_dir(scope)
    for record in sorted(state.iterdir()) if state.is_dir() else []:
        m = _TXN_RECORD.fullmatch(record.name)
        if m is not None and not _settle(_Txn(scope, m["name"], m["id"]), lock):
            keep.add(m["id"])  # unreadable record: touch none of that swap's dirs
    # A staging/backup dir no record of ours claims is garbage — including one that arrived
    # through version control, which must never be promoted.
    for child in sorted(scope.reviewers_dir.iterdir()):
        m = _TXN_DIR.fullmatch(child.name)
        if m is not None and m["id"] not in keep:
            shutil.rmtree(child, ignore_errors=True)


def _settle(txn: _Txn, lock: ReviewerLock) -> bool:
    """Resolve one recorded swap; False (and nothing touched) when the record can't be read."""
    try:
        record = ReviewerTxn.model_validate_json(txn.record.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return False
    current = lock.reviewers.get(txn.name)
    if current == record.intended:  # committed (a restore, where intended == prior, included)
        if record.intended is not None and not txn.target.exists() and txn.staged.exists():
            os.replace(txn.staged, txn.target)  # interrupted between the two moves: finish it
    elif current == record.prior:  # the lock write never landed: undo the swap
        if not record.had_target:
            _discard(txn.target)
        elif txn.old.exists():  # moved aside, so whatever is in place now is the new copy
            _discard(txn.target)
            os.replace(txn.old, txn.target)
    elif txn.old.exists():
        # The lock changed some other way since (a pull, a hand edit): nothing says which copy
        # is wanted, so keep what's in place and set the replaced dir aside — never delete it.
        os.replace(txn.old, txn.old.with_name(f".{txn.name}.recovered-{txn.id}"))
    shutil.rmtree(txn.old, ignore_errors=True)
    shutil.rmtree(txn.staged, ignore_errors=True)
    txn.record.unlink(missing_ok=True)
    return True


def _install_from(
    scope: Scope,
    src: Path,
    root: Path,
    name: str,
    source_name: str,
    settings: Settings,
    *,
    entry: ReviewerLockEntry | None,
    force: bool,
    make_entry: Callable[[str], ReviewerLockEntry],
    expect_hash: str | None = None,
) -> ReviewerLockEntry:
    """Stage, validate, hash, and swap in one reviewer, returning its new lock entry
    (`make_entry(digest)`), which the caller must write; keeps the existing dir's
    `override-harnesses:`. The staged copy must load exactly as `aeview run` would load it, so a
    broken upstream never replaces a working reviewer (or becomes the locked hash).

    Without `force`, an existing dir is replaced only if it still matches its lock `entry` at the
    moment of the swap — planning ran before the fetch, the confirm prompt and the staging, and
    an editor may have saved meanwhile."""
    target = _target(scope, name)
    _check_replaceable(scope, name, entry, force)  # fail fast, before any staging work
    override = _current_override(target)
    txn = _new_txn(scope, name)
    staged = txn.staged
    try:
        _materialize(src, root, staged, name, source_name, override)
        load_reviewer(staged, name, settings)
        digest = hash_reviewer_dir(staged)
        # Restore checks the *staged* copy, not an earlier read: a local source can change between
        # a pre-check and this copy.
        if expect_hash is not None and digest != expect_hash:
            raise InstallError("source content doesn't match the lock hash (run `aeview update`)")
        intended = make_entry(digest)
        # Again right before the swap: an edit (or an override change) saved during staging must
        # not be the thing this swap sets aside and deletes.
        _check_replaceable(scope, name, entry, force)
        if _current_override(target) != override:
            raise InstallError(f"'{name}' changed during the install; run it again")
        _swap(txn, install=True, prior=entry, intended=intended)
    except BaseException:
        if not txn.record.exists():  # before the swap began: just drop the staging copy
            shutil.rmtree(staged, ignore_errors=True)
        raise
    return intended


def _check_replaceable(
    scope: Scope, name: str, entry: ReviewerLockEntry | None, force: bool
) -> None:
    target = _target(scope, name)
    if force or not target.exists():
        return
    if entry is None:
        raise InstallError(f"{target} appeared meanwhile (--force to overwrite)")
    if local_state(scope, name, entry) != "ok":
        raise InstallError(_modified_msg(name))


def _current_override(target: Path) -> str:
    """The installed copy's `override-harnesses:` block to carry ("" when there's none). Missing,
    unreadable, or a layout we can't safely cut an override from all mean nothing to carry — and
    only a forced (or missing-copy) replace gets that far."""
    try:
        return extract_override((target / REVIEWER_FILE).read_text(encoding="utf-8"))
    except OSError, UnicodeDecodeError, FrontmatterLayoutError:
        return ""


def _upstream_hash(src: Path, root: Path, name: str, source_name: str) -> str:
    with tempfile.TemporaryDirectory(prefix="aeview-hash-") as tmp:
        dest = Path(tmp) / name
        _materialize(src, root, dest, name, source_name, "")
        return hash_reviewer_dir(dest)


def local_state(scope: Scope, name: str, entry: ReviewerLockEntry) -> LocalState:
    path = _target(scope, name)
    if not path.exists():
        return "missing"
    # No REVIEWER.md: other files may hold edits. An unhashable dir (unreadable, or a frontmatter
    # layout the hash can't strip) can't match either. Either way, replacing it needs --force.
    if not (path / REVIEWER_FILE).is_file():
        return "modified"
    return "ok" if _hash_or_none(path) == entry.hash else "modified"


class InstallInfo(NamedTuple):
    entry: ReviewerLockEntry
    state: LocalState


def install_info(reviewer_dir: Path) -> InstallInfo | None:
    """The lock entry + local state for a walk-up reviewer dir (`<root>/.aeview/reviewers/<name>`),
    or None when it isn't installed by aeview (or its lock is unreadable — doctor reports that)."""
    scope = scope_for("project", reviewer_dir.parents[2])  # maps a home root to global
    try:
        entry = read_lock(scope).reviewers.get(reviewer_dir.name)
    except LockError:
        return None
    return (
        None if entry is None else InstallInfo(entry, local_state(scope, reviewer_dir.name, entry))
    )


@contextmanager
def snapshot_local(
    tree: SourceTree, selected: list[Candidate]
) -> Iterator[tuple[SourceTree, list[Candidate]]]:
    """For a local source, the selected reviewers copied (within the limits) into a private
    snapshot, so the add confirm screen and the install see the same bytes even if the live dir
    changes while the prompt is open. A git checkout is already private, so it passes through."""
    if tree.parsed.type != "local":
        yield tree, selected
        return
    with tempfile.TemporaryDirectory(prefix="aeview-local-") as tmp:
        root = Path(tmp)
        frozen: list[Candidate] = []
        for c in selected:
            _materialize(c.path, tree.root, root / c.relpath, c.name, c.name, None)
            frozen.append(Candidate(c.name, root / c.relpath, c.relpath, c.reviewer, c.error))
        yield SourceTree(root, tree.parsed, None), frozen


# --- add -------------------------------------------------------------------------------------


@dataclass(slots=True)
class AddItem:
    candidate: Candidate
    name: str  # the installed name (differs from candidate.name under --rename)
    replaces: bool  # an existing dir is overwritten
    conflict: str | None = None


def _same_source(entry: ReviewerLockEntry, tree: SourceTree, scope: Scope, relpath: str) -> bool:
    """Same url, path, *and* ref: re-adding without the `#v1`/SHA a reviewer was pinned to would
    silently unpin it, so a different ref is a different source (`--force` to switch)."""
    return (
        entry.url == _lock_url(tree, scope)
        and entry.path == relpath
        and entry.ref == tree.parsed.ref
    )


def _lock_url(tree: SourceTree, scope: Scope) -> str:
    if tree.parsed.type == "local":
        return local_url_for_lock(Path(tree.parsed.url), scope)
    return tree.parsed.url


def plan_add(
    scope: Scope,
    lock: ReviewerLock,
    tree: SourceTree,
    selected: list[Candidate],
    rename: str | None,
    force: bool,
) -> list[AddItem]:
    items: list[AddItem] = []
    for candidate in selected:
        name = rename or candidate.name
        exists = _target(scope, name).exists()
        entry = lock.reviewers.get(name)
        item = AddItem(candidate, name, replaces=exists)
        if not force:
            if entry is not None and not _same_source(entry, tree, scope, candidate.relpath):
                # Checked even when the dir is missing (a fresh clone before `aeview install`): the
                # lock entry is what records the source, and a teammate committed it.
                ref = f"#{entry.ref}" if entry.ref else ""
                item.conflict = (
                    f"'{name}' is already installed from {entry.source}{ref} "
                    f"(--force to replace it)"
                )
            elif exists and entry is None:
                item.conflict = (
                    f"{scope.reviewers_dir / name} exists and isn't managed by aeview "
                    f"(--force to overwrite)"
                )
            elif exists and entry is not None and local_state(scope, name, entry) == "modified":
                item.conflict = _modified_msg(name)
        items.append(item)
    return items


def _modified_msg(name: str) -> str:
    return (
        f"'{name}' has local edits; --force to overwrite them, or delete its entry from "
        f"reviewers-lock.json to keep it as your own"
    )


def add_one(
    scope: Scope,
    lock: ReviewerLock,
    tree: SourceTree,
    item: AddItem,
    settings: Settings,
    *,
    force: bool,
) -> ReviewerLockEntry:
    candidate = item.candidate

    def make_entry(digest: str) -> ReviewerLockEntry:
        return ReviewerLockEntry(
            source=tree.parsed.display,
            source_type=tree.parsed.type,
            url=_lock_url(tree, scope),
            ref=tree.parsed.ref,
            commit=tree.commit,
            path=candidate.relpath,
            source_name=candidate.name if item.name != candidate.name else None,
            hash=digest,
        )

    entry = _install_from(
        scope,
        candidate.path,
        tree.root,
        item.name,
        candidate.name,
        settings,
        entry=lock.reviewers.get(item.name),
        force=force,
        make_entry=make_entry,
    )
    lock.reviewers[item.name] = entry
    return entry


# --- check / update --------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class Upstream:
    """Where an entry's upstream content lives — valid only inside its `inspected` block."""

    src: Path
    root: Path
    commit: str | None


@dataclass(slots=True)
class EntryStatus:
    name: str
    entry: ReviewerLockEntry
    local: LocalState
    upstream: UpstreamState = "current"
    upstream_error: str | None = None  # why upstream is unreachable/invalid
    new_commit: str | None = None  # the commit upstream is at, when it moved
    # Set only for `changed`, or `current` at a moved commit: where `apply_update` installs from.
    upstream_src: Upstream | None = None
    updated: bool = False  # apply_update installed upstream
    apply_error: str | None = None  # apply_update refused or failed

    @property
    def needs_attention(self) -> bool:
        return self.local != "ok" or self.upstream != "current" or self.apply_error is not None

    @property
    def detail(self) -> str | None:
        """The one message worth showing: why the apply failed, else why upstream couldn't be
        compared."""
        return self.apply_error or self.upstream_error

    @property
    def failed(self) -> bool:
        """`update` couldn't do what it was asked for this reviewer."""
        return self.apply_error is not None or self.upstream in ("unreachable", "invalid", "gone")


def select_entries(lock: ReviewerLock, names: list[str] | None) -> list[str]:
    if not names:
        return sorted(lock.reviewers)
    names = list(dict.fromkeys(names))
    unknown = [n for n in names if n not in lock.reviewers]
    if unknown:
        raise InstallError(f"not installed by aeview here: {', '.join(unknown)}")
    return names


@contextmanager
def inspected(scope: Scope, lock: ReviewerLock, names: list[str]) -> Iterator[list[EntryStatus]]:
    """Each entry's local + upstream state. Each source is resolved once and checked out at most
    once, and the checkouts stay open for the block so `apply_update` installs exactly what was
    inspected (and shown) — never a second, possibly newer, fetch. A reviewer whose upstream commit
    moved but whose content didn't is `current`."""
    statuses = [
        EntryStatus(n, lock.reviewers[n], local_state(scope, n, lock.reviewers[n])) for n in names
    ]
    groups: dict[tuple[LockSourceType, str, str | None], list[EntryStatus]] = {}
    for st in statuses:
        groups.setdefault((st.entry.source_type, st.entry.url, st.entry.ref), []).append(st)
    with ExitStack() as stack:
        for (source_type, url, ref), group in groups.items():
            if source_type == "local":
                _assess_local(group, local_path_from_lock(url, scope), stack)
                continue
            try:
                remote = resolve_remote(url, ref)
                # An intact copy at the remote's commit needs no checkout; a missing or modified
                # one does, so `update` can restore it (forced, for a modified one).
                if all(st.entry.commit == remote.commit and st.local == "ok" for st in group):
                    continue
                root = stack.enter_context(checkout(remote.url, remote.commit))
            except FetchError as exc:
                for st in group:
                    st.upstream, st.upstream_error = "unreachable", str(exc)
                continue
            _assess(group, root, remote.commit)
        yield statuses


def _reviewer_src(root: Path, relpath: str) -> Path | None:
    """The reviewer dir at `relpath` in a source, or None when it's gone or escapes the source."""
    src = root / relpath
    if not (src / REVIEWER_FILE).is_file() or not src.resolve().is_relative_to(root.resolve()):
        return None
    return src


def _assess_local(group: list[EntryStatus], root: Path, stack: ExitStack) -> None:
    """Assess a local source from a snapshot taken now: the live dir can change while the
    confirm prompt is open, and what's installed must be exactly what was inspected and shown."""
    if not root.is_dir():
        for st in group:
            st.upstream = "unreachable"
            st.upstream_error = f"local source {root} is not a directory"
        return
    snapshot = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="aeview-local-")))
    for st in group:
        src = _reviewer_src(root, st.entry.path)
        if src is None:
            continue  # _assess reports it gone
        try:
            _materialize(src, root, snapshot / st.entry.path, st.name, st.name, None)
        except INSTALL_ERRORS as exc:
            st.upstream, st.upstream_error = "invalid", str(exc)
    _assess([st for st in group if st.upstream != "invalid"], snapshot, None)


def _assess(group: list[EntryStatus], root: Path, commit: str | None) -> None:
    for st in group:
        if commit is not None and st.entry.commit == commit and st.local == "ok":
            continue
        src = _reviewer_src(root, st.entry.path)
        if src is None:
            st.upstream = "gone"
            continue
        st.new_commit = commit if commit != st.entry.commit else None
        source_name = st.entry.source_name or st.name
        try:
            changed = _upstream_hash(src, root, st.name, source_name) != st.entry.hash
        except INSTALL_ERRORS as exc:
            st.upstream, st.upstream_error = "invalid", str(exc)
            continue
        st.upstream = "changed" if changed else "current"
        st.upstream_src = Upstream(src, root, commit)


UpdateAction = Literal["update", "restore", "reset"]


def update_action(st: EntryStatus, *, force: bool) -> UpdateAction | None:
    """What `apply_update` will do to `st`'s files, or None when it leaves them alone: install a
    changed upstream, restore a missing copy, or (forced) reset a modified one — each a
    replacement the user must get to confirm."""
    if st.upstream_src is None:
        return None
    if st.local == "missing":
        return "restore"
    if st.local == "modified":
        return "reset" if force else None
    return "update" if st.upstream == "changed" else None


def apply_update(
    scope: Scope, lock: ReviewerLock, st: EntryStatus, settings: Settings, *, force: bool
) -> None:
    """Install `st`'s inspected upstream (inside its `inspected` block). An intact copy whose
    content didn't change only gets its commit bumped; a missing copy is reinstalled; a modified
    one is an error without `force` (and is reset to upstream with it)."""
    if st.local == "modified" and not force:
        st.apply_error = _modified_msg(st.name)
        return
    up = st.upstream_src
    if up is None:
        return
    if st.upstream == "current" and st.local == "ok":
        if up.commit is not None:
            st.entry = lock.reviewers[st.name] = st.entry.model_copy(update={"commit": up.commit})
        return
    source_name = st.entry.source_name or st.name
    commit = up.commit if up.commit is not None else st.entry.commit
    prior = st.entry
    try:
        new = _install_from(
            scope,
            up.src,
            up.root,
            st.name,
            source_name,
            settings,
            entry=prior,
            force=force,
            make_entry=lambda digest: prior.model_copy(update={"commit": commit, "hash": digest}),
        )
    except INSTALL_ERRORS as exc:
        st.apply_error = str(exc)
        return
    # `entry` follows the lock, so what's shown after an update is the commit now installed.
    st.entry = lock.reviewers[st.name] = new
    st.updated, st.local = True, "ok"


# --- install (restore from the lock) ---------------------------------------------------------


@dataclass(slots=True)
class RestoreResult:
    name: str
    action: Literal["kept", "restored", "failed"]
    error: str | None = None  # set exactly when action == "failed"


def restore(
    scope: Scope, lock: ReviewerLock, settings: Settings, *, force: bool
) -> list[RestoreResult]:
    """Bring every locked reviewer back to exactly what the lock records: fetch at the locked
    commit and require the locked hash. Never writes the lock (so it's inherently frozen)."""
    results: dict[str, RestoreResult] = {}
    todo: dict[tuple[LockSourceType, str, str | None], list[str]] = {}
    for name, entry in sorted(lock.reviewers.items()):
        state = local_state(scope, name, entry)
        if state == "ok":
            results[name] = RestoreResult(name, "kept")
        elif state == "modified" and not force:
            results[name] = RestoreResult(name, "failed", _modified_msg(name))
        else:
            todo.setdefault((entry.source_type, entry.url, entry.commit), []).append(name)

    for (source_type, url, commit), names in todo.items():
        try:
            with _locked_tree(scope, source_type, url, commit) as root:
                for name in names:
                    entry = lock.reviewers[name]
                    results[name] = _restore_one(scope, entry, name, root, settings, force=force)
        except (FetchError, InstallError) as exc:
            for name in names:
                results[name] = RestoreResult(name, "failed", str(exc))
    return [results[n] for n in sorted(results)]


@contextmanager
def _locked_tree(
    scope: Scope, source_type: LockSourceType, url: str, commit: str | None
) -> Iterator[Path]:
    if source_type == "local":
        path = local_path_from_lock(url, scope)
        if not path.is_dir():
            raise InstallError(f"local source {path} is not a directory")
        yield path
        return
    assert commit is not None  # ReviewerLockEntry requires a commit for every git source
    with checkout(url, commit) as root:
        yield root


def _restore_one(
    scope: Scope,
    entry: ReviewerLockEntry,
    name: str,
    root: Path,
    settings: Settings,
    *,
    force: bool,
) -> RestoreResult:
    src = _reviewer_src(root, entry.path)
    source_name = entry.source_name or name
    if src is None:
        missing = f"{entry.path} is not in the source at the locked commit"
        return RestoreResult(name, "failed", missing)
    try:
        _install_from(
            scope,
            src,
            root,
            name,
            source_name,
            settings,
            entry=entry,
            force=force,
            make_entry=lambda _digest: entry,  # restore installs exactly what the lock records
            expect_hash=entry.hash,
        )
    except INSTALL_ERRORS as exc:
        return RestoreResult(name, "failed", str(exc))
    return RestoreResult(name, "restored")


# --- remove ----------------------------------------------------------------------------------


@dataclass(slots=True)
class RemovePlan:
    names: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def plan_remove(scope: Scope, lock: ReviewerLock, names: list[str]) -> RemovePlan:
    plan = RemovePlan()
    for name in dict.fromkeys(names):
        if name in lock.reviewers:
            plan.names.append(name)
        elif SAFE_REVIEWER_NAME.fullmatch(name) and _target(scope, name).exists():
            plan.errors.append(
                f"'{name}' isn't managed by aeview (no lock entry); delete "
                f"{scope.reviewers_dir / name} yourself"
            )
        else:
            plan.errors.append(f"'{name}' is not installed in {scope.reviewers_dir}")
    return plan


def remove_one(scope: Scope, lock: ReviewerLock, name: str) -> None:
    """Move the dir aside (recorded, so an interrupted remove is undone) and drop its entry; the
    caller writes the lock, and `sweep` then deletes the dir."""
    _swap(_new_txn(scope, name), install=False, prior=lock.reviewers[name], intended=None)
    del lock.reviewers[name]
