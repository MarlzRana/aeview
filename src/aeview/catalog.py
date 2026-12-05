"""Discover the reviewers a source offers — anchored and shallow, never recursive.

At the discovery root (the source root, or the subpath a URL points at): a `REVIEWER.md` there makes
it the single reviewer. Otherwise the immediate children of three containers, in priority order:
`.aeview/reviewers/*/`, `reviewers/*/`, then `*/`. Nested catalogs are reached by pointing the
source at them — predictability over skills' depth-walk + recursive fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .contenthash import FrontmatterLayoutError, check_rewritable
from .resolve import (
    REVIEWER_FILE,
    ResolveError,
    Reviewer,
    load_reviewer,
    parse_reviewer,
)
from .schema import RESERVED_REVIEWER_NAMES, SAFE_REVIEWER_NAME

_CONTAINERS = (Path(".aeview") / "reviewers", Path("reviewers"))
_SKIP_CHILDREN = frozenset({".git", "node_modules", ".aeview", "reviewers"})


class CatalogError(Exception):
    """The discovery root is missing or escapes the source."""


@dataclass(slots=True)
class Candidate:
    name: str
    path: Path  # the reviewer directory inside the source
    relpath: str  # `path` relative to the source root, POSIX ("." for the root itself)
    reviewer: Reviewer | None  # None when invalid
    error: str | None = None


@dataclass(slots=True)
class Catalog:
    candidates: list[Candidate]
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> list[Candidate]:
        return [c for c in self.candidates if c.reviewer is not None]


def _children(container: Path, skip: frozenset[str] = frozenset()) -> list[Path]:
    if not container.is_dir():
        return []
    return sorted(c for c in container.iterdir() if c.is_dir() and c.name not in skip)


# REVIEWER.md is read whole and YAML-parsed during discovery — before the install's file/byte
# limits apply — so a source can't hand it an enormous file.
MAX_REVIEWER_MD_BYTES = 256 * 1024


def _too_big(md: Path) -> str | None:
    size = md.stat().st_size
    if size > MAX_REVIEWER_MD_BYTES:
        return f"REVIEWER.md is {size} bytes (limit {MAX_REVIEWER_MD_BYTES})"
    return None


def _load(path: Path, name: str, settings: Settings) -> tuple[Reviewer | None, str | None]:
    if not SAFE_REVIEWER_NAME.fullmatch(name):
        return None, f"invalid reviewer name '{name}' (use letters, digits, '-' or '_')"
    if name in RESERVED_REVIEWER_NAMES:
        return None, f"'{name}' is a reserved reviewer name"
    if (too_big := _too_big(path / REVIEWER_FILE)) is not None:
        return None, too_big
    try:
        reviewer = load_reviewer(path, name, settings)
        # Install rewrites the frontmatter as text (drop upstream's override, --rename); reject a
        # layout that can't be rewritten safely now rather than mangling it at install time.
        check_rewritable((path / REVIEWER_FILE).read_text(encoding="utf-8"))
    except (ResolveError, FrontmatterLayoutError, OSError, UnicodeDecodeError) as exc:
        return None, str(exc)
    return reviewer, None


def discover(root: Path, subpath: str | None, settings: Settings) -> Catalog:
    real_root = root.resolve()
    base = root / subpath if subpath else root
    if not base.resolve().is_relative_to(real_root):
        raise CatalogError(f"'{subpath}' escapes the source")
    if not base.is_dir():
        raise CatalogError(f"'{subpath}' is not a directory in the source")

    catalog = Catalog(candidates=[])
    root_md = base / REVIEWER_FILE
    if root_md.is_file():
        # Pointing straight at one reviewer: its dir name is incidental (a temp checkout, a repo
        # name), so the install name is the frontmatter name. Contain it *before* reading it — a
        # source can ship `REVIEWER.md -> /etc/passwd`.
        if not root_md.resolve().is_relative_to(real_root):
            catalog.warnings.append(f"skipped {_rel(base, root)}: it links outside the source")
            return catalog
        if (too_big := _too_big(root_md)) is not None:
            catalog.candidates.append(Candidate(base.name, base, _rel(base, root), None, too_big))
            return catalog
        try:
            name = parse_reviewer(root_md)[0].name
        except ResolveError as exc:
            catalog.candidates.append(Candidate(base.name, base, _rel(base, root), None, str(exc)))
            return catalog
        dirs = [(base, name)]
    else:
        found = [d for c in _CONTAINERS for d in _children(base / c)]
        found += _children(base, _SKIP_CHILDREN)
        dirs = [(d, d.name) for d in found]

    seen_real: set[Path] = set()
    by_name: dict[str, Candidate] = {}
    for path, name in dirs:
        md = path / REVIEWER_FILE
        if not md.is_file():
            continue
        real = path.resolve()
        if not real.is_relative_to(real_root) or not md.resolve().is_relative_to(real_root):
            catalog.warnings.append(f"skipped {_rel(path, root)}: it links outside the source")
            continue
        if real in seen_real:
            continue
        seen_real.add(real)
        if name in by_name:
            catalog.warnings.append(
                f"{_rel(path, root)} is shadowed by {by_name[name].relpath} (same name '{name}')"
            )
            continue
        # `name` is the dir name, or for the single-reviewer case the frontmatter name it'll
        # install as — load_reviewer checks the frontmatter against it, not the on-disk dir.
        reviewer, error = _load(path, name, settings)
        candidate = Candidate(name, path, _rel(path, root), reviewer, error)
        by_name[name] = candidate
        catalog.candidates.append(candidate)
    return catalog


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()
