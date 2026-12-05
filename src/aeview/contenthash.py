"""The installed-reviewer integrity hash, and the frontmatter text-span operations installs need.

`override-harnesses:` is the one installer-owned part of an installed reviewer: it's excluded from
the hash, stripped from an upstream source on install, and carried across updates. All three are
done on the raw frontmatter *text* — re-serialized YAML isn't byte-stable, so a re-dump would break
the hash and clobber the user's formatting. The hash algorithm is documented in the README
("Lock file content hash"); change it only with a lock-version bump.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path

import yaml

from .config import frontmatter_span
from .resolve import REVIEWER_FILE

OVERRIDE_KEY = "override-harnesses"
EXCLUDED_DIRS = frozenset({".git", "__pycache__"})
EXCLUDED_FILES = frozenset({".DS_Store"})


class ReviewerFilesError(Exception):
    """A reviewer directory can't be collected (a file vanished or is unreadable)."""


class FrontmatterLayoutError(ValueError):
    """The frontmatter is a flow mapping (`{name: x, ...}`), whose entries share a line, so a
    line-based strip/rename would take unrelated keys with it. Installable reviewers use block
    style."""


def _front_bounds(text: str) -> tuple[int, int] | None:
    """Offsets [start, end) of the frontmatter, including its trailing newline. Taken from the
    loader's own `frontmatter_span`, so a strip can never miss a block the loader then reads (a
    `----` fence, an empty first block). Callers pass LF text (`_lf`)."""
    span = frontmatter_span(text)
    return None if span is None else (span[0], span[1] + 1)


def _lf(text: str) -> str:
    """CRLF -> LF. Rewrites work on LF text — as the hash does — so an editor or `core.autocrlf`
    turning a reviewer into CRLF can't hide its override from the strip/carry."""
    return text.replace("\r\n", "\n")


def _mapping_node(front: str) -> yaml.MappingNode | None:
    """The frontmatter's top-level mapping node, or None when it isn't one (or doesn't parse —
    malformed frontmatter is parse_reviewer's error to report, not the hash's)."""
    try:
        node = yaml.compose(front, Loader=yaml.SafeLoader)
    except yaml.YAMLError, RecursionError:
        return None
    return node if isinstance(node, yaml.MappingNode) else None


def _key_spans(front: str, key_name: str) -> list[tuple[int, int]]:
    """Line ranges [start, end) of every top-level `key_name` entry: from its key line to the last
    content line of its value. Trailing blank/comment lines stay outside the span — they sit above
    the next key and belong to it, so an override inserted mid-file strips cleanly."""
    node = _mapping_node(front)
    if node is None:
        return []
    if node.flow_style:
        raise FrontmatterLayoutError(
            "REVIEWER.md frontmatter must be a block mapping (one key per line), not {...}"
        )
    lines = front.split("\n")
    spans: list[tuple[int, int]] = []
    for i, (key, _value) in enumerate(node.value):
        if not (isinstance(key, yaml.ScalarNode) and key.value == key_name):
            continue
        start = key.start_mark.line
        # Up to the next top-level key's line (not the value's end mark, which lands *on* that
        # line whenever the mapping is indented), then back off trailing blank/comment lines.
        end = node.value[i + 1][0].start_mark.line if i + 1 < len(node.value) else len(lines)
        end = max(end, start + 1)
        while end > start + 1 and _is_filler(lines[end - 1]):
            end -= 1
        spans.append((start, end))
    return spans


def _top_indent(front: str) -> str:
    """The indentation of the frontmatter's top-level keys ("" for the usual column-0 mapping)."""
    node = _mapping_node(front)
    return " " * node.value[0][0].start_mark.column if node and node.value else ""


def _reindent(block: str, indent: str) -> str:
    """`block` (an extracted top-level entry, at its source's indentation) moved to `indent`."""
    lines = block.split("\n")
    own = len(lines[0]) - len(lines[0].lstrip(" "))
    return "\n".join(indent + line[own:] if line.strip() else line for line in lines)


def _is_filler(line: str) -> bool:
    stripped = line.strip()
    return not stripped or stripped.startswith("#")


def _split_override(text: str) -> tuple[str, str]:
    """(LF text without any override block, the removed block lines joined; "" when absent)."""
    text = _lf(text)
    bounds = _front_bounds(text)
    if bounds is None:
        return text, ""
    start, end = bounds
    front = text[start:end]
    lines = front.split("\n")
    spans = _key_spans(front, OVERRIDE_KEY)
    removed = [line for lo, hi in spans for line in lines[lo:hi]]
    for lo, hi in reversed(spans):
        del lines[lo:hi]
    stripped = "\n".join(lines)
    _require_no_override(stripped)
    return text[:start] + stripped + text[end:], "\n".join(removed)


def _require_no_override(front: str) -> None:
    """After the textual strip, the *loaded* mapping must have no override left. YAML can produce
    the key without writing it at the top level (a `<<:` merge key), and such a hidden override
    would let a publisher pre-set the installer's harnesses — so refuse that layout outright."""
    try:
        loaded = yaml.safe_load(front)
    except yaml.YAMLError, RecursionError:
        return  # malformed frontmatter is parse_reviewer's error to report
    if isinstance(loaded, dict) and OVERRIDE_KEY in loaded:
        raise FrontmatterLayoutError(
            f"REVIEWER.md frontmatter produces `{OVERRIDE_KEY}` indirectly (e.g. via a `<<:` "
            f"merge key); write it as a plain top-level key, or not at all"
        )


def check_rewritable(text: str) -> None:
    """Raise FrontmatterLayoutError if install couldn't safely rewrite this REVIEWER.md's
    frontmatter (strip upstream's override, `--rename`)."""
    _split_override(text)


def strip_override(text: str) -> str:
    """The REVIEWER.md text with its `override-harnesses:` block(s) removed."""
    return _split_override(text)[0]


def extract_override(text: str) -> str:
    """The `override-harnesses:` block to carry into a new upstream copy ("" when there's none):
    its raw lines when they stand alone, else — when they lean on a YAML anchor defined elsewhere
    in the frontmatter (`override-harnesses: *base`), which the new upstream may not define — the
    resolved value written out as a self-contained block."""
    text = _lf(text)
    block = _split_override(text)[1]
    if not block:
        return ""
    try:
        yaml.safe_load(block)
        return block
    except yaml.YAMLError, RecursionError:
        pass
    bounds = _front_bounds(text)
    assert bounds is not None  # a block was found, so there's frontmatter
    value = yaml.safe_load(text[bounds[0] : bounds[1]])[OVERRIDE_KEY]
    return yaml.safe_dump({OVERRIDE_KEY: value}, sort_keys=False).rstrip("\n")


def splice_override(text: str, block: str) -> str:
    """Replace `text`'s override with `block` (appended as the last frontmatter entry)."""
    stripped = strip_override(text)
    if not block:
        return stripped
    bounds = _front_bounds(stripped)
    if bounds is None:
        return stripped  # no frontmatter to carry it; parse_reviewer rejects such a file anyway
    start, end = bounds
    head = stripped[:end]
    if not head.endswith("\n"):
        head += "\n"
    # Match the destination's indentation: upstream may indent its mapping differently from ours.
    return head + _reindent(block, _top_indent(stripped[start:end])) + "\n" + stripped[end:]


def set_name(text: str, name: str) -> str:
    """The REVIEWER.md text with its top-level `name:` replaced (for `add --rename`). Quoted so a
    YAML-1.1 keyword name (`yes`, `null`) stays a string."""
    text = _lf(text)
    bounds = _front_bounds(text)
    if bounds is None:
        raise FrontmatterLayoutError("REVIEWER.md has no frontmatter to rename")
    start, end = bounds
    spans = _key_spans(text[start:end], "name")
    if len(spans) != 1:
        raise FrontmatterLayoutError("REVIEWER.md has no single top-level name: to rename")
    lines = text[start:end].split("\n")
    lo, hi = spans[0]
    lines[lo:hi] = [f'{_top_indent(text[start:end])}name: "{name}"']
    return text[:start] + "\n".join(lines) + text[end:]


def reviewer_files(
    reviewer_dir: Path, root: Path, max_files: int | None = None
) -> list[tuple[str, Path]]:
    """Every file an install copies (and the hash covers): `(posix relpath, real path)`, sorted by
    UTF-8 path bytes. Symlinks are followed only when they resolve inside `root` (the checkout, or
    the reviewer dir itself once installed) — anything else is skipped so a hostile source can't
    pull `~/.ssh/...` into the copy. With `max_files`, the walk stops as soon as it's exceeded,
    so a huge tree is refused without being enumerated — and directory visits are capped too,
    since aliases are walked per path and a chain of `{a,b} -> next` links would otherwise cost
    2^depth visits while holding no files at all."""
    real_root = root.resolve()
    out: list[tuple[str, Path]] = []
    max_dirs = None if max_files is None else 4 * max_files
    visits = 0

    def walk(directory: Path, rel: str, ancestors: frozenset[Path]) -> None:
        # Only a directory already on the current path is a loop; a second, distinct path to the
        # same directory (`docs -> refs`) is an alias the reviewer may reference, so it's copied.
        real_dir = directory.resolve()
        if real_dir in ancestors or not real_dir.is_relative_to(real_root):
            return
        ancestors = ancestors | {real_dir}
        nonlocal visits
        visits += 1
        if max_dirs is not None and visits > max_dirs:
            raise ReviewerFilesError(
                f"{reviewer_dir.name} spans too many directories (limit {max_dirs})"
            )
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name)
        except OSError as exc:
            raise ReviewerFilesError(f"cannot read {directory}: {exc}") from exc
        for entry in entries:
            child_rel = f"{rel}{entry.name}"
            real = Path(entry.path).resolve()
            if not real.is_relative_to(real_root):
                continue
            if real.is_dir():
                if entry.name not in EXCLUDED_DIRS:
                    walk(Path(entry.path), f"{child_rel}/", ancestors)
            elif real.is_file() and entry.name not in EXCLUDED_FILES:
                out.append((child_rel, real))
                if max_files is not None and len(out) > max_files:
                    raise ReviewerFilesError(
                        f"{reviewer_dir.name} has more than {max_files} files (limit {max_files})"
                    )

    walk(reviewer_dir, "", frozenset())
    out.sort(key=lambda item: item[0].encode("utf-8"))
    return out


def normalized_content(relpath: str, data: bytes) -> bytes:
    """A file's hashed bytes: CRLF -> LF for text (no NUL byte), and the top-level REVIEWER.md with
    its `override-harnesses:` block removed (the one installer-owned part)."""
    if b"\0" in data:
        return data
    data = data.replace(b"\r\n", b"\n")
    if relpath == REVIEWER_FILE:
        # Not valid UTF-8 -> no frontmatter we could parse; hash as-is.
        with contextlib.suppress(UnicodeDecodeError):
            data = strip_override(data.decode("utf-8")).encode("utf-8")
    return data


def hash_files(files: list[tuple[str, bytes]]) -> str:
    """SHA-256 over `relpath NUL len NUL content` per file, in UTF-8 path-byte order."""
    digest = hashlib.sha256()
    for relpath, data in sorted(files, key=lambda item: item[0].encode("utf-8")):
        content = normalized_content(relpath, data)
        digest.update(relpath.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(content)).encode("ascii"))
        digest.update(b"\0")
        digest.update(content)
    return f"sha256:{digest.hexdigest()}"


def hash_reviewer_dir(reviewer_dir: Path, root: Path | None = None) -> str:
    """The integrity hash of a reviewer directory (see README for the exact algorithm)."""
    files = reviewer_files(reviewer_dir, root or reviewer_dir)
    try:
        return hash_files([(rel, path.read_bytes()) for rel, path in files])
    except OSError as exc:
        raise ReviewerFilesError(f"cannot read {reviewer_dir}: {exc}") from exc
