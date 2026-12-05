"""Parse an `aeview add` source string into where to fetch reviewers from. Pure: no I/O.

Grammar (README "Installing reviewers"):

    owner/repo[/subpath][#ref][@reviewer]
    https://github.com/owner/repo[.git][/tree/<ref>[/subpath]][#ref][@reviewer]
    https://<host>/group/.../repo/-/tree/<ref>[/subpath][@reviewer]      (GitLab-style)
    git@host:path.git | ssh://... | file://... | https://host/....git    [#ref][@reviewer]
    ./path | ../path | /abs/path | ~/path                                  [@reviewer]

Refs only ever come from `#ref` or a `/tree/<ref>` segment — never from `@`, which always selects
a reviewer (skills' "is `@v1.2` a tag or a skill name?" heuristic is deliberately not carried over).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard
from urllib.parse import unquote, urlsplit

from .schema import GIT_URL_PREFIXES
from .schema import LockSourceType as SourceType

_GITHUB_HOST = "github.com"
_SHORTHAND = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/.+)?")
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
_LOCAL_PREFIXES = ("./", "../", "/", "~")


class SourceError(Exception):
    """The source string can't be parsed or is unsafe."""


@dataclass(slots=True, frozen=True)
class ParsedSource:
    type: SourceType
    url: str  # git clone URL, or the absolute directory for a local source
    display: str  # human-readable / lock `source` (owner/repo, the URL, or the given path)
    ref: str | None = None
    subpath: str | None = None
    selector: str | None = None  # the `@reviewer` part


def is_commit_sha(ref: str | None) -> TypeGuard[str]:
    return ref is not None and _COMMIT_SHA.fullmatch(ref) is not None


def sanitize_subpath(raw: str) -> str | None:
    """A repo-relative POSIX subpath, or None for the root. `..` segments are rejected outright
    (containment is re-checked against the real checkout at discovery time)."""
    parts = [p for p in unquote(raw).replace("\\", "/").split("/") if p not in ("", ".")]
    if ".." in parts:
        raise SourceError(f"subpath '{raw}' must not contain '..'")
    return "/".join(parts) or None


def _split_selector(text: str) -> tuple[str, str | None]:
    """Peel a trailing `@reviewer`. The part after the last `@` must look like a name (no `/` or
    `:`), so `git@host:o/r.git` and `https://user@host/...` keep their `@`."""
    head, sep, tail = text.rpartition("@")
    if not sep or not head or "/" in tail or ":" in tail:
        return text, None
    if not tail:
        raise SourceError(f"'{text}' has an empty @reviewer selector")
    return head, tail


def _split_fragment(text: str) -> tuple[str, str | None, str | None]:
    """`base#ref[@reviewer]` -> (base, ref, selector); a `#` is only ever a fragment marker."""
    base, sep, frag = text.partition("#")
    if not sep:
        base, selector = _split_selector(base)
        return base, None, selector
    ref, at, selector = frag.partition("@")
    if at and not selector:
        raise SourceError(f"'{text}' has an empty @reviewer selector")
    return base, ref or None, selector or None


def _reject_credentials(url: str) -> None:
    parts = urlsplit(url)
    if parts.username or parts.password or parts.query:
        raise SourceError(
            "a source URL must not carry credentials or a query string (it is recorded in a "
            "lock file you may commit); configure a git credential helper or SSH instead"
        )


def _github(
    owner: str, repo: str, ref: str | None, subpath: str | None, selector: str | None
) -> ParsedSource:
    repo = repo.removesuffix(".git")
    return ParsedSource(
        type="github",
        url=f"https://{_GITHUB_HOST}/{owner}/{repo}.git",
        display=f"{owner}/{repo}",
        ref=ref,
        subpath=subpath,
        selector=selector,
    )


def _tree_ref(raw: str, fragment_ref: str | None, base: str) -> str:
    """The ref from a `/tree/<ref>/` segment. It's always one path segment, so a branch with a
    slash (`feat/x`) can't be expressed this way — use `owner/repo/<dir>#feat/x` instead."""
    if fragment_ref is not None:
        raise SourceError(f"'{base}' gives a ref twice (/tree/<ref>/ and #ref); use one")
    return unquote(raw)


def _parse_https(base: str, ref: str | None, selector: str | None) -> ParsedSource:
    _reject_credentials(base)
    parts = urlsplit(base)
    segments = [s for s in parts.path.split("/") if s]
    if "-" in segments and parts.netloc.lower() != _GITHUB_HOST:  # GitLab /…/repo/-/tree/<ref>
        dash = segments.index("-")
        if segments[dash + 1 : dash + 2] != ["tree"] or len(segments) < dash + 3:
            raise SourceError(f"'{base}': only /-/tree/<ref>/<path> URLs are supported")
        repo_path = "/".join(segments[:dash])
        return ParsedSource(
            type="git",
            url=f"{parts.scheme}://{parts.netloc}/{repo_path.removesuffix('.git')}.git",
            display=f"{parts.netloc}/{repo_path}",
            ref=_tree_ref(segments[dash + 2], ref, base),
            subpath=sanitize_subpath("/".join(segments[dash + 3 :])),
            selector=selector,
        )
    if parts.netloc.lower() == _GITHUB_HOST:
        if len(segments) < 2:
            raise SourceError(f"'{base}' is not a GitHub repository URL")
        owner, repo, rest = segments[0], segments[1], segments[2:]
        if not rest:
            return _github(owner, repo, ref, None, selector)
        if rest[0] != "tree" or len(rest) < 2:
            raise SourceError(
                f"'{base}': only GitHub repo and /tree/<ref>/<path> URLs are supported"
            )
        tree_ref = _tree_ref(rest[1], ref, base)
        return _github(owner, repo, tree_ref, sanitize_subpath("/".join(rest[2:])), selector)
    return ParsedSource(type="git", url=base, display=base, ref=ref, selector=selector)


def parse_source(raw: str, cwd: Path) -> ParsedSource:
    text = raw.strip()
    if not text:
        raise SourceError("empty source")
    if text.startswith(_LOCAL_PREFIXES) or text in (".", ".."):
        base, selector = _split_selector(text)
        path = Path(base).expanduser()
        path = (path if path.is_absolute() else cwd / path).resolve()
        return ParsedSource(type="local", url=str(path), display=base, selector=selector)

    base, ref, selector = _split_fragment(text)
    if base.startswith("http://"):
        raise SourceError(f"'{base}': use https:// (plain http is not supported)")
    if base.startswith("https://"):
        return _parse_https(base, ref, selector)
    if base.startswith(GIT_URL_PREFIXES):  # https:// was handled above
        if base.startswith("ssh://") and urlsplit(base).password:
            raise SourceError("an ssh:// source URL must not carry a password")
        return ParsedSource(type="git", url=base, display=base, ref=ref, selector=selector)
    if _SHORTHAND.fullmatch(base) and not base.startswith("."):
        owner, repo, *rest = base.split("/")
        return _github(owner, repo, ref, sanitize_subpath("/".join(rest)), selector)
    raise SourceError(
        f"unrecognized source '{raw}' (expected owner/repo, a git URL, or a ./local path)"
    )
