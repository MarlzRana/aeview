from __future__ import annotations

from pathlib import Path

import pytest

from aeview.sources import ParsedSource, SourceError, parse_source

_GH = "https://github.com/o/r.git"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("o/r", ParsedSource("github", _GH, "o/r")),
        ("o/r.git", ParsedSource("github", _GH, "o/r")),
        ("o/r@sec", ParsedSource("github", _GH, "o/r", selector="sec")),
        ("o/r#v1.2.0", ParsedSource("github", _GH, "o/r", ref="v1.2.0")),
        ("o/r#v1.2.0@sec", ParsedSource("github", _GH, "o/r", ref="v1.2.0", selector="sec")),
        ("o/r#feat/x", ParsedSource("github", _GH, "o/r", ref="feat/x")),
        ("o/r@v2", ParsedSource("github", _GH, "o/r", selector="v2")),  # `@` never means a ref
        ("o/r/catalog/python", ParsedSource("github", _GH, "o/r", subpath="catalog/python")),
        (
            "o/r/catalog/python@idioms",
            ParsedSource("github", _GH, "o/r", subpath="catalog/python", selector="idioms"),
        ),
        ("https://github.com/o/r", ParsedSource("github", _GH, "o/r")),
        ("https://github.com/o/r.git", ParsedSource("github", _GH, "o/r")),
        (
            "https://github.com/o/r/tree/main/catalog/python",
            ParsedSource("github", _GH, "o/r", ref="main", subpath="catalog/python"),
        ),
        ("https://github.com/o/r/tree/main", ParsedSource("github", _GH, "o/r", ref="main")),
        (
            "https://github.com/o/r/tree/main/foo/-/bar",  # a `-` dir isn't GitLab's delimiter
            ParsedSource("github", _GH, "o/r", ref="main", subpath="foo/-/bar"),
        ),
        (
            "https://gitlab.com/g/r/-/tree/dev",
            ParsedSource("git", "https://gitlab.com/g/r.git", "gitlab.com/g/r", "dev"),
        ),
        (
            "https://github.com/o/r/tree/main/a%20b@x",
            ParsedSource("github", _GH, "o/r", ref="main", subpath="a b", selector="x"),
        ),
        (
            "https://gitlab.com/g/sub/r/-/tree/dev/revs",
            ParsedSource(
                "git", "https://gitlab.com/g/sub/r.git", "gitlab.com/g/sub/r", "dev", "revs"
            ),
        ),
        (
            "git@gitlab.com:g/r.git",
            ParsedSource("git", "git@gitlab.com:g/r.git", "git@gitlab.com:g/r.git"),
        ),
        (
            "git@gitlab.com:g/r.git#dev@sec",
            ParsedSource(
                "git", "git@gitlab.com:g/r.git", "git@gitlab.com:g/r.git", "dev", selector="sec"
            ),
        ),
        (
            "ssh://git@host:7999/g/r.git",
            ParsedSource("git", "ssh://git@host:7999/g/r.git", "ssh://git@host:7999/g/r.git"),
        ),
        ("https://github.com/o/r#v1.2.0", ParsedSource("github", _GH, "o/r", ref="v1.2.0")),
        (
            "https://git.example.com/g/r.git#dev",
            ParsedSource(
                "git", "https://git.example.com/g/r.git", "https://git.example.com/g/r.git", "dev"
            ),
        ),
        (
            "o/r/catalog#feat/x",
            ParsedSource("github", _GH, "o/r", ref="feat/x", subpath="catalog"),
        ),
        (
            "https://github.com/o/r/tree/feat/x/dir",  # /tree/ refs are one segment
            ParsedSource("github", _GH, "o/r", ref="feat", subpath="x/dir"),
        ),
        (
            "https://git.example.com/g/r.git",
            ParsedSource(
                "git", "https://git.example.com/g/r.git", "https://git.example.com/g/r.git"
            ),
        ),
    ],
)
def test_parse_source(raw, expected):
    assert parse_source(raw, Path("/cwd")) == expected


def test_local_sources_resolve_against_cwd(tmp_path):
    parsed = parse_source("./revs@sec", tmp_path)
    assert parsed == ParsedSource(
        "local", str((tmp_path / "revs").resolve()), "./revs", selector="sec"
    )
    assert parse_source(str(tmp_path), Path("/")).url == str(tmp_path.resolve())


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "o/r/../../etc",  # traversal
        "https://github.com/o/r/tree/main/../x",
        "https://user:tok@github.com/o/r",  # credentials would land in a committed lock
        "https://git.example.com/r.git?token=x",
        "https://user@github.com/o/r",
        "ssh://git:secret@host/r.git",
        "https://github.com/o/r/tree/main/x#dev",  # a ref twice
        "https://gitlab.com/g/r/-/tree/main/x#dev",
        "https://gitlab.com/g/r/-/blob/main/x",
        "https://gitlab.com/g/r/-/tree",
        "git@host:o/r.git?token=x",
        "http://github.com/o/r",
        "https://github.com/o/r/blob/main/x.md",
        "https://github.com/o",
        "o/r@",
        "o/r#main@",
        "just-a-word",
    ],
)
def test_parse_source_rejects(raw):
    with pytest.raises(SourceError):
        parse_source(raw, Path("/cwd"))


def test_home_and_cwd_shorthands_are_local(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    home = parse_source("~/revs", Path("/cwd"))
    assert (home.type, home.url) == ("local", str((tmp_path / "revs").resolve()))
    for raw, expected in ((".", tmp_path), ("..", tmp_path.parent)):
        parsed = parse_source(raw, tmp_path)
        assert (parsed.type, parsed.url) == ("local", str(expected.resolve()))
