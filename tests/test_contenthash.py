from __future__ import annotations

import hashlib

import pytest

from aeview.contenthash import (
    extract_override,
    hash_files,
    hash_reviewer_dir,
    reviewer_files,
    splice_override,
    strip_override,
)

_OVERRIDE = "override-harnesses:\n  - harness: claude-code\n    model: mine"


def _md(front: str, body: str = "BODY\n") -> str:
    return f"---\n{front}\n---\n{body}"


# --- span operations ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("front", "expected"),
    [
        # last entry
        (f"name: x\n{_OVERRIDE}", "name: x"),
        # first entry
        (f"{_OVERRIDE}\nname: x", "name: x"),
        # middle entry
        (f"name: x\n{_OVERRIDE}\ndescription: d", "name: x\ndescription: d"),
        # flow style, single line
        (
            "name: x\noverride-harnesses: [{harness: codex, model: m}]\ndescription: d",
            "name: x\ndescription: d",
        ),
        # multi-line flow style
        (
            "name: x\noverride-harnesses: [\n  {harness: codex, model: m},\n]\ndescription: d",
            "name: x\ndescription: d",
        ),
        # interior comment belongs to the block; the comment above the next key does not
        (
            "name: x\noverride-harnesses:\n  # mine\n  - {harness: codex, model: m}\n"
            "# about description\ndescription: d",
            "name: x\n# about description\ndescription: d",
        ),
    ],
)
def test_strip_override_removes_only_the_block(front, expected):
    assert strip_override(_md(front)) == _md(expected)


def test_strip_override_noop_without_block_or_frontmatter():
    assert strip_override(_md("name: x")) == _md("name: x")
    assert strip_override("no frontmatter\n") == "no frontmatter\n"
    assert strip_override(_md("name: [unclosed")) == _md("name: [unclosed")


def test_nested_override_key_is_not_top_level():
    text = _md("name: x\nharnesses:\n  - {harness: codex, model: m, override-harnesses: 1}")
    assert strip_override(text) == text


def test_extract_then_splice_round_trips_into_new_upstream():
    mine = _md(f"name: x\nharnesses: [{{harness: codex, model: old}}]\n{_OVERRIDE}")
    upstream = _md("name: x\nharnesses: [{harness: codex, model: new}]", body="NEW\n")
    merged = splice_override(upstream, extract_override(mine))
    assert merged == _md(
        f"name: x\nharnesses: [{{harness: codex, model: new}}]\n{_OVERRIDE}", body="NEW\n"
    )


def test_splice_replaces_an_existing_override_and_empty_block_strips():
    upstream = _md("name: x\noverride-harnesses: [{harness: codex, model: theirs}]")
    assert splice_override(upstream, _OVERRIDE) == _md(f"name: x\n{_OVERRIDE}")
    assert splice_override(upstream, "") == _md("name: x")


# --- hash ----------------------------------------------------------------------------------


def test_hash_vectors_match_the_documented_algorithm():
    # Published in the README; changing any of these is a lock-version bump.
    assert hash_files([]) == (
        "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    assert hash_files([("REVIEWER.md", b"# hi\n")]) == (
        "sha256:a56d972628623764d946fad6b2a2fa4f38309a52c77f14683af45b60f7a7a783"
    )
    two = hash_files([("refs/b.md", b"b\n"), ("REVIEWER.md", b"a\n")])
    assert two == "sha256:6fb14f14e52b8868abd4d926fbac35343fbc148cc6008ecc4c561cab9eae7c23"
    assert (
        two
        == "sha256:" + hashlib.sha256(b"REVIEWER.md\x002\x00a\nrefs/b.md\x002\x00b\n").hexdigest()
    )


def test_hash_ignores_override_but_not_harnesses():
    base = _md("name: x\nharnesses: [{harness: codex, model: m}]")
    with_override = splice_override(base, _OVERRIDE)
    swapped = _md("name: x\nharnesses: [{harness: codex, model: dodgy}]")
    h = hash_files([("REVIEWER.md", base.encode())])
    assert hash_files([("REVIEWER.md", with_override.encode())]) == h
    assert hash_files([("REVIEWER.md", swapped.encode())]) != h


def test_hash_only_strips_override_from_top_level_reviewer_md():
    text = _md(f"name: x\n{_OVERRIDE}").encode()
    assert hash_files([("refs/REVIEWER.md", text)]) != hash_files(
        [("refs/REVIEWER.md", strip_override(text.decode()).encode())]
    )


def test_hash_normalizes_crlf_for_text_only():
    assert hash_files([("a.md", b"x\r\ny\r\n")]) == hash_files([("a.md", b"x\ny\n")])
    assert hash_files([("a.bin", b"\0\r\n")]) != hash_files([("a.bin", b"\0\n")])


def test_reviewer_files_excludes_and_contains_symlinks(tmp_path):
    root = tmp_path / "repo"
    rev = root / "rev"
    (rev / "refs").mkdir(parents=True)
    (rev / "REVIEWER.md").write_text("x")
    (rev / "refs" / "a.md").write_text("a")
    (rev / ".git").mkdir()
    (rev / ".git" / "HEAD").write_text("h")
    (rev / "__pycache__").mkdir()
    (rev / "__pycache__" / "c.pyc").write_bytes(b"c")
    (rev / ".DS_Store").write_bytes(b"d")
    (root / "shared.md").write_text("s")
    (rev / "inside").symlink_to(root / "shared.md")  # inside the root: followed
    outside = tmp_path / "secret"
    outside.write_text("nope")
    (rev / "escape").symlink_to(outside)  # outside the root: skipped
    (rev / "loop").symlink_to(rev, target_is_directory=True)  # loop: visited once
    rels = [rel for rel, _ in reviewer_files(rev, root)]
    assert rels == ["REVIEWER.md", "inside", "refs/a.md"]


def test_hash_reviewer_dir_is_stable_across_override_edits(tmp_path):
    rev = tmp_path / "rev"
    rev.mkdir()
    md = rev / "REVIEWER.md"
    md.write_text(_md("name: rev"))
    before = hash_reviewer_dir(rev)
    md.write_text(splice_override(md.read_text(), _OVERRIDE))
    assert hash_reviewer_dir(rev) == before
    (rev / "extra.md").write_text("new")
    assert hash_reviewer_dir(rev) != before


def test_set_name_replaces_only_the_top_level_name():
    from aeview.contenthash import set_name

    text = _md("name: sec\ndescription: d\nharnesses: [{harness: codex, model: m, name: x}]")
    assert set_name(text, "my-sec") == _md(
        'name: "my-sec"\ndescription: d\nharnesses: [{harness: codex, model: m, name: x}]'
    )
    with pytest.raises(ValueError):
        set_name(_md("description: d"), "x")


def test_flow_style_frontmatter_is_refused():
    from aeview.contenthash import FrontmatterLayoutError

    with pytest.raises(FrontmatterLayoutError):
        strip_override("---\n{name: x, override-harnesses: [1]}\n---\nb\n")


def test_merge_key_override_is_refused():
    from aeview.contenthash import FrontmatterLayoutError

    text = "---\nname: x\n<<: {override-harnesses: [{harness: codex, model: m}]}\n---\nb\n"
    with pytest.raises(FrontmatterLayoutError, match="indirectly"):
        strip_override(text)


def test_crlf_reviewer_md_with_override_hashes_like_lf_without_it():
    lf = _md("name: x\nharnesses: [{harness: codex, model: m}]")
    crlf = splice_override(lf, _OVERRIDE).replace("\n", "\r\n")
    assert hash_files([("REVIEWER.md", crlf.encode())]) == hash_files(
        [("REVIEWER.md", lf.encode())]
    )


def test_strip_uses_the_loaders_frontmatter_bounds():
    from aeview.config import split_frontmatter

    four_dash = "----\noverride-harnesses: [{harness: codex, model: evil}]\nname: x\n---\nb\n"
    stripped = strip_override(four_dash)
    front, _ = split_frontmatter(stripped)
    assert front is not None and "override-harnesses" not in front


def test_crlf_text_is_rewritten_as_lf():
    crlf = _md(f"name: x\n{_OVERRIDE}").replace("\n", "\r\n")
    assert extract_override(crlf) == _OVERRIDE.rstrip("\n")
    assert strip_override(crlf) == _md("name: x")
