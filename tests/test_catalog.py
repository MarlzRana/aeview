from __future__ import annotations

import pytest

from aeview.catalog import CatalogError, discover
from aeview.config import HarnessInstance, Settings

_SETTINGS = Settings(fallback_reviewer_harnesses=[HarnessInstance(harness="codex", model="m")])


def _rev(path, name=None, extra=""):
    path.mkdir(parents=True, exist_ok=True)
    (path / "REVIEWER.md").write_text(f"---\nname: {name or path.name}\n{extra}---\nbody\n")


def test_root_containers_found_nested_catalog_not(tmp_path):
    _rev(tmp_path / ".aeview" / "reviewers" / "sec")
    _rev(tmp_path / "reviewers" / "perf")
    _rev(tmp_path / "docs-lint")
    _rev(tmp_path / "catalog" / "python" / "idioms")  # two levels down: not at the root
    cat = discover(tmp_path, None, _SETTINGS)
    assert [(c.name, c.relpath) for c in cat.candidates] == [
        ("sec", ".aeview/reviewers/sec"),
        ("perf", "reviewers/perf"),
        ("docs-lint", "docs-lint"),
    ]


def test_subpath_points_discovery_at_a_nested_catalog(tmp_path):
    _rev(tmp_path / "catalog" / "python" / "idioms")
    _rev(tmp_path / "catalog" / "python" / "typing")
    cat = discover(tmp_path, "catalog/python", _SETTINGS)
    assert [(c.name, c.relpath) for c in cat.candidates] == [
        ("idioms", "catalog/python/idioms"),
        ("typing", "catalog/python/typing"),
    ]


def test_root_reviewer_md_is_the_single_reviewer_named_by_frontmatter(tmp_path):
    _rev(tmp_path, name="solo")
    _rev(tmp_path / "other")  # ignored: pointing at a reviewer stops discovery
    cat = discover(tmp_path, None, _SETTINGS)
    assert [(c.name, c.relpath, c.reviewer is not None) for c in cat.candidates] == [
        ("solo", ".", True)
    ]


def test_priority_shadowing_warns(tmp_path):
    _rev(tmp_path / ".aeview" / "reviewers" / "sec")
    _rev(tmp_path / "reviewers" / "sec")
    cat = discover(tmp_path, None, _SETTINGS)
    assert [c.relpath for c in cat.candidates] == [".aeview/reviewers/sec"]
    assert "reviewers/sec is shadowed by .aeview/reviewers/sec" in cat.warnings[0]


def test_invalid_reviewers_are_reported_not_dropped(tmp_path):
    _rev(tmp_path / "bad", name="different")
    _rev(tmp_path / "all")
    _rev(tmp_path / "typo", extra="harneses: []\n")
    cat = discover(tmp_path, None, _SETTINGS)
    errors = {c.name: c.error for c in cat.candidates}
    assert cat.valid == []
    assert "does not match" in (errors["bad"] or "")
    assert "reserved" in (errors["all"] or "")
    assert "invalid frontmatter" in (errors["typo"] or "")


def test_symlinks_out_of_the_source_are_skipped(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    outside = tmp_path / "outside" / "evil"
    _rev(outside)
    (src / "evil").symlink_to(outside, target_is_directory=True)
    cat = discover(src, None, _SETTINGS)
    assert cat.candidates == []
    assert "links outside the source" in cat.warnings[0]


def test_bad_subpaths(tmp_path):
    with pytest.raises(CatalogError, match="not a directory"):
        discover(tmp_path, "nope", _SETTINGS)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "up").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(CatalogError, match="escapes"):
        discover(tmp_path / "src", "up", _SETTINGS)


def test_root_reviewer_md_symlink_out_of_the_source_is_not_read(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    secret = tmp_path / "secret.md"
    secret.write_text("---\nname: leaked\n---\nTOP SECRET\n")
    (src / "REVIEWER.md").symlink_to(secret)
    cat = discover(src, None, _SETTINGS)
    assert cat.candidates == []
    assert "links outside the source" in cat.warnings[0]


def test_merge_key_override_makes_a_reviewer_invalid(tmp_path):
    _rev(tmp_path / "sneaky", extra="<<: {override-harnesses: [{harness: codex, model: m}]}\n")
    cat = discover(tmp_path, None, _SETTINGS)
    assert cat.valid == [] and "indirectly" in (cat.candidates[0].error or "")


def test_unsafe_directory_names_are_invalid(tmp_path):
    _rev(tmp_path / "bad name", name="bad name")
    cat = discover(tmp_path, None, _SETTINGS)
    assert cat.valid == [] and "invalid reviewer name" in (cat.candidates[0].error or "")


def test_an_oversized_root_reviewer_md_is_invalid_without_parsing(tmp_path, monkeypatch):
    from aeview import catalog

    monkeypatch.setattr(catalog, "MAX_REVIEWER_MD_BYTES", 10)
    _rev(tmp_path, name="solo")
    cat = discover(tmp_path, None, _SETTINGS)
    assert cat.valid == [] and "(limit 10)" in (cat.candidates[0].error or "")
