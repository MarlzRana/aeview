from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from aeview.schema import (
    PrTarget,
    ReviewedPr,
    ReviewOutput,
    RunManifest,
    duplicate_groups_json_schema,
    make_strict_schema,
    review_output_json_schema,
)


def test_review_output_round_trips():
    payload = {
        "verdict": "needs-attention",
        "summary": "x",
        "findings": [
            {
                "title": "t",
                "body": "b",
                "severity": "high",
                "category": "bug",
                "confidence": 0.5,
                "location": {"file": "a.py", "line_start": 1, "line_end": 2},
                "recommendation": "fix it",
            }
        ],
        "next_steps": ["s"],
    }
    out = ReviewOutput.model_validate(payload)
    assert out.verdict == "needs-attention"
    assert out.findings[0].location.line_end == 2


def test_json_schema_is_strict():
    schema = review_output_json_schema()
    assert schema["additionalProperties"] is False
    assert "verdict" in schema["required"]


def test_lenient_schema_omits_defaulted_required():
    # The claude (validate-and-reprompt) schema leaves defaulted fields optional.
    schema = review_output_json_schema()
    assert "findings" not in schema["required"]


def test_make_strict_schema_marks_every_property_required():
    # codex's constrained decoding requires all properties in `required`, recursively.
    schema = make_strict_schema(review_output_json_schema())
    assert set(schema["required"]) == {"verdict", "summary", "findings", "next_steps"}
    assert schema["additionalProperties"] is False
    for definition in schema.get("$defs", {}).values():
        if definition.get("type") == "object":
            assert set(definition["required"]) == set(definition["properties"])
            assert definition["additionalProperties"] is False


def test_make_strict_schema_does_not_mutate_the_base():
    base = review_output_json_schema()
    assert "findings" not in base["required"]  # lenient
    make_strict_schema(base)
    assert "findings" not in base["required"]  # still lenient — strict worked on a copy


def test_duplicate_groups_schema_shape():
    schema = duplicate_groups_json_schema()
    assert "duplicate_groups" in schema["properties"]
    strict = make_strict_schema(schema)
    assert strict["additionalProperties"] is False
    group = strict["$defs"]["DuplicateGroup"]
    assert set(group["required"]) == {"survivor", "duplicates"}


def test_run_manifest_lifts_legacy_pr_post_fields_and_keeps_extra_forbid():
    legacy = {
        "run_id": "old-run",
        "created_at": "2026-01-01T00:00:00.000000Z",
        "overall": "done",
        "invocation": {"reviewers": ["default"], "scope": {"type": "pr", "base": "main"}},
        "roster": [],
        "pr_post": {
            "target": {
                "number": 7,
                "url": "https://github.com/o/r/pull/7",
                "owner": "o",
                "repo": "r",
            },
            "head_sha": "deadbeefcafe",
            "progress_comment_id": 9001,
            "review_attempted": False,
            "review_url": None,
        },
    }
    manifest = RunManifest.model_validate_json(json.dumps(legacy))
    assert manifest.invocation.post_comments is True
    assert manifest.pr is not None
    assert manifest.pr.target == PrTarget(
        number=7, url="https://github.com/o/r/pull/7", owner="o", repo="r"
    )
    assert manifest.pr.head_sha == "deadbeefcafe"
    assert manifest.pr.base_ref == "main"
    assert manifest.pr_post is not None
    assert manifest.pr_post.progress_comment_id == 9001

    # Unknown keys inside pr_post are still rejected by extra="forbid".
    bad = {**legacy, "pr_post": {**legacy["pr_post"], "unexpected": 1}}
    with pytest.raises(ValidationError):
        RunManifest.model_validate_json(json.dumps(bad))


def test_reviewed_pr_from_gh_record_valid_and_rejection_cases():
    valid = ReviewedPr.from_gh_record(
        {
            "number": 7,
            "url": "https://github.com/o/r/pull/7",
            "headRefOid": "abc123",
            "baseRefName": "main",
        }
    )
    assert valid == ReviewedPr(
        target=PrTarget(number=7, url="https://github.com/o/r/pull/7", owner="o", repo="r"),
        head_sha="abc123",
        base_ref="main",
    )

    # Empty headRefOid/baseRefName normalize to None rather than empty strings.
    empty_refs = ReviewedPr.from_gh_record(
        {
            "number": 7,
            "url": "https://github.com/o/r/pull/7",
            "headRefOid": "",
            "baseRefName": "",
        }
    )
    assert empty_refs is not None and empty_refs.head_sha is None and empty_refs.base_ref is None

    # Missing/invalid number or url (including bool number and empty url) must be rejected.
    for bad in [
        {"url": "https://github.com/o/r/pull/7"},
        {"number": 7},
        {"number": 7, "url": ""},
        {"number": True, "url": "https://github.com/o/r/pull/7"},
        {"number": "7", "url": "https://github.com/o/r/pull/7"},
    ]:
        assert ReviewedPr.from_gh_record(bad) is None


def test_run_manifest_rejects_post_comments_without_pr_or_pr_post():
    from aeview.schema import Invocation, PrPost, ScopeSpec

    target = PrTarget(number=7, url="https://github.com/o/r/pull/7", owner="o", repo="r")
    inv = Invocation(reviewers=["default"], scope=ScopeSpec(type="pr"), post_comments=True)
    with pytest.raises(ValidationError, match="invocation.post_comments"):
        RunManifest(
            run_id="r1",
            created_at="2026-01-01T00:00:00Z",
            overall="done",
            invocation=inv,
            roster=[],
            pr=None,
            pr_post=PrPost(),
        )
    with pytest.raises(ValidationError, match="invocation.post_comments"):
        RunManifest(
            run_id="r2",
            created_at="2026-01-01T00:00:00Z",
            overall="done",
            invocation=inv,
            roster=[],
            pr=ReviewedPr(target=target),
            pr_post=None,
        )
    ok = RunManifest(
        run_id="r3",
        created_at="2026-01-01T00:00:00Z",
        overall="done",
        invocation=inv,
        roster=[],
        pr=ReviewedPr(target=target),
        pr_post=PrPost(),
    )
    assert ok.live_post is not None
    # `validate_assignment=True` prevents in-place mutations from breaking the invariant.
    with pytest.raises(ValidationError, match="invocation.post_comments"):
        ok.pr_post = None
