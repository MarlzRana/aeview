from __future__ import annotations

import pytest

from aeview.installui import parse_selection, safe


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("all", [0, 1, 2]),
        (" ALL ", [0, 1, 2]),
        ("1,3", [0, 2]),
        ("1 3", [0, 2]),
        ("3, 1", [0, 2]),
        ("1,1", [0]),
        ("0", None),
        ("4", None),
        ("", None),
        ("x", None),
        ("1,x", None),
        ("-1", None),
    ],
)
def test_parse_selection(raw, expected):
    assert parse_selection(raw, 3) == expected


def test_safe_strips_control_characters_and_never_parses_markup():
    text = safe("\x1b[31mred\x1b[0m\x07 [bold]x[/bold]\x9b")
    assert text.plain == "[31mred[0m [bold]x[/bold]"
    assert text.spans == []
