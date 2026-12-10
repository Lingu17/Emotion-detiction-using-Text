import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emotion_core import MAX_CHARS, clean_input, normalize_predictions, rank_emotions  # noqa: E402

FLAT = [
    {"label": "joy", "score": 0.7},
    {"label": "surprise", "score": 0.2},
    {"label": "neutral", "score": 0.1},
]


def test_normalize_accepts_flat_and_nested_shapes():
    assert normalize_predictions(FLAT) == normalize_predictions([FLAT])
    assert normalize_predictions([]) == []


def test_rank_sorts_descending_and_maps_emoji():
    ranked = rank_emotions(normalize_predictions(list(reversed(FLAT))))
    assert [r["emotion"] for r in ranked] == ["joy", "surprise", "neutral"]
    assert ranked[0]["emoji"] == "😄"


def test_unknown_label_gets_placeholder_emoji():
    assert rank_emotions([{"label": "awe", "score": 1.0}])[0]["emoji"] == "❓"


def test_clean_input_strips_and_caps_length():
    assert clean_input("  hi  ") == "hi"
    assert clean_input(None) == ""
    assert len(clean_input("x" * (MAX_CHARS + 50))) == MAX_CHARS
