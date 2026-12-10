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


from emotion_core import EMOTIONS, average_scores, dominant, split_sentences, text_stats, to_score_dict  # noqa: E402


def test_split_sentences():
    assert split_sentences("Hi there. How are you? Great!\nBye") == ["Hi there.", "How are you?", "Great!", "Bye"]
    assert split_sentences("") == []


def test_score_dict_has_every_emotion():
    d = to_score_dict(FLAT)
    assert set(d) == set(EMOTIONS)
    assert d["joy"] == 0.7 and d["anger"] == 0.0
    assert dominant(d) == ("joy", 0.7)


def test_average_scores():
    avg = average_scores([{"joy": 1.0}, {"joy": 0.0, "fear": 1.0}])
    assert avg["joy"] == 0.5 and avg["fear"] == 0.5


def test_text_stats():
    s = text_stats("Wow! Really? Yes.")
    assert s == {"characters": 17, "words": 3, "sentences": 3, "exclamations": 1, "questions": 1}
