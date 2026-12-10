import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import daily_tools as dt
from emotion_core import EMOTIONS


def sc(**kw):
    s = {e: 0.0 for e in EMOTIONS}
    s.update(kw)
    return s


def fake_scorer(texts):
    """Anger rises with the word 'furious', joy otherwise."""
    return [sc(anger=0.9) if "furious" in t else sc(joy=0.8, neutral=0.2) for t in texts]


def test_tone_check_flags_harsh_messages():
    harsh = dt.tone_check("You NEVER reply on time!! This is unacceptable.", sc(anger=0.8, disgust=0.1))
    assert harsh["verdict"] == "heated"
    assert any("ALL-CAPS" in i and "NEVER" in i for i in harsh["issues"])
    assert any("blame" in i for i in harsh["issues"])
    assert {"instead_of": "unacceptable", "try": "not what I expected"} in harsh["swaps"]
    calm = dt.tone_check("Thanks for the update, see you at 3 pm. FYI the room changed.", sc(joy=0.6, neutral=0.4))
    assert calm == {"verdict": "calm", "negativity": 0.0, "issues": [], "swaps": []}


def test_word_influence_finds_the_trigger():
    rows = dt.word_influence("I am furious today", fake_scorer)
    assert rows[0] == {"word": "furious", "influence": 0.9}
    assert dt.word_influence("", fake_scorer) == []
    assert dt.word_influence("w " * 61, fake_scorer) == []


def test_compare_drafts():
    a, b = sc(anger=0.7, neutral=0.3), sc(anger=0.1, neutral=0.9)
    table = dt.compare_drafts(a, b)
    assert table.iloc[0]["emotion"] in ("anger", "neutral") and abs(table.iloc[0]["change"]) == 0.6
    assert dt.calmer_draft(a, b).startswith("Draft B sounds calmer")
    assert dt.calmer_draft(a, a) == "Both drafts carry about the same tone."


def test_parse_chat_and_speakers():
    chat = "12/10/26, 9:41 PM - Asha: I'm furious about the delay\nwith no update\nRavi: Sorry! Fixing it now\n\nAsha: thanks, great work"
    rows = dt.parse_chat(chat)
    assert [r["speaker"] for r in rows] == ["Asha", "Ravi", "Asha"]
    assert rows[0]["message"] == "I'm furious about the delay with no update"
    summary = dt.speaker_summary(rows, fake_scorer([r["message"] for r in rows]))
    asha = summary.set_index("speaker").loc["Asha"]
    assert asha["messages"] == 2 and asha["negative_tone"] == pytest.approx(0.45)


def test_review_extremes():
    df = pd.DataFrame({"review": ["bad", "great", "meh"], "emotion": ["anger", "joy", "neutral"],
                       **{f"score_{e}": [0.0, 0.0, 0.0] for e in EMOTIONS}})
    df.loc[0, "score_anger"] = 0.9
    df.loc[1, "score_joy"] = 0.95
    ex = dt.review_extremes(df, "review", n=1)
    assert ex["most_negative"].iloc[0]["review"] == "bad"
    assert ex["most_positive"].iloc[0]["review"] == "great"


def test_journal_round_trip_streak_and_summary():
    today = date(2026, 12, 10)
    entries = [dt.journal_entry("good day", sc(joy=0.9), date(2026, 12, d)) for d in (8, 9, 10)]
    entries.append(dt.journal_entry("rough", sc(sadness=0.8), date(2026, 12, 1)))
    assert dt.journal_streak(entries, today) == 3
    assert dt.journal_streak(entries, date(2026, 12, 11)) == 3  # nothing yet today still counts yesterday
    days = dt.mood_by_day(entries)
    assert list(days["date"]) == ["2026-12-01", "2026-12-08", "2026-12-09", "2026-12-10"]
    summary = dt.weekly_summary(entries, today)
    assert "3 day(s) logged" in summary and "joy" in summary and "down" in summary
    data = dt.journal_to_csv(entries)
    loaded, skipped = dt.journal_from_csv(data + b"2026-13-01,bad date,joy,1,0,0,0,1,0,0,0\n")
    assert len(loaded) == 4 and skipped == 1
    with pytest.raises(ValueError):
        dt.journal_from_csv(b"a,b\n1,2\n")
    with pytest.raises(ValueError):
        dt.journal_entry("   ", sc(joy=1))


def test_prompts_and_report():
    assert dt.reflection_prompt(sc(sadness=0.9)).startswith("Write down one thing")
    assert set(dt.REFLECTION_PROMPTS) == set(EMOTIONS)
    report = dt.analysis_report("We won!", sc(joy=0.9, surprise=0.1), ["We won!"], [sc(joy=0.9)])
    assert "**Dominant emotion:** 😄 joy (90.0%)" in report and "1. We won! — 😄 joy (90%)" in report
