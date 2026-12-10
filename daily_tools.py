"""Everyday tools built on emotion scores: journal, tone check, chats, reviews and reports.

Every function takes plain score dicts (``{"joy": 0.7, ...}``) or a scoring
callable, so it can be unit-tested without the transformer model.
"""

from __future__ import annotations

import io
import re
from datetime import date, timedelta
from typing import Callable

import pandas as pd

from emotion_core import EMOJI_MAP, EMOTIONS, dominant

NEGATIVE = ("anger", "disgust", "fear", "sadness")
Scorer = Callable[[list[str]], list[dict]]


def negativity(scores: dict) -> float:
    return round(sum(scores.get(e, 0.0) for e in NEGATIVE), 4)


# ---------------------------------------------------------------- 1. tone check

_ABSOLUTES = re.compile(r"\b(always|never|everyone|nobody|nothing|every time)\b", re.I)
_BLAME = re.compile(r"\byou (always|never|should have|didn't|did not|failed|forgot|keep)\b", re.I)
_SHOUT = re.compile(r"\b[A-Z]{3,}\b")
_ACRONYMS = {"ASAP", "FYI", "USA", "CEO", "API", "PDF", "URL", "HTML", "CSV", "OK", "ETA", "EOD"}

SOFTER = {
    "you never": "it seems like … hasn't happened",
    "you always": "I've noticed … a few times",
    "asap": "when you get a chance",
    "unacceptable": "not what I expected",
    "ridiculous": "frustrating",
    "obviously": "",
    "whatever": "that's fine",
}


def tone_check(text: str, scores: dict, threshold: float = 0.35) -> dict:
    """Flag wording that may read as harsh before a message is sent."""
    issues = []
    neg = negativity(scores)
    label, conf = dominant(scores)
    if label in NEGATIVE and conf >= threshold:
        issues.append(f"Reads mostly as {label} ({conf:.0%}).")
    shouting = [w for w in _SHOUT.findall(text) if w not in _ACRONYMS]
    if shouting:
        issues.append("ALL-CAPS words can feel like shouting: " + ", ".join(sorted(set(shouting))[:5]) + ".")
    if re.search(r"[!?]{2,}", text):
        issues.append("Repeated !! or ?? raises the intensity.")
    if _BLAME.search(text):
        issues.append("“You always / you never” phrasing can sound like blame; try describing the situation instead.")
    elif _ABSOLUTES.search(text):
        issues.append("Absolute words (always, never, nobody) can overstate the point.")
    lower = text.lower()
    swaps = [{"instead_of": k, "try": v or "(leave it out)"} for k, v in SOFTER.items() if k in lower]
    verdict = "calm" if not issues else ("heated" if neg >= 0.6 or len(issues) >= 3 else "check before sending")
    return {"verdict": verdict, "negativity": neg, "issues": issues, "swaps": swaps}


# ---------------------------------------------------------------- 2. why this emotion

def word_influence(text: str, scorer: Scorer, max_words: int = 60) -> list[dict]:
    """Drop one word at a time and measure how much the dominant emotion's score falls."""
    words = text.split()
    if not words or len(words) > max_words:
        return []
    base = scorer([text])[0]
    label, base_score = dominant(base)
    variants = [" ".join(words[:i] + words[i + 1:]) or "." for i in range(len(words))]
    scores = scorer(variants)
    rows = [{"word": w, "influence": round(base_score - s.get(label, 0.0), 4)} for w, s in zip(words, scores)]
    return sorted(rows, key=lambda r: r["influence"], reverse=True)


# ---------------------------------------------------------------- 3. compare drafts

def compare_drafts(a: dict, b: dict) -> pd.DataFrame:
    rows = [{"emotion": e, "draft_a": round(a.get(e, 0.0), 4), "draft_b": round(b.get(e, 0.0), 4),
             "change": round(b.get(e, 0.0) - a.get(e, 0.0), 4)} for e in EMOTIONS]
    return pd.DataFrame(rows).sort_values("change", key=abs, ascending=False).reset_index(drop=True)


def calmer_draft(a: dict, b: dict) -> str:
    na, nb = negativity(a), negativity(b)
    if abs(na - nb) < 0.05:
        return "Both drafts carry about the same tone."
    return f"Draft {'A' if na < nb else 'B'} sounds calmer ({min(na, nb):.0%} vs {max(na, nb):.0%} negative tone)."


# ---------------------------------------------------------------- 4. chat analysis

_CHAT_LINE = re.compile(
    r"^(?:\[?[\d/.\-]+,?\s+[\d:]+(?:\s?[APap][Mm])?\]?\s*[-–]?\s*)?"  # optional WhatsApp-style timestamp
    r"(?P<speaker>[^:\n]{1,40}):\s+(?P<message>.+)$"
)


def parse_chat(text: str, max_lines: int = 500) -> list[dict]:
    """Read "Name: message" lines (WhatsApp exports included); other lines continue the previous message."""
    rows: list[dict] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = _CHAT_LINE.match(line)
        if m and not m.group("speaker").strip().startswith("http"):
            rows.append({"speaker": m.group("speaker").strip(), "message": m.group("message").strip()})
        elif rows:
            rows[-1]["message"] += " " + line
        if len(rows) >= max_lines:
            break
    return rows


def speaker_summary(rows: list[dict], scores: list[dict]) -> pd.DataFrame:
    """Messages, dominant emotion and average negative tone per speaker."""
    by: dict[str, list[dict]] = {}
    for r, s in zip(rows, scores):
        by.setdefault(r["speaker"], []).append(s)
    out = []
    for speaker, ss in by.items():
        avg = {e: sum(x.get(e, 0.0) for x in ss) / len(ss) for e in EMOTIONS}
        label, conf = dominant(avg)
        out.append({"speaker": speaker, "messages": len(ss), "mood": f"{EMOJI_MAP[label]} {label}",
                    "confidence": round(conf, 3), "negative_tone": negativity(avg)})
    return pd.DataFrame(out).sort_values("messages", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- 5. review insights

def review_extremes(df: pd.DataFrame, text_col: str, n: int = 5) -> dict:
    """Most negative and most joyful rows of a scored batch (needs score_<emotion> columns)."""
    neg = sum(df[f"score_{e}"] for e in NEGATIVE)
    ranked = df.assign(negative_tone=neg.round(4))
    cols = [text_col, "emotion", "negative_tone"]
    return {
        "most_negative": ranked.sort_values("negative_tone", ascending=False).head(n)[cols].reset_index(drop=True),
        "most_positive": ranked.sort_values("score_joy", ascending=False).head(n)[[text_col, "emotion", "score_joy"]].reset_index(drop=True),
    }


# ---------------------------------------------------------------- 6–8. mood journal

JOURNAL_COLUMNS = ["date", "entry", "emotion", "confidence", *EMOTIONS]


def journal_entry(text: str, scores: dict, day: date | None = None) -> dict:
    text = (text or "").strip()
    if not text:
        raise ValueError("Write something first")
    label, conf = dominant(scores)
    return {"date": (day or date.today()).isoformat(), "entry": text[:2000], "emotion": label,
            "confidence": round(conf, 4), **{e: round(scores.get(e, 0.0), 4) for e in EMOTIONS}}


def journal_to_csv(entries: list[dict]) -> bytes:
    return pd.DataFrame(entries, columns=JOURNAL_COLUMNS).to_csv(index=False).encode()


def journal_from_csv(data: bytes) -> tuple[list[dict], int]:
    df = pd.read_csv(io.BytesIO(data))
    if not {"date", "entry", *EMOTIONS} <= set(df.columns):
        raise ValueError("This is not a mood journal export.")
    entries, skipped = [], 0
    for row in df.to_dict("records"):
        try:
            day = date.fromisoformat(str(row["date"]))
            scores = {e: float(row[e]) for e in EMOTIONS}
            if any(pd.isna(v) or not 0 <= v <= 1 for v in scores.values()):
                raise ValueError
            entries.append(journal_entry(str(row["entry"]), scores, day))
        except (ValueError, TypeError):
            skipped += 1
    return entries, skipped


def mood_by_day(entries: list[dict]) -> pd.DataFrame:
    """One row per day: dominant emotion of the day's average and its negative tone."""
    if not entries:
        return pd.DataFrame(columns=["date", "entries", "emotion", "negative_tone"])
    df = pd.DataFrame(entries)
    out = []
    for day, g in df.groupby("date"):
        avg = {e: float(g[e].mean()) for e in EMOTIONS}
        out.append({"date": day, "entries": len(g), "emotion": dominant(avg)[0], "negative_tone": negativity(avg)})
    return pd.DataFrame(out).sort_values("date").reset_index(drop=True)


def journal_streak(entries: list[dict], today: date | None = None) -> int:
    """Consecutive days with at least one entry, ending today (or yesterday)."""
    days = {date.fromisoformat(e["date"]) for e in entries}
    cur = today or date.today()
    if cur not in days:
        cur -= timedelta(days=1)
    streak = 0
    while cur in days:
        streak += 1
        cur -= timedelta(days=1)
    return streak


def weekly_summary(entries: list[dict], today: date | None = None) -> str:
    """One-sentence look back at the last seven days compared with the week before."""
    today = today or date.today()
    days = mood_by_day(entries)
    if days.empty:
        return ""
    days["d"] = pd.to_datetime(days["date"]).dt.date
    this = days[days["d"] > today - timedelta(days=7)]
    prev = days[(days["d"] <= today - timedelta(days=7)) & (days["d"] > today - timedelta(days=14))]
    if this.empty:
        return "No entries in the last seven days."
    common = this["emotion"].mode().iloc[0]
    text = f"Last 7 days: {len(this)} day(s) logged, mostly {EMOJI_MAP[common]} {common}."
    if not prev.empty:
        delta = this["negative_tone"].mean() - prev["negative_tone"].mean()
        if abs(delta) >= 0.05:
            text += f" Negative tone is {'down' if delta < 0 else 'up'} {abs(delta):.0%} on the week before."
        else:
            text += " About the same as the week before."
    return text


# ---------------------------------------------------------------- 9. reflection prompts

REFLECTION_PROMPTS = {
    "anger": "What exactly crossed a line for you, and what would a fair outcome look like?",
    "disgust": "Which value of yours did this clash with?",
    "fear": "What is the worst realistic outcome, and one small step that makes it less likely?",
    "joy": "What made this good, and how could you get a little more of it this week?",
    "neutral": "What is one thing you are looking forward to?",
    "sadness": "Write down one thing that went okay today, however small. Who could you talk to?",
    "surprise": "What did you expect instead, and what does the difference tell you?",
}
SUPPORT_NOTE = ("If you are struggling, talking to someone you trust or a local helpline can help. "
                "This app reads text; it does not assess wellbeing.")


def reflection_prompt(scores: dict) -> str:
    return REFLECTION_PROMPTS[dominant(scores)[0]]


# ---------------------------------------------------------------- 10. shareable report

def analysis_report(text: str, scores: dict, sentences: list[str] | None = None,
                    sentence_scores: list[dict] | None = None) -> str:
    label, conf = dominant(scores)
    lines = ["# Emotion report", "", f"> {text[:500]}{'…' if len(text) > 500 else ''}", "",
             f"**Dominant emotion:** {EMOJI_MAP[label]} {label} ({conf:.1%})", "", "| Emotion | Score |", "| :--- | ---: |"]
    lines += [f"| {EMOJI_MAP[e]} {e} | {s:.1%} |" for e, s in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]
    if sentences and sentence_scores:
        lines += ["", "## Sentence by sentence", ""]
        for i, (s, sc) in enumerate(zip(sentences, sentence_scores), 1):
            lab, c = dominant(sc)
            lines.append(f"{i}. {s} — {EMOJI_MAP[lab]} {lab} ({c:.0%})")
    lines += ["", f"_Generated on {date.today().isoformat()} with the Emotion Detector._"]
    return "\n".join(lines) + "\n"
