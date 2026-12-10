"""Model-independent helpers for the Emotion Detector app.

Kept separate from the Streamlit UI so the ranking logic can be unit-tested
without downloading the transformer model.
"""

from __future__ import annotations

from typing import Iterable, Mapping

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
MAX_CHARS = 2000  # the model truncates long input anyway; keep requests bounded

EMOJI_MAP = {
    "anger": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "joy": "😄",
    "neutral": "😐",
    "sadness": "😢",
    "surprise": "😲",
}


def normalize_predictions(raw) -> list[dict]:
    """Return a flat list of ``{"label", "score"}`` dicts.

    Hugging Face pipelines return ``[{...}, ...]`` for one input with
    ``top_k=None`` but ``[[{...}, ...]]`` with the older
    ``return_all_scores=True`` option. Both shapes are accepted.
    """
    if not raw:
        return []
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        raw = raw[0]
    return [{"label": str(p["label"]).lower(), "score": float(p["score"])} for p in raw]


def rank_emotions(predictions: Iterable[Mapping]) -> list[dict]:
    """Sort predictions by score (highest first) and attach an emoji."""
    ranked = sorted(predictions, key=lambda p: p["score"], reverse=True)
    return [
        {
            "emoji": EMOJI_MAP.get(p["label"], "❓"),
            "emotion": p["label"],
            "confidence": round(p["score"], 4),
        }
        for p in ranked
    ]


def clean_input(text: str | None) -> str:
    """Strip whitespace and cap the length sent to the model."""
    return (text or "").strip()[:MAX_CHARS]
