"""Emotion Detector: score the emotions in English text, one sentence or a whole file."""

import altair as alt
import pandas as pd
import streamlit as st
from transformers import pipeline

from emotion_core import (
    EMOJI_MAP,
    EMOTIONS,
    MAX_CHARS,
    MODEL_NAME,
    average_scores,
    clean_input,
    dominant,
    rank_emotions,
    split_sentences,
    text_stats,
    to_score_dict,
)

st.set_page_config(page_title="Emotion Detector", page_icon="😄", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; max-width: 1150px; }
    .hero h1 { margin-bottom: .1rem; }
    .hero p { color: #5b6170; font-size: 1.05rem; margin-top: 0; }
    .result { border: 1px solid #e4e6f2; border-radius: 14px; padding: 1rem 1.2rem; background: #fafaff; }
    .result .label { font-size: 1.6rem; font-weight: 700; text-transform: capitalize; }
    .result .conf { color: #5b6170; }
    </style>
    """,
    unsafe_allow_html=True,
)

COLORS = {
    "anger": "#e4572e", "disgust": "#6a994e", "fear": "#7b2cbf", "joy": "#f4b400",
    "neutral": "#9aa0a6", "sadness": "#3a86ff", "surprise": "#ff8fab",
}
COLOR_SCALE = alt.Scale(domain=EMOTIONS, range=[COLORS[e] for e in EMOTIONS])

EXAMPLES = {
    "Pick an example…": "",
    "Product review": "I waited three weeks for this phone and it arrived broken. Support never replied. Honestly, I'm furious.",
    "Good news": "We just found out we're having twins! I can't stop smiling.",
    "Mixed feelings": "The new job is exciting. I'm also nervous about moving to a city where I don't know anyone.",
    "Neutral update": "The meeting has been moved to 3 pm on Thursday in room 204.",
}


@st.cache_resource(show_spinner="Loading the emotion model (the first run downloads it)…")
def load_model():
    # top_k=None returns the score of every emotion, not only the best one.
    return pipeline("text-classification", model=MODEL_NAME, top_k=None)


def classify(texts: list[str]) -> list[dict]:
    """Score many texts in one batched call."""
    raw = load_model()(texts, truncation=True, batch_size=16)
    return [to_score_dict(r) for r in raw]


def bar_chart(scores: dict, height: int = 260):
    df = pd.DataFrame({"emotion": list(scores), "score": list(scores.values())})
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("score:Q", title="Confidence", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("emotion:N", title=None, sort="-x"),
            color=alt.Color("emotion:N", scale=COLOR_SCALE, legend=None),
            tooltip=["emotion", alt.Tooltip("score:Q", format=".1%")],
        )
        .properties(height=height)
    )


if "history" not in st.session_state:
    st.session_state.history = []

st.markdown(
    "<div class='hero'><h1>Emotion Detector</h1>"
    "<p>Score anger, disgust, fear, joy, sadness, surprise and neutral tone in English text, "
    "from a single sentence to a whole CSV of reviews.</p></div>",
    unsafe_allow_html=True,
)

tab_text, tab_batch, tab_history = st.tabs(["Analyze text", "Batch (CSV)", "History"])

# ------------------------------------------------------------------ single text
with tab_text:
    example = st.selectbox("Try an example", list(EXAMPLES))
    user_text = st.text_area(
        "Text to analyze", value=EXAMPLES[example], height=140, max_chars=MAX_CHARS,
        placeholder="I can't believe we finally won the match!",
    )
    per_sentence = st.toggle("Also break the text down sentence by sentence", value=True)

    if st.button("Analyze", type="primary"):
        text = clean_input(user_text)
        if not text:
            st.warning("Please enter some text first.")
        else:
            try:
                with st.spinner("Analyzing…"):
                    overall = classify([text])[0]
                    sentences = split_sentences(text) if per_sentence else []
                    sentence_scores = classify(sentences) if len(sentences) > 1 else []
            except Exception as exc:  # model download or inference failure
                st.error(f"The model could not analyze this text: {exc}")
            else:
                label, conf = dominant(overall)
                st.session_state.history.insert(0, {"text": text, "emotion": label, "confidence": conf, **overall})

                left, right = st.columns([1, 1.6], gap="large")
                with left:
                    st.markdown(
                        f"<div class='result'><div>Dominant emotion</div>"
                        f"<div class='label'>{EMOJI_MAP[label]} {label}</div>"
                        f"<div class='conf'>{conf:.1%} confidence</div></div>",
                        unsafe_allow_html=True,
                    )
                    stats = text_stats(text)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Words", stats["words"])
                    c2.metric("Sentences", stats["sentences"])
                    c3.metric("! / ?", f"{stats['exclamations']} / {stats['questions']}")
                with right:
                    st.altair_chart(bar_chart(overall), use_container_width=True)

                ranked = rank_emotions([{"label": k, "score": v} for k, v in overall.items()])
                st.dataframe(
                    pd.DataFrame(ranked).rename(columns={"emoji": "", "emotion": "Emotion", "confidence": "Confidence"}),
                    hide_index=True, use_container_width=True,
                    column_config={"Confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)},
                )

                if sentence_scores:
                    st.subheader("Emotional arc")
                    rows = []
                    for i, (s, sc) in enumerate(zip(sentences, sentence_scores), 1):
                        lab, c = dominant(sc)
                        rows.append({"#": i, "sentence": s, "emotion": lab, "confidence": c})
                    arc = pd.DataFrame(rows)
                    st.altair_chart(
                        alt.Chart(arc).mark_circle(size=220).encode(
                            x=alt.X("#:O", title="Sentence", axis=alt.Axis(labelAngle=0)),
                            y=alt.Y("confidence:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                            color=alt.Color("emotion:N", scale=COLOR_SCALE),
                            tooltip=["sentence", "emotion", alt.Tooltip("confidence:Q", format=".1%")],
                        ).properties(height=240),
                        use_container_width=True,
                    )
                    st.dataframe(arc, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ batch
with tab_batch:
    st.write("Upload a CSV and pick the text column. Up to 1,000 rows are scored.")
    upload = st.file_uploader("CSV file", type=["csv"])
    if upload is not None:
        try:
            df = pd.read_csv(upload)
        except Exception as exc:
            st.error(f"Could not read the CSV: {exc}")
        else:
            text_cols = [c for c in df.columns if df[c].dtype == object] or list(df.columns)
            col = st.selectbox("Text column", text_cols)
            if st.button("Score rows", type="primary"):
                subset = df.head(1000).copy()
                texts = [clean_input(str(t)) or "." for t in subset[col].fillna("")]
                try:
                    with st.spinner(f"Scoring {len(texts):,} rows…"):
                        scores = classify(texts)
                except Exception as exc:
                    st.error(f"Scoring failed: {exc}")
                else:
                    subset["emotion"] = [dominant(s)[0] for s in scores]
                    subset["confidence"] = [round(dominant(s)[1], 4) for s in scores]
                    for e in EMOTIONS:
                        subset[f"score_{e}"] = [round(s[e], 4) for s in scores]
                    c1, c2 = st.columns([1, 1.4], gap="large")
                    with c1:
                        dist = subset["emotion"].value_counts().rename_axis("emotion").reset_index(name="rows")
                        st.altair_chart(
                            alt.Chart(dist).mark_arc(innerRadius=60).encode(
                                theta="rows:Q", color=alt.Color("emotion:N", scale=COLOR_SCALE),
                                tooltip=["emotion", "rows"],
                            ),
                            use_container_width=True,
                        )
                    with c2:
                        st.altair_chart(bar_chart(average_scores(scores)), use_container_width=True)
                        st.caption("Average confidence per emotion across all rows.")
                    st.dataframe(subset, use_container_width=True, hide_index=True)
                    st.download_button("Download results (CSV)", subset.to_csv(index=False).encode(),
                                       "emotion_results.csv", "text/csv")

# ------------------------------------------------------------------ history
with tab_history:
    hist = st.session_state.history
    if not hist:
        st.info("Texts you analyze in this session appear here.")
    else:
        hdf = pd.DataFrame(hist)
        st.dataframe(
            hdf[["text", "emotion", "confidence"]], hide_index=True, use_container_width=True,
            column_config={"confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)},
        )
        c1, c2 = st.columns(2)
        c1.download_button("Download history (CSV)", hdf.to_csv(index=False).encode(), "emotion_history.csv", "text/csv")
        if c2.button("Clear history"):
            st.session_state.history = []
            st.rerun()

st.divider()
st.caption(
    f"Model: [{MODEL_NAME}](https://huggingface.co/{MODEL_NAME}) · English only · "
    "Built by [Lingraj Malipatil](https://github.com/Lingu17)"
)
