"""Emotion Detector: score the emotions in a piece of English text."""

import altair as alt
import pandas as pd
import streamlit as st
from transformers import pipeline

from emotion_core import MAX_CHARS, MODEL_NAME, clean_input, normalize_predictions, rank_emotions

# Must be the first Streamlit command.
st.set_page_config(page_title="Emotion Detector", page_icon="😄", layout="centered")

st.markdown(
    """
    <style>
    .stTextArea textarea { border-radius: 10px; font-size: 1.05rem; min-height: 120px; }
    .stButton button {
        background: linear-gradient(90deg, #6366f1 0%, #06b6d4 100%);
        color: #fff; border: 0; border-radius: 8px; font-weight: 600; padding: 0.5em 2em;
    }
    .stButton button:hover { background: linear-gradient(90deg, #06b6d4 0%, #6366f1 100%); color: #fff; }
    h1.emotion-title { text-align: center; color: #6366f1; margin-bottom: 0; letter-spacing: 1px; }
    p.emotion-subtitle { text-align: center; color: #64748b; font-size: 1.1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<h1 class='emotion-title'>Emotion Detector</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='emotion-subtitle'>Analyze the emotions in your text instantly.</p>",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the emotion model (first run downloads it)...")
def load_emotion_model():
    # top_k=None returns the score of every emotion, not only the best one.
    return pipeline("text-classification", model=MODEL_NAME, top_k=None)


user_text = st.text_area(
    "Type a sentence to analyze emotions:",
    height=120,
    max_chars=MAX_CHARS,
    placeholder="I can't believe we finally won the match!",
)

if st.button("Analyze"):
    text = clean_input(user_text)
    if not text:
        st.warning("Please enter some text first.")
    else:
        try:
            classifier = load_emotion_model()
            with st.spinner("Analyzing..."):
                ranked = rank_emotions(normalize_predictions(classifier(text, truncation=True)))
        except Exception as exc:  # model download or inference failure
            st.error(f"The model could not analyze this text: {exc}")
        else:
            top = ranked[0]
            st.success(f"Dominant emotion: {top['emoji']} **{top['emotion'].title()}** ({top['confidence']:.1%})")

            df = pd.DataFrame(ranked)
            st.subheader("Predicted emotions")
            st.dataframe(
                df.rename(columns={"emoji": "Emoji", "emotion": "Emotion", "confidence": "Confidence"}),
                use_container_width=True,
                hide_index=True,
            )

            chart = (
                alt.Chart(df)
                .mark_bar()
                .encode(
                    x=alt.X("confidence:Q", title="Confidence", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("emotion:N", title="Emotion", sort="-x"),
                    color=alt.Color("emotion:N", legend=None),
                    tooltip=["emotion", alt.Tooltip("confidence:Q", format=".2%")],
                )
                .properties(height=300)
            )
            st.altair_chart(chart, use_container_width=True)

with st.expander("About this app"):
    st.markdown(
        f"""
**Emotion Detector** scores seven emotions (anger, disgust, fear, joy, neutral,
sadness, surprise) with the [`{MODEL_NAME}`](https://huggingface.co/{MODEL_NAME})
transformer model and ranks them by confidence.

Built by **Lingraj Malipatil** ·
[GitHub](https://github.com/Lingu17) ·
[LinkedIn](https://www.linkedin.com/in/lingraj-malipatil-a2735a241/)
"""
    )
