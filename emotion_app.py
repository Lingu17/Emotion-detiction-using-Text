"""Emotion Detector: score the emotions in English text, one sentence or a whole file."""

import altair as alt
import pandas as pd
import streamlit as st
from transformers import pipeline

import daily_tools as dt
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
    .verdict { border-radius: 12px; padding: .8rem 1rem; font-weight: 600; margin-bottom: .6rem; }
    .verdict.calm { background: #e9f7ef; color: #1e6b3a; border: 1px solid #bfe5cc; }
    .verdict.check { background: #fff7e6; color: #8a5a00; border: 1px solid #f3dca8; }
    .verdict.heated { background: #fdecec; color: #a12a2a; border: 1px solid #f2c2c2; }
    </style>
    """,
    unsafe_allow_html=True,
)

COLORS = {
    "anger": "#e4572e", "disgust": "#6a994e", "fear": "#7b2cbf", "joy": "#f4b400",
    "neutral": "#9aa0a6", "sadness": "#3a86ff", "surprise": "#ff8fab",
}
COLOR_SCALE = alt.Scale(domain=EMOTIONS, range=[COLORS[e] for e in EMOTIONS])
PERCENT = st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)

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


def as_percent(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        df[c] = (df[c] * 100).round(1)
    return df


def safe_classify(texts: list[str]):
    try:
        return classify(texts)
    except Exception as exc:  # model download or inference failure
        st.error(f"The model could not analyze this text: {exc}")
        return None


state = st.session_state
state.setdefault("history", [])
state.setdefault("journal", [])

st.markdown(
    "<div class='hero'><h1>Emotion Detector</h1>"
    "<p>Score anger, disgust, fear, joy, sadness, surprise and neutral tone in English text, "
    "from a single sentence to a whole CSV of reviews, and use it every day: check a message before you send it, "
    "keep a mood journal or read the mood of a group chat.</p></div>",
    unsafe_allow_html=True,
)

tab_text, tab_tone, tab_journal, tab_chat, tab_batch, tab_history = st.tabs(
    ["Analyze text", "Tone check", "Mood journal", "Chat analysis", "Batch (CSV)", "History"]
)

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
            with st.spinner("Analyzing…"):
                overall = safe_classify([text])
                sentences = split_sentences(text) if per_sentence else []
                sentence_scores = (safe_classify(sentences) or []) if overall and len(sentences) > 1 else []
            if overall:
                overall = overall[0]
                label, conf = dominant(overall)
                state.history.insert(0, {"text": text, "emotion": label, "confidence": conf, **overall})
                state.last = {"text": text, "scores": overall, "sentences": sentences if sentence_scores else [],
                              "sentence_scores": sentence_scores, "influence": None}

    last = state.get("last")
    if last:
        text, overall = last["text"], last["scores"]
        label, conf = dominant(overall)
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
            st.altair_chart(bar_chart(overall), width="stretch")

        ranked = rank_emotions([{"label": k, "score": v} for k, v in overall.items()])
        st.dataframe(
            as_percent(pd.DataFrame(ranked), "confidence").rename(
                columns={"emoji": "", "emotion": "Emotion", "confidence": "Confidence"}),
            hide_index=True, width="stretch", column_config={"Confidence": PERCENT},
        )

        if last["sentence_scores"]:
            st.subheader("Emotional arc")
            rows = []
            for i, (s, sc) in enumerate(zip(last["sentences"], last["sentence_scores"]), 1):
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
                width="stretch",
            )
            st.dataframe(as_percent(arc, "confidence"), hide_index=True, width="stretch",
                         column_config={"confidence": PERCENT})

        st.subheader(f"Why {label}?")
        if len(text.split()) > 60:
            st.caption("Word influence is available for texts up to 60 words.")
        elif last["influence"] is None:
            if st.button("Show which words drive it"):
                with st.spinner("Testing each word…"):
                    last["influence"] = dt.word_influence(text, classify)
                st.rerun()
        else:
            top = [r for r in last["influence"] if r["influence"] > 0.01][:8]
            if top:
                st.write("Removing these words lowers the **" + label + "** score the most: " +
                         ", ".join(f"`{r['word']}` (−{r['influence']:.0%})" for r in top))
            else:
                st.write("No single word drives the result; the tone comes from the text as a whole.")

        st.info(f"**Reflect:** {dt.reflection_prompt(overall)}")
        st.caption(dt.SUPPORT_NOTE)
        st.download_button("Download this analysis (Markdown)",
                           dt.analysis_report(text, overall, last["sentences"], last["sentence_scores"]).encode(),
                           "emotion_report.md", "text/markdown")

# ------------------------------------------------------------------ tone check
with tab_tone:
    st.write("Paste a message, email or post before you send it. See how it may come across and what to soften.")
    draft = st.text_area("Your message", height=130, max_chars=MAX_CHARS,
                         placeholder="You NEVER reply on time!! This is unacceptable.", key="tone_draft")
    if st.button("Check tone", type="primary"):
        msg = clean_input(draft)
        if not msg:
            st.warning("Paste a message first.")
        else:
            scored = safe_classify([msg])
            if scored:
                state.tone = {"text": msg, "result": dt.tone_check(msg, scored[0]), "scores": scored[0]}
    tone = state.get("tone")
    if tone:
        res = tone["result"]
        cls = {"calm": "calm", "heated": "heated"}.get(res["verdict"], "check")
        title = {"calm": "✓ Sounds calm", "heated": "Sounds heated"}.get(res["verdict"], "Check before sending")
        st.markdown(f"<div class='verdict {cls}'>{title} · negative tone {res['negativity']:.0%}</div>", unsafe_allow_html=True)
        for issue in res["issues"]:
            st.write("• " + issue)
        if res["swaps"]:
            st.markdown("**Softer wording**")
            st.dataframe(pd.DataFrame(res["swaps"]).rename(columns={"instead_of": "Instead of", "try": "Try"}),
                         hide_index=True, width="stretch")

    st.divider()
    st.markdown("#### Compare two drafts")
    a_col, b_col = st.columns(2)
    draft_a = a_col.text_area("Draft A", height=110, key="draft_a", placeholder="Why is this still not done?")
    draft_b = b_col.text_area("Draft B", height=110, key="draft_b", placeholder="Could you share an update on this when you can?")
    if st.button("Compare drafts"):
        a, b = clean_input(draft_a), clean_input(draft_b)
        if not (a and b):
            st.warning("Write both drafts first.")
        else:
            scored = safe_classify([a, b])
            if scored:
                st.success(dt.calmer_draft(*scored))
                st.dataframe(as_percent(dt.compare_drafts(*scored), "draft_a", "draft_b", "change").rename(columns={
                    "emotion": "Emotion", "draft_a": "Draft A %", "draft_b": "Draft B %", "change": "Change (pts)"}),
                    hide_index=True, width="stretch")

# ------------------------------------------------------------------ journal
with tab_journal:
    entries = state.journal
    if state.get("journal_flash"):
        st.success(state.pop("journal_flash"))
    s1, s2, s3 = st.columns(3)
    s1.metric("Entries", len(entries))
    s2.metric("Day streak", dt.journal_streak(entries))
    s3.metric("Days logged", len({e["date"] for e in entries}))
    if entries:
        st.caption(dt.weekly_summary(entries))

    with st.form("journal_form", clear_on_submit=True):
        entry = st.text_area("How was your day?", height=110, max_chars=MAX_CHARS,
                             placeholder="Presentation went better than expected, but I'm tired.")
        day = st.date_input("Date", format="YYYY-MM-DD")
        saved = st.form_submit_button("Save entry", type="primary")
    if saved:
        text = clean_input(entry)
        if not text:
            st.warning("Write something first.")
        else:
            scored = safe_classify([text])
            if scored:
                new = dt.journal_entry(text, scored[0], day)
                state.journal.append(new)
                state.journal_flash = (f"Saved: {EMOJI_MAP[new['emotion']]} {new['emotion']}. "
                                       f"**Reflect:** {dt.reflection_prompt(scored[0])}")
                st.rerun()

    if entries:
        days = dt.mood_by_day(entries)
        st.altair_chart(
            alt.Chart(days).mark_line(point=alt.OverlayMarkDef(size=90), color="#9aa0a6").encode(
                x=alt.X("date:T", title=None),
                y=alt.Y("negative_tone:Q", title="Negative tone", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                tooltip=["date:T", "emotion", alt.Tooltip("negative_tone:Q", format=".0%"), "entries"],
            ) + alt.Chart(days).mark_circle(size=120).encode(
                x="date:T", y="negative_tone:Q", color=alt.Color("emotion:N", scale=COLOR_SCALE)),
            width="stretch",
        )
        st.dataframe(pd.DataFrame(entries)[["date", "entry", "emotion"]].iloc[::-1], hide_index=True, width="stretch")
    j1, j2 = st.columns(2)
    j1.download_button("Download journal (CSV)", dt.journal_to_csv(entries), "mood_journal.csv", "text/csv",
                       disabled=not entries, width="stretch")
    restore = j2.file_uploader("Load a saved journal", type=["csv"], label_visibility="collapsed")
    if restore is not None and state.get("journal_file") != restore.file_id:
        try:
            loaded, skipped = dt.journal_from_csv(restore.getvalue())
        except ValueError as exc:
            st.error(str(exc))
        else:
            state.journal = loaded
            state.journal_file = restore.file_id
            state.journal_flash = f"Loaded {len(loaded)} entries" + (f"; skipped {skipped} invalid row(s)." if skipped else ".")
            st.rerun()
    st.caption("Entries stay in this browser session. Download the CSV to keep them and load it next time.")

# ------------------------------------------------------------------ chat
with tab_chat:
    st.write("Paste a group chat or support thread as `Name: message` lines. WhatsApp exports work as they are.")
    chat = st.text_area("Chat", height=180, key="chat_text",
                        placeholder="Asha: The delivery is late again and nobody told us\nRavi: Sorry! I'm on it now\nAsha: Thanks, appreciate it")
    if st.button("Read the room", type="primary"):
        rows = dt.parse_chat(chat)
        if not rows:
            st.warning("No `Name: message` lines found.")
        else:
            with st.spinner(f"Scoring {len(rows)} messages…"):
                scores = safe_classify([clean_input(r["message"]) or "." for r in rows])
            if scores:
                summary = dt.speaker_summary(rows, scores)
                st.dataframe(as_percent(summary, "confidence", "negative_tone").rename(columns={
                    "speaker": "Speaker", "messages": "Messages", "mood": "Overall mood",
                    "confidence": "Confidence", "negative_tone": "Negative tone"}),
                    hide_index=True, width="stretch",
                    column_config={"Confidence": PERCENT, "Negative tone": PERCENT})
                timeline = pd.DataFrame([{"#": i, "speaker": r["speaker"], "message": r["message"],
                                          "emotion": dominant(s)[0], "negative_tone": dt.negativity(s)}
                                         for i, (r, s) in enumerate(zip(rows, scores), 1)])
                st.altair_chart(
                    alt.Chart(timeline).mark_bar().encode(
                        x=alt.X("#:O", title="Message"), y=alt.Y("negative_tone:Q", title="Negative tone",
                                                                 scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                        color=alt.Color("emotion:N", scale=COLOR_SCALE),
                        tooltip=["speaker", "message", "emotion", alt.Tooltip("negative_tone:Q", format=".0%")],
                    ).properties(height=220),
                    width="stretch",
                )
                worst = timeline.sort_values("negative_tone", ascending=False).head(3)
                st.markdown("**Messages that may need a reply first**")
                for _, r in worst[worst["negative_tone"] > 0.3].iterrows():
                    st.write(f"• **{r['speaker']}**: {r['message']} — {EMOJI_MAP[r['emotion']]} {r['emotion']}")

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
                with st.spinner(f"Scoring {len(texts):,} rows…"):
                    scores = safe_classify(texts)
                if scores:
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
                            width="stretch",
                        )
                    with c2:
                        st.altair_chart(bar_chart(average_scores(scores)), width="stretch")
                        st.caption("Average confidence per emotion across all rows.")
                    ex = dt.review_extremes(subset, col)
                    n1, n2 = st.columns(2, gap="large")
                    n1.markdown("**Most negative rows** (read these first)")
                    n1.dataframe(as_percent(ex["most_negative"], "negative_tone"), hide_index=True, width="stretch",
                                 column_config={"negative_tone": PERCENT})
                    n2.markdown("**Happiest rows** (quotes for testimonials)")
                    n2.dataframe(as_percent(ex["most_positive"], "score_joy"), hide_index=True, width="stretch",
                                 column_config={"score_joy": PERCENT})
                    st.dataframe(subset, width="stretch", hide_index=True)
                    st.download_button("Download results (CSV)", subset.to_csv(index=False).encode(),
                                       "emotion_results.csv", "text/csv")

# ------------------------------------------------------------------ history
with tab_history:
    hist = state.history
    if not hist:
        st.info("Texts you analyze in this session appear here.")
    else:
        hdf = pd.DataFrame(hist)
        f1, f2 = st.columns([2, 1])
        query = f1.text_input("Search history", placeholder="Find a word…")
        moods = f2.multiselect("Emotion", EMOTIONS)
        shown = hdf[hdf["text"].str.contains(query, case=False, regex=False)] if query else hdf
        if moods:
            shown = shown[shown["emotion"].isin(moods)]
        st.dataframe(
            as_percent(shown[["text", "emotion", "confidence"]], "confidence"), hide_index=True, width="stretch",
            column_config={"confidence": PERCENT},
        )
        c1, c2 = st.columns(2)
        c1.download_button("Download history (CSV)", hdf.to_csv(index=False).encode(), "emotion_history.csv", "text/csv")
        if c2.button("Clear history"):
            state.history = []
            st.rerun()

st.divider()
st.caption(
    f"Model: [{MODEL_NAME}](https://huggingface.co/{MODEL_NAME}) · English only · "
    "Built by [Lingraj Malipatil](https://github.com/Lingu17)"
)
