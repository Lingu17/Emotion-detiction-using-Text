<p align="center">
  <img src="docs/assets/readme-hero.svg" alt="Emotion Detector — Type a sentence. Read its emotions. Write, classify, rank, visualize." width="1200" />
</p>

<p align="center">
  <strong>Emotion detection from text with a transformer model.</strong><br />
  Score anger, disgust, fear, joy, sadness, surprise and neutral tone in any English text, follow the emotional arc sentence by sentence, or score a whole CSV at once.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-Streamlit-FF4B4B?style=flat-square" alt="Python and Streamlit" />
  <img src="https://img.shields.io/badge/Model-DistilRoBERTa-FFD21E?style=flat-square" alt="DistilRoBERTa" />
  <img src="https://img.shields.io/badge/Hugging%20Face-Transformers-FF9D00?style=flat-square" alt="Hugging Face Transformers" />
  <img src="https://img.shields.io/badge/Charts-Altair-1F77B4?style=flat-square" alt="Altair charts" />
</p>

<p align="center">
  <a href="#the-product">Product</a> ·
  <a href="#engineering-decisions">Engineering</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#run-locally">Run locally</a> ·
  <a href="#creator">Creator</a>
</p>

---

## About

A Streamlit app that reads the emotions in English text. It scores seven emotions (anger, disgust, fear, joy, sadness, surprise and neutral) for a sentence, follows the emotional arc sentence by sentence through a longer text, and scores a whole CSV of reviews or messages at once.

It also helps with everyday writing and well-being. A tone check flags ALL-CAPS, repeated exclamation marks and blaming words before you send a message, and suggests softer wording. Compare two drafts to see which reads calmer, see which words drive a result, keep a private mood journal with streaks and weekly summaries, and analyse an exported WhatsApp chat to see each person's tone and which messages still need a reply.

**Who it's for:** anyone who wants to check the tone of a message, support teams reading customer feedback, and students learning NLP.

**Note:** this is a text classifier, not a diagnosis. Every analysis ends with a reflection prompt and a short note on where to find support.

## The product

Text rarely carries just one emotion. A product review can be mostly joy with a little surprise; a support ticket can mix anger and fear. A single positive/negative label hides that.

**Emotion Detector scores all seven emotions at once, shows how they change across a text, and scales to a whole file of messages.** It runs the [`j-hartmann/emotion-english-distilroberta-base`](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) model through a Hugging Face pipeline inside a clean Streamlit app.

| Capability | What you can do |
| :--- | :--- |
| **Seven-emotion scoring** | Get a confidence score for anger, disgust, fear, joy, neutral, sadness and surprise. |
| **Dominant emotion card** | The strongest emotion is highlighted with its emoji and confidence. |
| **Ranked table and chart** | Every score in a sorted table with progress bars and a colour-coded bar chart. |
| **Emotional arc** | Long text is split into sentences and each one is scored, so you can see where the mood shifts. |
| **Batch CSV scoring** | Upload a CSV (reviews, survey answers, chat logs), pick the text column and score up to 1,000 rows. |
| **Distribution overview** | A donut chart of dominant emotions and the average score per emotion across the file. |
| **Downloads** | Export batch results with per-emotion scores, or your session history, as CSV. |
| **Session history** | Every text you analyze is kept for the session so you can compare them. |
| **Examples and text stats** | Ready-made examples, plus word, sentence, `!` and `?` counts. |
| **Fast and safe input** | The model loads once and is cached; input is trimmed, capped at 2,000 characters and batched. |

### Everyday tools

Ten tools that put emotion scores to use in daily life:

| # | Tool | What it does |
| :--- | :--- | :--- |
| 1 | **Tone check** | Before you send a message: a calm / check / heated verdict, its negative tone, and why (ALL-CAPS, `!!`, "you always / you never" blame, absolutes). |
| 2 | **Softer wording** | Suggested swaps for phrases that read as harsh ("unacceptable" → "not what I expected"). |
| 3 | **Compare two drafts** | Score two versions of a message side by side and see which one sounds calmer. |
| 4 | **Why this emotion?** | Removes one word at a time to show which words drive the result (texts up to 60 words). |
| 5 | **Mood journal** | Write a daily entry; each one is scored and dated. Download it as CSV and load it back next time. |
| 6 | **Mood trend** | A day-by-day chart of negative tone, coloured by the day's dominant emotion. |
| 7 | **Streak & weekly summary** | Days in a row with an entry, and how this week compares with the last. |
| 8 | **Reflection prompt** | A short journaling question matched to the detected emotion, with a gentle support note. |
| 9 | **Chat analysis** | Paste a group chat, support thread or WhatsApp export: mood per speaker, a message-by-message tone chart and the messages that need a reply first. |
| 10 | **Review highlights** | In batch mode, the most negative rows to read first and the happiest ones to quote. |

Also: a Markdown report of any analysis, and search and emotion filters in History. The logic is in [`daily_tools.py`](daily_tools.py) and tested without the model.

### A workflow you can follow

**Paste a customer email → see "fear 62%" overall → the arc shows the last sentence turns to joy → upload last month's tickets as CSV → download the scored file**

**Draft a reply → Tone check says "heated" → swap the flagged phrases → compare both drafts → send the calmer one → log how the day went in the Mood journal**

Typical uses: triaging support tickets, analysing reviews and survey answers, checking the tone of a message before sending it.

## Engineering decisions

| Engineering problem | Implementation | Inspect the code |
| :--- | :--- | :--- |
| Loading a transformer on every click is slow | `@st.cache_resource` loads the pipeline once and reuses it across sessions. | [`emotion_app.py`](emotion_app.py) |
| One label hides mixed emotions | The pipeline runs with `top_k=None`, so every class score is returned and displayed. | [`emotion_app.py`](emotion_app.py) |
| Pipeline output shape differs between one text (`[[...]]`) and a batch | `normalize_predictions` and `to_score_dict` accept both shapes and always return all seven emotions. | [`emotion_core.py`](emotion_core.py) |
| Scoring sentences or CSV rows one by one is slow | Texts are sent to the model in batches (`batch_size=16`) with truncation. | [`emotion_app.py`](emotion_app.py) |
| Colours must mean the same thing on every chart | One fixed emotion → colour scale is shared by all charts. | [`emotion_app.py`](emotion_app.py) |
| UI-free logic should be testable | Sentence splitting, ranking, averaging and stats live in a plain module covered by pytest, without downloading the model. | [`emotion_core.py`](emotion_core.py), [`tests/`](tests/) |

## Architecture

```mermaid
flowchart LR
    U[Streamlit text area] --> P[Hugging Face pipeline<br/>text-classification]
    P --> M[DistilRoBERTa<br/>emotion model]
    M --> S[7 emotion scores]
    S --> T[Ranked table]
    S --> C[Altair bar chart]
```

| Layer | Technology |
| :--- | :--- |
| App | Streamlit (light theme) |
| Model | `j-hartmann/emotion-english-distilroberta-base` via Hugging Face Transformers |
| Data & charts | pandas, Altair |

<details>
<summary><strong>Scope and known limitations</strong></summary>

- The model is trained on English text; other languages give unreliable scores.
- Sarcasm and context outside the sentence are hard for any sentence-level classifier.
- The first run downloads the model (a few hundred MB) and needs an internet connection.

</details>

## Run locally

```bash
git clone https://github.com/Lingu17/Emotion-detiction-using-Text.git
cd Emotion-detiction-using-Text
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run emotion_app.py
```

Streamlit opens the app at [http://localhost:8501](http://localhost:8501).

**Run the tests** (no model download needed):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Project map

```text
Emotion-detiction-using-Text/
├── emotion_app.py          Streamlit UI: analyze, tone check, journal, chat, batch CSV, history
├── emotion_core.py         Normalizing, ranking, sentence splitting, averages, stats
├── daily_tools.py          Tone check, word influence, drafts, chat, journal, prompts, report
├── .streamlit/config.toml  Light theme
├── tests/                  pytest suites for emotion_core and daily_tools
├── requirements.txt        Runtime dependencies
└── requirements-dev.txt    Test dependencies
```

## Creator

**Lingraj Malipatil** · [GitHub @Lingu17](https://github.com/Lingu17) · [LinkedIn](https://www.linkedin.com/in/lingraj-malipatil-a2735a241/)

---

<p align="center"><strong>Emotion Detector</strong><br />Type a sentence. Read its emotions.</p>
