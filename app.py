"""
app.py
------
LexiSense - Smart Text Analyzer and Next Word Predictor
Streamlit web interface.

Run with:
    streamlit run app.py

This file wires together all backend modules:
    - ngram_model.py   for corpus training and bigram probabilities
    - smoothing.py     for Laplace, Add-k, and Backoff methods
    - evaluator.py     for perplexity calculation and model comparison
"""

import streamlit as st
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ngram_model import NgramModel
from smoothing import LaplaceSmoother, AddKSmoother, BackoffModel
from evaluator import (
    compute_perplexity,
    compare_all_models,
    sentence_log_prob,
    perplexity_label,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="LexiSense - N-gram Language Model",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for a clean, readable interface
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    .main-title {
        font-size: 2rem;
        font-weight: 600;
        color: var(--text-color, #1a1a2e);
        margin-bottom: 0.2rem;
    }
    @media (prefers-color-scheme: dark) {
        .main-title {
            color: #e0e7ff !important;
        }
    }
    .sub-title {
        font-size: 1rem;
        color: var(--text-color-secondary, #555);
        margin-bottom: 1.5rem;
    }
    @media (prefers-color-scheme: dark) {
        .sub-title {
            color: #a0aec0 !important;
        }
    }
    .stat-box {
        background: var(--background-secondary, #f8f9fa);
        border: 1px solid var(--border-color, #e0e0e0);
        border-radius: 8px;
        padding: 12px 16px;
        text-align: center;
        margin-bottom: 8px;
    }
    @media (prefers-color-scheme: dark) {
        .stat-box {
            background: #1f2937 !important;
            border-color: #374151 !important;
        }
    }
    .stat-value {
        font-size: 1.5rem;
        font-weight: 600;
        color: var(--text-color, #1a1a2e);
    }
    @media (prefers-color-scheme: dark) {
        .stat-value {
            color: #f3f4f6 !important;
        }
    }
    .stat-label {
        font-size: 0.75rem;
        color: var(--text-color-tertiary, #777);
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    @media (prefers-color-scheme: dark) {
        .stat-label {
            color: #9ca3af !important;
        }
    }
    .prediction-btn {
        background: #eef2ff;
        border: 1px solid #c7d2fe;
        border-radius: 6px;
        padding: 6px 12px;
        font-size: 0.85rem;
        color: #3730a3;
        margin: 3px;
        display: inline-block;
    }
    @media (prefers-color-scheme: dark) {
        .prediction-btn {
            background: #312e81 !important;
            border-color: #4c1d95 !important;
            color: #c4b5fd !important;
        }
    }
    .section-header {
        font-size: 1rem;
        font-weight: 600;
        color: var(--text-color, #1a1a2e);
        border-bottom: 2px solid #eef2ff;
        padding-bottom: 6px;
        margin-bottom: 12px;
    }
    @media (prefers-color-scheme: dark) {
        .section-header {
            color: #f3f4f6 !important;
            border-bottom-color: #312e81 !important;
        }
    }
    .perp-good     { color: #15803d; font-weight: 600; }
    .perp-moderate { color: #b45309; font-weight: 600; }
    .perp-bad      { color: #dc2626; font-weight: 600; }
    .model-card {
        background: var(--background-secondary, #f8f9fa);
        border-radius: 8px;
        border: 1px solid #e0e0e0;
        padding: 14px;
        margin-bottom: 10px;
    }
    @media (prefers-color-scheme: dark) {
        .model-card {
            background: #1f2937 !important;
            border-color: #374151 !important;
        }
    }
    .tag-good     { background:#dcfce7; color:#166534; padding:2px 8px; border-radius:12px; font-size:0.75rem; }
    .tag-moderate { background:#fef9c3; color:#854d0e; padding:2px 8px; border-radius:12px; font-size:0.75rem; }
    .tag-bad      { background:#fee2e2; color:#991b1b; padding:2px 8px; border-radius:12px; font-size:0.75rem; }
    @media (prefers-color-scheme: dark) {
        .tag-good     { background:#064e3b !important; color:#86efac !important; }
        .tag-moderate { background:#78350f !important; color:#fcd34d !important; }
        .tag-bad      { background:#7f1d1d !important; color:#fca5a5 !important; }
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

if "model" not in st.session_state:
    st.session_state.model    = None
    st.session_state.laplace  = None
    st.session_state.addk     = None
    st.session_state.backoff  = None
    st.session_state.trained  = False
    st.session_state.corpus_name = ""

# ---------------------------------------------------------------------------
# Helper: train all models from raw text
# ---------------------------------------------------------------------------

def train_all(raw_text, corpus_name="Custom"):
    model   = NgramModel()
    model.train(raw_text)
    laplace = LaplaceSmoother(model)
    addk    = AddKSmoother(model, k=0.5)
    backoff = BackoffModel(model)

    st.session_state.model       = model
    st.session_state.laplace     = laplace
    st.session_state.addk        = addk
    st.session_state.backoff     = backoff
    st.session_state.trained     = True
    st.session_state.corpus_name = corpus_name

# ---------------------------------------------------------------------------
# Sidebar - corpus loader
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## Corpus Setup")
    st.markdown("Choose a preloaded corpus or upload your own text file.")

    corpus_choice = st.radio(
        "Select corpus",
        ["News Articles", "Cricket Commentary", "Technology Text", "Upload my own"],
        index=0,
    )

    k_value = st.slider(
        "Add-k smoothing value (k)",
        min_value=0.01,
        max_value=2.0,
        value=0.5,
        step=0.01,
        help="Controls how much probability mass is redistributed to unseen bigrams.",
    )

    if corpus_choice == "Upload my own":
        uploaded_file = st.file_uploader("Upload a .txt file", type=["txt"])
        if uploaded_file:
            raw = uploaded_file.read().decode("utf-8", errors="ignore")
            if st.button("Train on uploaded file"):
                with st.spinner("Training model on your corpus..."):
                    train_all(raw, corpus_name=uploaded_file.name)
                st.success("Model trained successfully.")
    else:
        corpus_map = {
            "News Articles"        : "corpora/news.txt",
            "Cricket Commentary"   : "corpora/cricket.txt",
            "Technology Text"      : "corpora/technology.txt",
        }
        if st.button("Load and Train"):
            path = corpus_map[corpus_choice]
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    raw = f.read()
                with st.spinner("Training model..."):
                    train_all(raw, corpus_name=corpus_choice)
                st.success("Model trained successfully.")
            else:
                st.error(f"Corpus file not found: {path}")

    # Update k value in real time
    if st.session_state.trained and st.session_state.addk:
        st.session_state.addk.set_k(k_value)

    # Corpus stats in sidebar
    if st.session_state.trained:
        st.markdown("---")
        st.markdown("### Corpus Statistics")
        stats = st.session_state.model.get_stats()
        st.markdown(f"""
        <div class='stat-box'>
            <div class='stat-value'>{stats['vocabulary_size']:,}</div>
            <div class='stat-label'>Unique words</div>
        </div>
        <div class='stat-box'>
            <div class='stat-value'>{stats['total_sentences']:,}</div>
            <div class='stat-label'>Sentences</div>
        </div>
        <div class='stat-box'>
            <div class='stat-value'>{stats['unique_bigrams']:,}</div>
            <div class='stat-label'>Unique bigrams</div>
        </div>
        """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------

st.markdown("<div class='main-title'>LexiSense</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-title'>N-gram Language Model - Next Word Predictor, Sentence Scorer, and Smoothing Comparator</div>",
    unsafe_allow_html=True,
)

if not st.session_state.trained:
    st.info("Load a corpus from the sidebar to begin. Choose a domain and click Load and Train.")
    st.stop()

model   = st.session_state.model
laplace = st.session_state.laplace
addk    = st.session_state.addk
backoff = st.session_state.backoff

# ---------------------------------------------------------------------------
# Tab layout
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "Next Word Prediction",
    "Sentence Scorer",
    "Model Comparison",
    "Corpus Explorer",
])

# ===========================================================================
# Tab 1: Next Word Prediction
# ===========================================================================

with tab1:
    st.markdown("<div class='section-header'>Type a sentence to see live predictions</div>", unsafe_allow_html=True)

    col_input, col_method = st.columns([3, 1])

    with col_input:
        user_sentence = st.text_input(
            "Your sentence",
            placeholder="Start typing here, e.g.  the batsman",
            key="sentence_input",
            label_visibility="collapsed",
        )

    with col_method:
        pred_method = st.selectbox(
            "Smoothing method",
            ["No Smoothing", "Laplace (Add-1)", "Add-k", "Backoff"],
            key="pred_method",
        )

    if user_sentence:
        words = user_sentence.strip().split()
        last_word = words[-1] if words else ""

        prob_func_map = {
            "No Smoothing"   : model.bigram_prob,
            "Laplace (Add-1)": laplace.bigram_prob,
            "Add-k"          : addk.bigram_prob,
            "Backoff"        : backoff.bigram_prob,
        }
        chosen_func = prob_func_map[pred_method]

        predictions = model.predict_next_words(
            last_word, top_n=7, prob_func=chosen_func
        )

        # Perplexity of the current sentence
        pp = compute_perplexity(user_sentence, chosen_func)
        pp_label, pp_cat = perplexity_label(pp)
        pp_display = f"{pp:.1f}" if pp != float("inf") else "inf"

        col_pred, col_perp = st.columns([2, 1])

        with col_pred:
            st.markdown("**Predicted next words**")
            if predictions:
                pred_labels = [w for w, _ in predictions]
                pred_probs  = [p for _, p in predictions]

                fig = px.bar(
                    x=pred_labels,
                    y=pred_probs,
                    labels={"x": "Word", "y": "Probability"},
                    color=pred_probs,
                    color_continuous_scale="Blues",
                )
                fig.update_layout(
                    height=280,
                    margin=dict(l=0, r=0, t=10, b=0),
                    showlegend=False,
                    coloraxis_showscale=False,
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                )
                fig.update_xaxes(tickfont=dict(size=13))
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("**Click a word to append it to your sentence**")
                cols = st.columns(len(predictions))
                for idx, (word, prob) in enumerate(predictions):
                    with cols[idx]:
                        if st.button(f"{word}\n{prob:.3f}", key=f"pred_{idx}"):
                            st.session_state["sentence_input"] = user_sentence + " " + word
                            st.rerun()
            else:
                st.warning("No predictions found. Try a different word or smoothing method.")

        with col_perp:
            st.markdown("**Perplexity score**")
            css_class = f"perp_{pp_cat}"
            st.markdown(f"""
            <div class='stat-box' style='margin-top:12px;'>
                <div class='stat-value'>{pp_display}</div>
                <div class='stat-label'>Perplexity</div>
            </div>
            <div style='text-align:center;margin-top:8px;'>
                <span class='{css_class}'>{pp_label}</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Sentence probability
            sp = model.sentence_probability(user_sentence)
            lp = sentence_log_prob(user_sentence, chosen_func)
            st.markdown("**Sentence probability**")
            st.metric("Raw probability", f"{sp:.2e}" if sp > 0 else "0")
            st.metric("Log probability", str(lp))

# ===========================================================================
# Tab 2: Sentence Scorer
# ===========================================================================

with tab2:
    st.markdown("<div class='section-header'>Score and compare two sentences</div>", unsafe_allow_html=True)
    st.markdown("Type two sentences and see how the N-gram model rates their naturalness under each smoothing method.")

    s1 = st.text_input("Sentence A", placeholder="e.g.  the batsman hit a brilliant six", key="s1")
    s2 = st.text_input("Sentence B", placeholder="e.g.  the six hit batsman a brilliant", key="s2")

    if s1 and s2:
        st.markdown("---")
        st.markdown("### Perplexity comparison across all smoothing methods")

        rows = []
        for label, sentence in [("Sentence A", s1), ("Sentence B", s2)]:
            for method_name, pfunc in [
                ("No Smoothing", model.bigram_prob),
                ("Laplace",      laplace.bigram_prob),
                ("Add-k",        addk.bigram_prob),
                ("Backoff",      backoff.bigram_prob),
            ]:
                pp = compute_perplexity(sentence, pfunc)
                pp_val = round(pp, 2) if pp != float("inf") else 9999
                rows.append({
                    "Sentence"         : label,
                    "Smoothing Method" : method_name,
                    "Perplexity"       : pp_val,
                })

        df = pd.DataFrame(rows)
        fig = px.bar(
            df,
            x="Smoothing Method",
            y="Perplexity",
            color="Sentence",
            barmode="group",
            color_discrete_sequence=["#6366f1", "#f59e0b"],
        )
        fig.update_layout(
            height=350,
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(l=0, r=0, t=20, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Log probabilities**")
        log_rows = []
        for label, sentence in [("Sentence A", s1), ("Sentence B", s2)]:
            for method_name, pfunc in [
                ("No Smoothing", model.bigram_prob),
                ("Laplace",      laplace.bigram_prob),
                ("Add-k",        addk.bigram_prob),
                ("Backoff",      backoff.bigram_prob),
            ]:
                lp = sentence_log_prob(sentence, pfunc)
                log_rows.append({
                    "Sentence"         : label,
                    "Smoothing Method" : method_name,
                    "Log Probability"  : lp if lp != float("-inf") else "-inf",
                })
        st.dataframe(pd.DataFrame(log_rows), use_container_width=True, hide_index=True)

# ===========================================================================
# Tab 3: Model Comparison
# ===========================================================================

with tab3:
    st.markdown("<div class='section-header'>Compare all smoothing methods on the same sentence</div>", unsafe_allow_html=True)
    st.markdown(
        "This panel directly demonstrates Step 12 of the lab manual: testing and comparing "
        "how Laplace smoothing and Backoff model affect perplexity and probability."
    )

    test_sentence = st.text_input(
        "Enter a sentence to analyse",
        placeholder="e.g.  the team won the match",
        key="compare_sentence",
    )

    if test_sentence:
        results = compare_all_models(
            test_sentence, model, laplace, addk, backoff
        )

        cols = st.columns(4)
        color_map = {"good": "#dcfce7", "moderate": "#fef9c3", "bad": "#fee2e2"}
        text_map  = {"good": "#166534", "moderate": "#854d0e", "bad": "#991b1b"}

        for col, (method_name, data) in zip(cols, results.items()):
            bg    = color_map[data["category"]]
            fg    = text_map[data["category"]]
            pp    = data["perplexity"]
            label = data["label"]
            with col:
                st.markdown(f"""
                <div class='model-card' style='border-top: 4px solid {fg};'>
                    <div style='font-weight:600; font-size:0.85rem; color:#374151; margin-bottom:8px;'>{method_name}</div>
                    <div style='font-size:1.8rem; font-weight:700; color:{fg};'>{pp}</div>
                    <div style='font-size:0.75rem; color:#6b7280; margin-top:2px;'>perplexity</div>
                    <div style='margin-top:8px;'>
                        <span style='background:{bg}; color:{fg}; padding:3px 10px; border-radius:12px; font-size:0.75rem;'>{label}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # Also show bigram probability breakdown
        st.markdown("---")
        st.markdown("### Bigram probability breakdown")
        st.markdown("How each method assigns probability to each word pair in the sentence.")

        words = ["<s>"] + test_sentence.lower().split() + ["</s>"]
        breakdown_rows = []
        for i in range(len(words) - 1):
            w1, w2 = words[i], words[i + 1]
            breakdown_rows.append({
                "Bigram"          : f"{w1} -> {w2}",
                "No Smoothing"    : round(model.bigram_prob(w1, w2), 6),
                "Laplace"         : round(laplace.bigram_prob(w1, w2), 6),
                "Add-k"           : round(addk.bigram_prob(w1, w2), 6),
                "Backoff"         : round(backoff.bigram_prob(w1, w2), 6),
            })

        df_bigrams = pd.DataFrame(breakdown_rows)
        st.dataframe(df_bigrams, use_container_width=True, hide_index=True)

# ===========================================================================
# Tab 4: Corpus Explorer
# ===========================================================================

with tab4:
    st.markdown("<div class='section-header'>Explore the trained corpus</div>", unsafe_allow_html=True)

    top_n_words = st.slider("How many top words to show", 5, 40, 20)
    top_words   = model.get_top_words(n=top_n_words)

    if top_words:
        words_list = [w for w, _ in top_words]
        count_list = [c for _, c in top_words]

        fig = px.bar(
            x=words_list,
            y=count_list,
            labels={"x": "Word", "y": "Frequency"},
            color=count_list,
            color_continuous_scale="Viridis",
        )
        fig.update_layout(
            height=350,
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(l=0, r=0, t=10, b=0),
            coloraxis_showscale=False,
        )
        fig.update_xaxes(tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### Top bigrams by frequency")
    top_bigrams = model.bigram_counts.most_common(20)
    bigram_rows = [
        {"Bigram": f"{w1} {w2}", "Count": count}
        for (w1, w2), count in top_bigrams
        if w1 not in ("<s>", "</s>") and w2 not in ("<s>", "</s>")
    ]
    st.dataframe(pd.DataFrame(bigram_rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### Full vocabulary statistics")
    stats = model.get_stats()
    col1, col2, col3, col4, col5 = st.columns(5)
    for col, (label, val) in zip(
        [col1, col2, col3, col4, col5],
        [
            ("Vocabulary size",  f"{stats['vocabulary_size']:,}"),
            ("Total tokens",     f"{stats['total_tokens']:,}"),
            ("Total sentences",  f"{stats['total_sentences']:,}"),
            ("Unique bigrams",   f"{stats['unique_bigrams']:,}"),
            ("Unique trigrams",  f"{stats['unique_trigrams']:,}"),
        ],
    ):
        with col:
            st.markdown(f"""
            <div class='stat-box'>
                <div class='stat-value'>{val}</div>
                <div class='stat-label'>{label}</div>
            </div>
            """, unsafe_allow_html=True)