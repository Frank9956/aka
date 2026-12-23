import os
import psutil
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

import pandas as pd

from core.answer import MODEL, answer
from core.clean import is_junk
from core.extract import extract_doc, pick_chunks
from core.discover import (best_k, cluster_keywords, representatives,
                           label_topics, run_kmeans, to_2d)
from core.ingest import file_hash, make_chunks
from core.search import embed, top_chunks


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data(show_spinner=False, max_entries=20)
def index_file(data, name):
    chunks = make_chunks(data, name)
    vectors = embed(load_model(), [c["text"] for c in chunks]) if chunks else None
    return chunks, vectors


st.title("Autonomous Knowledge Agent")

mb = psutil.Process().memory_info().rss / 1024**2
st.sidebar.caption(f"Memory used: {mb:.0f} MB")
typed_key = st.sidebar.text_input("Gemini API key", type="password")
# The server key is never put in the text box, so visitors cannot reveal it.
api_key = typed_key or os.getenv("GEMINI_API_KEY", "")
files = st.sidebar.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

chunks, vectors, seen = [], [], set()
for f in files or []:
    data = f.getvalue()
    key = file_hash(data)
    if key in seen:
        st.sidebar.info(f"Skipped duplicate: {f.name}")
        continue
    seen.add(key)
    try:
        new_chunks, new_vectors = index_file(data, f.name)
    except Exception as e:
        st.sidebar.error(f"Could not read {f.name}: {e}")
        continue
    if not new_chunks:
        st.sidebar.warning(f"No text in {f.name}. It may be a scanned PDF.")
        continue
    chunks += new_chunks
    vectors.append(new_vectors)

if not chunks:
    st.write("Upload PDFs in the sidebar to start.")
    st.stop()

all_vectors = np.vstack(vectors)
ask_tab, extract_tab, topics_tab = st.tabs(["Ask", "Extract", "Topics"])

with ask_tab:
    question = st.text_input("Ask a question about your documents")
    if question:
        found = top_chunks(load_model(), question, chunks, all_vectors)
        if api_key:
            try:
                st.write(answer(question, found, api_key))
            except Exception as e:
                st.error(f"Could not get an answer: {e}")
        else:
            st.info("Add an API key to get a written answer. Matching passages are below.")
        st.subheader("Sources")
        for i, c in enumerate(found, start=1):
            with st.expander(f"[{i}] {c['doc']}, page {c['page']}"):
                st.write(c["text"])

with extract_tab:
    st.write("Find methods, datasets, metrics and results in each paper. "
             "Everything starts as a candidate until you review it.")
    if "records" not in st.session_state:
        st.session_state["records"] = {}
    docs = sorted({c["doc"] for c in chunks})
    if st.button("Extract from all papers"):
        if not api_key:
            st.warning("Add your Gemini API key in the sidebar first.")
        else:
            for d in docs:
                with st.spinner(f"Reading {d}"):
                    try:
                        picked = pick_chunks(load_model(), chunks, all_vectors, d)
                        st.session_state["records"][d] = extract_doc(picked, d, api_key, MODEL)
                    except Exception as e:
                        st.error(f"{d}: {e}")

    rows = [r for d in docs for r in st.session_state["records"].get(d, [])]
    if rows:
        table = pd.DataFrame(rows)
        kinds = st.multiselect("Show types", sorted(table["type"].unique()),
                               default=sorted(table["type"].unique()))
        table = table[table["type"].isin(kinds)]
        bad = int((~table["quote_found"]).sum())
        st.caption(f"{len(table)} records. {bad} have a quote that was NOT found in the "
                   "page text. Check those first.")
        shown = ["doc", "page", "type", "name", "detail", "evidence", "quote_found", "review"]
        edited = st.data_editor(
            table[shown], hide_index=True, use_container_width=True,
            disabled=[c for c in shown if c != "review"],
            column_config={"review": st.column_config.SelectboxColumn(
                "review", options=["candidate", "approved", "rejected"])})
        st.download_button("Download CSV", edited.to_csv(index=False), "extracted.csv")

with topics_tab:
    # Junk is removed only here. Search keeps all text, so no answer is lost.
    keep = [i for i, c in enumerate(chunks) if not is_junk(c["text"])]
    removed = len(chunks) - len(keep)
    topic_chunks = [chunks[i] for i in keep]
    topic_vectors = all_vectors[keep]
    st.caption(f"Removed {removed} junk chunks (very short, symbols, references).")
    if len(topic_chunks) < 6:
        st.write("Upload more text to find topics.")
        st.stop()
    max_k = min(10, len(topic_chunks) - 1)
    suggested, scores = best_k(topic_vectors)
    k = st.slider("Number of topics", 2, max_k, min(6, max_k))
    st.caption(f"Best silhouette score was at {suggested} topics. "
               "Silhouette is only a hint. Judge the topics by reading them.")
    labels, centers = run_kmeans(topic_vectors, k)
    keywords = cluster_keywords(topic_chunks, labels)
    reps = {c: [topic_chunks[i]["text"] for i in representatives(topic_vectors, labels, centers, c)]
            for c in range(k)}

    state_key = (k, len(topic_chunks))
    if "titles" not in st.session_state or st.session_state.get("titles_key") != state_key:
        st.session_state["titles"], st.session_state["titles_key"] = {}, state_key
    if st.button("Name topics with Gemini"):
        if not api_key:
            st.warning("Add your Gemini API key in the sidebar first.")
        else:
            try:
                found = label_topics({c: (keywords[c], reps[c]) for c in range(k)},
                                     api_key, MODEL)
                if found:
                    st.session_state["titles"] = found
                else:
                    st.warning("Gemini did not return usable names. Showing keywords.")
            except Exception as e:
                st.error(f"Could not name topics: {e}")
    titles = st.session_state["titles"]
    names = {c: (f"{titles[c]} ({keywords[c]})" if c in titles else keywords[c])
             for c in range(k)}

    points = to_2d(topic_vectors)
    st.scatter_chart(pd.DataFrame({
        "x": points[:, 0], "y": points[:, 1],
        "topic": [f"Topic {l + 1}: {names[l]}" for l in labels]}),
        x="x", y="y", color="topic")
    st.caption("2D picture made with PCA. Clusters are made from the full embeddings.")

    for c in range(k):
        members = [topic_chunks[i] for i in np.where(labels == c)[0]]
        counts = pd.Series([m["doc"] for m in members]).value_counts()
        with st.expander(f"Topic {c + 1}: {names[c]} ({len(members)} chunks)"):
            st.write("Chunks from each paper:")
            st.dataframe(counts.rename("chunks"))
            st.write("Most typical passages:")
            for i in representatives(topic_vectors, labels, centers, c):
                st.markdown(f"**{topic_chunks[i]['doc']}, page {topic_chunks[i]['page']}**")
                st.write(topic_chunks[i]["text"])
