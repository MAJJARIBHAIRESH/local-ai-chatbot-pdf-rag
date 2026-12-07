"""Cloud-ready PDF RAG Assistant with page-level citations & anti-hallucination guardrails."""
import io
import re
from pathlib import Path
import numpy as np
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Local AI PDF RAG Chatbot", page_icon="📄", layout="wide")

st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #0284C7 100%);
    padding: 1.5rem 2rem;
    border-radius: 16px;
    color: white;
    margin-bottom: 1.2rem;
}
.hero h1 { margin: 0; font-size: 1.9rem; }
.hero p { margin: 0.35rem 0 0 0; opacity: 0.92; }
</style>
<div class="hero">
  <h1>📄 Local AI Chatbot — PDF Retrieval-Augmented Generation (RAG)</h1>
  <p>Page-Aware Chunking · TF-IDF Hybrid Cosine Retrieval · Grounded Page Citations & Refusal Guardrail</p>
</div>
""", unsafe_allow_html=True)

def extract_chunks(pdf_bytes: bytes, source_name: str, chunk_size: int = 550, overlap: int = 100):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks = []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            chunks.append({"source": source_name, "page": page_idx, "text": text[start:end]})
            if end == len(text):
                break
            start += chunk_size - overlap
    return chunks

with st.sidebar:
    st.header("📚 PDF Knowledge Base")
    bundled = [p for p in Path(".").glob("*.pdf")]
    selected_bundled = st.multiselect("Bundled Project PDFs:", [p.name for p in bundled], default=[p.name for p in bundled])
    uploaded_files = st.file_uploader("Or Upload Custom PDFs", type=["pdf"], accept_multiple_files=True)
    min_score = st.slider("Anti-Hallucination Similarity Threshold", 0.05, 0.45, 0.12, 0.01)
    top_k = st.slider("Top-K Retrieved Chunks", 1, 5, 3)

all_chunks = []
for fname in selected_bundled:
    p = Path(fname)
    if p.exists():
        all_chunks.extend(extract_chunks(p.read_bytes(), p.name))

if uploaded_files:
    for uf in uploaded_files:
        all_chunks.extend(extract_chunks(uf.read(), uf.name))

if not all_chunks:
    st.warning("Select at least one bundled PDF or upload a PDF in the sidebar.")
    st.stop()

vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
tfidf_matrix = vectorizer.fit_transform([c["text"] for c in all_chunks])

c1, c2, c3 = st.columns(3)
c1.metric("Indexed PDF Chunks", len(all_chunks))
c2.metric("Active Documents", len(set(c["source"] for c in all_chunks)))
c3.metric("Guardrail Threshold", f"{min_score:.2f}")

samples = [
    "How does the PDF RAG architecture process and retrieve documents?",
    "What stack is used for the backend and frontend?",
    "How are hallucinations prevented when answering from PDFs?",
    "What is the current weather in Tokyo today?",
]
sample_q = st.selectbox("Quick test questions (includes 1 out-of-scope guardrail test):", ["Write your own..."] + samples)
query = st.text_input("Ask a question grounded in your PDFs:", value="" if sample_q == "Write your own..." else sample_q)

if query.strip():
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
    best_idx = np.argsort(scores)[::-1][:top_k]
    best_score = float(scores[best_idx[0]])

    if best_score < min_score:
        st.error(f"🛡️ **Guardrail Triggered (Top Similarity: {best_score:.3f} < {min_score:.2f}):** This question is not covered in the indexed PDF documents.")
    else:
        top_chunk = all_chunks[best_idx[0]]
        st.success(f"**Grounded Answer (Confidence Score: {best_score:.3f}):**\n\n{top_chunk['text']}\n\n📌 **Primary Source:** `{top_chunk['source']}` · **Page {top_chunk['page']}**")
        with st.expander("🔍 View All Retrieved Context Chunks & Page Citations"):
            for rank, idx in enumerate(best_idx, start=1):
                if scores[idx] >= min_score * 0.7:
                    ch = all_chunks[idx]
                    st.markdown(f"**#{rank} · `{ch['source']}` (Page {ch['page']}) — Similarity: `{scores[idx]:.3f}`**")
                    st.info(ch["text"])
