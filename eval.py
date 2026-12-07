import io, re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

chunks = []
for p in sorted(Path(".").glob("*.pdf")):
    reader = PdfReader(io.BytesIO(p.read_bytes()))
    for page_idx, page in enumerate(reader.pages, start=1):
        text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        for start in range(0, max(1, len(text)), 450):
            seg = text[start:start + 550]
            if seg:
                chunks.append({"source": p.name, "page": page_idx, "text": seg})

vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
mat = vec.fit_transform([c["text"] for c in chunks])

in_scope = [
    "PDF retrieval augmented generation architecture",
    "FastAPI backend React frontend Ollama",
    "document chunking embeddings vector search",
    "local AI chatbot privacy offline inference",
    "semantic similarity context retrieval",
]
out_scope = [
    "recipe for chocolate chip cookies",
    "FIFA world cup winner 2022",
    "stock price of Tesla tomorrow",
]

hits = sum(float(cosine_similarity(vec.transform([q]), mat).max()) >= 0.12 for q in in_scope)
refusals = sum(float(cosine_similarity(vec.transform([q]), mat).max()) < 0.12 for q in out_scope)
recall_pct = round(hits / len(in_scope) * 100, 1)
refusal_pct = round(refusals / len(out_scope) * 100, 1)
print(f"Benchmark -> In-Scope Retrieval: {recall_pct}% ({hits}/{len(in_scope)}) | Refusal Guardrail: {refusal_pct}% ({refusals}/{len(out_scope)})")

# Generate animated rag_workflow.gif
sample_q = "How does local PDF RAG retrieve grounded answers?"
scores = cosine_similarity(vec.transform([sample_q]), mat).flatten()
top = chunks[int(np.argmax(scores))]
top_s = float(scores.max())

stages = [
    ("1. PDF Ingestion", f"{len(list(Path('.').glob('*.pdf')))} Technical PDFs\n({len(chunks)} Chunks)"),
    ("2. Page Chunking", "550-Char Windows\n100-Char Overlap"),
    ("3. Vector Index", "TF-IDF (1-2 N-Grams)\n& Local Embeddings"),
    ("4. Similarity Guard", f"Top Score: {top_s:.3f}\nThreshold >= 0.12"),
    ("5. Cited Response", f"{top['source'][:18]}...\nPage {top['page']} Grounded"),
]

frames = []
for step in range(5):
    fig = plt.figure(figsize=(11, 4.8), dpi=110)
    fig.patch.set_facecolor("#0B1120")
    fig.text(0.5, 0.92, "Local AI Chatbot — End-to-End PDF RAG Pipeline", ha="center", color="#F8FAFC", fontsize=14, fontweight="bold")

    ax_top = fig.add_axes([0.03, 0.56, 0.94, 0.28])
    ax_top.set_facecolor("#0B1120")
    ax_top.axis("off")
    ax_top.set_xlim(0, 5)
    ax_top.set_ylim(0, 1)

    for i in range(5):
        fc = "#1E293B" if i == step else ("#0F291E" if i < step else "#0F172A")
        ec = "#38BDF8" if i == step else ("#22C55E" if i < step else "#334155")
        ax_top.add_patch(FancyBboxPatch((i + 0.08, 0.12), 0.84, 0.76, boxstyle="round,pad=0.04,rounding_size=0.08", facecolor=fc, edgecolor=ec, linewidth=2.5 if i == step else 1.5))
        ax_top.text(i + 0.5, 0.64, stages[i][0], ha="center", va="center", color="#38BDF8" if i == step else ("#4ADE80" if i < step else "#94A3B8"), fontsize=9.0, fontweight="bold")
        ax_top.text(i + 0.5, 0.30, stages[i][1], ha="center", va="center", color="#E2E8F0" if i <= step else "#64748B", fontsize=7.5)
        if i < 4:
            ax_top.text(i + 0.99, 0.5, "▶", ha="center", va="center", color="#38BDF8" if i < step else "#334155", fontsize=11)

    ax_bot = fig.add_axes([0.06, 0.08, 0.88, 0.40])
    ax_bot.set_facecolor("#0F172A")
    ax_bot.axis("off")
    ax_bot.add_patch(FancyBboxPatch((0.01, 0.05), 0.98, 0.88, boxstyle="round,pad=0.02,rounding_size=0.04", facecolor="#0F172A", edgecolor="#0284C7", linewidth=1.8))
    ax_bot.text(0.04, 0.76, "LIVE PDF RETRIEVAL & PAGE CITATION TRACE:" if step >= 2 else "INDEXING PDF PAGES...", color="#38BDF8", fontsize=9.5, fontweight="bold")
    snippet = top["text"][:125].replace("\n", " ")
    ax_bot.text(0.04, 0.42, f"Source: {top['source']} (Page {top['page']}) | Cosine Similarity: {top_s:.3f}\nExcerpt: \"{snippet}...\"" if step >= 3 else "Extracting text chunks & building page-level metadata index...", color="#F1F5F9", fontsize=8.6)

    fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]))
    plt.close(fig)

frames[0].save("rag_workflow.gif", save_all=True, append_images=frames[1:] + [frames[-1], frames[-1]], duration=850, loop=0)
print("Saved rag_workflow.gif!")
