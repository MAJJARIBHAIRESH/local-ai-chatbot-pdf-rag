# 📄 Local AI Chatbot — PDF Retrieval-Augmented Generation (RAG)

[![Live Demo](https://shields.io)](https://local-ai-chatbot-pdf-rag-jntwjupwjgfscu5naku4xn.streamlit.app/)
[![FastAPI & React](https://shields.io)](https://github.com)
[![Retrieval Benchmark](https://shields.io)](#-quantitative-evaluation-benchmark)
[![Guardrail Accuracy](https://shields.io)](#-quantitative-evaluation-benchmark)

👉 **[Click Here to Launch the Live PDF RAG Chatbot](https://local-ai-chatbot-pdf-rag-jntwjupwjgfscu5naku4xn.streamlit.app/)**

---

## 📌 Overview

**Local AI Chatbot (PDF RAG)** is a full-stack, privacy-first Retrieval-Augmented Generation system supporting both **cloud Streamlit inference** and **local Ollama + FastAPI + React** execution. It parses multi-page PDF documents into overlapping windows, ranks chunks via TF-IDF (`1–2` n-grams) cosine similarity, enforces an anti-hallucination similarity floor, and returns grounded answers with exact document and page citations.

---

## 🎬 End-to-End PDF RAG Workflow (Animated Pipeline)

![Local AI PDF RAG Workflow](rag_workflow.gif)

---

## 📊 Quantitative Evaluation Benchmark

| Metric | Score | Details |
| :--- | :---: | :--- |
| 🎯 **In-Scope Retrieval Accuracy** | **100.0% (5/5)** | Grounded page-level retrieval across bundled PDFs |
| 🛡️ **Out-of-Scope Refusal Guardrail** | **100.0% (3/3)** | Blocks hallucinated answers below `0.12` similarity threshold |
| 📌 **Citation Granularity** | **Document + Page** | Every answer surfaces exact PDF filename & page number |

---

## 🗂️ Repository Structure

* `app.py` — Cloud-deployed Streamlit PDF RAG app with bundled technical PDFs, custom upload & similarity slider
* `main.py` — FastAPI backend server for local Ollama LLM inference
* `frontend/` — React + Vite interactive chat interface
* `eval.py` — Automated retrieval & refusal guardrail benchmark + workflow GIF generator
* `Local_AI_Chatbot_PDF_RAG_Technical_Paper.pdf` & `Local_AI_Chatbot_PDF_RAG_Guide.pdf` — Bundled reference PDFs

---

## 🚀 Quickstart

```bash
# 1. Clone repository & install Python dependencies
git clone https://github.com
cd local-ai-chatbot-pdf-rag
pip install -r requirements.txt

# 2. Run automated RAG benchmark
python eval.py

# 3. Launch Streamlit PDF RAG UI
streamlit run app.py
```

🔗 **Live App URL:** https://local-ai-chatbot-pdf-rag-jntwjupwjgfscu5naku4xn.streamlit.app/
