---
theme: unnamed
layout: intro
transition: slideLeft
progress: bottom
---

# Local CPU RAG & LangGraph Application
### Building a Persistent, Multi-Turn Document Assistant on Localhost

Module 04B • LangChain Components + LangGraph StateGraph Runtime

---
layout: image
---

<div style="display: flex; justify-content: center; align-items: center;">
  <img src="resources/rag-flow.jpeg" alt="Local RAG Query and Generation Flow" style="max-height: 410px; width: auto; max-width: 100%; object-fit: contain;" />
</div>

---
layout: two-columns
---

# From Single-Turn Scripts to a Real App

Why move beyond one-off CLI scripts (`query_rag_pdf.py`)?

- **Stateless CLI Calls:** Every execution forgets previous questions
- **Cloud Dependency:** Requires external Pinecone & Groq API keys
- **Static Corpus:** No interactive way to add or delete documents at runtime

::right::

# What We Are Building Today

- **100% Local Execution:** `all-MiniLM-L6-v2` (`384d`) + `Qwen2.5-1.5B-Instruct` on CPU
- **Persistent Vector Store:** Custom `SQLiteVectorStore` with instant `doc_id` deletion
- **Stateful Multi-Turn Chat:** **LangGraph** `StateGraph` + `SqliteSaver` `checkpointer`
- **Web & Desktop UI:** Shared Flask host + PyWebView Qt desktop shell

---
layout: default
---

# Application Architecture (Top-Down Demo Flow)

1. **Frontend Layer (`index.html`, `rag.html`, `rag.js`):** Workspace hub, document upload/delete sidebar, and multi-turn chat bound to `thread_id`
2. **Web & Desktop Host (`web_app.py`, `desktop_app.py`):** Decoupled Flask server & PyWebView window registering module `Blueprint`s
3. **Module API Blueprint (`rag_routes.py`):** REST endpoints (`/api/rag/upload`, `/api/rag/documents`, `/api/rag/chat`)
4. **LangGraph Engine (`rag_engine.py`):** `RAGState` `TypedDict`, `SQLiteVectorStore`, and compiled `StateGraph` (`retrieve` $\rightarrow$ `generate`)



---
layout: image
---

<div style="display: flex; justify-content: center; align-items: center;">
  <img src="resources/rag_architecture.svg" alt="End-to-End RAG Pipeline" style="max-height: 410px; width: auto; max-width: 100%; object-fit: contain;" />
</div>

---
layout: two-columns
---

# LangChain vs. LangGraph in Our App

### LangChain (Component Layer)

- `PyPDFLoader` & `TextLoader` for multi-format ingestion
- `RecursiveCharacterTextSplitter` (`chunk_size=800`, `overlap=120`)
- `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`, `384d` CPU)
- `HuggingFacePipeline` (`Qwen/Qwen2.5-1.5B-Instruct`, CPU)

::right::

### LangGraph (Orchestration Runtime)

- **`StateGraph`:** Explicit `retrieve` $\rightarrow$ `generate` execution graph
- **`TypedDict` (`RAGState`):** Typed schema holding `messages`, `question`, `context`, `sources`, and `answer`
- **`add_messages` Reducer:** Appends each turn cleanly to state
- **`SqliteSaver` `checkpointer`:** Persists chat threads across HTTP requests

---
layout: image
---

<div style="display: flex; justify-content: center; align-items: center;">
  <img src="resources/rag_application.svg#svgView(viewBox(630,90,200,450))" alt="End-to-End RAG Pipeline" style="max-height: 410px; width: auto; max-width: 100%; object-fit: contain;" />
</div>


---
layout: default
---

# Live Coding & Execution Time

1. **Step 01:** Create `templates/index.html` & `templates/rag.html`
2. **Step 02:** Wire `src/agentic_course/web_app.py` & `desktop_app.py`
3. **Step 03:** Implement `src/agentic_course/module_04_rag/rag_routes.py`
4. **Step 04:** Build `src/agentic_course/module_04_rag/rag_engine.py`
5. **Launch:** Run `uv run course-web` or `uv run course-desktop`