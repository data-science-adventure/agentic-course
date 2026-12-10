---
theme: unnamed
layout: intro
transition: slideLeft
progress: bottom
---

# Retrieval-Augmented Generation (RAG)
### Grounding LLMs in Private & Up-to-Date Knowledge

Module 04 • LangChain Components → LangGraph Agentic Orchestration

---
layout: two-columns
---

# Why Do We Need RAG?

LLMs have fundamental limitations in production:

- **Static Knowledge Cutoff:** Pretrained weights freeze at training time
- **No Private Data Access:** Cannot read internal PDFs, wikis, or records
- **Hallucinations:** Confident guesses when evidence is missing

::right::

# How RAG Solves It

- **External Knowledge Store:** Keeps documents outside model weights
- **Semantic Retrieval:** Finds relevant passages at query time
- **Grounded Generation:** Conditions the LLM on retrieved evidence with citations

---
layout: default
---

# Core Concepts Behind RAG

1. **Document Loading & Chunking:** Split long PDFs into overlapping passages (`chunk_size`, `chunk_overlap`) while preserving page metadata
2. **Dense Embeddings:** Map text into fixed-dimension vectors (`384d`) to solve the **vocabulary mismatch** problem
3. **Vector Database & Similarity:** Index vectors and metadata for fast nearest-neighbor lookup (`cosine` similarity)
4. **Prompt Augmentation & Grounded LLM:** Inject top-$k$ passages into the prompt and instruct the model to answer **only** from context
---
layout: image
image: resources/rag-flow.jpeg
---

---
layout: default
---

# End-to-End RAG Pipeline

- **Phase 1 (Offline):** Load → Chunk → Embed → Upsert into Vector DB
- **Phase 2 (Online):** Embed Query → Top-$k$ Search → Augment Prompt → Generate Cited Answer

---
layout: image
---

<div style="display: flex; justify-content: center; align-items: center;">
  <img src="resources/raq-concepts.svg" alt="End-to-End RAG Pipeline" style="max-height: 410px; width: auto; max-width: 100%; object-fit: contain;" />
</div>

---
layout: default
---

# Vector Distance & Similarity Metrics

- **Cosine Similarity:** Measures angle between vectors; invariant to chunk length
- **Euclidean ($L_2$):** Measures straight-line spatial distance
- **Dot Product:** Combines angle and vector magnitude

> Our demo locks `dimension=384` and `metric="cosine"` to match `all-MiniLM-L6-v2`.

---
layout: image
image: resources/distance.svg
---

---
layout: two-columns
---

# State of the Art in RAG (2026)

Modern production RAG goes beyond single-shot vector lookup:

- **Hybrid Search + Reranking:** Dense vectors + BM25 lexical search refined by cross-encoders
- **Contextual & Late Chunking:** Preserving document-wide context inside each chunk
- **Multimodal & Graph RAG:** Retrieving across tables, diagrams, and entity relationships

::right::

### Agentic RAG with LangGraph

- **LangChain Layer:** Loaders, splitters, embeddings, retrievers & chat models
- **LangGraph `StateGraph`:** Explicit `TypedDict` state + cyclic control flow
- **`conditional_edge`:** Grade retrieved chunks → rewrite query if weak
- **`checkpointer`:** Durable multi-turn memory & human-in-the-loop gates

---
layout: default
---

# Hands-On Demo Architecture

- **Embeddings:** `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`, `384d`)
- **Vector Store:** `Pinecone` Serverless (`aws` / `us-east-1`, `cosine`)
- **Reader LLM:** `ChatGroq` (`openai/gpt-oss-20b`, `temperature=0`)

---
layout: image
---

<div style="display: flex; justify-content: center; align-items: center;">
  <img src="resources/rag-tutorial.svg" alt="End-to-End RAG Pipeline" style="max-height: 410px; width: auto; max-width: 100%; object-fit: contain;" />
</div>

---
layout: default
---

# Demo Step 1: `create_pinecone_index.py`

Provisioning the vector index before any document is ingested:

- Enforces `EMBEDDING_DIMENSION = 384` and `metric="cosine"`
- Idempotent check via `pc.has_index(index_name)`
- Optional clean rebuild when `RESET_INDEX=true`
- Polls `describe_index(...).status["ready"]` until live

```bash
uv run m4-create-index
```

---
layout: default
---

# Demo Step 2: `load_rag_pdf.py`

Loading, chunking, and batch-upserting `rag.pdf` into Pinecone:

- `PyPDFLoader` extracts every page with `page` metadata
- `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`
- Batched `vector_store.add_documents(...)` (`BATCH_SIZE = 100`)
- Verifies total vectors via `index.describe_index_stats()`
    
```bash
uv run m4-load-pdf
```

---
layout: default
---

# Demo Step 3: `query_rag_pdf.py`

Retrieving top-$k$ passages and generating page-cited answers:

- Embeds the user question with the **exact same** `384d` encoder
- `vector_store.as_retriever(search_kwargs={"k": 4})`
- Formats `[Page N]` context into `ChatPromptTemplate`
- Invokes `prompt | llm` (`groq:openai/gpt-oss-20b`, `temperature=0`)

```bash
uv run m4-query-pdf
```

---
layout: default
---

# Live Coding & Execution Time

1. `create_pinecone_index.py` → Provision `384d` cosine index
2. `load_rag_pdf.py` → Chunk & upsert `rag.pdf`
3. `query_rag_pdf.py` → Retrieve & generate cited answers