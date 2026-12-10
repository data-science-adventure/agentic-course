
# 🦜 Agentic AI Course: LangChain & LangGraph Masterclass

A hands-on, module-based course for building production-ready AI agents and retrieval pipelines using **LangChain** and **LangGraph**, powered by modern tool-calling architectures, vector retrieval, and local/cloud LLMs.

## 📂 Project Architecture

The course is organized into structured modules within the `src/` directory. Each lesson includes CLI entry points managed via `uv`.

```shell
agentic-course
├── agent_output
│   ├── multi_tool_agent_messages.json
│   └── shopping_state_graph_messages.json
├── blackboard.excalidraw
├── build.sh
├── desktop.spec
├── llms.excalidraw
├── pyproject.toml
├── rag_data
│   ├── chat_checkpoints.sqlite
│   ├── uploads
│   └── vector_store.sqlite
├── rag.pdf
├── README.md
├── resources
│   ├── distance.svg
│   ├── rag-flow.jpeg
│   ├── rag-flow.svg
│   ├── rag-tutorial.svg
│   └── raq-concepts.svg
├── src
│   └── agentic_course
│       ├── __init__.py
│       ├── main.py
│       ├── web_app.py
│       ├── desktop_app.py
│       ├── module_01_basics
│       │   ├── __init__.py
│       │   └── llm_intro.py
│       ├── module_02_tools
│       │   ├── __init__.py
│       │   ├── multi_tool_agent.py
│       │   └── simple_tools.py
│       ├── module_03_langgraph
│       │   ├── __init__.py
│       │   └── shopping_state_graph.py
│       ├── module_04_rag
│       │   ├── __init__.py
│       │   ├── create_pinecone_index.py
│       │   ├── load_rag_pdf.py
│       │   ├── query_rag_pdf.py
│       │   ├── rag_engine.py
│       │   └── rag_routes.py
│       └── utils
│           └── save_message_to_json.py
├── static
│   └── js
│       └── rag.js
├── templates
│   ├── coming_soon.html
│   ├── index.html
│   ├── rag.html
│   └── react-visualizer.html
└── uv.lock
```


## 🛠️ Core Concepts Covered

### Module 01: Foundations & LCEL

- **LangChain Expression Language (LCEL)**: Building modular chains using `PromptTemplate | LLM | OutputParser`.
- **Local Hugging Face Pipelines**: Running lightweight models like `gpt2` without external API dependencies.
- **LangSmith Telemetry**: Automatic tracing of chain execution via environment variables.

### Module 02: Tool Integration & Modern Agents

- **`@tool` Decorator**: Converting standard Python functions into LLM-understandable tools.
- **`create_agent` Factory**: Assembling tool-calling agents backed by standard graph execution loops.
- **Docstring Engineering**: Writing type-annotated docstrings that LLMs use to infer _when_ and _how_ to invoke custom tools.
- **Compound Queries**: Multi-tool execution in a single reasoning pass.

### Module 03: LangGraph & Orchestration Foundations

- **Model Swapping & Tool Binding**: Using `init_chat_model` with `ChatGroq` (`groq:...`) and `.bind_tools(...)` for tool-driven workflows.
- **Cyclic Control Flow & State**: Comparing iterative tool-calling loops against explicit **LangGraph** **`StateGraph`** orchestration, **node**s, **conditional_edge**s, and **checkpointer**s.

### Module 04: Retrieval-Augmented Generation (RAG) & Pinecone


- **Pinecone Serverless RAG Pipeline (`create_pinecone_index.py`, `load_rag_pdf.py`, `query_rag_pdf.py`)**:
    - Provisioning a Pinecone index with explicit `dimension` and `metric` (`cosine`) aligned to your embedding model (`384` dims for `sentence-transformers/all-MiniLM-L6-v2`, or `1536` dims for `text-embedding-3-small`).
    - Loading PDFs with `PyPDFLoader`, chunking with `RecursiveCharacterTextSplitter`, upserting via `PineconeVectorStore`, and querying with `.as_retriever(...)` + `ChatGroq`.
- **Additional Project — Local CPU RAG & LangGraph Application (`rag_engine.py`, `rag_routes.py`, `rag.html`, `rag.js`)**:
    - **Local Embeddings & SQLite Vector Store (`SQLiteVectorStore`)**: Generates `384d` normalized embeddings on CPU via `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`) and stores chunks + vectors in `rag_data/vector_store.sqlite` with document upload, listing, and deletion by `doc_id`.
    - **Stateful LangGraph Retrieval & Generation (`LocalRAGEngine`)**: Orchestrates a `StateGraph` (`RAGState` `TypedDict` with `retrieve` and `generate` `node`s) backed by `SqliteSaver` (`checkpointer`) in `rag_data/chat_checkpoints.sqlite` for multi-turn grounded Q&A with source/page citations using a local CPU Hugging Face causal LM (`Qwen/Qwen2.5-1.5B-Instruct`).
    - **Shared Web & Desktop Shell (`web_app.py`, `desktop_app.py`, `index.html`)**: Exposes the workspace hub (`/`), `/rag` blueprint routes, and PyWebView desktop window so future agent modules can plug in cleanly.


### Utilities: State Inspection

- **`save_messages_to_json`**: Serializing runtime message histories (`HumanMessage`, `AIMessage`, `ToolMessage`) into JSON files under `agent_output/` for debugging.

## 🚀 Getting Started with `uv`

### 1. Environment Setup

Clone the repository and sync project dependencies using `uv`:

```shell
uv sync
```

Set up your `.env` file in the root directory:

```shell
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key
GROQ_API_KEY=your_groq_key
PINECONE_API_KEY=your_pinecone_key
INDEX_NAME=your_pinecone_index_name
```

## 🏃 Running Lessons

You can run lessons using either the **interactive menu** or direct **CLI script commands**.

### Option A: Interactive Menu (Recommended)

Run the dynamic lesson selector:

```shell
uv run show-modules
```

### Option B: Direct CLI Execution

Execute specific lesson scripts directly:

```shell
# Run Module 01: Hello World LCEL Demo
uv run m1-intro

# Run Module 02: Custom Tools Agent
uv run m2-tools

# Run Module 02: Multi-Tool Agent Execution
uv run m2-multi-tool

# Run Module 03: Shopping Workflow
uv run m3-shopping

# Run Module 04: Create / Reset Pinecone Index
uv run m4-create-index

# Run Module 04: Load and Split PDF into Pinecone
uv run m4-load-pdf

# Run Module 04: Query Indexed PDF with ChatGroq
uv run m4-query-pdf
```

### Option C: Web & Desktop Workspace

```shell
# Launch Flask web workspace
uv run course-web

# Launch PyWebView desktop workspace
uv run course-desktop
```

## 💡 Best Practices for Custom Tools & RAG

1. **Explicit Docstrings & Type Hints**: Clear docstrings and explicit type annotations (e.g., `product: str`, `k: int = 4`) give models and callers unambiguous contracts.
2. **Embedding Dimension Lockstep**: Always match the Pinecone index `dimension` to your embedding model's output size to avoid `400` dimension errors.
3. **Structured Returns & Grounded Context**: Return clear text/JSON from tools and format retrieved passages with source/page metadata so generation stays grounded.