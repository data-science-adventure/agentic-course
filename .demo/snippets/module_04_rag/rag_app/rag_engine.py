import json
import sqlite3
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

import numpy as np
import torch
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_CPU_LLM_ID = "Qwen/Qwen2.5-1.5B-Instruct"


class RAGState(TypedDict):
    """Explicit typed global state passed across LangGraph nodes."""
    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    context: str
    sources: list[dict]
    answer: str


class SQLiteVectorStore:
    """
    Lightweight, persistent local vector database backed by SQLite + NumPy cosine similarity.
    Supports instant document listing, addition, and deletion by doc_id.
    """

    def __init__(self, db_path: Path, embeddings: HuggingFaceEmbeddings):
        self.db_path = db_path
        self.embeddings = embeddings
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_doc_id ON document_chunks(doc_id)"
            )

    def add_documents(self, chunks: list[Document], doc_id: str, filename: str) -> int:
        if not chunks:
            return 0
        texts = [c.page_content for c in chunks]
        vectors = self.embeddings.embed_documents(texts)

        rows = []
        for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
            arr = np.asarray(vec, dtype=np.float32)
            page_num = int(chunk.metadata.get("page", 0)) + 1 if "page" in chunk.metadata else 1
            rows.append(
                (
                    str(uuid.uuid4()),
                    doc_id,
                    filename,
                    page_num,
                    idx,
                    chunk.page_content,
                    arr.tobytes(),
                )
            )

        with self.conn:
            self.conn.executemany(
                """
                INSERT INTO document_chunks
                (chunk_id, doc_id, filename, page, chunk_index, content, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def similarity_search(self, query: str, k: int = 4) -> list[dict]:
        cursor = self.conn.execute(
            "SELECT doc_id, filename, page, content, embedding FROM document_chunks"
        )
        rows = cursor.fetchall()
        if not rows:
            return []

        q_vec = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        q_norm = np.linalg.norm(q_vec) + 1e-10

        scored: list[dict] = []
        for doc_id, filename, page, content, blob in rows:
            d_vec = np.frombuffer(blob, dtype=np.float32)
            d_norm = np.linalg.norm(d_vec) + 1e-10
            cosine_sim = float(np.dot(q_vec, d_vec) / (q_norm * d_norm))
            scored.append(
                {
                    "doc_id": doc_id,
                    "filename": filename,
                    "page": page,
                    "content": content,
                    "score": round(cosine_sim, 3),
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:k]

    def list_documents(self) -> list[dict]:
        cursor = self.conn.execute(
            """
            SELECT doc_id, filename, COUNT(*) as chunk_count
            FROM document_chunks
            GROUP BY doc_id, filename
            ORDER BY ROWID DESC
            """
        )
        return [
            {"doc_id": row[0], "filename": row[1], "chunks": row[2]}
            for row in cursor.fetchall()
        ]

    def delete_document(self, doc_id: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))


class LocalRAGEngine:
    """Combines LangChain loaders/splitters/embeddings with a LangGraph StateGraph."""

    def __init__(self, data_dir: str | Path = "rag_data"):
        self.base_dir = Path(data_dir).resolve()
        self.uploads_dir = self.base_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

        # 1. Local 384d CPU Bi-Encoder
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_ID,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # 2. Local SQLite Vector Database
        self.vector_store = SQLiteVectorStore(
            db_path=self.base_dir / "vector_store.sqlite",
            embeddings=self.embeddings,
        )

        # Lazy-loaded CPU LLM so Flask/PyWebView starts immediately
        self._llm: HuggingFacePipeline | None = None

        # 3. Compile LangGraph StateGraph with SQLite Checkpointer
        cp_conn = sqlite3.connect(
            str(self.base_dir / "chat_checkpoints.sqlite"), check_same_thread=False
        )
        self.checkpointer = SqliteSaver(cp_conn)
        self.graph = self._build_graph()

    def _get_llm(self) -> HuggingFacePipeline:
        if self._llm is None:
            tokenizer = AutoTokenizer.from_pretrained(LOCAL_CPU_LLM_ID)
            model = AutoModelForCausalLM.from_pretrained(
                LOCAL_CPU_LLM_ID,
                torch_dtype=torch.float32,
                device_map="cpu",
                low_cpu_mem_usage=True,
            )
            gen_pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=384,
                do_sample=False,
                return_full_text=False,
            )
            self._llm = HuggingFacePipeline(pipeline=gen_pipe)
        return self._llm

    def _build_graph(self):
        def retrieve_node(state: RAGState) -> dict:
            hits = self.vector_store.similarity_search(state["question"], k=4)
            if not hits:
                return {"context": "", "sources": []}

            context_parts = [
                f"[{h['filename']} | Page {h['page']}]\n{h['content']}" for h in hits
            ]
            sources = [
                {
                    "filename": h["filename"],
                    "page": h["page"],
                    "score": h["score"],
                    "snippet": h["content"][:180] + "...",
                }
                for h in hits
            ]
            return {
                "context": "\n\n---\n\n".join(context_parts),
                "sources": sources,
            }

        def generate_node(state: RAGState) -> dict:
            if not state["context"].strip():
                msg = (
                    "No documents are indexed yet, or no relevant passages were found. "
                    "Please upload a PDF, TXT, or Markdown file first."
                )
                return {
                    "answer": msg,
                    "messages": [
                        HumanMessage(content=state["question"]),
                        AIMessage(content=msg),
                    ],
                }

            history_slice = state.get("messages", [])[-6:]
            history_str = "\n".join(
                f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
                for m in history_slice
            )

            prompt = (
                "<|im_start|>system\n"
                "You are a grounded RAG assistant. Answer the user's question using ONLY "
                "the retrieved context below. Cite the document name and page number. "
                "If the answer is not present in the context, state that clearly.<|im_end|>\n"
                "<|im_start|>user\n"
                f"Conversation History:\n{history_str or 'None'}\n\n"
                f"Retrieved Context:\n{state['context']}\n\n"
                f"Question: {state['question']}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )

            llm = self._get_llm()
            answer_text = llm.invoke(prompt).strip()
            return {
                "answer": answer_text,
                "messages": [
                    HumanMessage(content=state["question"]),
                    AIMessage(content=answer_text),
                ],
            }

        builder = StateGraph(RAGState)
        builder.add_node("retrieve", retrieve_node)
        builder.add_node("generate", generate_node)
        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "generate")
        builder.add_edge("generate", END)
        return builder.compile(checkpointer=self.checkpointer)

    def add_document(self, file_path: str, original_filename: str) -> dict:
        ext = Path(file_path).suffix.lower()
        if ext == ".pdf":
            raw_docs = PyPDFLoader(file_path).load()
        elif ext in {".txt", ".md", ".csv", ".json", ".py", ".lark"}:
            raw_docs = TextLoader(file_path, encoding="utf-8").load()
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=120,
            add_start_index=True,
        )
        chunks = splitter.split_documents(raw_docs)
        doc_id = str(uuid.uuid4())[:8]
        count = self.vector_store.add_documents(chunks, doc_id=doc_id, filename=original_filename)
        return {"doc_id": doc_id, "filename": original_filename, "chunks": count}

    def list_documents(self) -> list[dict]:
        return self.vector_store.list_documents()

    def delete_document(self, doc_id: str) -> None:
        self.vector_store.delete_document(doc_id)

    def chat(self, question: str, thread_id: str = "default") -> dict:
        result = self.graph.invoke(
            {"question": question},
            config={"configurable": {"thread_id": thread_id}},
        )
        return {"answer": result["answer"], "sources": result.get("sources", [])}