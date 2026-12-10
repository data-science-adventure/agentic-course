from pathlib import Path
from flask import Blueprint, jsonify, render_template, request
from werkzeug.utils import secure_filename

from agentic_course.module_04_rag.rag_engine import LocalRAGEngine

rag_bp = Blueprint("rag", __name__)
_rag_engine: LocalRAGEngine | None = None


def init_rag_module(runtime_dir: Path) -> None:
    """Initializes Module 04's LocalRAGEngine (LangGraph StateGraph + SqliteSaver checkpointer)."""
    global _rag_engine
    _rag_engine = LocalRAGEngine(data_dir=runtime_dir / "rag_data")


def get_engine() -> LocalRAGEngine:
    if _rag_engine is None:
        raise RuntimeError("LocalRAGEngine is not initialized. Call init_rag_module() first.")
    return _rag_engine


@rag_bp.route("/rag")
def rag_page():
    """Serves the live Local CPU RAG Application."""
    return render_template("rag.html")


@rag_bp.route("/api/rag/documents", methods=["GET"])
def list_documents():
    return jsonify({"success": True, "documents": get_engine().list_documents()})


@rag_bp.route("/api/rag/upload", methods=["POST"])
def upload_document():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded."}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"success": False, "error": "Empty filename."}), 400

    engine = get_engine()
    safe_name = secure_filename(file.filename)
    dest_path = engine.uploads_dir / safe_name
    file.save(str(dest_path))

    try:
        doc = engine.add_document(str(dest_path), original_filename=file.filename)
        return jsonify({"success": True, "document": doc})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@rag_bp.route("/api/rag/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id: str):
    get_engine().delete_document(doc_id)
    return jsonify({"success": True, "deleted": doc_id})


@rag_bp.route("/api/rag/chat", methods=["POST"])
def chat_with_docs():
    payload = request.get_json() or {}
    question = payload.get("question", "").strip()
    thread_id = payload.get("thread_id", "default").strip()
    if not question:
        return jsonify({"success": False, "error": "Question cannot be empty."}), 400

    try:
        reply = get_engine().chat(question=question, thread_id=thread_id)
        return jsonify({"success": True, **reply})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500