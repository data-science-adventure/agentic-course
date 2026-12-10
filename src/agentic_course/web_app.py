import os
import sys
from pathlib import Path
from flask import Flask, render_template

from agentic_course.module_04_rag.rag_routes import init_rag_module, rag_bp

if getattr(sys, "frozen", False):
    template_folder = os.path.join(sys._MEIPASS, "templates")
    static_folder = os.path.join(sys._MEIPASS, "static")
    runtime_dir = Path(sys.executable).resolve().parent
else:
    # Resolves agentic-course/templates and agentic-course/static from src/agentic_course/web_app.py
    repo_root = Path(__file__).resolve().parents[2]
    template_folder = str(repo_root / "templates")
    static_folder = str(repo_root / "static")
    runtime_dir = repo_root

app = Flask(__name__, template_folder=template_folder, static_folder=static_folder)

# Initialize and register course modules
init_rag_module(runtime_dir)
app.register_blueprint(rag_bp)


# ---------------------------------------------------------------------------
# WORKSPACE HUB & UPCOMING MODULE PREVIEWS
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serves the main Agentic Course workspace hub."""
    return render_template("index.html")


@app.route("/react-visualizer")
def react_visualizer_page():
    """Serves the interactive ReAct Trace & Tool Inspector."""
    return render_template("react-visualizer.html")


@app.route("/corrective-rag")
def corrective_rag_page():
    """Serves the Coming Soon preview for the Corrective RAG (CRAG) Agent."""
    return render_template(
        "coming_soon.html",
        title="Corrective RAG (CRAG) Agent",
        badge="Module 04B • Coming Soon",
        icon="git-branch",
        description=(
            "Cyclic LangGraph StateGraph that grades retrieved chunks for relevance "
            "and routes low-scoring queries through a self-correcting rewrite loop."
        ),
        primitives="StateGraph | TypedDict | grade_node | conditional_edge | rewrite_node",
    )


@app.route("/hitl-agent")
def hitl_agent_page():
    """Serves the Coming Soon preview for the Human-in-the-Loop Approval Agent."""
    return render_template(
        "coming_soon.html",
        title="Human-in-the-Loop Approval Agent",
        badge="Module 03B • Coming Soon",
        icon="shield-check",
        description=(
            "Durable checkpointer execution with native interrupt() gates to pause, "
            "inspect state, and approve or reject sensitive tool calls."
        ),
        primitives="StateGraph | SqliteSaver checkpointer | interrupt() | Command(resume=...)",
    )


@app.route("/supervisor-studio")
def supervisor_studio_page():
    """Serves the Coming Soon preview for the Multi-Agent Supervisor Studio."""
    return render_template(
        "coming_soon.html",
        title="Multi-Agent Supervisor Studio",
        badge="Capstone • Coming Soon",
        icon="network",
        description=(
            "Supervisor StateGraph coordinating specialized Researcher, Tool Executor, "
            "and Critic nodes over a shared typed state."
        ),
        primitives="StateGraph | Supervisor Router | conditional_edge | Shared TypedDict State",
    )


def main():
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()