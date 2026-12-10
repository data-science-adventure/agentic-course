document.addEventListener("DOMContentLoaded", () => {
  if (window.lucide && typeof window.lucide.createIcons === "function") {
    window.lucide.createIcons();
  }

  const uploadInput = document.getElementById("doc-upload-input");
  const uploadStatus = document.getElementById("upload-status");
  const documentsList = document.getElementById("documents-list");
  const docCountBadge = document.getElementById("doc-count-badge");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const chatMessages = document.getElementById("chat-messages");
  const sendBtn = document.getElementById("send-btn");
  const newChatBtn = document.getElementById("new-chat-btn");
  const threadIdLabel = document.getElementById("thread-id-label");

  // Unique thread_id bound to LangGraph's SqliteSaver checkpointer
  let threadId = "rag-" + Math.random().toString(36).substring(2, 9);
  threadIdLabel.textContent = threadId;

  function showStatus(message, isError = false) {
    uploadStatus.textContent = message;
    uploadStatus.className = `text-xs font-semibold px-3 py-2 rounded-lg ${
      isError
        ? "bg-rose-50 text-rose-700 border border-rose-200"
        : "bg-emerald-50 text-emerald-700 border border-emerald-200"
    }`;
    uploadStatus.classList.remove("hidden");
  }

  async function refreshDocuments() {
    try {
      const res = await fetch("/api/rag/documents");
      const data = await res.json();
      if (!data.success) return;

      const docs = data.documents || [];
      docCountBadge.textContent = String(docs.length);
      documentsList.innerHTML = "";

      if (docs.length === 0) {
        const emptyNote = document.createElement("p");
        emptyNote.className = "text-xs text-slate-400 italic py-2";
        emptyNote.textContent = "No documents indexed yet.";
        documentsList.appendChild(emptyNote);
        return;
      }

      docs.forEach((doc) => {
        const item = document.createElement("div");
        item.className =
          "flex items-center justify-between p-2.5 bg-slate-50 border border-slate-200 rounded-xl gap-2";

        const metaDiv = document.createElement("div");
        metaDiv.className = "min-w-0 flex-1";

        const titleP = document.createElement("p");
        titleP.className = "text-xs font-bold text-slate-800 truncate";
        titleP.title = doc.filename;
        titleP.textContent = doc.filename;

        const subP = document.createElement("p");
        subP.className = "text-[11px] text-slate-500";
        subP.textContent = `${doc.chunks} chunks • ID: ${doc.doc_id}`;

        metaDiv.appendChild(titleP);
        metaDiv.appendChild(subP);

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className =
          "p-1.5 text-slate-400 hover:text-rose-600 hover:bg-rose-50 rounded-lg transition-colors";
        delBtn.title = "Delete document";
        delBtn.innerHTML = `<i data-lucide="trash-2" class="w-4 h-4"></i>`;
        delBtn.addEventListener("click", async () => {
          delBtn.disabled = true;
          try {
            const delRes = await fetch(`/api/rag/documents/${encodeURIComponent(doc.doc_id)}`, {
              method: "DELETE",
            });
            const delData = await delRes.json();
            if (delData.success) {
              showStatus(`Deleted "${doc.filename}" (${doc.doc_id}) from vector store.`);
              await refreshDocuments();
            } else {
              showStatus(delData.error || "Failed to delete document.", true);
            }
          } catch (err) {
            showStatus("Network error while deleting document.", true);
          }
        });

        item.appendChild(metaDiv);
        item.appendChild(delBtn);
        documentsList.appendChild(item);
      });

      if (window.lucide && typeof window.lucide.createIcons === "function") {
        window.lucide.createIcons();
      }
    } catch (err) {
      console.error("Failed to fetch documents:", err);
    }
  }

  uploadInput.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    showStatus(`Embedding "${file.name}" with all-MiniLM-L6-v2...`);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/rag/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (data.success) {
        showStatus(
          `Indexed "${data.document.filename}" (${data.document.chunks} chunks).`
        );
        await refreshDocuments();
      } else {
        showStatus(data.error || "Upload failed.", true);
      }
    } catch (err) {
      showStatus("Network error during document upload.", true);
    } finally {
      uploadInput.value = "";
    }
  });

  function appendMessage(role, text, sources = []) {
    const wrapper = document.createElement("div");
    wrapper.className = role === "user" ? "flex justify-end" : "flex justify-start";

    const bubble = document.createElement("div");
    bubble.className =
      role === "user"
        ? "max-w-2xl bg-emerald-600 text-white px-4 py-3 rounded-2xl rounded-br-sm text-sm shadow-xs whitespace-pre-wrap"
        : "max-w-3xl bg-white border border-slate-200 text-slate-800 px-5 py-4 rounded-2xl rounded-bl-sm text-sm shadow-xs space-y-3";

    const contentDiv = document.createElement("div");
    contentDiv.className = "whitespace-pre-wrap leading-relaxed";
    contentDiv.textContent = text;
    bubble.appendChild(contentDiv);

    if (role === "assistant" && Array.isArray(sources) && sources.length > 0) {
      const srcBox = document.createElement("div");
      srcBox.className = "pt-2.5 border-t border-slate-100 space-y-1.5";

      const headerP = document.createElement("p");
      headerP.className = "text-[11px] font-bold uppercase tracking-wider text-slate-400";
      headerP.textContent = "Retrieved Context Chunks";
      srcBox.appendChild(headerP);

      sources.forEach((src) => {
        const badge = document.createElement("div");
        badge.className =
          "text-[11px] bg-slate-50 border border-slate-200/80 rounded-lg px-2.5 py-1.5 text-slate-600";

        const titleSpan = document.createElement("span");
        titleSpan.className = "font-bold text-emerald-700";
        titleSpan.textContent = `${src.filename} (Page ${src.page})`;

        const scoreSpan = document.createElement("span");
        scoreSpan.textContent = ` — cosine score: ${src.score}`;

        const snippetSpan = document.createElement("span");
        snippetSpan.className = "block text-slate-400 mt-0.5";
        snippetSpan.textContent = src.snippet;

        badge.appendChild(titleSpan);
        badge.appendChild(scoreSpan);
        badge.appendChild(snippetSpan);
        srcBox.appendChild(badge);
      });

      bubble.appendChild(srcBox);
    }

    wrapper.appendChild(bubble);
    chatMessages.appendChild(wrapper);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return bubble;
  }

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = chatInput.value.trim();
    if (!question) return;

    appendMessage("user", question);
    chatInput.value = "";
    sendBtn.disabled = true;
    chatInput.disabled = true;

    const thinkingBubble = appendMessage(
      "assistant",
      "Searching vector store & generating grounded answer on CPU..."
    );

    try {
      const res = await fetch("/api/rag/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, thread_id: threadId }),
      });
      const data = await res.json();
      thinkingBubble.parentElement.remove();

      if (data.success) {
        appendMessage("assistant", data.answer, data.sources);
      } else {
        appendMessage("assistant", `Error: ${data.error || "Unknown error"}`);
      }
    } catch (err) {
      thinkingBubble.parentElement.remove();
      appendMessage("assistant", "Network error: could not reach Flask backend.");
    } finally {
      sendBtn.disabled = false;
      chatInput.disabled = false;
      chatInput.focus();
    }
  });

  newChatBtn.addEventListener("click", () => {
    threadId = "rag-" + Math.random().toString(36).substring(2, 9);
    threadIdLabel.textContent = threadId;
    chatMessages.innerHTML = "";
    appendMessage(
      "assistant",
      "Started a fresh conversation thread. All indexed documents remain available."
    );
  });

  refreshDocuments();
});