"""Streamlit chat UI for the RAG assistant.

Run: streamlit run app.py
"""

import shutil
import tempfile
from pathlib import Path

import streamlit as st

from src import config
from src.ingest import (
    SUPPORTED_EXTENSIONS, index_size, ingest_paths, list_indexed_sources, remove_indexed_source,
)
from src.rag import answer

st.set_page_config(page_title="RAG Chat Assistant", page_icon=":books:", layout="wide")

if "messages" not in st.session_state:
    # Each message: {"role": "user"|"assistant", "content": str, "sources": list}
    st.session_state.messages = []


def save_and_ingest(uploaded_files) -> int:
    if not uploaded_files:
        return 0
    validated: list[tuple[str, object]] = []
    seen_names: set[str] = set()
    for uf in uploaded_files:
        # Keep only the file name so an upload name containing a path
        # (for example from a directory upload) cannot write outside DATA_DIR.
        raw_name = uf.name
        if raw_name is not None and not isinstance(raw_name, str):
            raise ValueError(f"Invalid upload filename: {raw_name!r}")
        normalized = (raw_name or "").replace("\\", "/")
        if "\x00" in normalized or normalized.endswith(("/", "/.")):
            raise ValueError(f"Invalid upload filename: {raw_name!r}")
        safe_name = Path(normalized).name.strip()
        if not safe_name or safe_name in {".", ".."}:
            raise ValueError(f"Invalid upload filename: {raw_name!r}")
        if Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {safe_name!r}")
        lower_name = safe_name.lower()
        if lower_name in seen_names:
            raise ValueError(f"Duplicate upload filename: {safe_name!r}")
        seen_names.add(lower_name)
        validated.append((safe_name, uf))
    if not validated:
        return 0
    with tempfile.TemporaryDirectory() as staging_dir:
        staged_paths: list[Path] = []
        for safe_name, uf in validated:
            staged = Path(staging_dir) / safe_name
            staged.write_bytes(uf.getbuffer())
            staged_paths.append(staged)
        added = ingest_paths(staged_paths)
        if added == 0:
            if config.DATA_DIR.exists():
                for staged in staged_paths:
                    stale = config.DATA_DIR / staged.name
                    if stale.exists():
                        stale.unlink()
            return 0
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        for staged in staged_paths:
            shutil.copy2(staged, config.DATA_DIR / staged.name)
    return added


# --- Sidebar: document management ---
with st.sidebar:
    st.title("Documents")

    uploaded = st.file_uploader(
        "Upload documents",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Ingest uploaded files", type="primary"):
        try:
            with st.spinner("Embedding and indexing..."):
                added = save_and_ingest(uploaded)
            if added == 0:
                st.warning(f"No text chunks were extracted from {len(uploaded)} file(s).")
            else:
                st.success(f"Indexed {added} chunk(s) from {len(uploaded)} file(s).")
        except Exception as e:
            st.error(f"Ingestion failed: {e}")

    st.divider()
    try:
        n_chunks = index_size()
    except Exception:
        n_chunks = 0
    st.metric("Indexed chunks", n_chunks)

    try:
        indexed_sources = list_indexed_sources()
    except Exception as exc:
        st.error(f"Could not list indexed documents: {exc}")
        indexed_sources = {}
    if indexed_sources:
        st.subheader("Indexed documents")
        source = st.selectbox(
            "Source to remove", list(indexed_sources),
            format_func=lambda name: f"{name} ({indexed_sources[name]} chunks)",
        )
        st.caption("Removing a source clears this chat and removes its index entries only. Original files remain on disk.")
        if st.button("Remove selected source"):
            try:
                removed = remove_indexed_source(source)
                if removed:
                    st.session_state.messages = []
                st.session_state.index_notice = (
                    f"Removed {removed} chunk(s); original file unchanged." if removed
                    else "Source was already removed."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Removal failed: {exc}")
    if "index_notice" in st.session_state:
        st.success(st.session_state.pop("index_notice"))

    st.divider()
    st.subheader("Answer scope")
    restrict_sources = st.checkbox("Restrict answers to selected documents", key="restrict_sources")
    selected_sources = None
    if restrict_sources:
        selected_sources = st.multiselect(
            "Documents to search", options=list(indexed_sources), key="rag_source_names",
        )
        if not selected_sources:
            st.warning("Select at least one document to start chatting in this scope.")
    scope = tuple(sorted(selected_sources)) if selected_sources is not None else None
    if st.session_state.get("answer_scope") != scope:
        st.session_state.messages = []
        st.session_state.answer_scope = scope
        st.info("Chat cleared because the document scope changed.")
    st.caption("Changing the selected document scope starts a fresh conversation.")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "Chat via Groq API. Embeddings run locally on first ingest."
    )

# --- Main: chat ---
st.title("RAG Chat Assistant")
st.caption(
    f"Ask questions about your documents. Powered by {config.CHAT_MODEL} "
    "(Groq) + Chroma."
)

if n_chunks == 0:
    st.info("No documents indexed yet. Upload files in the sidebar to get started.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for src_doc in msg["sources"]:
                    st.markdown(f"**{src_doc['source']}**")
                    st.text(src_doc["snippet"])

def handle_chat_turn(messages: list[dict], question: str, answer_fn):
    """Run one chat turn without leaving an orphaned user message on failure."""
    cleaned = question.strip() if isinstance(question, str) else ""
    if not cleaned:
        return None
    history = [(m["role"], m["content"]) for m in messages]
    try:
        reply, source_docs = answer_fn(cleaned, history)
    except Exception as exc:
        return False, f"Something went wrong: {exc}", []
    if not isinstance(reply, str) or not reply.strip():
        return False, "Something went wrong: model returned an invalid response.", []
    sources = []
    seen = set()
    docs = source_docs if isinstance(source_docs, (list, tuple)) else []
    for doc in docs:
        raw_meta = getattr(doc, "metadata", None)
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        raw_source = meta.get("source")
        source = raw_source.strip() if isinstance(raw_source, str) and raw_source.strip() else "unknown"
        content = getattr(doc, "page_content", None)
        content_text = content if isinstance(content, str) else ""
        key = (source, content_text)
        if key in seen:
            continue
        seen.add(key)
        snippet = content_text[:400]
        if len(content_text) > 400:
            snippet += "..."
        sources.append({"source": source, "snippet": snippet})
    messages.append({"role": "user", "content": cleaned})
    messages.append({"role": "assistant", "content": reply, "sources": sources})
    return True, reply, sources


if question := st.chat_input(
    "Ask a question about your documents...",
    disabled=selected_sources is not None and not selected_sources,
):
    cleaned = question.strip()
    if not cleaned:
        st.stop()
    with st.spinner("Thinking..."):
        def answer_in_scope(question, history):
            return answer(question, history, source_names=selected_sources)

        outcome = handle_chat_turn(st.session_state.messages, cleaned, answer_in_scope)
    if outcome is None:
        st.stop()
    failed = not outcome[0]
    reply, sources = outcome[1], outcome[2]

    with st.chat_message("user"):
        st.markdown(cleaned)
    with st.chat_message("assistant"):
        if failed:
            st.error(reply)
        else:
            st.markdown(reply)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**{s['source']}**")
                    st.text(s["snippet"])
