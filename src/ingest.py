"""Load documents, split them into chunks, embed, and persist to Chroma.

Run from the project root:
    python -m src.ingest            # ingest everything in DATA_DIR
    python -m src.ingest a.pdf b.md # ingest specific files
"""

import hashlib
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config
from src.llm import get_embeddings

LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": lambda p: TextLoader(p, encoding="utf-8"),
    ".md": lambda p: TextLoader(p, encoding="utf-8"),
    ".docx": Docx2txtLoader,
}

SUPPORTED_EXTENSIONS = set(LOADERS)


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
    )


def load_documents(paths: list[Path]) -> list[Document]:
    docs: list[Document] = []
    for path in paths:
        loader_factory = LOADERS.get(path.suffix.lower())
        if loader_factory is None:
            print(f"Skipping unsupported file: {path.name}")
            continue
        loaded = loader_factory(str(path)).load()
        for doc in loaded:
            doc.metadata["source"] = path.name
        docs.extend(loaded)
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(docs)


def chunk_id(chunk: Document) -> str:
    """Stable ID for a chunk, derived from its source file and text.

    The same chunk from the same file always gets the same ID, so storing it
    again replaces the existing entry instead of adding a duplicate.
    """
    key = f"{chunk.metadata.get('source', '')}\0{chunk.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def ingest_paths(paths: list[Path]) -> int:
    """Ingest the given files into the vector store. Returns chunk count stored.

    Re-ingesting a file replaces the chunks stored for it earlier, so running
    ingest again (or uploading an edited version of a file) does not leave
    duplicate or outdated chunks in the index.
    """
    seen_names: dict[str, Path] = {}
    for p in paths:
        resolved = p.resolve()
        key = p.name.lower()
        existing = seen_names.get(key)
        if existing is not None and existing != resolved:
            raise ValueError(f"Duplicate filename across directories: {p.name!r}")
        seen_names[key] = resolved
    docs = load_documents(paths)
    if not docs:
        return 0
    chunks = split_documents(docs)

    # Identical chunks (for example the same file listed twice) share an ID.
    unique: dict[str, Document] = {}
    for chunk in chunks:
        unique.setdefault(chunk_id(chunk), chunk)

    sources = sorted({doc.metadata["source"] for doc in docs})
    if not unique:
        if index_size() == 0:
            return 0
        store = get_vector_store()
        store.delete(where={"source": {"$in": sources}})
        return 0
    store = get_vector_store()
    existing_ids = set(store.get(where={"source": {"$in": sources}}, include=[])["ids"])
    store.add_documents(list(unique.values()), ids=list(unique))
    stale_ids = sorted(existing_ids - set(unique))
    if stale_ids:
        store.delete(ids=stale_ids)
    return len(unique)


def ingest_directory() -> tuple[int, bool]:
    """Ingest every supported file in DATA_DIR. Returns (chunk_count, had_failure)."""
    paths = [
        p
        for p in sorted(config.DATA_DIR.glob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not paths:
        print(f"No supported documents found in {config.DATA_DIR}")
        return 0, False
    print(f"Ingesting {len(paths)} file(s): {', '.join(p.name for p in paths)}")
    count = 0
    failed = False
    for path in paths:
        try:
            count += ingest_paths([path])
        except Exception as exc:
            reason = exc.__cause__ or exc
            print(f"Could not read {path.name}: {reason}")
            failed = True
    return count, failed


def index_size() -> int:
    """Number of chunks currently in the vector store (0 if none)."""
    if not config.CHROMA_DIR.exists():
        return 0
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        return client.get_collection(config.COLLECTION_NAME).count()
    except Exception:
        return 0


def main() -> int:
    """CLI entry point. Returns 0 on success, 1 if any file could not be ingested."""
    args = sys.argv[1:]
    failed = False
    if args:
        count = 0
        seen_names: dict[str, str] = {}
        for arg in args:
            path = Path(arg)
            if not path.exists():
                print(f"File not found: {arg}")
                failed = True
                continue
            if not path.is_file():
                print(f"Not a file: {arg}")
                failed = True
                continue
            name_key = path.name.lower()
            if name_key in seen_names:
                print(
                    f"Skipping duplicate filename {path.name!r} ({arg}); "
                    f"conflicts with {seen_names[name_key]}"
                )
                failed = True
                continue
            seen_names[name_key] = arg
            # Ingest one file at a time so one unreadable file (for example a
            # corrupt PDF) does not stop the others or end in a traceback.
            try:
                count += ingest_paths([path])
            except Exception as exc:
                reason = exc.__cause__ or exc
                print(f"Could not read {path.name}: {reason}")
                failed = True
    else:
        count, failed = ingest_directory()
    print(f"Done. Stored {count} chunk(s). Index now holds {index_size()} chunk(s).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
