"""Load documents, split them into chunks, embed, and persist to Chroma.

Run from the project root:
    python -m src.ingest            # ingest everything in DATA_DIR
    python -m src.ingest a.pdf b.md # ingest specific files
    python -m src.ingest --list        # list indexed sources
    python -m src.ingest --remove a.pdf # remove a source from the index
"""

import hashlib
import sys
from contextlib import contextmanager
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
    sources = sorted({p.name for p in paths if p.suffix.lower() in SUPPORTED_EXTENSIONS})
    if not sources:
        return 0
    docs = load_documents(paths)
    chunks = split_documents(docs) if docs else []

    # Identical chunks (for example the same file listed twice) share an ID.
    unique: dict[str, Document] = {}
    for chunk in chunks:
        unique.setdefault(chunk_id(chunk), chunk)

    if not unique:
        with _existing_collection() as collection:
            if collection is None:
                return 0
            ids = collection.get(where={"source": {"$in": sources}}, include=[])["ids"]
            for offset in range(0, len(ids), 1000):
                collection.delete(ids=ids[offset:offset + 1000])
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
    try:
        with _existing_collection() as collection:
            return 0 if collection is None else collection.count()
    except Exception:
        return 0


@contextmanager
def _existing_collection():
    """Open the index without creating a collection or loading an embedding model."""
    if not config.CHROMA_DIR.exists():
        yield None
        return
    import chromadb

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        names = [getattr(collection, "name", collection) for collection in client.list_collections()]
        if config.COLLECTION_NAME not in names:
            yield None
        else:
            yield client.get_collection(config.COLLECTION_NAME, embedding_function=None)
    finally:
        if hasattr(client, "close"):
            client.close()


def list_indexed_sources() -> dict[str, int]:
    """Return indexed source names and their chunk counts, sorted by source name."""
    with _existing_collection() as collection:
        if collection is None:
            return {}
        counts: dict[str, int] = {}
        offset = 0
        while True:
            batch = collection.get(limit=1000, offset=offset, include=["metadatas"])
            metadata = batch["metadatas"] or []
            for item in metadata:
                source = item.get("source") if item else None
                if isinstance(source, str) and source:
                    counts[source] = counts.get(source, 0) + 1
            size = len(batch["ids"])
            if size < 1000:
                break
            offset += size
        return dict(sorted(counts.items()))


def remove_indexed_source(source: str) -> int:
    """Remove only chunks with the exact source name; leave source files untouched."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Provide an exact indexed source name.")
    with _existing_collection() as collection:
        if collection is None:
            return 0
        ids = collection.get(where={"source": source}, include=[])["ids"]
        for offset in range(0, len(ids), 1000):
            collection.delete(ids=ids[offset:offset + 1000])
        return len(ids)


def main() -> int:
    """CLI entry point. Returns 0 on success, 1 if any file could not be ingested."""
    args = sys.argv[1:]
    if args and args[0] in {"--list", "--remove"}:
        if args == ["--list"]:
            try:
                sources = list_indexed_sources()
                for source, count in sources.items():
                    print(f"{source}\t{count} chunk(s)")
                if not sources:
                    print("No indexed documents.")
                return 0
            except Exception as exc:
                print(f"Could not list indexed documents: {exc}")
                return 1
        if len(args) == 2 and args[0] == "--remove":
            try:
                removed = remove_indexed_source(args[1])
                if not removed:
                    print(f"Indexed source not found: {args[1]}")
                    return 1
                print(f"Removed {removed} chunk(s) from {args[1]}; source file unchanged.")
                return 0
            except Exception as exc:
                print(f"Could not remove indexed source: {exc}")
                return 1
        print("Usage: python -m src.ingest --list | --remove SOURCE")
        return 1
    failed = False
    if args:
        count = 0
        seen_names: dict[str, tuple[str, Path]] = {}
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
            resolved = path.resolve()
            if name_key in seen_names:
                prev_arg, prev_resolved = seen_names[name_key]
                if prev_resolved == resolved:
                    continue
                print(
                    f"Skipping duplicate filename {path.name!r} ({arg}); "
                    f"conflicts with {prev_arg}"
                )
                failed = True
                continue
            seen_names[name_key] = (arg, resolved)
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
