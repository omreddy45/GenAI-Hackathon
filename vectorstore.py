"""
vectorstore.py — Manages ChromaDB vector store: store, search, and delete chunks.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from chromadb.config import Settings

# ── Model (runs locally on GPU if available) ──────────────────────────────────
print("🔧 Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Embedding model ready!")

# ── ChromaDB client (persistent local storage) ────────────────────────────────
chroma_client = chromadb.PersistentClient(
    path="./chroma_db",
    settings=Settings(anonymized_telemetry=False)
)

COLLECTION_NAME = "notes"


def get_collection():
    """Get or create the main notes collection."""
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}  # cosine similarity for better semantic search
    )


def store_chunks(chunks: list[dict]) -> int:
    """
    Embed and store chunks in ChromaDB.

    Args:
        chunks: Output from chunker.py

    Returns:
        Number of chunks stored
    """
    if not chunks:
        print("⚠️  No chunks to store.")
        return 0

    collection = get_collection()

    texts = [c["text"] for c in chunks]
    ids = [c["chunk_id"] for c in chunks]
    metadatas = [
        {
            "page": c["page"],
            "source_pdf": c.get("source_pdf", "unknown"),
            "word_count": c.get("word_count", 0),
            "chunk_index": c.get("chunk_index", 0)
        }
        for c in chunks
    ]

    print(f"🔢 Generating embeddings for {len(texts)} chunks...")
    embeddings = embedder.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    ).tolist()

    # Add in batches to avoid memory issues
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        collection.add(
            documents=texts[i:i+batch_size],
            embeddings=embeddings[i:i+batch_size],
            ids=ids[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size]
        )

    total = collection.count()
    print(f"✅ Stored {len(chunks)} chunks. Total in DB: {total}")
    return len(chunks)


def search(query: str, top_k: int = 5, source_pdf: str = None) -> list[dict]:
    """
    Semantic search: find the most relevant chunks for a query.

    Args:
        query:      User's question
        top_k:      Number of results to return
        source_pdf: Optional — filter by specific PDF filename

    Returns:
        List of {text, page, source_pdf, score} sorted by relevance
    """
    collection = get_collection()

    if collection.count() == 0:
        return []

    query_embedding = embedder.encode(
        [query], normalize_embeddings=True
    ).tolist()

    where_filter = {"source_pdf": source_pdf} if source_pdf else None

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        # Convert cosine distance to similarity score (0-100%)
        score = round((1 - dist) * 100, 1)
        chunks.append({
            "text": doc,
            "page": meta["page"],
            "source_pdf": meta["source_pdf"],
            "score": score
        })

    return chunks


def get_all_sources() -> list[str]:
    """Return list of all PDFs currently indexed."""
    collection = get_collection()
    if collection.count() == 0:
        return []
    results = collection.get(include=["metadatas"])
    pdfs = set(m["source_pdf"] for m in results["metadatas"])
    return sorted(pdfs)


def delete_pdf(source_pdf: str) -> int:
    """Remove all chunks from a specific PDF."""
    collection = get_collection()
    results = collection.get(where={"source_pdf": source_pdf})
    ids = results["ids"]
    if ids:
        collection.delete(ids=ids)
    print(f"🗑️  Removed {len(ids)} chunks for: {source_pdf}")
    return len(ids)


def clear_all() -> None:
    """Wipe entire vector store (use with caution)."""
    chroma_client.delete_collection(COLLECTION_NAME)
    print("🗑️  Cleared all data from vector store.")


def get_stats() -> dict:
    """Return stats about what's in the DB."""
    collection = get_collection()
    count = collection.count()
    sources = get_all_sources()
    return {
        "total_chunks": count,
        "indexed_pdfs": sources,
        "num_pdfs": len(sources)
    }


if __name__ == "__main__":
    stats = get_stats()
    print(f"\n📊 Vector Store Stats: {stats}")