"""
chunker.py — Splits OCR text into meaningful, overlapping chunks for RAG retrieval.
"""

import re


def clean_text(text: str) -> str:
    """Basic cleanup of OCR output."""
    # Fix multiple spaces
    text = re.sub(r' +', ' ', text)
    # Fix multiple newlines
    text = re.sub(r'\n+', '\n', text)
    # Remove lone special characters (OCR artifacts)
    text = re.sub(r'(?<!\w)[^\w\s,.?!:;()\-\'\"]{2,}(?!\w)', '', text)
    return text.strip()


def split_into_sentences(text: str) -> list[str]:
    """Split text into rough sentences for smarter chunking."""
    # Split on period, newline, or common punctuation
    parts = re.split(r'(?<=[.!?])\s+|\n', text)
    return [p.strip() for p in parts if len(p.strip()) > 10]


def chunk_pages(pages_data: list[dict],
                chunk_size: int = 300,
                overlap: int = 60) -> list[dict]:
    """
    Splits OCR page data into overlapping word-based chunks.

    Args:
        pages_data: Output from ocr.py — list of {page, text, ...}
        chunk_size:  Target words per chunk
        overlap:     Words to repeat between consecutive chunks (for context continuity)

    Returns:
        List of chunks: [{chunk_id, text, page, word_count, source_pdf}, ...]
    """
    chunks = []
    chunk_index = 0

    for page in pages_data:
        raw_text = page.get("text", "").strip()
        page_num = page.get("page", 0)
        source_pdf = page.get("source_pdf", "unknown.pdf")

        if not raw_text:
            print(f"   ⚠️  Page {page_num} has no text, skipping.")
            continue

        cleaned = clean_text(raw_text)
        words = cleaned.split()

        if len(words) == 0:
            continue

        # Sliding window chunking
        start = 0
        page_chunk_count = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            if len(chunk_text) > 40:  # skip tiny meaningless chunks
                chunk_id = f"pdf_{source_pdf}_p{page_num}_c{page_chunk_count}"
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "page": page_num,
                    "word_count": len(chunk_words),
                    "source_pdf": source_pdf,
                    "chunk_index": chunk_index
                })
                chunk_index += 1
                page_chunk_count += 1

            if end == len(words):
                break
            start += chunk_size - overlap  # slide with overlap

    print(f"✅ Chunking complete: {len(chunks)} chunks from {len(pages_data)} pages")
    return chunks


def print_chunk_summary(chunks: list[dict]):
    """Debug helper — prints chunk stats."""
    pages = set(c["page"] for c in chunks)
    avg_words = sum(c["word_count"] for c in chunks) / len(chunks) if chunks else 0
    print(f"\n📊 Chunk Summary:")
    print(f"   Total chunks : {len(chunks)}")
    print(f"   Pages covered: {sorted(pages)}")
    print(f"   Avg words/chunk: {avg_words:.0f}")


if __name__ == "__main__":
    # Quick test with dummy data
    dummy_pages = [
        {"page": 1, "text": "Machine learning is a subset of artificial intelligence. "
                             "It enables systems to learn from data. Neural networks are inspired by the brain. "
                             "Deep learning uses many layers. Training requires lots of data and compute.",
         "source_pdf": "test.pdf"},
        {"page": 2, "text": "Gradient descent is the main optimization algorithm. "
                             "Loss functions measure prediction error. Backpropagation updates weights. "
                             "Overfitting happens when a model memorizes training data.",
         "source_pdf": "test.pdf"},
    ]
    chunks = chunk_pages(dummy_pages, chunk_size=30, overlap=5)
    print_chunk_summary(chunks)
    for c in chunks:
        print(f"\n[{c['chunk_id']}] {c['text'][:100]}...")