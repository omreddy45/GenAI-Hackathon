"""
llm.py — Local LLM answer generation using Ollama + Mistral 7B.
All inference runs on your machine — zero internet required after setup.
"""

import ollama
import time

MODEL = "mistral"  # Change to "llama3" or "phi3" if preferred

SYSTEM_PROMPT = """You are a precise study assistant that ONLY answers questions based on the provided notes.

STRICT RULES:
1. Answer ONLY from the notes provided — never use outside knowledge.
2. If the answer is not in the notes, respond exactly: "I don't have enough information in the notes to answer this."
3. Be concise and factual. Do not speculate or add extra context.
4. Always refer to specific details from the notes when answering.
5. Never make up facts, definitions, or examples not present in the notes."""


def build_prompt(question: str, context_chunks: list[dict],
                 chat_history: list[tuple] = None) -> list[dict]:
    """
    Build the message list for Ollama chat API.

    Args:
        question:      Current user question
        context_chunks: Retrieved chunks from vector store
        chat_history:  List of (question, answer) tuples for memory

    Returns:
        messages list for ollama.chat()
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Add conversation history (last 4 exchanges for memory)
    if chat_history:
        for past_q, past_a in chat_history[-4:]:
            messages.append({"role": "user", "content": past_q})
            messages.append({"role": "assistant", "content": past_a})

    # Build context block from retrieved chunks
    if context_chunks:
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            source = f"[Page {chunk['page']} | {chunk['source_pdf']} | Relevance: {chunk['score']}%]"
            context_parts.append(f"{source}\n{chunk['text']}")
        context_block = "\n\n---\n\n".join(context_parts)

        user_message = f"""NOTES (use ONLY these to answer):
{context_block}

QUESTION: {question}"""
    else:
        user_message = f"""No relevant notes were found.

QUESTION: {question}

Since no relevant notes were found, respond: "I don't have enough information in the notes to answer this." """

    messages.append({"role": "user", "content": user_message})
    return messages


def generate_answer(question: str,
                    context_chunks: list[dict],
                    chat_history: list[tuple] = None) -> dict:
    """
    Generate an answer using the local LLM.

    Args:
        question:       User's question
        context_chunks: Retrieved chunks from vectorstore.search()
        chat_history:   Previous (question, answer) pairs

    Returns:
        {answer, sources, confidence, time_taken}
    """
    start = time.time()

    # If no relevant chunks found, skip LLM
    if not context_chunks:
        return {
            "answer": "I don't have enough information in the notes to answer this.",
            "sources": [],
            "confidence": 0,
            "time_taken": 0
        }

    # Filter out very low-confidence chunks (below 10% similarity)
    good_chunks = [c for c in context_chunks if c["score"] >= 10]
    if not good_chunks:
        return {
            "answer": "I don't have enough information in the notes to answer this.",
            "sources": [],
            "confidence": 0,
            "time_taken": 0
        }

    messages = build_prompt(question, good_chunks, chat_history)

    try:
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            options={
                "temperature": 0.1,    # Low temp = more factual, less creative
                "top_p": 0.9,
                "num_ctx": 4096
            }
        )
        answer = response["message"]["content"].strip()
    except Exception as e:
        answer = f"❌ LLM error: {str(e)}\nMake sure Ollama is running: `ollama serve`"

    # Build source list (deduplicated)
    seen = set()
    sources = []
    for c in good_chunks:
        key = (c["page"], c["source_pdf"])
        if key not in seen:
            seen.add(key)
            sources.append({
                "page": c["page"],
                "source_pdf": c["source_pdf"],
                "score": c["score"]
            })

    # Overall confidence = average of top chunk scores
    confidence = round(sum(c["score"] for c in good_chunks) / len(good_chunks), 1)

    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
        "time_taken": round(time.time() - start, 2)
    }


def check_ollama() -> bool:
    """Check if Ollama is running and model is available."""
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=3)
        if response.status_code == 200:
            models = response.json().get("models", [])
            available = [m["name"] for m in models]
            if not any(MODEL in m for m in available):
                print(f"⚠️  Model '{MODEL}' not pulled yet. Run: ollama pull {MODEL}")
                return False
            print(f"✅ Ollama running with model: {MODEL}")
            return True
    except Exception:
        print("⚠️  Ollama not reachable, but continuing anyway...")
    return False


if __name__ == "__main__":
    print("🔍 Checking Ollama...")
    if check_ollama():
        print("✅ Ollama is ready!")
        # Quick test
        test_chunks = [{"text": "Photosynthesis converts sunlight into glucose using chlorophyll.",
                        "page": 1, "source_pdf": "biology.pdf", "score": 85.0}]
        result = generate_answer("What is photosynthesis?", test_chunks)
        print(f"\nAnswer: {result['answer']}")
        print(f"Sources: {result['sources']}")
        print(f"Confidence: {result['confidence']}%")