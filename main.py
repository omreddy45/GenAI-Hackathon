"""
main.py — Entry point for the Notes RAG Assistant.
"""

from ui import build_ui, CSS

if __name__ == "__main__":
    print("🚀 Starting Notes RAG Assistant...")
    print("📍 Open your browser at: http://localhost:7860")
    print("   Press Ctrl+C to stop.\n")
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False, css=CSS)