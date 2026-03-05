"""
app.py — Streamlit UI for the Handwritten Notes RAG Assistant.
Run with: streamlit run app.py
"""

import streamlit as st
import os
import base64
import tempfile
import fitz  # PyMuPDF
from ocr import ocr_pdf
from chunker import chunk_pages
from vectorstore import store_chunks, search, get_stats, clear_all
from llm import generate_answer, check_ollama
from report import generate_report

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Notes RAG",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&family=Cabinet+Grotesk:wght@400;500;700;800&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"], .stApp {
    font-family: 'Cabinet Grotesk', sans-serif;
    background-color: #080c10 !important;
    color: #e2e8f0;
}

/* Hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem !important; max-width: 100% !important; }

/* ── HEADER ── */
.app-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.5rem 0 1.5rem;
    border-bottom: 1px solid #1a2030;
    margin-bottom: 1.5rem;
}
.app-logo {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}
.app-logo-mark {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, #3b82f6, #8b5cf6);
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
}
.app-title {
    font-family: 'DM Mono', monospace;
    font-size: 1.1rem;
    font-weight: 500;
    color: #f1f5f9;
    letter-spacing: -0.02em;
}
.app-tagline {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #475569;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.35rem 0.85rem;
    border-radius: 100px;
    font-size: 0.78rem;
    font-family: 'DM Mono', monospace;
    font-weight: 500;
}
.status-ok   { background: #052e16; color: #4ade80; border: 1px solid #166534; }
.status-warn { background: #431407; color: #fb923c; border: 1px solid #9a3412; }

/* ── PANELS ── */
.panel {
    background: #0d1117;
    border: 1px solid #1a2030;
    border-radius: 12px;
    padding: 1.25rem;
    margin-bottom: 1rem;
}
.panel-title {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #475569;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.panel-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #1a2030;
}

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] {
    background: #0d1117 !important;
    border: 1.5px dashed #1e3a5f !important;
    border-radius: 10px !important;
    padding: 1rem !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #3b82f6 !important;
}

/* ── BUTTONS ── */
.stButton > button {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    border-radius: 8px !important;
    border: none !important;
    transition: all 0.15s ease !important;
    letter-spacing: 0.01em !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563eb, #7c3aed) !important;
    color: white !important;
}
.stButton > button[kind="primary"]:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.35) !important;
}
.stButton > button[kind="secondary"] {
    background: #0d1117 !important;
    color: #94a3b8 !important;
    border: 1px solid #1a2030 !important;
}
.stButton > button[kind="secondary"]:hover {
    border-color: #334155 !important;
    color: #e2e8f0 !important;
}

/* ── STATS ROW ── */
.stats-row {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 0.6rem;
    margin-bottom: 0.75rem;
}
.stat-card {
    background: #080c10;
    border: 1px solid #1a2030;
    border-radius: 8px;
    padding: 0.65rem 0.85rem;
    text-align: center;
}
.stat-val {
    font-family: 'DM Mono', monospace;
    font-size: 1.4rem;
    font-weight: 500;
    color: #3b82f6;
    line-height: 1;
}
.stat-lbl {
    font-size: 0.68rem;
    color: #475569;
    margin-top: 0.2rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── PDF PREVIEW ── */
.pdf-preview-wrap {
    border-radius: 8px;
    overflow: hidden;
    background: #111827;
    border: 1px solid #1a2030;
}
.pdf-page-img {
    width: 100%;
    display: block;
}
.page-nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.5rem 0.75rem;
    background: #080c10;
    border-top: 1px solid #1a2030;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: #475569;
}

/* ── SOURCE HIGHLIGHT ── */
.source-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    background: #0f1d35;
    color: #60a5fa;
    border: 1px solid #1e3a5f;
    padding: 0.2rem 0.6rem;
    border-radius: 6px;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    margin: 0.15rem;
    cursor: pointer;
    transition: all 0.15s;
}
.source-chip:hover {
    background: #1e3a5f;
    border-color: #3b82f6;
}
.source-chip.active {
    background: #1e3a5f;
    color: #93c5fd;
    border-color: #3b82f6;
    box-shadow: 0 0 0 2px rgba(59,130,246,0.2);
}

/* ── HIGHLIGHTED PAGE ── */
.highlight-badge {
    display: inline-block;
    background: linear-gradient(135deg, #f59e0b, #ef4444);
    color: white;
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    padding: 0.15rem 0.5rem;
    border-radius: 4px;
    font-weight: 500;
    margin-left: 0.5rem;
    vertical-align: middle;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.7; }
}

/* ── CHAT ── */
.chat-wrap {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    padding: 0.25rem 0;
}
.msg-row {
    display: flex;
    gap: 0.75rem;
    align-items: flex-start;
}
.msg-row.user { flex-direction: row-reverse; }
.avatar {
    width: 30px; height: 30px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.8rem;
    flex-shrink: 0;
    font-family: 'DM Mono', monospace;
}
.avatar.user { background: linear-gradient(135deg, #2563eb, #7c3aed); color: white; }
.avatar.bot  { background: #1a2030; color: #94a3b8; border: 1px solid #263348; }
.bubble {
    max-width: 85%;
    padding: 0.85rem 1rem;
    border-radius: 12px;
    font-size: 0.9rem;
    line-height: 1.6;
}
.bubble.user {
    background: #0f1d35;
    border: 1px solid #1e3a5f;
    color: #bfdbfe;
    border-top-right-radius: 3px;
}
.bubble.bot {
    background: #0d1117;
    border: 1px solid #1a2030;
    color: #e2e8f0;
    border-top-left-radius: 3px;
}
.bubble-footer {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-top: 0.6rem;
    flex-wrap: wrap;
}
.conf-badge {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    padding: 0.15rem 0.5rem;
    border-radius: 4px;
}
.conf-high { background: #052e16; color: #4ade80; }
.conf-mid  { background: #422006; color: #fbbf24; }
.conf-low  { background: #2d0a0a; color: #f87171; }
.time-badge {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #334155;
}
.empty-state {
    text-align: center;
    padding: 3rem 1rem;
    color: #334155;
    font-family: 'DM Mono', monospace;
    font-size: 0.82rem;
}
.empty-icon { font-size: 2rem; margin-bottom: 0.5rem; }

/* ── INPUT ── */
.stTextInput > div > div > input {
    background: #0d1117 !important;
    border: 1px solid #1a2030 !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.88rem !important;
    padding: 0.6rem 0.9rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 2px rgba(59,130,246,0.15) !important;
}
.stTextInput > div > div > input::placeholder { color: #334155 !important; }

/* ── SPINNER ── */
.stSpinner > div { border-top-color: #3b82f6 !important; }

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #1e3a5f; border-radius: 4px; }

/* ── OCR PROGRESS ── */
.ocr-progress {
    background: #080c10;
    border: 1px solid #1a2030;
    border-radius: 8px;
    padding: 0.6rem 0.85rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: #475569;
    margin-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("chat_history", []),
    ("qa_for_report", []),
    ("pdf_bytes", None),
    ("pdf_name", None),
    ("pdf_total_pages", 0),
    ("preview_page", 1),
    ("highlighted_pages", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_stats_data():
    return get_stats()

def render_pdf_page(pdf_bytes: bytes, page_num: int, highlight: bool = False) -> str:
    """Render a PDF page to base64 PNG. Optionally draw a highlight border."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc[page_num - 1]
    mat = fitz.Matrix(1.8, 1.8)
    if highlight:
        # Draw a glowing amber rectangle around the full page
        rect = page.rect
        page.draw_rect(rect, color=(0.96, 0.62, 0.04), width=6)
    pix = page.get_pixmap(matrix=mat)
    img_bytes = pix.tobytes("png")
    doc.close()
    return base64.b64encode(img_bytes).decode()

def get_db_stats_html():
    stats = get_stats_data()
    pdfs  = stats.get("num_pdfs", 0)
    chunks = stats.get("total_chunks", 0)
    names  = ", ".join(stats.get("indexed_pdfs", [])) or "—"
    return pdfs, chunks, names


# ── HEADER ───────────────────────────────────────────────────────────────────
ollama_ok = check_ollama()
status_cls  = "status-ok"   if ollama_ok else "status-warn"
status_text = "mistral · ready" if ollama_ok else "mistral · offline"
status_dot  = "●" 

st.markdown(f"""
<div class="app-header">
  <div class="app-logo">
    <div class="app-logo-mark">✦</div>
    <div>
      <div class="app-title">Notes RAG</div>
      <div class="app-tagline">Handwritten PDF Intelligence</div>
    </div>
  </div>
  <span class="status-pill {status_cls}">{status_dot} {status_text}</span>
</div>
""", unsafe_allow_html=True)

if not ollama_ok:
    st.warning("⚠️ Run `ollama pull mistral` to enable answer generation.")

# ── LAYOUT ───────────────────────────────────────────────────────────────────
left_col, mid_col, right_col = st.columns([1.1, 1.4, 1.5])


# ══════════════════════════════════════════════════════════════════════════════
# LEFT — Upload + DB stats
# ══════════════════════════════════════════════════════════════════════════════
with left_col:
    st.markdown('<div class="panel-title">⬆ Upload</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "PDF", type=["pdf"], label_visibility="collapsed"
    )

    if st.button("⚡ Process PDF", type="primary", use_container_width=True):
        if uploaded_file is None:
            st.error("Please upload a PDF first.")
        else:
            pdf_bytes = uploaded_file.read()
            st.session_state.pdf_bytes = pdf_bytes
            st.session_state.pdf_name  = uploaded_file.name
            st.session_state.highlighted_pages = []
            st.session_state.preview_page = 1

            # Count pages
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            st.session_state.pdf_total_pages = len(doc)
            doc.close()

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf_bytes)
                tmp_path = tmp.name

            with st.spinner("🔍 Running OCR..."):
                pages_data = ocr_pdf(tmp_path)
                for p in pages_data:
                    p["source_pdf"] = uploaded_file.name

            with st.spinner("✂️ Chunking..."):
                chunks = chunk_pages(pages_data)

            with st.spinner("🔢 Embedding..."):
                count = store_chunks(chunks)

            os.unlink(tmp_path)
            st.success(f"✅ {len(pages_data)} pages · {count} chunks indexed")
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # DB stats
    st.markdown('<div class="panel-title">◈ Database</div>', unsafe_allow_html=True)
    pdfs, chunks, names = get_db_stats_html()
    st.markdown(f"""
    <div class="stats-row">
        <div class="stat-card"><div class="stat-val">{pdfs}</div><div class="stat-lbl">PDFs</div></div>
        <div class="stat-card"><div class="stat-val">{chunks}</div><div class="stat-lbl">Chunks</div></div>
        <div class="stat-card"><div class="stat-val">{st.session_state.pdf_total_pages}</div><div class="stat-lbl">Pages</div></div>
    </div>
    <div style="font-family:'DM Mono',monospace;font-size:0.72rem;color:#334155;padding:0.3rem 0;">{names}</div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🗑 Clear DB", use_container_width=True):
            clear_all()
            st.session_state.chat_history = []
            st.session_state.qa_for_report = []
            st.session_state.pdf_bytes = None
            st.session_state.pdf_name  = None
            st.session_state.pdf_total_pages = 0
            st.session_state.highlighted_pages = []
            st.success("Cleared!")
            st.rerun()
    with col_b:
        if st.button("🔄 Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.qa_for_report = []
            st.session_state.highlighted_pages = []
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # Report
    st.markdown('<div class="panel-title">◎ Export</div>', unsafe_allow_html=True)
    if st.button("📄 Generate Report", use_container_width=True):
        if not st.session_state.qa_for_report:
            st.warning("Ask some questions first!")
        else:
            report_path = "qa_report.pdf"
            generate_report(st.session_state.qa_for_report, output_path=report_path)
            with open(report_path, "rb") as f:
                st.download_button(
                    "⬇ Download PDF Report", f.read(),
                    file_name="qa_report.pdf", mime="application/pdf",
                    use_container_width=True
                )


# ══════════════════════════════════════════════════════════════════════════════
# MIDDLE — PDF Preview with source highlighting
# ══════════════════════════════════════════════════════════════════════════════
with mid_col:
    highlighted = st.session_state.highlighted_pages
    current_page = st.session_state.preview_page

    # Title with highlight indicator
    if highlighted:
        badge = f'<span class="highlight-badge">SOURCE</span>'
        title_extra = f"Page {current_page} {badge}" if current_page in highlighted else f"Page {current_page}"
        st.markdown(f'<div class="panel-title">◉ PDF Preview &nbsp; <span style="color:#e2e8f0;font-size:0.85rem;text-transform:none;letter-spacing:0">{title_extra}</span></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="panel-title">◉ PDF Preview</div>', unsafe_allow_html=True)

    if st.session_state.pdf_bytes:
        is_highlighted = current_page in highlighted
        img_b64 = render_pdf_page(st.session_state.pdf_bytes, current_page, highlight=is_highlighted)

        border_color = "#f59e0b" if is_highlighted else "#1a2030"
        shadow = "0 0 20px rgba(245,158,11,0.3)" if is_highlighted else "none"

        st.markdown(f"""
        <div style="border-radius:10px;overflow:hidden;border:2px solid {border_color};
                    box-shadow:{shadow};background:#111827;transition:all 0.3s;">
            <img src="data:image/png;base64,{img_b64}" style="width:100%;display:block;" />
            <div style="display:flex;align-items:center;justify-content:space-between;
                        padding:0.5rem 0.75rem;background:#080c10;
                        border-top:1px solid #1a2030;
                        font-family:'DM Mono',monospace;font-size:0.72rem;color:#475569;">
                <span>{'🔶 SOURCE PAGE' if is_highlighted else '📄 ' + st.session_state.pdf_name}</span>
                <span>{current_page} / {st.session_state.pdf_total_pages}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Page navigation
        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        nav_cols = st.columns([1, 3, 1])

        with nav_cols[0]:
            if st.button("◀", use_container_width=True):
                if st.session_state.preview_page > 1:
                    st.session_state.preview_page -= 1
                    st.rerun()

        with nav_cols[1]:
            # Show source page quick-jump chips
            if highlighted:
                chips_html = '<div style="text-align:center;padding:0.25rem 0">'
                for pg in sorted(set(highlighted)):
                    active = "active" if pg == current_page else ""
                    chips_html += f'<span class="source-chip {active}" title="Jump to source page {pg}">pg {pg}</span>'
                chips_html += '</div>'
                st.markdown(chips_html, unsafe_allow_html=True)

                # Quick jump buttons for source pages
                if len(highlighted) > 0:
                    jump_cols = st.columns(min(len(set(highlighted)), 4))
                    for idx, pg in enumerate(sorted(set(highlighted))[:4]):
                        with jump_cols[idx]:
                            if st.button(f"→{pg}", key=f"jump_{pg}", use_container_width=True):
                                st.session_state.preview_page = pg
                                st.rerun()

        with nav_cols[2]:
            if st.button("▶", use_container_width=True):
                if st.session_state.preview_page < st.session_state.pdf_total_pages:
                    st.session_state.preview_page += 1
                    st.rerun()

    else:
        st.markdown("""
        <div style="background:#0d1117;border:1.5px dashed #1a2030;border-radius:10px;
                    padding:3rem 1rem;text-align:center;">
            <div style="font-size:2.5rem;margin-bottom:0.75rem;opacity:0.3;">📄</div>
            <div style="font-family:'DM Mono',monospace;font-size:0.78rem;color:#334155;">
                Upload and process a PDF<br>to see preview here
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# RIGHT — Chat
# ══════════════════════════════════════════════════════════════════════════════
with right_col:
    st.markdown('<div class="panel-title">◆ Chat</div>', unsafe_allow_html=True)

    # Chat messages
    chat_container = st.container(height=480)
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown("""
            <div class="empty-state">
                <div class="empty-icon">✦</div>
                <div>Upload a PDF and ask a question</div>
                <div style="margin-top:0.4rem;font-size:0.7rem;color:#263348">
                    Sources will be highlighted in the preview
                </div>
            </div>
            """, unsafe_allow_html=True)

        for item in st.session_state.chat_history:
            q, ans, sources, confidence, time_taken = item

            # User bubble
            st.markdown(f"""
            <div class="msg-row user">
                <div class="avatar user">U</div>
                <div class="bubble user">{q}</div>
            </div>
            """, unsafe_allow_html=True)

            # Confidence
            if confidence >= 70:
                conf_cls, conf_icon = "conf-high", "▲"
            elif confidence >= 40:
                conf_cls, conf_icon = "conf-mid", "◆"
            else:
                conf_cls, conf_icon = "conf-low", "▼"

            # Source chips
            seen = set()
            src_html = ""
            for s in sources:
                key = (s.get("source_pdf",""), s.get("page",""))
                if key not in seen:
                    seen.add(key)
                    src_html += f'<span class="source-chip">📄 {s.get("source_pdf","?")} · p{s.get("page","?")}</span>'

            # Bot bubble
            st.markdown(f"""
            <div class="msg-row">
                <div class="avatar bot">AI</div>
                <div class="bubble bot">
                    {ans}
                    <div class="bubble-footer">
                        <span class="conf-badge {conf_cls}">{conf_icon} {confidence}%</span>
                        <span class="time-badge">⏱ {time_taken}s</span>
                        {src_html}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Input form
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    with st.form(key="question_form", clear_on_submit=True):
        q_col, btn_col = st.columns([5, 1])
        with q_col:
            question = st.text_input(
                "q", placeholder="Ask about your notes...",
                label_visibility="collapsed"
            )
        with btn_col:
            submit = st.form_submit_button("Send", use_container_width=True)

    if submit and question.strip():
        stats = get_stats_data()
        if stats["total_chunks"] == 0:
            st.error("No notes indexed yet — upload a PDF first.")
        else:
            with st.spinner("Searching and generating answer..."):
                chunks = search(question, top_k=5)
                past   = [(q, a) for q, a, _, _, _ in st.session_state.chat_history]
                result = generate_answer(question, chunks, past)

            # Extract source pages and update highlighted pages
            source_pages = list({s.get("page") for s in result["sources"] if s.get("page")})
            st.session_state.highlighted_pages = source_pages
            if source_pages:
                st.session_state.preview_page = sorted(source_pages)[0]

            st.session_state.chat_history.append((
                question,
                result["answer"],
                result["sources"],
                result["confidence"],
                result["time_taken"]
            ))
            st.session_state.qa_for_report.append({
                "question": question,
                "answer": result["answer"],
                "sources": result["sources"],
                "confidence": result["confidence"],
                "time_taken": result["time_taken"]
            })
            st.rerun()