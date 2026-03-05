"""
app.py — Streamlit UI for the Handwritten Notes RAG Assistant.
Run with: streamlit run app.py

Install extra deps: pip install gtts
"""

import streamlit as st
import streamlit.components.v1 as components
import os
import base64
import tempfile
import io
import fitz  # PyMuPDF
from gtts import gTTS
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
@import url('https://fonts.googleapis.com/css2?family=Geist+Mono:wght@300;400;500;600&family=Geist:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
    --bg:         #ffffff;
    --bg-subtle:  #f8f9fa;
    --bg-muted:   #f1f3f5;
    --border:     #e5e7eb;
    --border-mid: #d1d5db;
    --text:       #111827;
    --text-mid:   #374151;
    --text-muted: #6b7280;
    --text-faint: #9ca3af;
    --accent:     #18181b;
    --accent-fg:  #ffffff;
    --blue:       #2563eb;
    --blue-light: #eff6ff;
    --blue-mid:   #bfdbfe;
    --green:      #16a34a;
    --green-light:#f0fdf4;
    --amber:      #d97706;
    --amber-light:#fffbeb;
    --red:        #dc2626;
    --red-light:  #fef2f2;
    --purple:     #7c3aed;
    --purple-light:#f5f3ff;
    --purple-mid: #ddd6fe;
    --radius:     8px;
    --radius-lg:  12px;
    --shadow-sm:  0 1px 2px rgba(0,0,0,0.05);
    --shadow:     0 1px 3px rgba(0,0,0,0.08), 0 1px 2px rgba(0,0,0,0.04);
}

html, body, [class*="css"], .stApp {
    font-family: 'Geist', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text);
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem !important; max-width: 100% !important; }

/* ── HEADER ── */
.app-header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0.625rem 0 1.25rem; border-bottom: 1px solid var(--border); margin-bottom: 1.5rem;
}
.app-logo { display: flex; align-items: center; gap: 0.75rem; }
.app-logo-mark {
    width: 32px; height: 32px; background: var(--accent); border-radius: 7px;
    display: flex; align-items: center; justify-content: center; font-size: 0.95rem; color: white;
}
.app-title { font-size: 0.9375rem; font-weight: 600; color: var(--text); letter-spacing: -0.025em; }
.app-tagline {
    font-family: 'Geist Mono', monospace; font-size: 0.6875rem;
    color: var(--text-faint); letter-spacing: 0.04em; margin-top: 1px;
}
.status-pill {
    display: inline-flex; align-items: center; gap: 0.375rem;
    padding: 0.3rem 0.75rem; border-radius: 100px; font-size: 0.75rem;
    font-family: 'Geist Mono', monospace; font-weight: 500; border: 1px solid;
}
.status-ok   { background: var(--green-light); color: var(--green); border-color: #bbf7d0; }
.status-warn { background: var(--amber-light); color: var(--amber); border-color: #fde68a; }

/* ── SECTION LABELS ── */
.panel-title {
    font-family: 'Geist Mono', monospace; font-size: 0.6875rem; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--text-faint); margin-bottom: 0.75rem;
    display: flex; align-items: center; gap: 0.5rem; font-weight: 500;
}
.panel-title::after { content: ''; flex: 1; height: 1px; background: var(--border); }

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] {
    background: var(--bg-subtle) !important; border: 1.5px dashed var(--border-mid) !important;
    border-radius: var(--radius-lg) !important; padding: 0.75rem !important;
}

/* ── BUTTONS ── */
.stButton > button {
    font-family: 'Geist', sans-serif !important; font-size: 0.8125rem !important;
    font-weight: 500 !important; border-radius: var(--radius) !important;
    transition: all 0.12s ease !important; box-shadow: var(--shadow-sm) !important;
}
.stButton > button[kind="primary"] {
    background: var(--accent) !important; color: var(--accent-fg) !important;
    border: 1px solid var(--accent) !important;
}
.stButton > button[kind="primary"]:hover {
    background: #27272a !important; transform: translateY(-1px) !important;
}
.stButton > button[kind="secondary"] {
    background: var(--bg) !important; color: var(--text-mid) !important;
    border: 1px solid var(--border-mid) !important;
}
.stButton > button[kind="secondary"]:hover {
    background: var(--bg-subtle) !important; color: var(--text) !important;
}

/* ── STATS ROW ── */
.stats-row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.5rem; margin-bottom: 0.625rem; }
.stat-card {
    background: var(--bg-subtle); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 0.625rem 0.75rem; text-align: center;
}
.stat-val { font-size: 1.375rem; font-weight: 600; color: var(--text); line-height: 1; letter-spacing: -0.03em; }
.stat-lbl {
    font-family: 'Geist Mono', monospace; font-size: 0.6rem; color: var(--text-faint);
    margin-top: 0.2rem; text-transform: uppercase; letter-spacing: 0.07em; font-weight: 500;
}

/* ── PDF HIGHLIGHT BADGE ── */
.highlight-badge {
    display: inline-block; background: var(--amber-light); color: var(--amber);
    font-family: 'Geist Mono', monospace; font-size: 0.65rem; padding: 0.1rem 0.45rem;
    border-radius: 4px; font-weight: 600; margin-left: 0.5rem; vertical-align: middle;
    border: 1px solid #fde68a; text-transform: uppercase; animation: pulse 2.5s infinite;
}
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.6; } }

/* ── SOURCE CHIPS ── */
.source-chip {
    display: inline-flex; align-items: center; gap: 0.25rem;
    background: var(--bg-subtle); color: var(--blue); border: 1px solid var(--blue-mid);
    padding: 0.175rem 0.55rem; border-radius: 5px;
    font-family: 'Geist Mono', monospace; font-size: 0.6875rem;
    margin: 0.125rem; font-weight: 500;
}
.source-chip.active {
    background: var(--blue-light); border-color: #93c5fd;
    box-shadow: 0 0 0 2px rgba(37,99,235,0.12);
}

/* ── CHAT BUBBLES ── */
.msg-row { display: flex; gap: 0.625rem; align-items: flex-start; margin-bottom: 0.75rem; }
.msg-row.user { flex-direction: row-reverse; }
.avatar {
    width: 28px; height: 28px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.7rem; flex-shrink: 0; font-family: 'Geist Mono', monospace; font-weight: 600;
}
.avatar.user { background: var(--accent); color: var(--accent-fg); }
.avatar.bot  { background: var(--bg-subtle); color: var(--text-muted); border: 1px solid var(--border); }
.bubble {
    max-width: 85%; padding: 0.75rem 0.9rem; border-radius: var(--radius-lg);
    font-size: 0.875rem; line-height: 1.65; box-shadow: var(--shadow-sm);
}
.bubble.user { background: var(--accent); color: var(--accent-fg); border-top-right-radius: 3px; }
.bubble.bot  { background: var(--bg); border: 1px solid var(--border); color: var(--text-mid); border-top-left-radius: 3px; }
.bubble-footer { display: flex; align-items: center; gap: 0.4rem; margin-top: 0.5rem; flex-wrap: wrap; }
.conf-badge {
    font-family: 'Geist Mono', monospace; font-size: 0.675rem;
    padding: 0.125rem 0.45rem; border-radius: 4px; font-weight: 600; border: 1px solid;
}
.conf-high { background: var(--green-light); color: var(--green); border-color: #bbf7d0; }
.conf-mid  { background: var(--amber-light); color: var(--amber); border-color: #fde68a; }
.conf-low  { background: var(--red-light);   color: var(--red);   border-color: #fecaca; }
.time-badge { font-family: 'Geist Mono', monospace; font-size: 0.675rem; color: var(--text-faint); }

/* ── SPEAK BUTTON ── */
.speak-btn {
    display: inline-flex; align-items: center; gap: 0.3rem;
    background: var(--purple-light); color: var(--purple);
    border: 1px solid var(--purple-mid); padding: 0.125rem 0.5rem;
    border-radius: 5px; font-family: 'Geist Mono', monospace;
    font-size: 0.675rem; font-weight: 500; cursor: pointer; transition: all 0.12s;
}
.speak-btn:hover { background: var(--purple-mid); }

/* ── MIC WIDGET ── */
.mic-bar {
    display: flex; align-items: center; gap: 0.5rem;
    background: var(--bg-subtle); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 0.4rem 0.65rem; margin-bottom: 0.4rem;
}
.mic-btn {
    width: 30px; height: 30px; border-radius: 50%; flex-shrink: 0;
    background: var(--bg); border: 1.5px solid var(--border-mid);
    color: var(--text-muted); font-size: 0.9rem; cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    transition: all 0.15s;
}
.mic-btn:hover { background: var(--purple-light); border-color: var(--purple-mid); color: var(--purple); }
.mic-btn.recording {
    background: var(--red-light); border-color: #fca5a5; color: var(--red);
    animation: mic-pulse 1s infinite;
}
@keyframes mic-pulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(220,38,38,0.3); }
    50%       { box-shadow: 0 0 0 5px rgba(220,38,38,0); }
}
.mic-label {
    font-family: 'Geist Mono', monospace; font-size: 0.72rem; color: var(--text-faint); flex: 1;
}
.mic-transcript {
    font-family: 'Geist', sans-serif; font-size: 0.8rem; color: var(--text-mid);
    font-style: italic; flex: 2; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}

/* ── AUDIO PLAYER ── */
.tts-player {
    background: var(--purple-light); border: 1px solid var(--purple-mid);
    border-radius: var(--radius); padding: 0.4rem 0.75rem; margin-bottom: 0.5rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.tts-label {
    font-family: 'Geist Mono', monospace; font-size: 0.7rem; color: var(--purple);
    font-weight: 500; flex-shrink: 0;
}
audio { flex: 1; height: 28px; }
audio::-webkit-media-controls-panel { background: var(--purple-light); }

/* ── INPUT ── */
.stTextInput > div > div > input {
    background: var(--bg) !important; border: 1px solid var(--border-mid) !important;
    border-radius: var(--radius) !important; color: var(--text) !important;
    font-family: 'Geist', sans-serif !important; font-size: 0.875rem !important;
    padding: 0.55rem 0.875rem !important; box-shadow: var(--shadow-sm) !important;
    transition: border-color 0.15s, box-shadow 0.15s !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--text-mid) !important; box-shadow: 0 0 0 3px rgba(0,0,0,0.06) !important;
}
.stTextInput > div > div > input::placeholder { color: var(--text-faint) !important; }

.empty-state { text-align: center; padding: 3.5rem 1rem; color: var(--text-faint); font-size: 0.8125rem; }
.empty-icon  { font-size: 1.75rem; margin-bottom: 0.625rem; opacity: 0.4; }
.empty-sub   { margin-top: 0.375rem; font-family: 'Geist Mono', monospace; font-size: 0.7rem; }

::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: var(--bg-muted); }
::-webkit-scrollbar-thumb { background: var(--border-mid); border-radius: 4px; }

[data-testid="stAlert"] { border-radius: var(--radius) !important; font-size: 0.8125rem !important; }
[data-testid="stForm"]  { border: none !important; padding: 0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("chat_history",    []),
    ("qa_for_report",   []),
    ("pdf_bytes",       None),
    ("pdf_name",        None),
    ("pdf_total_pages", 0),
    ("preview_page",    1),
    ("highlighted_pages", []),
    ("tts_audio",       None),
    ("tts_label",       ""),
    ("voice_text",      ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helpers ───────────────────────────────────────────────────────────────────
def render_pdf_page(pdf_bytes: bytes, page_num: int, highlight: bool = False) -> str:
    doc  = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc[page_num - 1]
    if highlight:
        page.draw_rect(page.rect, color=(0.85, 0.50, 0.05), width=5)
    pix = page.get_pixmap(matrix=fitz.Matrix(1.8, 1.8))
    b64 = base64.b64encode(pix.tobytes("png")).decode()
    doc.close()
    return b64

def text_to_speech_b64(text: str) -> str:
    clean = text.replace("**","").replace("*","").replace("#","").replace("`","")
    tts   = gTTS(text=clean[:2500], lang='en', slow=False)
    buf   = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

def get_db_stats():
    s = get_stats()
    return s.get("num_pdfs",0), s.get("total_chunks",0), ", ".join(s.get("indexed_pdfs",[])) or "—"


# ── HEADER ───────────────────────────────────────────────────────────────────
ollama_ok   = check_ollama()
status_cls  = "status-ok"       if ollama_ok else "status-warn"
status_text = "mistral · ready" if ollama_ok else "mistral · offline"

st.markdown(f"""
<div class="app-header">
  <div class="app-logo">
    <div class="app-logo-mark">✦</div>
    <div>
      <div class="app-title">Notes RAG</div>
      <div class="app-tagline">Handwritten PDF Intelligence</div>
    </div>
  </div>
  <span class="status-pill {status_cls}">● {status_text}</span>
</div>
""", unsafe_allow_html=True)

if not ollama_ok:
    st.warning("⚠️  Run `ollama pull mistral` to enable answer generation.")

# ── LAYOUT ───────────────────────────────────────────────────────────────────
left_col, mid_col, right_col = st.columns([1.1, 1.4, 1.5])


# ══════════════════════════════════════════════════════════════════════════════
# LEFT — Upload + DB
# ══════════════════════════════════════════════════════════════════════════════
with left_col:
    st.markdown('<div class="panel-title">Upload</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("PDF", type=["pdf"], label_visibility="collapsed")

    if st.button("⚡ Process PDF", type="primary", use_container_width=True):
        if uploaded_file is None:
            st.error("Please upload a PDF first.")
        else:
            pdf_bytes = uploaded_file.read()
            st.session_state.pdf_bytes        = pdf_bytes
            st.session_state.pdf_name         = uploaded_file.name
            st.session_state.highlighted_pages = []
            st.session_state.preview_page     = 1

            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            st.session_state.pdf_total_pages = len(doc)
            doc.close()

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf_bytes)
                tmp_path = tmp.name

            with st.spinner("Running OCR…"):
                pages_data = ocr_pdf(tmp_path)
                for p in pages_data:
                    p["source_pdf"] = uploaded_file.name

            with st.spinner("Chunking…"):
                chunks = chunk_pages(pages_data)

            with st.spinner("Embedding…"):
                count = store_chunks(chunks)

            os.unlink(tmp_path)
            st.success(f"✓ {len(pages_data)} pages · {count} chunks indexed")
            st.rerun()

    st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Knowledge Base</div>', unsafe_allow_html=True)

    pdfs, chunks_count, names = get_db_stats()
    st.markdown(f"""
    <div class="stats-row">
        <div class="stat-card"><div class="stat-val">{pdfs}</div><div class="stat-lbl">PDFs</div></div>
        <div class="stat-card"><div class="stat-val">{chunks_count}</div><div class="stat-lbl">Chunks</div></div>
        <div class="stat-card"><div class="stat-val">{st.session_state.pdf_total_pages}</div><div class="stat-lbl">Pages</div></div>
    </div>
    <div style="font-family:'Geist Mono',monospace;font-size:0.6875rem;color:#9ca3af;
                padding:0.3rem 0.1rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{names}</div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    ca, cb = st.columns(2)
    with ca:
        if st.button("Clear DB", use_container_width=True):
            clear_all()
            st.session_state.chat_history     = []
            st.session_state.qa_for_report    = []
            st.session_state.pdf_bytes        = None
            st.session_state.pdf_name         = None
            st.session_state.pdf_total_pages  = 0
            st.session_state.highlighted_pages = []
            st.session_state.tts_audio        = None
            st.success("Cleared.")
            st.rerun()
    with cb:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history     = []
            st.session_state.qa_for_report    = []
            st.session_state.highlighted_pages = []
            st.session_state.tts_audio        = None
            st.rerun()

    st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Export</div>', unsafe_allow_html=True)
    if st.button("Generate Report", use_container_width=True):
        if not st.session_state.qa_for_report:
            st.warning("Ask some questions first.")
        else:
            report_path = "qa_report.pdf"
            generate_report(st.session_state.qa_for_report, output_path=report_path)
            with open(report_path, "rb") as f:
                st.download_button(
                    "Download PDF Report", f.read(),
                    file_name="qa_report.pdf", mime="application/pdf",
                    use_container_width=True
                )


# ══════════════════════════════════════════════════════════════════════════════
# MIDDLE — PDF Preview
# ══════════════════════════════════════════════════════════════════════════════
with mid_col:
    highlighted  = st.session_state.highlighted_pages
    current_page = st.session_state.preview_page

    badge_html   = '<span class="highlight-badge">Source</span>' if current_page in highlighted else ""
    st.markdown(
        f'<div class="panel-title">Preview &nbsp;'
        f'<span style="color:var(--text-mid);font-size:0.8rem;text-transform:none;'
        f'letter-spacing:0;font-family:Geist,sans-serif;font-weight:500">'
        f'Page {current_page}{badge_html}</span></div>',
        unsafe_allow_html=True
    )

    if st.session_state.pdf_bytes:
        is_hl   = current_page in highlighted
        img_b64 = render_pdf_page(st.session_state.pdf_bytes, current_page, highlight=is_hl)
        border  = "#fbbf24" if is_hl else "#e5e7eb"
        shadow  = "0 0 0 3px rgba(217,119,6,0.15), 0 4px 12px rgba(0,0,0,0.08)" if is_hl else "0 1px 3px rgba(0,0,0,0.08)"

        st.markdown(f"""
        <div style="border-radius:10px;overflow:hidden;border:1.5px solid {border};
                    box-shadow:{shadow};background:#f9fafb;transition:all 0.25s ease;">
            <img src="data:image/png;base64,{img_b64}" style="width:100%;display:block;" />
            <div style="display:flex;align-items:center;justify-content:space-between;
                        padding:0.5rem 0.75rem;background:#f8f9fa;border-top:1px solid #e5e7eb;
                        font-family:'Geist Mono',monospace;font-size:0.7rem;">
                <span style="color:{'#d97706' if is_hl else '#9ca3af'};font-weight:{'600' if is_hl else '400'}">
                    {'◆ Source Page' if is_hl else st.session_state.pdf_name}
                </span>
                <span style="color:#9ca3af">{current_page} / {st.session_state.pdf_total_pages}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        nc = st.columns([1, 3, 1])

        with nc[0]:
            if st.button("←", use_container_width=True):
                if st.session_state.preview_page > 1:
                    st.session_state.preview_page -= 1
                    st.rerun()

        with nc[1]:
            if highlighted:
                chips = "".join(
                    f'<span class="source-chip {"active" if pg == current_page else ""}">p{pg}</span>'
                    for pg in sorted(set(highlighted))
                )
                st.markdown(f'<div style="text-align:center;padding:0.3rem 0">{chips}</div>', unsafe_allow_html=True)
                jc = st.columns(min(len(set(highlighted)), 4))
                for idx, pg in enumerate(sorted(set(highlighted))[:4]):
                    with jc[idx]:
                        if st.button(f"→p{pg}", key=f"jump_{pg}", use_container_width=True):
                            st.session_state.preview_page = pg
                            st.rerun()

        with nc[2]:
            if st.button("→", use_container_width=True):
                if st.session_state.preview_page < st.session_state.pdf_total_pages:
                    st.session_state.preview_page += 1
                    st.rerun()
    else:
        st.markdown("""
        <div style="background:#f8f9fa;border:1.5px dashed #d1d5db;border-radius:10px;
                    padding:3.5rem 1rem;text-align:center;">
            <div style="font-size:2rem;margin-bottom:0.75rem;opacity:0.25;">📄</div>
            <div style="font-size:0.8125rem;color:#9ca3af;font-weight:500;">No PDF loaded</div>
            <div style="font-family:'Geist Mono',monospace;font-size:0.7rem;color:#d1d5db;margin-top:0.375rem;">
                Upload and process a PDF to preview it here
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# RIGHT — Chat + Voice
# ══════════════════════════════════════════════════════════════════════════════
with right_col:
    st.markdown('<div class="panel-title">Chat</div>', unsafe_allow_html=True)

    # ── TTS audio player (shows when an answer was read aloud) ────────────
    if st.session_state.tts_audio:
        st.markdown(f"""
        <div class="tts-player">
            <span class="tts-label">🔊 {st.session_state.tts_label[:40] + ('…' if len(st.session_state.tts_label) > 40 else '')}</span>
            <audio controls autoplay>
                <source src="data:audio/mp3;base64,{st.session_state.tts_audio}" type="audio/mp3">
            </audio>
        </div>
        """, unsafe_allow_html=True)

    # ── Chat messages ─────────────────────────────────────────────────────
    chat_container = st.container(height=400)
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown("""
            <div class="empty-state">
                <div class="empty-icon">✦</div>
                <div style="font-weight:500;color:#374151;">Ask a question about your notes</div>
                <div class="empty-sub">Type below or use 🎤 mic · Source pages highlight in preview</div>
            </div>
            """, unsafe_allow_html=True)

        for idx, item in enumerate(st.session_state.chat_history):
            q, ans, sources, confidence, time_taken = item

            # User bubble
            st.markdown(f"""
            <div class="msg-row user">
                <div class="avatar user">U</div>
                <div class="bubble user">{q}</div>
            </div>
            """, unsafe_allow_html=True)

            conf_cls  = "conf-high" if confidence >= 70 else ("conf-mid" if confidence >= 40 else "conf-low")
            conf_icon = "↑"         if confidence >= 70 else ("→"        if confidence >= 40 else "↓")

            seen, src_html = set(), ""
            for s in sources:
                k = (s.get("source_pdf",""), s.get("page",""))
                if k not in seen:
                    seen.add(k)
                    src_html += f'<span class="source-chip">📄 {s.get("source_pdf","?")} · p{s.get("page","?")}</span>'

            st.markdown(f"""
            <div class="msg-row">
                <div class="avatar bot">AI</div>
                <div class="bubble bot">
                    {ans}
                    <div class="bubble-footer">
                        <span class="conf-badge {conf_cls}">{conf_icon} {confidence}%</span>
                        <span class="time-badge">{time_taken}s</span>
                        {src_html}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # 🔊 Read aloud button per message
            if st.button(f"🔊 Read aloud", key=f"speak_{idx}"):
                with st.spinner("Generating audio…"):
                    st.session_state.tts_audio = text_to_speech_b64(ans)
                    st.session_state.tts_label = q
                st.rerun()

    # ── Voice input widget (Web Speech API via iframe) ────────────────────
    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

    # We use a self-contained HTML component for the mic
    # It writes the transcript to a hidden Streamlit text input via DOM manipulation
    voice_component = components.html("""
    <style>
        * { box-sizing: border-box; font-family: 'Geist', sans-serif; margin: 0; padding: 0; }
        body { background: transparent; }
        .mic-bar {
            display: flex; align-items: center; gap: 0.5rem;
            background: #f8f9fa; border: 1px solid #e5e7eb;
            border-radius: 8px; padding: 0.4rem 0.65rem;
        }
        .mic-btn {
            width: 30px; height: 30px; border-radius: 50%; flex-shrink: 0;
            background: white; border: 1.5px solid #d1d5db;
            color: #6b7280; font-size: 0.9rem; cursor: pointer;
            display: flex; align-items: center; justify-content: center;
            transition: all 0.15s; outline: none;
        }
        .mic-btn:hover { background: #f5f3ff; border-color: #ddd6fe; color: #7c3aed; }
        .mic-btn.recording {
            background: #fef2f2; border-color: #fca5a5; color: #dc2626;
            animation: mic-pulse 1s infinite;
        }
        @keyframes mic-pulse {
            0%, 100% { box-shadow: 0 0 0 0 rgba(220,38,38,0.3); }
            50%       { box-shadow: 0 0 0 5px rgba(220,38,38,0); }
        }
        .mic-label { font-size: 0.72rem; color: #9ca3af; font-family: 'Geist Mono', monospace; width: 80px; flex-shrink: 0; }
        .mic-transcript {
            flex: 1; font-size: 0.8rem; color: #374151; font-style: italic;
            overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
            padding: 0.15rem 0.5rem; background: white; border: 1px solid #e5e7eb;
            border-radius: 6px; min-height: 28px; display: flex; align-items: center;
        }
        .send-voice-btn {
            padding: 0.25rem 0.7rem; background: #18181b; color: white;
            border: none; border-radius: 6px; font-size: 0.75rem; cursor: pointer;
            font-family: 'Geist Mono', monospace; font-weight: 500; flex-shrink: 0;
            display: none;
        }
        .send-voice-btn.visible { display: block; }
        .send-voice-btn:hover { background: #27272a; }
    </style>

    <div class="mic-bar">
        <button class="mic-btn" id="micBtn" onclick="toggleMic()" title="Click to speak">🎤</button>
        <span class="mic-label" id="micLabel">Click to speak</span>
        <div class="mic-transcript" id="micTranscript">—</div>
        <button class="send-voice-btn" id="sendBtn" onclick="sendTranscript()">Send ↑</button>
    </div>

    <script>
    let recognition = null;
    let listening    = false;
    let finalText    = '';

    const micBtn    = document.getElementById('micBtn');
    const micLabel  = document.getElementById('micLabel');
    const micTrans  = document.getElementById('micTranscript');
    const sendBtn   = document.getElementById('sendBtn');

    function toggleMic() {
        if (listening) { stopMic(); return; }
        const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SR) { micTrans.textContent = '⚠ Use Chrome/Edge'; return; }

        recognition = new SR();
        recognition.lang = 'en-US';
        recognition.interimResults = true;
        recognition.continuous = false;

        recognition.onstart = () => {
            listening = true;
            micBtn.classList.add('recording');
            micLabel.textContent = 'Listening…';
            micTrans.textContent = '…';
            sendBtn.classList.remove('visible');
            finalText = '';
        };

        recognition.onresult = (e) => {
            let interim = '', final = '';
            for (let i = e.resultIndex; i < e.results.length; i++) {
                if (e.results[i].isFinal) final += e.results[i][0].transcript;
                else interim += e.results[i][0].transcript;
            }
            micTrans.textContent = final || interim || '…';
            if (final) { finalText = final.trim(); }
        };

        recognition.onerror = (e) => {
            micTrans.textContent = '⚠ ' + e.error;
            stopMic();
        };

        recognition.onend = () => {
            stopMic();
            if (finalText) {
                micTrans.textContent = '✓ ' + finalText;
                sendBtn.classList.add('visible');
                // Try to fill the Streamlit text input automatically
                fillStreamlitInput(finalText);
            }
        };

        recognition.start();
    }

    function stopMic() {
        listening = false;
        micBtn.classList.remove('recording');
        micLabel.textContent = 'Click to speak';
        if (recognition) { try { recognition.stop(); } catch(e){} }
    }

    function fillStreamlitInput(text) {
        // Walk up to parent frame and find the question input
        try {
            const inputs = window.parent.document.querySelectorAll('input[type="text"]');
            inputs.forEach(inp => {
                const ph = inp.getAttribute('placeholder') || '';
                if (ph.toLowerCase().includes('notes') || ph.toLowerCase().includes('ask')) {
                    const nativeInputValueSetter = Object.getOwnPropertyDescriptor(
                        window.parent.HTMLInputElement.prototype, 'value').set;
                    nativeInputValueSetter.call(inp, text);
                    inp.dispatchEvent(new Event('input', { bubbles: true }));
                    inp.focus();
                }
            });
        } catch(e) { console.log('Cross-frame fill:', e); }
    }

    function sendTranscript() {
        if (!finalText) return;
        fillStreamlitInput(finalText);
        micTrans.textContent = '✓ Filled: ' + finalText;
        sendBtn.classList.remove('visible');
    }
    </script>
    """, height=52, scrolling=False)

    # ── Text input form ───────────────────────────────────────────────────
    st.markdown("<div style='height:0.25rem'></div>", unsafe_allow_html=True)
    with st.form(key="question_form", clear_on_submit=True):
        qc, bc = st.columns([5, 1])
        with qc:
            question = st.text_input(
                "q", placeholder="Ask about your notes…",
                label_visibility="collapsed"
            )
        with bc:
            submit = st.form_submit_button("Send", use_container_width=True)

    if submit and question.strip():
        stats = get_stats()
        if stats["total_chunks"] == 0:
            st.error("No notes indexed yet — upload a PDF first.")
        else:
            with st.spinner("Searching and generating answer…"):
                retrieved = search(question, top_k=5)
                past      = [(q, a) for q, a, _, _, _ in st.session_state.chat_history]
                result    = generate_answer(question, retrieved, past)

            source_pages = list({s.get("page") for s in result["sources"] if s.get("page")})
            st.session_state.highlighted_pages = source_pages
            if source_pages:
                st.session_state.preview_page = sorted(source_pages)[0]

            st.session_state.chat_history.append((
                question, result["answer"], result["sources"],
                result["confidence"], result["time_taken"]
            ))
            st.session_state.qa_for_report.append({
                "question":   question,
                "answer":     result["answer"],
                "sources":    result["sources"],
                "confidence": result["confidence"],
                "time_taken": result["time_taken"]
            })
            st.rerun()