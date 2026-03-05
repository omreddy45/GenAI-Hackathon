"""
report.py — Bonus: Auto-generate a PDF report of the Q&A session using ReportLab.
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                 Table, TableStyle, HRFlowable)
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from datetime import datetime
import os


def generate_report(qa_pairs: list[dict], output_path: str = "qa_report.pdf") -> str:
    """
    Generate a formatted PDF report of the Q&A session.

    Args:
        qa_pairs: List of {question, answer, sources, confidence, time_taken}
        output_path: Where to save the PDF

    Returns:
        Path to generated PDF
    """
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=colors.HexColor("#1a1a2e"),
        spaceAfter=6
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=11,
        textColor=colors.HexColor("#666666"),
        spaceAfter=20
    )
    question_style = ParagraphStyle(
        "Question",
        parent=styles["Normal"],
        fontSize=12,
        textColor=colors.HexColor("#1a1a2e"),
        fontName="Helvetica-Bold",
        spaceAfter=6,
        leftIndent=10
    )
    answer_style = ParagraphStyle(
        "Answer",
        parent=styles["Normal"],
        fontSize=11,
        textColor=colors.HexColor("#2d2d2d"),
        spaceAfter=6,
        leftIndent=10,
        leading=16
    )
    source_style = ParagraphStyle(
        "Source",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#888888"),
        leftIndent=10,
        spaceAfter=4
    )

    story = []

    # Header
    story.append(Paragraph("📓 Notes Q&A Session Report", title_style))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%B %d, %Y at %H:%M')} | "
        f"Total Questions: {len(qa_pairs)}",
        subtitle_style
    ))
    story.append(HRFlowable(width="100%", thickness=2,
                             color=colors.HexColor("#4f46e5")))
    story.append(Spacer(1, 0.5*cm))

    # Q&A entries
    for i, qa in enumerate(qa_pairs, 1):
        # Question
        story.append(Paragraph(f"Q{i}: {qa['question']}", question_style))

        # Confidence badge
        conf = qa.get("confidence", 0)
        conf_color = "#22c55e" if conf >= 70 else "#f59e0b" if conf >= 40 else "#ef4444"
        conf_label = "High" if conf >= 70 else "Medium" if conf >= 40 else "Low"
        story.append(Paragraph(
            f'<font color="{conf_color}">● {conf_label} Confidence ({conf}%)</font>  '
            f'<font color="#aaaaaa">| {qa.get("time_taken", 0)}s</font>',
            source_style
        ))

        # Answer
        answer_text = qa["answer"].replace("\n", "<br/>")
        story.append(Paragraph(f"A: {answer_text}", answer_style))

        # Sources
        sources = qa.get("sources", [])
        if sources:
            src_parts = []
            for s in sources:
                src_parts.append(f"📄 {s['source_pdf']} — Page {s['page']} ({s['score']}%)")
            story.append(Paragraph("Sources: " + " | ".join(src_parts), source_style))

        story.append(Spacer(1, 0.3*cm))
        story.append(HRFlowable(width="100%", thickness=0.5,
                                 color=colors.HexColor("#e5e7eb")))
        story.append(Spacer(1, 0.3*cm))

    # Summary table
    if qa_pairs:
        story.append(Spacer(1, 0.5*cm))
        story.append(Paragraph("Session Summary", title_style))
        avg_conf = sum(q.get("confidence", 0) for q in qa_pairs) / len(qa_pairs)
        answered = sum(1 for q in qa_pairs
                       if "don't have enough" not in q.get("answer", "").lower())

        table_data = [
            ["Metric", "Value"],
            ["Total Questions", str(len(qa_pairs))],
            ["Answered from Notes", str(answered)],
            ["Unanswerable", str(len(qa_pairs) - answered)],
            ["Avg. Confidence", f"{avg_conf:.1f}%"],
        ]
        t = Table(table_data, colWidths=[8*cm, 6*cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4f46e5")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.HexColor("#f9fafb"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e5e7eb")),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(t)

    doc.build(story)
    print(f"✅ Report saved: {output_path}")
    return output_path