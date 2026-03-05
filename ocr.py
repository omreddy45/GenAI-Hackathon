"""
ocr.py — Maximum-yield EasyOCR for handwriting on blank paper.
Goal: extract every possible word with high confidence.

Install: pip install easyocr opencv-python-headless numpy pymupdf
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import fitz
import numpy as np
import cv2
import easyocr

# ── Load model once globally ───────────────────────────────────────────────
print("🔧 Loading EasyOCR model...")
reader = easyocr.Reader(['en'], gpu=True, model_storage_directory='.easyocr_models')
print("✅ EasyOCR ready!")

# ── Tunable constants ──────────────────────────────────────────────────────
CONF_THRESHOLD  = 0.15   # very permissive — we want max word yield
UPSCALE_FACTOR  = 1.5    # higher = more detail for EasyOCR to read
CLAHE_CLIP      = 3.0    # contrast enhancement strength
SHARPEN_AMOUNT  = 1.6    # unsharp mask strength (1.0 = no sharpening)


def preprocess_image(img_array: np.ndarray) -> np.ndarray:
    """
    Aggressive preprocessing pipeline for handwriting on blank white paper.
    Every step is tuned to maximise word detection yield.
    """
    # ── Step 1: Grayscale ──────────────────────────────────────────────────
    if len(img_array.shape) == 3:
        # Use luminosity-weighted conversion — better than cv2.COLOR_RGB2GRAY
        # for preserving ink contrast across pen colors
        gray = np.dot(img_array[..., :3], [0.2126, 0.7152, 0.0722]).astype(np.uint8)
    else:
        gray = img_array.copy()

    # ── Step 2: Upscale ───────────────────────────────────────────────────
    # EasyOCR accuracy improves significantly with larger images
    # INTER_LANCZOS4 is the highest quality interpolation
    h, w = gray.shape
    gray = cv2.resize(gray, (int(w * UPSCALE_FACTOR), int(h * UPSCALE_FACTOR)),
                      interpolation=cv2.INTER_LANCZOS4)

    # ── Step 3: Denoise ───────────────────────────────────────────────────
    # fastNlMeansDenoising removes paper grain while preserving ink edges
    # h=10 is gentle enough not to smear thin strokes
    denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)

    # ── Step 4: CLAHE contrast enhancement ───────────────────────────────
    # Adaptive — handles pages with uneven lighting or faint ink
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8))
    contrasted = clahe.apply(denoised)

    # ── Step 5: Unsharp mask sharpening ──────────────────────────────────
    # Recovers stroke crispness lost during denoise, without ringing artifacts
    blur = cv2.GaussianBlur(contrasted, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(contrasted, SHARPEN_AMOUNT, blur, -(SHARPEN_AMOUNT - 1.0), 0)

    # ── Step 6: Gamma correction ──────────────────────────────────────────
    # Darkens ink relative to paper — makes light pen strokes pop
    gamma = 0.75
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    gamma_corrected = cv2.LUT(sharpened, lut)

    # ── Step 7: Deskew ────────────────────────────────────────────────────
    _, thresh = cv2.threshold(gamma_corrected, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) > 100:
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if 0.2 < abs(angle) < 25:
            h2, w2 = gamma_corrected.shape
            M = cv2.getRotationMatrix2D((w2 // 2, h2 // 2), angle, 1.0)
            gamma_corrected = cv2.warpAffine(
                gamma_corrected, M, (w2, h2),
                flags=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REPLICATE
            )

    # ── Step 8: Adaptive threshold binarisation ───────────────────────────
    # Converts to clean black-on-white — EasyOCR loves high contrast binary
    # blockSize=51 handles varying ink density across the page
    binary = cv2.adaptiveThreshold(
        gamma_corrected, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=51,
        C=15
    )

    # ── Step 9: Morphological closing ─────────────────────────────────────
    # Closes small gaps inside letters (dotted i's, broken strokes)
    # WITHOUT merging separate characters
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)

    return closed


def extract_text_from_image(img_array: np.ndarray, page_num: int) -> dict:
    """
    Run EasyOCR on a single page with maximum-yield parameters.
    We run TWO passes with different settings and merge results
    to catch words that one pass might miss.
    """
    processed = preprocess_image(img_array)

    # ── Pass 1: Wide merge — catches full words/phrases ───────────────────
    results_wide = reader.readtext(
        processed,
        detail=1,
        paragraph=False,
        width_ths=1.0,        # merge horizontally close boxes aggressively
        height_ths=0.8,       # allow varying line heights
        text_threshold=0.4,   # lower = catches fainter text
        low_text=0.25,        # lower = finds more text candidates
        link_threshold=0.25,  # how aggressively to link text regions
        canvas_size=1920,     # large canvas = more context for recognition
        mag_ratio=1.2,        # internal magnification
        slope_ths=0.2,        # tolerate slightly slanted handwriting
        ycenter_ths=0.6,      # vertical grouping tolerance
        add_margin=0.15,      # margin around detected boxes
    )

    # ── Pass 2: Tight merge — catches isolated words wide pass missed ─────
    results_tight = reader.readtext(
        processed,
        detail=1,
        paragraph=False,
        width_ths=0.5,
        height_ths=0.5,
        text_threshold=0.3,
        low_text=0.2,
        link_threshold=0.2,
        canvas_size=1920,
        mag_ratio=1.4,
        slope_ths=0.3,
        ycenter_ths=0.8,
        add_margin=0.2,
    )

    # ── Merge passes, deduplicate by bounding box overlap ─────────────────
    all_results = results_wide + results_tight
    merged = _deduplicate(all_results)

    # ── Sort top-to-bottom, left-to-right (bucketed into row bands) ────────
    merged.sort(key=lambda r: (round(r[0][0][1] / 40) * 40, r[0][0][0]))

    words = []
    confidences = []
    low_conf_count = 0

    for (bbox, text, conf) in merged:
        text = text.strip()
        if not text:
            continue
        if conf >= CONF_THRESHOLD:
            words.append(text)
            confidences.append(conf)
        else:
            low_conf_count += 1

    full_text = " ".join(words)
    avg_confidence = round(sum(confidences) / len(confidences), 3) if confidences else 0.0

    return {
        "page": page_num,
        "text": full_text,
        "avg_confidence": avg_confidence,
        "word_count": len(full_text.split()),
        "low_conf_skipped": low_conf_count,
    }


def _bbox_iou(box_a, box_b) -> float:
    """Compute IoU between two EasyOCR bounding boxes (4 corner points)."""
    def to_rect(box):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        return min(xs), min(ys), max(xs), max(ys)

    ax1, ay1, ax2, ay2 = to_rect(box_a)
    bx1, by1, bx2, by2 = to_rect(box_b)

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _deduplicate(results: list, iou_threshold: float = 0.4) -> list:
    """
    Remove duplicate detections from merged passes.
    Keep the higher-confidence detection when two boxes overlap significantly.
    """
    # Sort by confidence descending so we keep the best one
    results = sorted(results, key=lambda r: r[2], reverse=True)
    kept = []
    for candidate in results:
        bbox_c, _, _ = candidate
        duplicate = False
        for kept_item in kept:
            bbox_k, _, _ = kept_item
            if _bbox_iou(bbox_c, bbox_k) > iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def ocr_pdf(pdf_path: str, dpi: int = 300, key_path: str = None) -> list[dict]:
    """Main entry: PDF -> EasyOCR (dual-pass) -> list of page dicts."""
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    print(f"Processing {total_pages} page(s) via EasyOCR dual-pass (DPI={dpi})...")

    results = []
    for i, page in enumerate(doc):
        print(f"   OCR page {i+1}/{total_pages}...", end="", flush=True)

        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)

        page_data = extract_text_from_image(img_array, page_num=i + 1)
        results.append(page_data)

        skipped = page_data["low_conf_skipped"]
        conf_str = f"{page_data['avg_confidence'] * 100:.0f}% confidence"
        skip_str = f", {skipped} low-conf skipped" if skipped else ""
        print(f" done — {page_data['word_count']} words, {conf_str}{skip_str}")

    doc.close()
    print(f"\n✅ OCR complete! {total_pages} page(s) processed.")
    return results


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python ocr.py <path_to_pdf>")
        sys.exit(1)
    data = ocr_pdf(sys.argv[1])
    for p in data:
        print(f"\n--- Page {p['page']} ({p['avg_confidence']*100:.0f}%) ---")
        print(p["text"][:500] or "[No text detected]")