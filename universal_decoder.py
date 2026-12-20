"""Universal document-to-Markdown/JSON/HTML decoder.

Automatically chooses the fastest accurate path per page:
1. Direct Unicode PDF text extraction (~20 pages/s)
2. Legacy Hindi font decoding (Kruti Dev / Vivek / DevLys -> Unicode) (~20 pages/s)
3. Automatic RapidOCR fallback for scanned PDF pages or image files
"""

import argparse
import ctypes
import time
from pathlib import Path
from typing import Any

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

from krutidev import is_legacy_hindi_font, krutidev_to_unicode
from main import (
    _build_rapidocr_params,
    format_spatial_layout,
    parse_page_selection,
    process_image,
    resolve_input_path,
    write_outputs,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".tsv", ".json", ".xml", ".html", ".htm"}


def _is_broken_devanagari_font(font_name: str, ch: str) -> bool:
    """Detect subsetted ArialUnicodeMS fonts that have broken Devanagari /ToUnicode CMaps."""
    return "+" in font_name and "arialunicodems" in font_name.lower() and "\u0900" <= ch <= "\u097f"


def extract_pdf_page_spans(
    page: pdfium.PdfPage, scale: float
) -> tuple[
    list[dict[str, Any]],
    list[tuple[float, float, float, float]],
    list[tuple[float, float, float, float]],
    int,
    int,
]:
    """Extract text spans + bounding boxes from a PDF page's embedded text layer.

    Also returns bounding boxes for:
    - masthead_regions: xxxGIDHxxx/xxxGIDExxx vector masthead markers
    - broken_font_regions: subsetted ArialUnicodeMS Devanagari with broken /ToUnicode CMaps
    """
    pw, ph = page.get_size()
    width_px = int(round(pw * scale))
    height_px = int(round(ph * scale))
    tp = page.get_textpage()
    n_chars = tp.count_chars()

    buf = ctypes.create_string_buffer(256)
    flags = ctypes.c_int()
    spans: list[dict[str, Any]] = []
    masthead_regions: list[tuple[float, float, float, float]] = []
    broken_font_regions: list[tuple[float, float, float, float]] = []
    cur_chars: list[str] = []
    cur_legacy: bool | None = None
    cur_broken: bool = False
    cur_box: list[float] | None = None
    prev_x1: float | None = None
    prev_yc: float | None = None

    def flush_span() -> None:
        if not cur_chars or cur_box is None:
            return
        raw_s = "".join(cur_chars).strip()
        if not raw_s:
            return
        if raw_s in ("xxxGIDHxxx", "xxxGIDExxx"):
            is_hindi = raw_s == "xxxGIDHxxx"
            masthead_text = "भारत का राजपत्र" if is_hindi else "The Gazette of India"
            y_shift = (60.0 if is_hindi else 36.0) * scale
            my0 = max(0.0, cur_box[1] - y_shift)
            my1 = max(my0 + 12.0 * scale, cur_box[3] - y_shift)
            mx0 = max(0.0, (float(width_px) - len(masthead_text) * 8.0 * scale) / 2.0)
            mx1 = min(float(width_px), mx0 + len(masthead_text) * 8.0 * scale)
            spans.append(
                {
                    "text": masthead_text,
                    "score": 1.0,
                    "bbox": [round(mx0, 2), round(my0, 2), round(mx1, 2), round(my1, 2)],
                    "x0": mx0,
                    "y0": my0,
                    "x1": mx1,
                    "y1": my1,
                    "yc": (my0 + my1) / 2.0,
                    "height": max(my1 - my0, 1.0),
                    "broken": False,
                }
            )
            return
        if cur_broken:
            pad = 4.0 * scale
            broken_font_regions.append(
                (
                    max(0.0, cur_box[0] - pad),
                    max(0.0, cur_box[1] - pad),
                    min(float(width_px), cur_box[2] + pad),
                    min(float(height_px), cur_box[3] + pad),
                )
            )
            # Keep decoded text as fallback when --ocr-broken-fonts is not enabled
        text_s = krutidev_to_unicode(raw_s) if cur_legacy else raw_s
        spans.append(
            {
                "text": text_s,
                "score": 1.0,
                "bbox": [round(v, 2) for v in cur_box],
                "x0": cur_box[0],
                "y0": cur_box[1],
                "x1": cur_box[2],
                "y1": cur_box[3],
                "yc": (cur_box[1] + cur_box[3]) / 2.0,
                "height": max(cur_box[3] - cur_box[1], 1.0),
                "broken": cur_broken,
            }
        )

    for ci in range(n_chars):
        ch = tp.get_text_range(ci, 1)
        if ch in ("\r", "\n", "\x00"):
            flush_span()
            cur_chars, cur_legacy, cur_broken, cur_box = [], None, False, None
            prev_x1, prev_yc = None, None
            continue

        left, bottom, right, top = tp.get_charbox(ci)
        x0 = left * scale
        x1 = right * scale
        y0 = (ph - top) * scale
        y1 = (ph - bottom) * scale
        if x1 <= x0 and ch == " ":
            if cur_chars:
                cur_chars.append(" ")
            continue

        yc = (y0 + y1) / 2.0
        ch_h = max(y1 - y0, 6.0)
        font_size_px = max(pdfium_c.FPDFText_GetFontSize(tp, ci) * scale, ch_h, 8.0 * scale)
        font_name = ""
        if pdfium_c.FPDFText_GetFontInfo(tp, ci, buf, 256, ctypes.byref(flags)):
            font_name = buf.value.decode("utf-8", "ignore")
        legacy = is_legacy_hindi_font(font_name)
        broken = _is_broken_devanagari_font(font_name, ch)

        new_line = prev_yc is not None and abs(yc - prev_yc) > 0.75 * font_size_px
        big_gap = prev_x1 is not None and (x0 - prev_x1) > 1.2 * font_size_px
        font_switch = cur_legacy is not None and legacy != cur_legacy and ch != " "

        if new_line or big_gap or font_switch:
            flush_span()
            cur_chars, cur_legacy, cur_broken, cur_box = [], None, False, None

        if cur_legacy is None:
            cur_legacy = legacy
        if broken:
            cur_broken = True
        cur_chars.append(ch)
        if cur_box is None:
            cur_box = [x0, y0, x1, y1]
        else:
            cur_box[0] = min(cur_box[0], x0)
            cur_box[1] = min(cur_box[1], y0)
            cur_box[2] = max(cur_box[2], x1)
            cur_box[3] = max(cur_box[3], y1)
        prev_x1 = x1
        prev_yc = yc

    flush_span()
    return spans, masthead_regions, broken_font_regions, width_px, height_px


def extract_pdf_image_boxes(
    page: pdfium.PdfPage, scale: float, ph: float, min_px: float = 40.0
) -> list[tuple[float, float, float, float]]:
    """Return top-down pixel bounding boxes for embedded image objects on a PDF page."""
    boxes: list[tuple[float, float, float, float]] = []
    n_objs = pdfium_c.FPDFPage_CountObjects(page)
    l, b, r, t = ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
    for i in range(n_objs):
        obj = pdfium_c.FPDFPage_GetObject(page, i)
        if pdfium_c.FPDFPageObj_GetType(obj) != pdfium_c.FPDF_PAGEOBJ_IMAGE:
            continue
        if pdfium_c.FPDFPageObj_GetBounds(obj, ctypes.byref(l), ctypes.byref(b), ctypes.byref(r), ctypes.byref(t)):
            x0 = max(0.0, l.value * scale)
            x1 = max(x0, r.value * scale)
            y0 = max(0.0, (ph - t.value) * scale)
            y1 = max(y0, (ph - b.value) * scale)
            if (x1 - x0) >= min_px and (y1 - y0) >= 20.0:
                boxes.append((x0, y0, x1, y1))
    return boxes


def _merge_boxes(boxes: list[tuple[float, float, float, float]], gap_y: float = 12.0) -> list[tuple[float, float, float, float]]:
    """Merge overlapping or vertically adjacent OCR regions to minimize OCR calls."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: (b[1], b[0]))
    merged: list[list[float]] = [list(ordered[0])]
    for x0, y0, x1, y1 in ordered[1:]:
        last = merged[-1]
        if y0 <= last[3] + gap_y:
            last[0] = min(last[0], x0)
            last[1] = min(last[1], y0)
            last[2] = max(last[2], x1)
            last[3] = max(last[3], y1)
        else:
            merged.append([x0, y0, x1, y1])
    return [(b[0], b[1], b[2], b[3]) for b in merged]


def _box_has_text(img_box: tuple[float, float, float, float], spans: list[dict[str, Any]]) -> bool:
    """Check if embedded text spans already cover this image region."""
    ix0, iy0, ix1, iy1 = img_box
    for s in spans:
        cx = (s["x0"] + s["x1"]) / 2.0
        cy = (s["y0"] + s["y1"]) / 2.0
        if ix0 <= cx <= ix1 and iy0 <= cy <= iy1:
            return True
    return False


def decode_universal(
    input_path: Path,
    scale: float = 1.5,
    lang: str = "hi",
    use_cuda: bool = False,
    min_text_chars: int = 15,
    pages_spec: str | None = None,
    force_ocr: bool = False,
    ocr_broken_fonts: bool = False,
    on_page_done: Any = None,
) -> list[dict[str, Any]]:
    """Decode PDF, image, or text file using direct decoding with automatic OCR fallback."""
    ext = input_path.suffix.lower()
    ocr_engine = None

    def get_ocr():
        nonlocal ocr_engine
        if ocr_engine is None:
            import onnxruntime as ort
            from rapidocr import RapidOCR

            if use_cuda:
                ort.preload_dlls()
            ocr_engine = RapidOCR(
                params=_build_rapidocr_params(
                    use_cuda=use_cuda,
                    threads_per_worker=4,
                    lang=lang,
                    use_cls=False,
                )
            )
        return ocr_engine

    if ext in TEXT_EXTENSIONS:
        content = input_path.read_text(encoding="utf-8", errors="replace")
        return [
            {
                "page": 1,
                "scale": 1.0,
                "engine": "text",
                "width": 900,
                "height": 1200,
                "avg_score": 1.0,
                "layout_text": content,
                "raw_text": content,
                "blocks": [],
            }
        ]

    if ext in IMAGE_EXTENSIONS:
        with Image.open(input_path) as img:
            rgb = img.convert("RGB")
            page_data = process_image(get_ocr(), np.array(rgb), 1, 1.0)
            page_data["engine"] = "rapidocr"
            return [page_data]

    if ext != ".pdf":
        raise SystemExit(f"Unsupported file format: {ext}")

    pdf = pdfium.PdfDocument(str(input_path))
    pages: list[dict[str, Any]] = []
    direct_count = 0
    hybrid_count = 0
    ocr_count = 0
    try:
        selected = parse_page_selection(pages_spec, len(pdf))
        total_pages = len(selected)
        print(f"Processing {total_pages} page(s) from {input_path.name}...", flush=True)
        for pos, page_idx in enumerate(selected, 1):
            page = pdf[page_idx]
            _, ph = page.get_size()
            spans, masthead_regions, broken_regions, width_px, height_px = ([], [], [], 0, 0)
            total_chars = 0
            if not force_ocr:
                spans, masthead_regions, broken_regions, width_px, height_px = extract_pdf_page_spans(page, scale)
                if ocr_broken_fonts:
                    spans = [s for s in spans if not s.get("broken")]
                    ocr_regions = masthead_regions + broken_regions
                else:
                    ocr_regions = masthead_regions
                total_chars = sum(len(s["text"].strip()) for s in spans) + len(ocr_regions)

            if not force_ocr and total_chars >= min_text_chars:
                img_boxes = [
                    box
                    for box in extract_pdf_image_boxes(page, scale, ph)
                    if not _box_has_text(box, spans)
                ]
                all_ocr_regions = _merge_boxes(img_boxes + ocr_regions)
                engine_tag = "pdf-direct"
                if all_ocr_regions:
                    pil_full = page.render(scale=scale).to_pil().convert("RGB")
                    ocr = get_ocr()
                    ocr_added = 0
                    existing_count = len(spans)
                    for ix0, iy0, ix1, iy1 in all_ocr_regions:
                        crop = pil_full.crop((int(ix0), int(iy0), int(ix1), int(iy1)))
                        res = ocr(np.array(crop))
                        if not res.txts or res.boxes is None:
                            continue
                        score_list = list(res.scores) if res.scores is not None else [None] * len(res.txts)
                        for b, txt, sc in zip(res.boxes, res.txts, score_list):
                            if not txt:
                                continue
                            xs = [float(p[0]) + ix0 for p in b]
                            ys = [float(p[1]) + iy0 for p in b]
                            bx0, bx1 = min(xs), max(xs)
                            by0, by1 = min(ys), max(ys)
                            cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
                            if any(
                                s["x0"] <= cx <= s["x1"] and s["y0"] <= cy <= s["y1"]
                                for s in spans[:existing_count]
                            ):
                                continue
                            spans.append(
                                {
                                    "text": txt,
                                    "score": round(float(sc), 4) if sc is not None else None,
                                    "bbox": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                                    "x0": bx0,
                                    "y0": by0,
                                    "x1": bx1,
                                    "y1": by1,
                                    "yc": (by0 + by1) / 2.0,
                                    "height": max(by1 - by0, 1.0),
                                }
                            )
                            ocr_added += 1
                    if ocr_added:
                        hybrid_count += 1
                        engine_tag = "pdf-direct+ocr"
                    else:
                        direct_count += 1
                else:
                    direct_count += 1

                layout_text = format_spatial_layout(spans)
                raw_text = "\n".join(s["text"] for s in spans)
                blocks = [
                    {"text": s["text"], "score": s["score"], "bbox": s["bbox"]}
                    for s in spans
                ]
                scores = [b["score"] for b in blocks if b["score"] is not None]
                avg_score = round(sum(scores) / len(scores), 4) if scores else 1.0
                page_data = {
                    "page": page_idx + 1,
                    "scale": scale,
                    "engine": engine_tag,
                    "width": width_px,
                    "height": height_px,
                    "avg_score": avg_score,
                    "layout_text": layout_text,
                    "raw_text": raw_text,
                    "blocks": blocks,
                }
                pages.append(page_data)
            else:
                ocr_count += 1
                pil_image = page.render(scale=scale).to_pil().convert("RGB")
                page_data = process_image(get_ocr(), np.array(pil_image), page_idx + 1, scale)
                page_data["engine"] = "rapidocr-fallback"
                pages.append(page_data)

            print(
                f"[{pos}/{total_pages}] Page {page_idx + 1} ({page_data['engine']}) -> {len(page_data['blocks'])} blocks",
                flush=True,
            )
            if on_page_done is not None:
                on_page_done(page_data, list(pages))
    finally:
        pdf.close()

    print(
        f"Mode breakdown: {direct_count} direct PDF, {hybrid_count} mixed PDF+image OCR, {ocr_count} full-page OCR",
        flush=True,
    )
    return pages


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Universal document decoder (direct PDF/Kruti-Dev decoding + automatic OCR fallback)."
    )
    parser.add_argument("input", help="Path to a PDF, image, or text file.")
    parser.add_argument("-o", "--output", help="Base output path (default: <input>.universal).")
    parser.add_argument("--scale", type=float, default=1.5, help="Render/coordinate scale (default: 1.5).")
    parser.add_argument("--pages", default=None, help="1-based PDF page range, e.g. '1-50'.")
    parser.add_argument("--lang", default="hi", help="Fallback OCR language ('hi' or 'default').")
    parser.add_argument("--force-ocr", action="store_true", help="Force RapidOCR on every page.")
    parser.add_argument(
        "--ocr-broken-fonts",
        action="store_true",
        help="Also OCR subsetted ArialUnicodeMS Devanagari spans that have broken /ToUnicode CMaps.",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=10,
        help="Write incremental outputs every N pages (default: 10).",
    )
    parser.add_argument("--cuda", action="store_true", help="Use CUDA for OCR fallback pages.")
    parser.add_argument("--raw", action="store_true", help="Write .txt instead of .md.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = resolve_input_path(args.input)
    if not input_path.is_file():
        raise SystemExit(f"File not found: {input_path.resolve()}")
    if input_path.stat().st_size == 0:
        raise SystemExit(f"File is empty (0 bytes): {input_path.resolve()}")

    base_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}.universal")

    def flush_page(page_data: dict[str, Any], pages_so_far: list[dict[str, Any]]) -> None:
        if args.flush_every <= 0 or len(pages_so_far) % args.flush_every != 0:
            return
        text_path, json_path, html_path = write_outputs(pages_so_far, input_path, base_path, raw=args.raw)
        print(
            f"  -> Saved {len(pages_so_far)} page(s) in {text_path.name}, {json_path.name}, {html_path.name}",
            flush=True,
        )

    t0 = time.perf_counter()
    pages = decode_universal(
        input_path=input_path,
        scale=args.scale,
        lang=args.lang,
        use_cuda=args.cuda,
        pages_spec=args.pages,
        force_ocr=args.force_ocr,
        ocr_broken_fonts=args.ocr_broken_fonts,
        on_page_done=flush_page,
    )
    elapsed = time.perf_counter() - t0
    text_path, json_path, html_path = write_outputs(pages, input_path, base_path, raw=args.raw)

    all_scores = [b["score"] for pg in pages for b in pg["blocks"] if b["score"] is not None]
    total_chars = sum(len(pg["layout_text"]) for pg in pages)
    total_words = sum(len(pg["layout_text"].split()) for pg in pages)
    avg_conf = f"{sum(all_scores) / len(all_scores):.4f}" if all_scores else "1.0000"
    print(
        f"Completed {len(pages)} page(s) in {elapsed:.2f}s ({len(pages) / max(elapsed, 1e-6):.2f} pages/s)."
        f"\nTotal Stats: blocks={len(all_scores)}, words={total_words}, chars={total_chars}, avg_conf={avg_conf}"
        f"\nFinal files:\n- {text_path} ({text_path.stat().st_size} B)\n- {json_path} ({json_path.stat().st_size} B)\n- {html_path} ({html_path.stat().st_size} B)"
    )


if __name__ == "__main__":
    main()
