"""CLI tool for extracting layout-aligned Markdown, JSON, and visual HTML from PDFs and images using RapidOCR."""

import argparse
import html
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pypdfium2 as pdfium
from PIL import Image
from rapidocr import RapidOCR


def extract_items(
    boxes: np.ndarray | list | None,
    txts: tuple[str, ...] | list[str] | None,
    scores: tuple[float, ...] | list[float] | None,
) -> list[dict[str, Any]]:
    """Normalize RapidOCR detections into a list of bounding-box dicts."""
    if not txts or boxes is None or len(boxes) == 0:
        return []

    score_list = list(scores) if scores is not None else [None] * len(txts)
    items: list[dict[str, Any]] = []
    for box, text, score in zip(boxes, txts, score_list):
        if not text:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        items.append(
            {
                "text": text,
                "score": round(float(score), 4) if score is not None else None,
                "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "yc": (y0 + y1) / 2.0,
                "height": max(y1 - y0, 1.0),
            }
        )
    return items


def format_spatial_layout(items: list[dict[str, Any]]) -> str:
    """Reconstruct visual 2D alignment from bounding-box items."""
    if not items:
        return ""

    heights = [item["height"] for item in items]
    char_widths = [
        (item["x1"] - item["x0"]) / len(item["text"])
        for item in items
        if len(item["text"]) > 2
    ]
    med_h = statistics.median(heights)
    med_cw = statistics.median(char_widths) if char_widths else med_h * 0.55
    min_x = min(item["x0"] for item in items)

    sorted_items = sorted(items, key=lambda item: item["yc"])
    lines: list[list[dict[str, Any]]] = []
    for item in sorted_items:
        if not lines or abs(item["yc"] - lines[-1][0]["yc"]) > 0.55 * med_h:
            lines.append([item])
        else:
            lines[-1].append(item)

    rendered_lines: list[str] = []
    prev_y: float | None = None
    for line in lines:
        line.sort(key=lambda item: item["x0"])
        line_y = sum(item["yc"] for item in line) / len(line)
        if prev_y is not None and (line_y - prev_y) > 1.7 * med_h:
            rendered_lines.append("")
        prev_y = line_y

        buf = ""
        for item in line:
            col = max(0, round((item["x0"] - min_x) / med_cw))
            if len(buf) < col:
                buf += " " * (col - len(buf))
            elif buf:
                buf += " "
            buf += item["text"]
        rendered_lines.append(buf.rstrip())

    return "\n".join(rendered_lines)


def build_html_document(pages: list[dict[str, Any]], title: str) -> str:
    """Build a standalone HTML document preserving exact page dimensions and text positions."""
    page_blocks: list[str] = []
    for page in pages:
        width = page["width"]
        height = page["height"]
        spans: list[str] = []
        for block in page["blocks"]:
            x0, y0, x1, y1 = block["bbox"]
            box_w = max(x1 - x0, 1.0)
            box_h = max(y1 - y0, 1.0)
            font_size = max(8.0, round(box_h * 0.78, 1))
            text_escaped = html.escape(block["text"])
            spans.append(
                f'    <div class="ocr-box" style="left:{x0:.1f}px;top:{y0:.1f}px;'
                f'width:{box_w:.1f}px;height:{box_h:.1f}px;font-size:{font_size:.1f}px;">'
                f"{text_escaped}</div>"
            )
        page_label = (
            f'  <div class="page-label">Page {page["page"]}</div>\n'
            if len(pages) > 1
            else ""
        )
        page_blocks.append(
            f'{page_label}  <div class="ocr-page" style="width:{width}px;height:{height}px;">\n'
            + "\n".join(spans)
            + "\n  </div>"
        )

    title_escaped = html.escape(title)
    body_html = "\n".join(page_blocks)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{title_escaped}</title>
  <style>
    body {{
      margin: 24px;
      background: #e9ecef;
      font-family: "Segoe UI", Arial, sans-serif;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 24px;
    }}
    .page-label {{
      font-size: 13px;
      color: #495057;
      margin-bottom: -16px;
      font-weight: 600;
    }}
    .ocr-page {{
      position: relative;
      background: #ffffff;
      box-shadow: 0 2px 12px rgba(0, 0, 0, 0.12);
      overflow: hidden;
      flex-shrink: 0;
    }}
    .ocr-box {{
      position: absolute;
      white-space: nowrap;
      line-height: 1.05;
      color: #111111;
      user-select: text;
    }}
  </style>
</head>
<body>
{body_html}
</body>
</html>
"""


def process_image(ocr: RapidOCR, img_array: np.ndarray, page_num: int) -> dict[str, Any]:
    """Run RapidOCR on a single image array and return structured page data."""
    height, width = img_array.shape[:2]
    result = ocr(img_array)
    items = extract_items(result.boxes, result.txts, result.scores)
    layout_text = format_spatial_layout(items)
    raw_text = "\n".join(result.txts or [])
    blocks = [
        {"text": item["text"], "score": item["score"], "bbox": item["bbox"]}
        for item in items
    ]
    return {
        "page": page_num,
        "width": int(width),
        "height": int(height),
        "layout_text": layout_text,
        "raw_text": raw_text,
        "blocks": blocks,
    }


def run_ocr_pages(ocr: RapidOCR, input_path: Path, scale: float) -> list[dict[str, Any]]:
    """Run OCR across all pages of a PDF or a single image file."""
    if input_path.suffix.lower() == ".pdf":
        pdf = pdfium.PdfDocument(str(input_path))
        pages: list[dict[str, Any]] = []
        try:
            for page_index in range(len(pdf)):
                pil_image = pdf[page_index].render(scale=scale).to_pil()
                pages.append(process_image(ocr, np.array(pil_image), page_index + 1))
        finally:
            pdf.close()
        return pages

    with Image.open(input_path) as pil_image:
        rgb_image = pil_image.convert("RGB")
        return [process_image(ocr, np.array(rgb_image), 1)]


def format_markdown(pages: list[dict[str, Any]], raw: bool) -> str:
    """Format extracted pages into layout-aligned Markdown or raw text."""
    sections: list[str] = []
    multi_page = len(pages) > 1
    for page in pages:
        body = page["raw_text"] if raw else page["layout_text"]
        if raw:
            if multi_page:
                header = f"--- Page {page['page']} ---"
                sections.append(f"{header}\n{body}" if body else header)
            elif body:
                sections.append(body)
        else:
            heading = f"## Page {page['page']}\n\n" if multi_page else ""
            sections.append(f"{heading}```text\n{body}\n```")
    return "\n\n".join(sections)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract layout-aligned Markdown, JSON, and visual HTML from a PDF or image using RapidOCR."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="example.pdf",
        help="Path to a PDF or image file (default: example.pdf).",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Base output path (writes .md/.txt, .json, and .html alongside it; default: <input>).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="PDF render scale factor (default: 2.0).",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Write plain unaligned .txt instead of layout-aligned .md (still writes .json and .html).",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="Enable CUDA execution provider (requires onnxruntime-gpu + CUDA libs).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.is_file():
        raise SystemExit(f"File not found: {input_path.resolve()}")

    if args.cuda:
        ort.preload_dlls()
    ocr = RapidOCR(params={"EngineConfig.onnxruntime.use_cuda": args.cuda})

    pages = run_ocr_pages(ocr, input_path, scale=args.scale)
    base_path = Path(args.output) if args.output else input_path

    text_ext = ".txt" if args.raw else ".md"
    text_path = base_path.with_suffix(text_ext)
    json_path = base_path.with_suffix(".json")
    html_path = base_path.with_suffix(".html")

    text_output = format_markdown(pages, raw=args.raw)
    json_payload = {
        "source": input_path.name,
        "page_count": len(pages),
        "pages": pages,
    }
    html_output = build_html_document(pages, title=input_path.name)

    text_path.write_text(text_output, encoding="utf-8")
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path.write_text(html_output, encoding="utf-8")

    print(text_output)
    print(f"\nSaved to:\n- {text_path}\n- {json_path}\n- {html_path}")


if __name__ == "__main__":
    main()
