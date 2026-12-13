"""CLI tool for extracting layout-aligned Markdown or text from PDFs and images using RapidOCR."""

import argparse
import statistics
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pypdfium2 as pdfium
from rapidocr import RapidOCR


def format_spatial_layout(boxes: np.ndarray | list, txts: tuple[str, ...] | list[str]) -> str:
    """Reconstruct visual 2D alignment from RapidOCR bounding boxes and text."""
    if not txts or boxes is None or len(boxes) == 0:
        return ""

    items: list[tuple[float, float, float, float, str]] = []
    heights: list[float] = []
    char_widths: list[float] = []

    for box, text in zip(boxes, txts):
        if not text:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        height = max(y1 - y0, 1.0)
        heights.append(height)
        if len(text) > 2:
            char_widths.append((x1 - x0) / len(text))
        items.append((x0, x1, (y0 + y1) / 2.0, height, text))

    if not items:
        return ""

    med_h = statistics.median(heights)
    med_cw = statistics.median(char_widths) if char_widths else med_h * 0.55
    min_x = min(item[0] for item in items)

    items.sort(key=lambda item: item[2])
    lines: list[list[tuple[float, float, float, float, str]]] = []
    for item in items:
        if not lines or abs(item[2] - lines[-1][0][2]) > 0.55 * med_h:
            lines.append([item])
        else:
            lines[-1].append(item)

    rendered_lines: list[str] = []
    prev_y: float | None = None
    for line in lines:
        line.sort(key=lambda item: item[0])
        line_y = sum(item[2] for item in line) / len(line)
        if prev_y is not None and (line_y - prev_y) > 1.7 * med_h:
            rendered_lines.append("")
        prev_y = line_y

        buf = ""
        for x0, _, _, _, text in line:
            col = max(0, round((x0 - min_x) / med_cw))
            if len(buf) < col:
                buf += " " * (col - len(buf))
            elif buf:
                buf += " "
            buf += text
        rendered_lines.append(buf.rstrip())

    return "\n".join(rendered_lines)


def format_page_output(result, fmt: str) -> str:
    """Format a single RapidOCR result as layout-aligned or raw text."""
    if fmt == "raw":
        return "\n".join(result.txts or [])
    return format_spatial_layout(result.boxes, result.txts or [])


def ocr_pdf(ocr: RapidOCR, pdf_path: Path, scale: float = 2.0, fmt: str = "md") -> str:
    """Render each PDF page and run OCR, returning formatted text."""
    pdf = pdfium.PdfDocument(str(pdf_path))
    sections: list[str] = []
    try:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            pil_image = page.render(scale=scale).to_pil()
            result = ocr(np.array(pil_image))
            body = format_page_output(result, fmt)

            if fmt == "md":
                heading = f"## Page {page_index + 1}\n\n" if len(pdf) > 1 else ""
                sections.append(f"{heading}```text\n{body}\n```")
            else:
                if len(pdf) > 1:
                    header = f"--- Page {page_index + 1} ---"
                    sections.append(f"{header}\n{body}" if body else header)
                elif body:
                    sections.append(body)
    finally:
        pdf.close()
    return "\n\n".join(sections)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract layout-aligned Markdown or text from a PDF or image using RapidOCR."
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
        help="Output file path (default: <input>.md, or <input>.txt with --raw).",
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
        help="Output plain unaligned text (.txt) instead of layout-aligned Markdown (.md).",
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

    fmt = "raw" if args.raw else "md"
    if input_path.suffix.lower() == ".pdf":
        output_text = ocr_pdf(ocr, input_path, scale=args.scale, fmt=fmt)
    else:
        result = ocr(str(input_path))
        body = format_page_output(result, fmt)
        output_text = f"```text\n{body}\n```" if fmt == "md" else body

    default_ext = ".txt" if args.raw else ".md"
    output_path = Path(args.output) if args.output else input_path.with_suffix(default_ext)
    output_path.write_text(output_text, encoding="utf-8")
    print(output_text)
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
