"""CLI tool for extracting text from PDFs and images using RapidOCR."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pypdfium2 as pdfium
from rapidocr import RapidOCR


def ocr_pdf(ocr: RapidOCR, pdf_path: Path, scale: float = 2.0) -> str:
    """Render each PDF page and run OCR, returning extracted text."""
    pdf = pdfium.PdfDocument(str(pdf_path))
    pages_text: list[str] = []
    try:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            pil_image = page.render(scale=scale).to_pil()
            result = ocr(np.array(pil_image))
            text = "\n".join(result.txts or [])
            if len(pdf) > 1:
                header = f"--- Page {page_index + 1} ---"
                pages_text.append(f"{header}\n{text}" if text else header)
            elif text:
                pages_text.append(text)
    finally:
        pdf.close()
    return "\n".join(pages_text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract text from a PDF or image using RapidOCR."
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
        help="Output .txt file path (default: <input>.txt).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="PDF render scale factor (default: 2.0).",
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

    if input_path.suffix.lower() == ".pdf":
        output_text = ocr_pdf(ocr, input_path, scale=args.scale)
    else:
        result = ocr(str(input_path))
        output_text = "\n".join(result.txts or [])

    output_path = Path(args.output) if args.output else input_path.with_suffix(".txt")
    output_path.write_text(output_text, encoding="utf-8")
    print(output_text)
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
