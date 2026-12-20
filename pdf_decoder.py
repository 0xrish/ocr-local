"""Minimal PDF text-layer decoder: extracts embedded English + Kruti Dev Hindi to Markdown."""

import ctypes
import sys
import time
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from krutidev import is_legacy_hindi_font, krutidev_to_unicode


def decode_pdf(pdf_path: Path, max_pages: int | None = None) -> str:
    pdf = pdfium.PdfDocument(str(pdf_path))
    buf = ctypes.create_string_buffer(256)
    flags = ctypes.c_int()
    total = min(len(pdf), max_pages) if max_pages else len(pdf)
    pages_out: list[str] = []

    try:
        for page_idx in range(total):
            page = pdf[page_idx]
            _, ph = page.get_size()
            tp = page.get_textpage()
            n_chars = tp.count_chars()

            lines: list[str] = []
            cur_chars: list[str] = []
            cur_legacy: bool | None = None
            prev_x1: float | None = None
            prev_yc: float | None = None

            def flush_span() -> None:
                if not cur_chars:
                    return
                raw_s = "".join(cur_chars).strip()
                if not raw_s or raw_s in ("xxxGIDHxxx", "xxxGIDExxx"):
                    return
                text_s = krutidev_to_unicode(raw_s) if cur_legacy else raw_s
                lines.append(text_s)

            for ci in range(n_chars):
                ch = tp.get_text_range(ci, 1)
                if ch in ("\r", "\n", "\x00"):
                    flush_span()
                    cur_chars, cur_legacy = [], None
                    prev_x1, prev_yc = None, None
                    continue

                left, bottom, right, top = tp.get_charbox(ci)
                y0, y1 = ph - top, ph - bottom
                if right <= left and ch == " ":
                    if cur_chars:
                        cur_chars.append(" ")
                    continue

                yc = (y0 + y1) / 2.0
                font_size = max(pdfium_c.FPDFText_GetFontSize(tp, ci), y1 - y0, 8.0)
                font_name = ""
                if pdfium_c.FPDFText_GetFontInfo(tp, ci, buf, 256, ctypes.byref(flags)):
                    font_name = buf.value.decode("utf-8", "ignore")
                legacy = is_legacy_hindi_font(font_name)

                new_line = prev_yc is not None and abs(yc - prev_yc) > 0.75 * font_size
                big_gap = prev_x1 is not None and (left - prev_x1) > 1.2 * font_size
                font_switch = cur_legacy is not None and legacy != cur_legacy and ch != " "

                if new_line or big_gap or font_switch:
                    flush_span()
                    cur_chars, cur_legacy = [], None

                if cur_legacy is None:
                    cur_legacy = legacy
                cur_chars.append(ch)
                prev_x1, prev_yc = right, yc

            flush_span()
            pages_out.append(f"## Page {page_idx + 1}\n\n" + "\n".join(lines))
    finally:
        pdf.close()

    return "\n\n".join(pages_out)


if __name__ == "__main__":
    pdf_file = Path(sys.argv[1] if len(sys.argv) > 1 else "test2.pdf")
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    t0 = time.perf_counter()
    md_text = decode_pdf(pdf_file, max_pages=limit)
    out_file = pdf_file.with_suffix(".decoded.md")
    out_file.write_text(md_text, encoding="utf-8")
    print(f"Decoded to {out_file} in {time.perf_counter() - t0:.2f}s ({len(md_text)} chars)")
