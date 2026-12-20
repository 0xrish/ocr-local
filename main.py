"""CLI tool for extracting layout-aligned Markdown, JSON, and visual HTML from PDFs and images using RapidOCR."""

import argparse
import html
import json
import os
import statistics
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np
import onnxruntime as ort
import pypdfium2 as pdfium
from PIL import Image
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

from krutidev import is_legacy_hindi_font, krutidev_to_unicode

_WORKER_OCR: RapidOCR | None = None


def _build_rapidocr_params(
    use_cuda: bool,
    threads_per_worker: int,
    lang: str,
    use_cls: bool = True,
    det_tiny: bool = False,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "Global.use_cls": use_cls,
        "EngineConfig.onnxruntime.use_cuda": use_cuda,
        "EngineConfig.onnxruntime.intra_op_num_threads": threads_per_worker,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Rec.rec_batch_num": 4 if use_cuda else 16,
    }
    if det_tiny:
        params["Det.model_type"] = ModelType.TINY
    lang_norm = lang.lower().strip()
    if lang_norm in ("hi", "hindi", "devanagari"):
        params["Rec.ocr_version"] = OCRVersion.PPOCRV5
        params["Rec.lang_type"] = LangRec.DEVANAGARI
        params["Rec.model_type"] = ModelType.MOBILE
    return params


def _init_worker(
    use_cuda: bool, threads_per_worker: int, lang: str, use_cls: bool, det_tiny: bool
) -> None:
    """Initialize one RapidOCR engine per worker process."""
    global _WORKER_OCR
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    if use_cuda:
        ort.preload_dlls()
    _WORKER_OCR = RapidOCR(
        params=_build_rapidocr_params(
            use_cuda, threads_per_worker, lang, use_cls=use_cls, det_tiny=det_tiny
        )
    )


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
        if page["blocks"]:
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
        else:
            spans.append(
                f'    <pre class="hunyuan-text">{html.escape(page["layout_text"])}</pre>'
            )
        page_label = (
            f'  <div class="page-label">Page {page["page"]}</div>\n'
            if len(pages) > 1
            else ""
        )
        page_blocks.append(
            f'{page_label}  <div class="ocr-page" style="width:{width}px;min-height:{height}px;">\n'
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
    .hunyuan-text {{
      margin: 0;
      padding: 32px;
      white-space: pre-wrap;
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 14px;
      line-height: 1.5;
      color: #111111;
    }}
  </style>
</head>
<body>
{body_html}
</body>
</html>
"""


def process_image(
    ocr: RapidOCR, img_array: np.ndarray, page_num: int, scale: float
) -> dict[str, Any]:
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
    scores = [b["score"] for b in blocks if b["score"] is not None]
    avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0
    return {
        "page": page_num,
        "scale": scale,
        "width": int(width),
        "height": int(height),
        "avg_score": avg_score,
        "layout_text": layout_text,
        "raw_text": raw_text,
        "blocks": blocks,
    }


def _ocr_pdf_task(task: tuple[str, int, float]) -> dict[str, Any]:
    """Worker task: render a single PDF page at the given scale and run OCR."""
    if _WORKER_OCR is None:
        raise RuntimeError("Worker OCR engine is not initialized.")
    pdf_path_str, page_index, scale = task
    pdf = pdfium.PdfDocument(pdf_path_str)
    try:
        pil_image = pdf[page_index].render(scale=scale).to_pil()
        return process_image(_WORKER_OCR, np.array(pil_image), page_index + 1, scale)
    finally:
        pdf.close()


def _ocr_image_task(task: tuple[str, float]) -> dict[str, Any]:
    """Worker task: load an image, optionally upscale, and run OCR."""
    if _WORKER_OCR is None:
        raise RuntimeError("Worker OCR engine is not initialized.")
    image_path_str, factor = task
    with Image.open(image_path_str) as pil_image:
        rgb_image = pil_image.convert("RGB")
        if factor != 1.0:
            new_size = (
                max(1, round(rgb_image.width * factor)),
                max(1, round(rgb_image.height * factor)),
            )
            rgb_image = rgb_image.resize(new_size, Image.Resampling.LANCZOS)
        return process_image(_WORKER_OCR, np.array(rgb_image), 1, factor)


def _page_quality_key(page: dict[str, Any]) -> tuple[float, float]:
    """Score a page pass by average confidence, then confidence-weighted char count."""
    weighted_chars = sum(
        len(b["text"]) * (b["score"] or 0.0) for b in page["blocks"]
    )
    return (round(page["avg_score"], 3), weighted_chars)


def select_best_page_pass(pass_a: dict[str, Any], pass_b: dict[str, Any]) -> dict[str, Any]:
    """Pick the higher-accuracy pass between two dual-run candidates."""
    winner = pass_a if _page_quality_key(pass_a) >= _page_quality_key(pass_b) else pass_b
    selected = dict(winner)
    selected["dual_pass"] = {
        "pass_a": {"scale": pass_a["scale"], "avg_score": pass_a["avg_score"], "blocks": len(pass_a["blocks"])},
        "pass_b": {"scale": pass_b["scale"], "avg_score": pass_b["avg_score"], "blocks": len(pass_b["blocks"])},
        "selected_scale": winner["scale"],
    }
    return selected


def write_outputs(
    pages: list[dict[str, Any]],
    input_path: Path,
    base_path: Path,
    raw: bool,
) -> tuple[Path, Path, Path]:
    """Write .md/.txt, .json, and .html outputs for all completed pages so far."""
    ordered_pages = sorted(pages, key=lambda p: p["page"])
    text_ext = ".txt" if raw else ".md"
    text_path = base_path.with_suffix(text_ext)
    json_path = base_path.with_suffix(".json")
    html_path = base_path.with_suffix(".html")

    text_output = format_markdown(ordered_pages, raw=raw)
    json_payload = {
        "source": input_path.name,
        "page_count": len(ordered_pages),
        "pages": ordered_pages,
    }
    html_output = build_html_document(ordered_pages, title=input_path.name)

    text_path.write_text(text_output, encoding="utf-8")
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path.write_text(html_output, encoding="utf-8")
    return text_path, json_path, html_path


def parse_page_selection(spec: str | None, total_pages: int) -> list[int]:
    """Parse a 1-based page selection like '1-5' or '1,3,5' into 0-based indices."""
    if not spec:
        return list(range(total_pages))
    indices: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = max(1, int(start_s))
            end = min(total_pages, int(end_s))
            for p in range(start, end + 1):
                if p - 1 not in seen:
                    seen.add(p - 1)
                    indices.append(p - 1)
        else:
            p = int(part)
            if 1 <= p <= total_pages and p - 1 not in seen:
                seen.add(p - 1)
                indices.append(p - 1)
    if not indices:
        raise SystemExit(f"No valid pages selected from '{spec}' (PDF has {total_pages} pages).")
    return indices


def run_ocr_pages(
    input_path: Path,
    scale: float,
    dual_scale: float,
    dual: bool,
    workers: int | None,
    use_cuda: bool,
    hybrid: bool = False,
    lang: str = "default",
    use_cls: bool = True,
    det_tiny: bool = False,
    pages_spec: str | None = None,
    on_page_done: Any = None,
) -> list[dict[str, Any]]:
    """Run single- or dual-pass OCR concurrently across multiple worker processes."""
    is_pdf = input_path.suffix.lower() == ".pdf"
    if is_pdf:
        pdf = pdfium.PdfDocument(str(input_path))
        total_pages = len(pdf)
        pdf.close()
        selected_indices = parse_page_selection(pages_spec, total_pages)
        scales = [scale, dual_scale] if dual and dual_scale != scale else [scale]
        tasks = [
            (str(input_path), page_idx, s)
            for page_idx in selected_indices
            for s in scales
        ]
        page_numbers = [idx + 1 for idx in selected_indices]
        expected_per_page = len(scales)
        worker_fn = _ocr_pdf_task
    else:
        selected_indices = [0]
        page_numbers = [1]
        factors = [1.0, 1.5] if dual else [1.0]
        tasks = [(str(input_path), f) for f in factors]
        expected_per_page = len(factors)
        worker_fn = _ocr_image_task

    cpu_cores = os.cpu_count() or 4
    total_tasks = len(tasks)
    if hybrid and total_tasks > 1:
        cpu_workers = max(1, min(workers if workers is not None else 3, cpu_cores - 1, total_tasks - 1))
        threads_per_cpu = max(1, (cpu_cores - 1) // cpu_workers)
        print(
            f"Processing {len(page_numbers)} page(s) ({total_tasks} task(s)) in HYBRID mode (1 GPU + {cpu_workers} CPU workers)...",
            flush=True,
        )
    elif use_cuda:
        max_workers = 1
        threads_per_worker = max(1, cpu_cores)
        print(f"Processing {len(page_numbers)} page(s) ({total_tasks} task(s)) with 1 GPU worker...", flush=True)
    else:
        max_workers = max(1, min(workers if workers is not None else min(cpu_cores, 4), total_tasks))
        threads_per_worker = max(1, cpu_cores // max_workers)
        print(f"Processing {len(page_numbers)} page(s) ({total_tasks} task(s)) with {max_workers} CPU worker(s)...", flush=True)

    by_page: dict[int, list[dict[str, Any]]] = {}
    completed_pages: dict[int, dict[str, Any]] = {}

    def handle_result(idx: int, res: dict[str, Any], tag: str = "") -> None:
        page_num = res["page"]
        prefix = f"[{tag}] " if tag else ""
        print(
            f"[{idx}/{total_tasks}] {prefix}Page {page_num} (scale={res['scale']}) -> {len(res['blocks'])} blocks (avg={res['avg_score']:.3f})",
            flush=True,
        )
        candidates = by_page.setdefault(page_num, [])
        candidates.append(res)
        if len(candidates) == expected_per_page:
            final_page = (
                select_best_page_pass(candidates[0], candidates[1])
                if len(candidates) == 2
                else candidates[0]
            )
            completed_pages[page_num] = final_page
            if on_page_done is not None:
                on_page_done(final_page, [completed_pages[k] for k in sorted(completed_pages)])

    if hybrid and total_tasks > 1:
        task_iter = iter(tasks)
        done_count = 0
        with (
            ProcessPoolExecutor(
                max_workers=1,
                initializer=_init_worker,
                initargs=(True, 1, lang, use_cls, det_tiny),
            ) as gpu_exec,
            ProcessPoolExecutor(
                max_workers=cpu_workers,
                initializer=_init_worker,
                initargs=(False, threads_per_cpu, lang, use_cls, det_tiny),
            ) as cpu_exec,
        ):
            in_flight: dict[Any, tuple[Any, str]] = {}
            for _ in range(1):
                t = next(task_iter, None)
                if t is not None:
                    in_flight[gpu_exec.submit(worker_fn, t)] = (gpu_exec, "GPU")
            for _ in range(cpu_workers):
                t = next(task_iter, None)
                if t is not None:
                    in_flight[cpu_exec.submit(worker_fn, t)] = (cpu_exec, "CPU")

            while in_flight:
                done_set, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done_set:
                    exec_ref, tag = in_flight.pop(fut)
                    done_count += 1
                    handle_result(done_count, fut.result(), tag=tag)
                    next_t = next(task_iter, None)
                    if next_t is not None:
                        in_flight[exec_ref.submit(worker_fn, next_t)] = (exec_ref, tag)
    elif max_workers == 1:
        _init_worker(use_cuda, threads_per_worker, lang, use_cls, det_tiny)
        for idx, t in enumerate(tasks, 1):
            handle_result(idx, worker_fn(t))
    else:
        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_worker,
            initargs=(use_cuda, threads_per_worker, lang, use_cls, det_tiny),
        ) as executor:
            futures = [executor.submit(worker_fn, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futures), 1):
                handle_result(idx, fut.result())

    return [completed_pages[p] for p in page_numbers]


def run_hunyuan_pages(
    input_path: Path,
    model_dir: str,
    scale: float,
    prompt: str,
    max_new_tokens: int,
    quantize: bool = True,
    pages_spec: str | None = None,
    on_page_done: Any = None,
) -> list[dict[str, Any]]:
    """Run local HunyuanOCR-1.5 VLM page-by-page with incremental flushing."""
    import torch
    from transformers import AutoProcessor, HunYuanVLForConditionalGeneration

    use_gpu = torch.cuda.is_available()
    if not use_gpu:
        threads = os.cpu_count() or 8
        torch.set_num_threads(threads)
        torch.set_flush_denormal(True)

    print(f"Loading HunyuanOCR from {model_dir}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    dtype = torch.float16 if use_gpu else torch.float32
    device_map = "auto" if use_gpu else None
    model = HunYuanVLForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval()

    if not use_gpu and quantize:
        print("Applying CPU INT8 dynamic quantization for faster inference...", flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", UserWarning)
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )

    pil_pages: list[tuple[int, Image.Image]] = []
    if input_path.suffix.lower() == ".pdf":
        pdf = pdfium.PdfDocument(str(input_path))
        try:
            selected_indices = parse_page_selection(pages_spec, len(pdf))
            for idx in selected_indices:
                pil_pages.append((idx + 1, pdf[idx].render(scale=scale).to_pil().convert("RGB")))
        finally:
            pdf.close()
    else:
        with Image.open(input_path) as img:
            pil_pages.append((1, img.convert("RGB")))

    pages: list[dict[str, Any]] = []
    total = len(pil_pages)
    for pos, (page_num, pil_image) in enumerate(pil_pages, 1):
        print(f"[{pos}/{total}] Generating Page {page_num} ({pil_image.width}x{pil_image.height})...", flush=True)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1] :]
        text = processor.batch_decode(
            gen, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        page_data = {
            "page": page_num,
            "scale": scale,
            "engine": "hunyuan",
            "width": pil_image.width,
            "height": pil_image.height,
            "avg_score": None,
            "layout_text": text,
            "raw_text": text,
            "blocks": [],
        }
        pages.append(page_data)
        print(f"[{pos}/{total}] Page {page_num} (HunyuanOCR) -> {len(text)} chars", flush=True)
        if on_page_done is not None:
            on_page_done(page_data, list(pages))

    return pages


def run_pdf_text_pages(
    input_path: Path,
    scale: float,
    pages_spec: str | None = None,
    on_page_done: Any = None,
) -> list[dict[str, Any]]:
    """Extract embedded PDF text + bounding boxes directly via pypdfium2 (converting legacy Hindi fonts)."""
    import ctypes
    import pypdfium2.raw as pdfium_c

    if input_path.suffix.lower() != ".pdf":
        raise SystemExit("--engine pdf only supports .pdf files.")

    pdf = pdfium.PdfDocument(str(input_path))
    pages: list[dict[str, Any]] = []
    buf = ctypes.create_string_buffer(256)
    flags = ctypes.c_int()

    try:
        selected_indices = parse_page_selection(pages_spec, len(pdf))
        total = len(selected_indices)
        print(f"Extracting {total} page(s) directly via pypdfium2 text layer...", flush=True)

        for pos, page_idx in enumerate(selected_indices, 1):
            page = pdf[page_idx]
            pw, ph = page.get_size()
            width_px = int(round(pw * scale))
            height_px = int(round(ph * scale))
            tp = page.get_textpage()
            n_chars = tp.count_chars()

            spans: list[dict[str, Any]] = []
            cur_chars: list[str] = []
            cur_legacy: bool | None = None
            cur_box: list[float] | None = None
            prev_x1: float | None = None
            prev_yc: float | None = None

            def flush_span() -> None:
                if not cur_chars or cur_box is None:
                    return
                raw_s = "".join(cur_chars).strip()
                if not raw_s or raw_s in ("xxxGIDHxxx", "xxxGIDExxx"):
                    return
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
                    }
                )

            for ci in range(n_chars):
                ch = tp.get_text_range(ci, 1)
                if ch in ("\r", "\n", "\x00"):
                    flush_span()
                    cur_chars, cur_legacy, cur_box = [], None, None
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

                new_line = prev_yc is not None and abs(yc - prev_yc) > 0.75 * font_size_px
                big_gap = prev_x1 is not None and (x0 - prev_x1) > 1.2 * font_size_px
                font_switch = cur_legacy is not None and legacy != cur_legacy and ch != " "

                if new_line or big_gap or font_switch:
                    flush_span()
                    cur_chars, cur_legacy, cur_box = [], None, None

                if cur_legacy is None:
                    cur_legacy = legacy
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
            layout_text = format_spatial_layout(spans)
            raw_text = "\n".join(s["text"] for s in spans)
            blocks = [
                {"text": s["text"], "score": s["score"], "bbox": s["bbox"]}
                for s in spans
            ]
            page_data = {
                "page": page_idx + 1,
                "scale": scale,
                "engine": "pdf",
                "width": width_px,
                "height": height_px,
                "avg_score": 1.0 if blocks else 0.0,
                "layout_text": layout_text,
                "raw_text": raw_text,
                "blocks": blocks,
            }
            pages.append(page_data)
            if pos % 25 == 0 or pos == total:
                print(f"[{pos}/{total}] Page {page_idx + 1} (pdf-text) -> {len(blocks)} blocks", flush=True)
            if on_page_done is not None:
                on_page_done(page_data, list(pages))
    finally:
        pdf.close()

    return pages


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
        elif page.get("engine") == "hunyuan":
            heading = f"## Page {page['page']}\n\n" if multi_page else ""
            sections.append(f"{heading}{body}")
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
        help="Primary PDF render scale factor (default: 2.0).",
    )
    parser.add_argument(
        "--dual-scale",
        type=float,
        default=3.0,
        help="Secondary PDF render scale for dual-pass accuracy check (default: 3.0).",
    )
    parser.add_argument(
        "--no-dual",
        action="store_true",
        help="Disable dual-pass verification and run a single pass per page.",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: auto, up to 4 CPU cores).",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Write plain unaligned .txt instead of layout-aligned .md (still writes .json and .html).",
    )
    parser.add_argument(
        "--lang",
        default="default",
        help="Recognition language for RapidOCR (use 'hi' or 'devanagari' for Hindi+English).",
    )
    parser.add_argument(
        "--no-cls",
        action="store_true",
        help="Skip text orientation classifier in RapidOCR for faster processing on upright pages.",
    )
    parser.add_argument(
        "--det-tiny",
        action="store_true",
        help="Use smaller/faster PP-OCRv6_det_tiny detection model in RapidOCR.",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=10,
        help="Write incremental outputs every N completed pages (0 = only at end; default: 10).",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Run 1 GPU CUDA worker + CPU workers concurrently with dynamic load balancing.",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="Enable CUDA execution provider (forces 1 worker to avoid GPU OOM).",
    )
    parser.add_argument(
        "--engine",
        choices=("rapidocr", "hunyuan", "pdf"),
        default="rapidocr",
        help="OCR engine to use: rapidocr (default), hunyuan (VLM), or pdf (ultra-fast embedded text + Kruti Dev).",
    )
    parser.add_argument(
        "--model-dir",
        default="D:/ocr/HunyuanOCR",
        help="Local path or HF repo ID for HunyuanOCR (default: D:/ocr/HunyuanOCR).",
    )
    parser.add_argument(
        "--prompt",
        default="Extract all text from the document image in clean Markdown format, preserving reading order and tables.",
        help="Prompt for HunyuanOCR VLM.",
    )
    parser.add_argument(
        "--pages",
        default=None,
        help="1-based page range/list for PDFs, e.g. '1-5' or '1,3,5' (default: all).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="Max tokens to generate per page with HunyuanOCR (default: 2048).",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Disable CPU INT8 dynamic quantization for HunyuanOCR.",
    )
    return parser.parse_args()


def resolve_input_path(raw_input: str) -> Path:
    """Resolve a local path or file:/// URI to a Path."""
    if raw_input.startswith("file://"):
        parsed = urlparse(raw_input)
        path_str = unquote(parsed.path)
        if len(path_str) >= 3 and path_str[0] == "/" and path_str[2] == ":":
            path_str = path_str[1:]
        return Path(path_str)
    return Path(raw_input)


def main() -> None:
    args = parse_args()
    input_path = resolve_input_path(args.input)
    if not input_path.is_file():
        raise SystemExit(f"File not found: {input_path.resolve()}")
    if input_path.stat().st_size == 0:
        raise SystemExit(f"File is empty (0 bytes): {input_path.resolve()}")

    base_path = Path(args.output) if args.output else input_path

    def flush_page(page_data: dict[str, Any], pages_so_far: list[dict[str, Any]]) -> None:
        if args.flush_every <= 0 or len(pages_so_far) % args.flush_every != 0:
            return
        text_path, json_path, html_path = write_outputs(
            pages_so_far, input_path, base_path, raw=args.raw
        )
        print(
            f"  -> Saved {len(pages_so_far)} page(s) in {text_path.name}, {json_path.name}, {html_path.name}",
            flush=True,
        )

    t0 = time.perf_counter()
    if args.engine == "pdf":
        pages = run_pdf_text_pages(
            input_path=input_path,
            scale=args.scale,
            pages_spec=args.pages,
            on_page_done=flush_page,
        )
    elif args.engine == "hunyuan":
        pages = run_hunyuan_pages(
            input_path=input_path,
            model_dir=args.model_dir,
            scale=args.scale,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            quantize=not args.no_quantize,
            pages_spec=args.pages,
            on_page_done=flush_page,
        )
    else:
        pages = run_ocr_pages(
            input_path=input_path,
            scale=args.scale,
            dual_scale=args.dual_scale,
            dual=not args.no_dual,
            workers=args.workers,
            use_cuda=args.cuda,
            hybrid=args.hybrid,
            lang=args.lang,
            use_cls=not args.no_cls,
            det_tiny=args.det_tiny,
            pages_spec=args.pages,
            on_page_done=flush_page,
        )

    elapsed = time.perf_counter() - t0
    text_path, json_path, html_path = write_outputs(pages, input_path, base_path, raw=args.raw)
    all_scores = [b["score"] for pg in pages for b in pg["blocks"] if b["score"] is not None]
    total_chars = sum(len(pg["layout_text"]) for pg in pages)
    total_words = sum(len(pg["layout_text"].split()) for pg in pages)
    avg_conf = f"{sum(all_scores) / len(all_scores):.4f}" if all_scores else "n/a"
    min_conf = f"{min(all_scores):.4f}" if all_scores else "n/a"
    print(
        f"\nCompleted {len(pages)} page(s) in {elapsed:.2f}s ({len(pages) / max(elapsed, 1e-6):.2f} pages/s)."
        f"\nTotal Stats: blocks={len(all_scores)}, words={total_words}, chars={total_chars}, avg_conf={avg_conf}, min_conf={min_conf}"
        f"\nFinal files:\n- {text_path} ({text_path.stat().st_size} B)\n- {json_path} ({json_path.stat().st_size} B)\n- {html_path} ({html_path.stat().st_size} B)"
    )


if __name__ == "__main__":
    main()
