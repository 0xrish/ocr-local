# ocr-local

Fast, offline document extraction CLI for PDFs, images, and legacy Hindi-encoded PDFs. Outputs **2D layout-aligned Markdown (`.md`)**, **structured JSON (`.json`)**, and **aligned HTML (`.html`)** (plus optional plain `.txt`).

---

## Project Structure

```text
ocr-local/
├── universal_decoder.py  # Recommended: auto-routes PDFs, images, Kruti Dev fonts, and scans
├── main.py               # Multi-process OCR CLI (RapidOCR, HunyuanOCR-1.5 VLM, and PDF text)
├── pdf_decoder.py        # Minimal standalone PDF text-layer + Kruti Dev decoder
├── krutidev.py           # Legacy Kruti Dev 010 / Vivek / DevLys -> Unicode Devanagari converter
├── requirements.txt      # Pinned Python dependencies
├── .gitignore            # Excludes venv/, caches, PDFs, model weights, and generated outputs
└── README.md             # Project documentation
```

---

## Setup

### 1. Clone & Create Virtual Environment

#### Windows (PowerShell)

```powershell
git clone https://github.com/0xrish/ocr-local.git
cd ocr-local
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### Linux / macOS

```bash
git clone https://github.com/0xrish/ocr-local.git
cd ocr-local
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **CPU-only machines:** Replace `onnxruntime-gpu==1.26.0` in `requirements.txt` with `onnxruntime` if you do not have an NVIDIA GPU.

> **Optional (`--engine hunyuan`):** Install `torch`, `torchvision`, `transformers`, `accelerate`, and `huggingface_hub`, and place `tencent/HunyuanOCR` weights in `D:\ocr\HunyuanOCR`.

---

## How It Works

### 1. `universal_decoder.py` (Smart Auto-Router)
Automatically picks the fastest accurate path **per page**:
1. **Plain text / markup (`.txt`, `.md`, `.csv`, `.json`, `.html`, `.xml`):** Reads directly.
2. **Digital PDFs (`extract_pdf_page_spans`):** Uses `pypdfium2` + `FPDFText_GetFontInfo` to inspect each character's font and bounding box:
   - Standard Unicode spans (`TimesNewRoman`, `Arial`, `Mangal`, etc.) are kept as-is.
   - Legacy ASCII-mapped Hindi spans (`KrutiDev`, `Vivek`, `DevLys`) are converted to Unicode Devanagari via `krutidev_to_unicode()`.
   - Gazette masthead markers (`xxxGIDHxxx` / `xxxGIDExxx`) are decoded cleanly to `"भारत का राजपत्र"` and `"The Gazette of India"` centered above the `CG-DL` code.
3. **Mixed PDFs with embedded images (`FPDF_PAGEOBJ_IMAGE`):** Crops any image regions not already covered by embedded text, runs `RapidOCR` on them, offsets coordinates back to full-page space, and merges them into the same 2D layout.
4. **Scanned PDF pages (`< 15` embedded chars) & image files (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`):** Automatically falls back to `RapidOCR` (`PP-OCRv5` Devanagari+English with `--lang hi`, or `PP-OCRv6` with `--lang default`).
5. **Broken `/ToUnicode` CMaps (optional `--ocr-broken-fonts`):** Routes subsetted `ArialUnicodeMS` Devanagari spans with broken `/ToUnicode` tables to `RapidOCR`.

### 2. `main.py` (Multi-Process OCR & Engines)
Supports three engines (`--engine`):
- **`rapidocr` (default):** Divides pages across `ProcessPoolExecutor` workers (`-w`), runs optional **dual-pass verification** (`--scale 2.0` vs `--dual-scale 3.0`) picking the higher-confidence pass per page, or runs **hybrid GPU + CPU** (`--hybrid`) with dynamic `FIRST_COMPLETED` task dispatch.
- **`pdf`:** Direct `pypdfium2` + `krutidev.py` text-layer extraction (~15–20 pages/sec).
- **`hunyuan`:** Local `HunyuanOCR-1.5` Vision-Language Model with CPU INT8 dynamic quantization (`torch.ao.quantization.quantize_dynamic`) and semantic Markdown table output.

### 3. Output Formats
Every run writes three synchronized files (flushed incrementally every `--flush-every` pages):
- **`.md`** — 2D spatially aligned text inside fenced ```` ```text ```` blocks (`## Page N` headers for multi-page PDFs), or plain `.txt` with `--raw`.
- **`.json`** — Page dimensions, `layout_text`, `raw_text`, `avg_score`, and every block's `text`, `score`, and `bbox` (`[x0, y0, x1, y1]`).
- **`.html`** — Standalone HTML page cards rendering the exact 2D monospace-aligned text (`white-space: pre`, `Consolas` / monospace) so columns never collapse or overlap.

---

## Commands & Examples

### Universal Auto-Mode (`universal_decoder.py`)

```powershell
# Auto-decode a PDF (direct text + Kruti Dev + OCR only on images/scans)
.\venv\Scripts\python.exe universal_decoder.py test2.pdf --flush-every 50

# Specific page range
.\venv\Scripts\python.exe universal_decoder.py test2.pdf --pages 1-50 --flush-every 50

# Also OCR subsetted ArialUnicodeMS spans with broken Devanagari /ToUnicode CMaps
.\venv\Scripts\python.exe universal_decoder.py test2.pdf --pages 1-10 --ocr-broken-fonts

# PNG / JPG image (Hindi + English by default)
.\venv\Scripts\python.exe universal_decoder.py page.png

# PNG / JPG image (English / Latin)
.\venv\Scripts\python.exe universal_decoder.py page.png --lang default

# Force full-page RapidOCR on every PDF page
.\venv\Scripts\python.exe universal_decoder.py document.pdf --force-ocr --cuda
```

### Multi-Process RapidOCR (`main.py`)

```powershell
# Default dual-pass OCR on a PDF or image
.\venv\Scripts\python.exe main.py document.pdf

# Fast Hindi + English OCR (single-pass, skip orientation classifier, 4 workers)
.\venv\Scripts\python.exe main.py test2.pdf --lang hi --no-dual --no-cls -w 4 --pages 1-50

# Hybrid GPU + CPU pool (1 CUDA worker + 3 CPU workers, dynamic load balancing)
.\venv\Scripts\python.exe main.py test2.pdf --lang hi --no-dual --no-cls --hybrid --scale 1.35 --pages 1-50

# Direct PDF text-layer decoding (no OCR, ~20 pages/sec)
.\venv\Scripts\python.exe main.py test2.pdf --engine pdf --flush-every 50

# Local HunyuanOCR-1.5 VLM (slower on CPU, rich semantic Markdown tables)
.\venv\Scripts\python.exe main.py example.pdf --engine hunyuan -o example_hunyuan

# Custom output base path & plain .txt output
.\venv\Scripts\python.exe main.py document.pdf -o out\result --raw
```

### Minimal Standalone PDF Decoder (`pdf_decoder.py`)

```powershell
# Decode all pages (or pass page limit as 2nd argument) -> <input>.decoded.md
.\venv\Scripts\python.exe pdf_decoder.py test2.pdf
.\venv\Scripts\python.exe pdf_decoder.py test2.pdf 50
```

---

## CLI Options Reference

### `universal_decoder.py`

| Flag | Default | Description |
| :--- | :--- | :--- |
| `input` | *(required)* | Path to a PDF, image, or text file (supports `file:///` URIs) |
| `-o`, `--output` | `<input>.universal` | Base output path (writes `.md`/`.txt`, `.json`, `.html`) |
| `--scale` | `1.5` | PDF render / coordinate scale factor |
| `--pages` | `all` | 1-based page range/list (e.g., `1-50` or `1,3,5`) |
| `--lang` | `hi` | Fallback OCR language (`hi` for Hindi+English, `default` for English/Latin) |
| `--force-ocr` | `False` | Force full-page `RapidOCR` on every page |
| `--ocr-broken-fonts` | `False` | Also OCR subsetted `ArialUnicodeMS` Devanagari spans with broken `/ToUnicode` |
| `--flush-every` | `10` | Write incremental outputs every `N` pages (`0` = only at end) |
| `--cuda` | `False` | Enable CUDA for OCR fallback pages |
| `--raw` | `False` | Write plain `.txt` instead of `.md` |

### `main.py`

| Flag | Default | Description |
| :--- | :--- | :--- |
| `input` | `example.pdf` | Path to a PDF or image file (supports `file:///` URIs) |
| `-o`, `--output` | `<input>` | Base output path (writes `.md`/`.txt`, `.json`, `.html`) |
| `--engine` | `rapidocr` | Engine: `rapidocr`, `hunyuan`, or `pdf` |
| `--scale` | `2.0` | Primary PDF render scale factor |
| `--dual-scale` | `3.0` | Secondary PDF scale for dual-pass accuracy check |
| `--no-dual` | `False` | Disable dual-pass verification (single pass per page) |
| `-w`, `--workers` | `auto` (up to 4) | Number of concurrent worker processes |
| `--lang` | `default` | RapidOCR language (`hi` / `devanagari` for Hindi+English) |
| `--no-cls` | `False` | Skip orientation classifier for faster processing on upright pages |
| `--det-tiny` | `False` | Use smaller/faster `PP-OCRv6_det_tiny` detection model |
| `--hybrid` | `False` | Combine 1 GPU CUDA worker + CPU workers concurrently |
| `--cuda` | `False` | Enable CUDA execution provider (forces 1 worker) |
| `--flush-every` | `10` | Write incremental outputs every `N` pages (`0` = only at end) |
| `--pages` | `all` | 1-based page range/list (e.g., `1-5` or `1,3,5`) |
| `--raw` | `False` | Output plain unaligned `.txt` instead of `.md` |
| `--model-dir` | `D:/ocr/HunyuanOCR` | Local path or HF repo ID for `--engine hunyuan` |
| `--prompt` | *(Markdown prompt)* | Custom prompt for `--engine hunyuan` |
| `--max-new-tokens` | `2048` | Max tokens per page for `--engine hunyuan` |
| `--no-quantize` | `False` | Disable CPU INT8 dynamic quantization for `--engine hunyuan` |

---

## Troubleshooting

- **First run downloads `.onnx` models:** `RapidOCR` downloads its ONNX models into `venv` once on first run; all subsequent runs are offline.
- **Paths with spaces or `(1)` in PowerShell:** Always quote the path (e.g., `.\venv\Scripts\python.exe main.py "D:\ocr\1193278 (1) table .pdf"`).
- **4 GB VRAM GPUs (e.g., GTX 1050) with `--cuda`:** Dense pages with orientation classification enabled can hit `ptxas fatal : Memory allocation failure` / `bad allocation`. Either omit `--cuda` to run on CPU, or pass `--no-cls --hybrid` (which sets `Rec.rec_batch_num=4` and skips `cls`).
