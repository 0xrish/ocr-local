# ocr-local

Offline CLI tool that extracts text from PDFs and images using [RapidOCR](https://github.com/RapidAI/RapidOCR) and [pypdfium2](https://github.com/pypdfium2-team/pypdfium2), generating:

- **Layout-aligned Markdown (`.md`)** (or plain `.txt` with `--raw`)
- **Structured JSON (`.json`)** with page dimensions, text, confidence scores, and bounding boxes
- **Visual HTML (`.html`)** reproducing the exact pixel positions of the original PDF/image

## Why This Exists

Standard OCR tools dump each detected text box on a new line, breaking multi-column headers, key-value pairs, and tables. `ocr-local` uses the bounding-box coordinates from `RapidOCR` to group text into visual rows and preserve horizontal spacing inside fenced Markdown blocks—so invoices, forms, and legal documents stay readable and aligned.

## Project Structure

```text
ocr-local/
├── main.py               # Multi-process OCR CLI (RapidOCR, HunyuanOCR, and PDF text)
├── universal_decoder.py  # Auto-router: direct PDF + Kruti Dev + image/scanned OCR fallback
├── pdf_decoder.py        # Minimal standalone PDF text-layer + Kruti Dev decoder
├── krutidev.py           # Legacy Kruti Dev 010 / Vivek ASCII Hindi -> Unicode converter
├── requirements.txt      # Pinned Python dependencies
├── .gitignore            # Excludes venv/, caches, PDFs, model weights, and generated outputs
└── README.md             # Project documentation
```

## Prerequisites

- Python 3.10+ (tested on Python 3.14)
- Optional: NVIDIA GPU with CUDA 12 libraries if using `--cuda`

## Setup

Clone the repository, create a virtual environment, and install dependencies:

### Windows (PowerShell)

```powershell
git clone https://github.com/0xrish/ocr-local.git
cd ocr-local
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS

```bash
git clone https://github.com/0xrish/ocr-local.git
cd ocr-local
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **CPU-only machines:** If you do not have an NVIDIA GPU (or want a smaller install), replace `onnxruntime-gpu==1.26.0` in `requirements.txt` with `onnxruntime`.

## Usage

Run on a PDF (creates `<filename>.md`, `<filename>.json`, and `<filename>.html` next to the input file):

```powershell
.\venv\Scripts\python.exe main.py path\to\document.pdf
```

Run on an image (`.png`, `.jpg`, etc.):

```powershell
.\venv\Scripts\python.exe main.py path\to\page.png
```

Save output to a custom path:

```powershell
.\venv\Scripts\python.exe main.py document.pdf -o output\result.md
```

Increase PDF render resolution for small or blurry text:

```powershell
.\venv\Scripts\python.exe main.py document.pdf --scale 3.0
```

Run with local `HunyuanOCR-1.5` VLM (requires `torch`, `transformers`, `accelerate`, and weights in `D:\ocr\HunyuanOCR`):

```powershell
.\venv\Scripts\python.exe main.py document.pdf --engine hunyuan
```

Output plain, unaligned text (`.txt`) instead of layout-aligned Markdown:

```powershell
.\venv\Scripts\python.exe main.py document.pdf --raw
```

## Universal Auto-Mode (`universal_decoder.py`)

Automatically decodes Unicode and legacy Kruti Dev PDF text layers at ~15–20 pages/sec and runs `RapidOCR` only on embedded images or scanned pages:

```powershell
.\venv\Scripts\python.exe universal_decoder.py path\to\document.pdf
```

## CLI Options (`main.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `input` | `example.pdf` | Path to the input PDF or image file |
| `-o`, `--output` | `<input>` | Base output path (writes `.md`/`.txt`, `.json`, and `.html`) |
| `--scale` | `2.0` | Primary PDF rendering scale factor |
| `--dual-scale` | `3.0` | Secondary PDF scale for dual-pass accuracy verification |
| `--no-dual` | `False` | Disable dual-pass verification (single pass per page) |
| `-w`, `--workers` | `auto` (up to 4) | Number of concurrent worker processes |
| `--raw` | `False` | Output plain unaligned `.txt` instead of layout-aligned `.md` |
| `--engine` | `rapidocr` | OCR engine: `rapidocr` (images/scanned PDFs), `hunyuan` (VLM), or `pdf` (ultra-fast embedded text + Kruti Dev) |
| `--det-tiny` | `False` | Use smaller/faster `PP-OCRv6_det_tiny` detection model |
| `--flush-every` | `10` | Write incremental outputs every N completed pages (`0` = only at end) |
| `--model-dir` | `D:/ocr/HunyuanOCR` | Local path or HF repo ID for `--engine hunyuan` |
| `--prompt` | *(Markdown prompt)* | Custom prompt for `--engine hunyuan` |
| `--pages` | `all` | 1-based PDF page range/list (e.g., `1-5` or `1,3,5`) |
| `--max-new-tokens` | `2048` | Max tokens to generate per page with `--engine hunyuan` |
| `--lang` | `default` | RapidOCR language (`hi` / `devanagari` for Hindi + English) |
| `--no-cls` | `False` | Skip orientation classifier for faster processing on upright pages |
| `--hybrid` | `False` | Combine 1 GPU CUDA worker + CPU workers concurrently |
| `--cuda` | `False` | Enable CUDA execution provider (forces 1 worker) |

## How It Works

1. **Multi-Process Page Division & Dual-Pass OCR:** Pages are divided across worker processes (`ProcessPoolExecutor`). By default, each page is rendered and OCR'd at two scales (`--scale 2.0` and `--dual-scale 3.0`) concurrently, and the higher-confidence / higher-yield pass is selected per page.
2. **OCR:** `RapidOCR` runs text detection, direction classification, and recognition using ONNX Runtime (`PP-OCRv6` / `ch_ppocr_mobile_v2.0` models, downloaded automatically on first run).
3. **Outputs:**
   - **`.md`**: `format_spatial_layout()` clusters bounding boxes into visual rows by vertical center, estimates character column offsets from median character width, and writes fenced ```` ```text ```` blocks (with `## Page N` headers for multi-page PDFs) so Markdown viewers do not collapse whitespace.
   - **`.json`**: Writes page metadata (`width`, `height`, `layout_text`, `raw_text`) and every detected block (`text`, `score`, `bbox`).
   - **`.html`**: Renders a standalone HTML page per input page using exact pixel coordinates (`left`, `top`, `width`, `height`, `font-size`) so the layout matches the original PNG/PDF in any browser.

## Troubleshooting

- **First run is slower / needs internet once:** `RapidOCR` downloads its `.onnx` model files into `venv` on the first run; subsequent runs are fully offline.
- **CUDA `ptxas fatal : Memory allocation failure` or `bad allocation`:** Older or 4 GB VRAM GPUs (e.g., GTX 1050) can run out of memory during CUDA PTX JIT compilation or batch recognition on dense pages. Omit `--cuda` to run reliably on CPU.
