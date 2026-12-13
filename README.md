# PDF & Image OCR (RapidOCR)

Lightweight CLI tool to extract layout-aligned Markdown (`.md`) or raw text from PDFs and images using [RapidOCR](https://github.com/RapidAI/RapidOCR) and [pypdfium2](https://github.com/pypdfium2-team/pypdfium2).

## Features

- Reconstructs visual 2D column/table alignment from OCR bounding boxes into `.md` (`<input>.md`, UTF-8).
- Supports multi-page PDFs and image files (`.png`, `.jpg`, etc.).
- Optional `--raw` flag to output plain unaligned `.txt`.
- Defaults to CPU inference for broad compatibility and low memory usage, with optional `--cuda` acceleration.

## Setup

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note:** If your machine does not have an NVIDIA GPU, you can replace `onnxruntime-gpu` in `requirements.txt` with `onnxruntime`.

## Usage

Run on the included default (`example.pdf` → `example.md`):

```powershell
.\venv\Scripts\python.exe main.py
```

Run on any PDF or image:

```powershell
.\venv\Scripts\python.exe main.py path\to\document.pdf
```

### Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `input` | `example.pdf` | Path to the input PDF or image file |
| `-o`, `--output` | `<input>.md` (or `.txt` with `--raw`) | Custom output file path |
| `--scale` | `2.0` | PDF rendering scale factor |
| `--raw` | `False` | Output plain unaligned `.txt` instead of layout-aligned `.md` |
| `--cuda` | `False` | Enable CUDA execution provider (`onnxruntime-gpu`) |

> **GPU Note:** Older 4 GB GPUs (e.g., GTX 1050) may hit `ptxas fatal : Memory allocation failure` / `bad allocation` with `--cuda` on dense pages. Omit `--cuda` to run reliably on CPU.
