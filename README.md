# PDF & Image OCR (RapidOCR)

Lightweight CLI tool to extract text from PDFs and images using [RapidOCR](https://github.com/RapidAI/RapidOCR) and [pypdfium2](https://github.com/pypdfium2-team/pypdfium2), saving the extracted text to a `.txt` file.

## Features

- Extracts text from multi-page PDFs and image files (`.png`, `.jpg`, etc.).
- Saves output to `<input>.txt` (UTF-8) or a custom path via `-o`.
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

Run on the included sample (`example.pdf` → `example.txt`):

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
| `-o`, `--output` | `<input>.txt` | Custom output `.txt` file path |
| `--scale` | `2.0` | PDF rendering scale factor |
| `--cuda` | `False` | Enable CUDA execution provider (`onnxruntime-gpu`) |

> **GPU Note:** Older 4 GB GPUs (e.g., GTX 1050) may hit `ptxas fatal : Memory allocation failure` / `bad allocation` with `--cuda` on dense pages. Omit `--cuda` to run reliably on CPU.
