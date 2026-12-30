# Local Model Scanner

A desktop application and CLI for browsing and inspecting local AI models —
GGUF, safetensors, MLX, ComfyUI layouts, and Hugging Face hub caches.

![Local Model Scanner](docs/screenshot.png)

## Features

- **Grouped models** — sharded files (`-00001-of-00007`, `model-00001-of-00012`)
  are shown as one model with a combined size and a per-file list.
- **Structural classification** — categories (LLM, Diffusion Model, VAE, LoRA,
  Text Encoder, Multimodal Projector, Partial Download) are derived from file
  internals: tensor-name structure, config `model_type` taxonomy, and GGUF
  metadata. Every entry records how it was classified.
- **Rich detail cards** — provenance (quantized by, repository, license, tags),
  architecture (context window, layers, experts, vocab, hidden size),
  quantization, and shard file lists.
- **Header-only GGUF parsing** — metadata is read without touching tensor
  data, so scans are fast. Results are cached on disk keyed by file
  fingerprint; repeat scans are near-instant.
- **Optional online enrichment** — when a model has a known Hugging Face
  source, repo metadata (downloads, likes, pipeline, description) is fetched
  in the background and cached. Used only as a tiebreaker for unclassified
  models.
- **Desktop GUI** — searchable/filterable model list, resizable panels with
  VS Code-style collapse rails, and an Open Folder action.

## Install

Python 3.10+ is required.

```bash
git clone https://github.com/prashantkamdar/local-model-scanner.git
cd local-model-scanner
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS with Homebrew Python, Tkinter may need installing first:

```bash
brew install python-tk
```

## Usage

Desktop app (default scan root: `~/work/models`, changeable in the UI):

```bash
python3 model_scanner_app.py
```

CLI:

```bash
python3 model_scanner.py ~/path/to/models
python3 model_scanner.py --verbose          # full metadata per model
python3 model_scanner.py --output json      # machine-readable output
python3 model_scanner.py --limit 20         # cap the table
python3 model_scanner.py --no-cache         # ignore the scan cache
```

## How classification works

1. `config.json` `model_type` (transformers taxonomy)
2. Tensor-name structure of the safetensors header / GGUF tensor names
3. Directory layout (ComfyUI conventions)
4. Hugging Face `pipeline_tag`, only for otherwise unclassified models

Filenames are never used to decide a category, except as a flagged fallback
for metadata-less GGUF files.

## Project layout

- `model_scanner_app.py` — desktop GUI (customtkinter)
- `model_scanner.py` — scanning, parsing, grouping, caching, CLI
- `hf_enrich.py` — Hugging Face API enrichment with on-disk cache

## License

MIT — see [LICENSE](LICENSE).
