# Contributing to `ane-semantic`

Contributions, bug reports, and Apple Silicon / Linux benchmarks are welcome.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate

# Apple Silicon (macOS):
pip install -e ".[all,dev]"

# Linux (CPU-only zero-GPU install; omit --index-url for CUDA/ROCm GPU):
# pip install 'torch>=2.3' --index-url https://download.pytorch.org/whl/cpu
# pip install -e ".[linux,dev]"
```

## Running Tests & Lint

All unit and end-to-end tests run offline without downloading weights using the deterministic `mock` backend (plus live Metal parity on Apple Silicon, `inotify` on Linux, and live CUDA/ROCm parity when a GPU PyTorch wheel is installed):

```bash
pytest -v
ruff check src tests
```

## Guidelines

- **No redistributed model weights:** Never commit `.mlpackage`, `.safetensors`, `.npy`, or tokenizer binaries. Users export or cache local weights via `ane-semantic export` (macOS) or Hugging Face cache (Linux).
- **Keep dependencies minimal:** Core MCP stdio transport (`mcp_server.py`), coding-loop CLI (`coding_loop.py`), and local control panel (`ui_server.py` + `static/dashboard.html`) intentionally use only the Python standard library and zero frontend build steps.
- **Preserve CPU-only parity:** Any Metal or CUDA gallery optimization must maintain exact (`0.0` max abs diff) parity against the NumPy INT8 CPU reference path.
- **Respect security boundaries:** Never weaken loopback binding, `Host`/`Origin`/`X-ANE-Token` checks, root path containment, or secret-file hard-blocks (`.ssh`, `.aws`, `.local/share/keyrings`, `.env`, `*.pem`, `*.key`, `*.kdbx`).
