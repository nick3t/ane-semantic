"""Offline discovery and Core ML (CPU_AND_NE) export for EmbeddingGemma-2 text encoding.

Builds a channel-first [batch, channels, 1, seq_len] MLProgram targeting Apple Neural Engine
(ComputeUnit.CPU_AND_NE) with zero Metal GPU contention. Upstream `google/embeddinggemma-2`
weights are public Apache-2.0 (`gated: false` — no Hugging Face login required) and are
downloaded on demand into your local Hugging Face cache; no weights are stored in this repo.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TABLE = "eg2_embed_tokens_scaled_f16.npy"
_DEFAULT_ARTIFACTS_DIR = Path.home() / ".cache" / "ane-semantic" / "artifacts"
DEFAULT_PREBUILT_HF_REPO = "misterbusy/embeddinggemma-2-ane-coreml"
DEFAULT_PREBUILT_HF_REVISION = "34742077b4b25ad14671ae00fac825b76b30606d"
_UV = [
    "uv",
    "run",
    "--offline",
    "--python",
    "3.12",
    "--with",
    "coremltools",
    "--with",
    "tokenizers",
    "--with",
    "numpy",
    "python3",
]


def hf_snapshots(model_id: str) -> list[Path]:
    """List local Hugging Face snapshots for model_id, newest first."""
    home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub")).expanduser()
    folder = hub / ("models--" + model_id.replace("/", "--")) / "snapshots"
    if not folder.is_dir():
        return []
    return sorted((p for p in folder.glob("*") if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)


def _snapshot(*required: str) -> Path | None:
    candidates = [Path(os.environ[k]).expanduser() for k in ("EG2_SNAPSHOT_DIR", "EG2_SNAP") if os.getenv(k)]
    candidates.extend(hf_snapshots("google/embeddinggemma-2"))
    return next((p.resolve() for p in candidates if all((p / f).is_file() for f in required)), None)


def _offline_mode() -> bool:
    for key in ("HF_HUB_OFFLINE", "ANE_SEMANTIC_OFFLINE"):
        if os.getenv(key, "").strip().lower() in ("1", "true", "yes"):
            return True
    return False


def ensure_eg2_snapshot(*required: str, auto_download: bool = True) -> Path:
    """Return a local `google/embeddinggemma-2` snapshot, downloading anonymously (Apache-2.0, ungated) if absent."""
    snap = _snapshot(*required)
    if snap is not None:
        return snap
    if not auto_download or _offline_mode():
        raise FileNotFoundError(
            "Missing local google/embeddinggemma-2 snapshot (offline / --no-download). "
            "Run `ane-semantic export` online or set EG2_SNAPSHOT_DIR."
        )
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Local google/embeddinggemma-2 snapshot not found and `huggingface-hub` is not installed. "
            'Install export extras (`pip install -e ".[all]"`) or set EG2_SNAPSHOT_DIR.'
        ) from exc

    allow = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "special_tokens_map.json",
    ]
    downloaded = Path(
        snapshot_download(
            repo_id="google/embeddinggemma-2",
            allow_patterns=allow,
            token=False,
        )
    ).resolve()
    if not all((downloaded / f).is_file() for f in required):
        raise FileNotFoundError(f"Downloaded google/embeddinggemma-2 snapshot at {downloaded} is missing {required}")
    return downloaded


def _verify_sha256sums(folder: Path) -> None:
    sums_file = folder / "SHA256SUMS.txt"
    if not sums_file.is_file():
        return
    for raw_ln in sums_file.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = ln.split(None, 1)
        if len(parts) != 2:
            continue
        expected_hex, rel = parts[0].lower(), parts[1].strip().lstrip("*")
        target = (folder / rel).resolve()
        if not target.is_file() or not target.is_relative_to(folder):
            raise FileNotFoundError(f"SHA256SUMS.txt references missing or invalid file: {rel}")
        h = hashlib.sha256()
        with target.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest().lower() != expected_hex:
            raise ValueError(f"SHA-256 checksum mismatch for {rel}: expected {expected_hex}, got {h.hexdigest()}")


def _inspect_artifacts_in_dir(folder: Path) -> AneArtifacts:
    """Inspect a single explicit directory for Core ML artifacts without falling back to global cache dirs."""
    resolved = folder.expanduser().resolve()
    table = resolved / _TABLE
    tok = resolved / "tokenizer.json"
    lengths = [128]
    if resolved.is_dir():
        for p in sorted(resolved.glob("eg2_text_ane_b1_s*.mlpackage")):
            suffix = p.stem.rsplit("_s", 1)[1]
            if suffix.isdecimal() and int(suffix) != 128:
                lengths.append(int(suffix))
    for seq_len in lengths:
        b1 = _package(resolved, 1, seq_len)
        b4 = _package(resolved, 4, seq_len)
        if b1 and table.is_file() and tok.is_file():
            return AneArtifacts(resolved, b1, b4, table, tok, seq_len)
    return AneArtifacts(
        resolved,
        _package(resolved, 1, 128),
        _package(resolved, 4, 128),
        table if table.is_file() else None,
        tok if tok.is_file() else None,
        128,
    )


def download_prebuilt_ane_artifacts(
    repo_id: str = DEFAULT_PREBUILT_HF_REPO,
    out_dir: str | Path = _DEFAULT_ARTIFACTS_DIR,
    *,
    revision: str | None = None,
    auto_download: bool = True,
) -> dict[str, str]:
    """Download and SHA-256-verify a pre-exported Apache-2.0 Core ML CPU_AND_NE bundle from Hugging Face Hub."""
    if not auto_download or _offline_mode():
        raise RuntimeError("Cannot download prebuilt Core ML artifacts while offline / --no-download is enabled.")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "`huggingface-hub` is required for `--prebuilt` downloads (`pip install huggingface-hub`)."
        ) from exc

    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    pinned_rev = revision if revision is not None else (DEFAULT_PREBUILT_HF_REVISION if repo_id == DEFAULT_PREBUILT_HF_REPO else None)
    dl_kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "local_dir": str(out),
        "token": False,
        "allow_patterns": [
            "eg2_embed_tokens_scaled_f16.npy",
            "tokenizer.json",
            "eg2_text_ane_b*_s*.mlpackage/**",
            "SHA256SUMS.txt",
            "LICENSE*",
            "NOTICE*",
        ],
    }
    if pinned_rev:
        dl_kwargs["revision"] = pinned_rev
    snapshot_download(**dl_kwargs)
    _verify_sha256sums(out)
    art = _inspect_artifacts_in_dir(out)
    if not art.ready:
        raise FileNotFoundError(f"Prebuilt bundle from {repo_id!r} in {out} is incomplete (missing Core ML packages).")
    res = {
        "source_repo": repo_id,
        "artifacts_dir": str(art.artifacts_dir),
        "b1_mlpackage": str(art.b1_mlpackage),
        "embed_table_path": str(art.embed_table_path),
        "tokenizer_path": str(art.tokenizer_path),
    }
    if pinned_rev:
        res["revision"] = pinned_rev
    if art.b4_mlpackage:
        res["b4_mlpackage"] = str(art.b4_mlpackage)
    return res


@dataclass(frozen=True)
class AneArtifacts:
    """Matched Core ML artifact bundle (batch-4 package is optional)."""

    artifacts_dir: Path
    b1_mlpackage: Path | None
    b4_mlpackage: Path | None
    embed_table_path: Path | None
    tokenizer_path: Path | None
    seq_len: int = 128

    @property
    def ready(self) -> bool:
        return bool(self.b1_mlpackage and self.embed_table_path and self.tokenizer_path)


def _package(folder: Path, batch: int, seq_len: int) -> Path | None:
    path = folder / f"eg2_text_ane_b{batch}_s{seq_len}.mlpackage"
    data = path / "Data/com.apple.CoreML"
    files = [path / "Manifest.json", data / "model.mlmodel", data / "weights/weight.bin"]
    return path if all(p.is_file() and p.stat().st_size for p in files) else None


def resolve_ane_artifacts(artifacts_dir: str | Path | None = None) -> AneArtifacts:
    """Locate the first complete local Core ML bundle without mixing tables and packages."""
    snap = _snapshot("tokenizer.json")
    tokenizer = snap / "tokenizer.json" if snap else None
    dirs = [
        artifacts_dir,
        os.getenv("ANE_SEMANTIC_ARTIFACTS_DIR"),
        _DEFAULT_ARTIFACTS_DIR,
    ]
    candidates: list[AneArtifacts] = []
    for directory in dirs:
        if not directory:
            continue
        folder = Path(directory).expanduser().resolve()
        table = folder / _TABLE
        local_tok = folder / "tokenizer.json"
        tok = local_tok if local_tok.is_file() else tokenizer
        lengths = [128]
        if folder.is_dir():
            for p in sorted(folder.glob("eg2_text_ane_b1_s*.mlpackage")):
                suffix = p.stem.rsplit("_s", 1)[1]
                if suffix.isdecimal() and int(suffix) != 128:
                    lengths.append(int(suffix))
        for length in lengths:
            result = AneArtifacts(
                folder,
                _package(folder, 1, length),
                _package(folder, 4, length),
                table if table.is_file() and table.stat().st_size else None,
                tok,
                length,
            )
            if result.ready:
                return result
            candidates.append(result)
    return max(candidates, key=lambda a: bool(a.b1_mlpackage) + bool(a.embed_table_path))


def isolated_command(cmd: list[str]) -> list[str]:
    """Prevent uv from discovering or mutating a parent project's environment."""
    return [*cmd[:2], "--no-project", *cmd[2:]] if cmd == _UV else cmd


def _imports(cmd: list[str], packages: str) -> bool:
    try:
        result = subprocess.run(
            [*isolated_command(cmd), "-B", "-c", f"import {packages}"],
            timeout=30,
            capture_output=True,
            env={**os.environ, "UV_NO_PROJECT": "1", "UV_PYTHON_DOWNLOADS": "never"},
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def detect_ane_python_cmd(check_availability: bool = False) -> list[str] | None:
    """Find a Python interpreter able to run Core ML (coremltools + tokenizers + numpy)."""
    packages = "coremltools, tokenizers, numpy"
    for exe in dict.fromkeys([sys.executable, os.getenv("ANE_SEMANTIC_PYTHON")]):
        if exe and _imports([os.path.expanduser(exe)], packages):
            return [os.path.expanduser(exe)]
    if shutil.which("uv") and (not check_availability or _imports(_UV, packages)):
        return _UV.copy()
    return None


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def default_backend() -> str:
    return "coreml_ane" if is_apple_silicon() else "torch_cpu"


def resolve_backend(backend: str) -> str:
    return default_backend() if backend == "auto" else backend


def probe_ane_environment(artifacts_dir: str | Path | None = None) -> dict[str, Any]:
    """Inspect text backends without loading model weights or initializing GPU contexts."""
    from .torch_eg2 import probe_torch_cpu_environment, probe_torch_gpu_environment

    cpu = probe_torch_cpu_environment(artifacts_dir)
    gpu = probe_torch_gpu_environment(artifacts_dir)
    apple = is_apple_silicon()
    art = resolve_ane_artifacts(artifacts_dir)
    return {
        "platform": sys.platform,
        "machine": platform.machine(),
        "recommended_backend": default_backend(),
        "torch_cpu_ready": cpu["ready"],
        "torch_cpu": cpu,
        "torch_gpu_ready": gpu["ready"],
        "torch_gpu": gpu,
        "artifacts_ready": art.ready,
        "artifacts_dir": str(art.artifacts_dir),
        "b1_path": str(art.b1_mlpackage) if art.b1_mlpackage else None,
        "b4_path": str(art.b4_mlpackage) if art.b4_mlpackage else None,
        "embed_table_path": str(art.embed_table_path) if art.embed_table_path else None,
        "tokenizer_path": str(art.tokenizer_path) if art.tokenizer_path else None,
        "seq_len": art.seq_len,
        "coremltools_in_current_python": apple and _imports([sys.executable], "coremltools"),
        "ane_runner_cmd": detect_ane_python_cmd(check_availability=True) if apple else None,
        "is_apple_silicon": apple,
    }


probe_environment = probe_ane_environment


def _program(mb: Any, fp16: Any, cfg: dict[str, Any], weights: dict[str, Any], batch: int, seq_len: int) -> Any:
    """Build EmbeddingGemma-2 in ANE-friendly [batch, channels, 1, sequence] layout."""
    import numpy as np

    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    layers = cfg["num_hidden_layers"]
    rope = {}
    for kind, params in cfg["rope_parameters"].items():
        dim = 512 if kind == "full_attention" else 256
        freq = 1 / (params["rope_theta"] ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
        angles = np.outer(np.arange(seq_len, dtype=np.float32), freq)
        angles = np.tile(angles, (1, 2)).T[None, None, :, :]
        rope[kind] = (np.cos(angles).astype(np.float16), np.sin(angles).astype(np.float16))

    def conv(x: Any, name: str) -> Any:
        return mb.conv(x=x, weight=weights[name + ".weight"][:, :, None, None])

    def rms(x: Any, name: str | None, axis: int = 1) -> Any:
        xs = mb.mul(x=x, y=np.float16(1 / 32))
        ms = mb.reduce_mean(x=mb.mul(x=xs, y=xs), axes=[axis], keep_dims=True)
        y = mb.mul(x=xs, y=mb.rsqrt(x=mb.add(x=ms, y=np.float16(1e-6))))
        if name is None:
            return y
        shape = [1, 1, 1, 1]
        shape[axis] = -1
        return mb.mul(x=y, y=weights[name + ".weight"].reshape(shape))

    def rotate(x: Any, kind: str) -> Any:
        cos, sin = rope[kind]
        left, right = mb.split(x=x, num_splits=2, axis=2)
        rotated = mb.concat(values=[mb.mul(x=right, y=np.float16(-1)), left], axis=2)
        return mb.add(x=mb.mul(x=x, y=cos), y=mb.mul(x=rotated, y=sin))

    def repeat(x: Any, count: int) -> Any:
        groups = [x] if count == 1 else mb.split(x=x, num_splits=count, axis=1)
        return mb.concat(values=[g for g in groups for _ in range(heads // count)], axis=1)

    def transpose(x: Any) -> Any:
        return mb.transpose(x=x, perm=[0, 1, 3, 2])

    def gate(x: Any, name: str) -> Any:
        return mb.gelu(x=conv(x, name), mode="TANH_APPROXIMATION")

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(batch, channels, 1, seq_len), dtype=fp16) for channels in (hidden, 1, 1)]
    )
    def program(inputs_embeds: Any, attn_mask: Any, pool_weights: Any) -> Any:
        x = inputs_embeds
        ple = conv(x, "ple.per_layer_model_projection")
        ple = mb.mul(x=ple, y=np.float16(hidden**-0.5))
        slices = mb.split(x=ple, num_splits=layers, axis=1)
        for i, kind in enumerate(cfg["layer_types"]):
            p = f"layers.{i}."
            att = p + "self_attn."
            dim = rope[kind][0].shape[2]
            kv_heads = weights[att + "k_proj.weight"].shape[0] // dim
            h = rms(x, p + "input_layernorm")
            q = mb.reshape(x=conv(h, att + "q_proj"), shape=(batch, heads, dim, seq_len))
            k = mb.reshape(x=conv(h, att + "k_proj"), shape=(batch, kv_heads, dim, seq_len))
            v = mb.reshape(x=conv(h, att + "v_proj"), shape=(batch, kv_heads, dim, seq_len))
            q = rotate(rms(q, att + "q_norm", 2), kind)
            k = repeat(rotate(rms(k, att + "k_norm", 2), kind), kv_heads)
            v = repeat(rms(v, None, 2), kv_heads)
            scores = mb.add(x=mb.matmul(x=transpose(q), y=k), y=attn_mask)
            probs = mb.softmax(x=scores, axis=-1)
            ctx = transpose(mb.matmul(x=probs, y=transpose(v)))
            ctx = mb.reshape(x=ctx, shape=(batch, heads * dim, 1, seq_len))
            x = mb.add(x=x, y=rms(conv(ctx, att + "o_proj"), p + "post_attention_layernorm"))

            h = rms(x, p + "pre_feedforward_layernorm")
            ff = mb.mul(x=gate(h, p + "mlp.gate_proj"), y=conv(h, p + "mlp.up_proj"))
            ff = conv(ff, p + "mlp.down_proj")
            x = mb.add(x=x, y=rms(ff, p + "post_feedforward_layernorm"))

            block = p + "ple_block."
            pi = rms(slices[i], "ple.per_layer_projection_norm")
            gated = mb.mul(x=gate(x, block + "per_layer_input_gate"), y=pi)
            po = rms(conv(gated, block + "per_layer_projection"), block + "post_per_layer_input_norm")
            x = mb.mul(x=mb.add(x=x, y=po), y=np.float16(weights[p + "layer_scalar"].item()))

        pooled = mb.reduce_sum(x=mb.mul(x=rms(x, "norm"), y=pool_weights), axes=[3], keep_dims=True)
        emb = mb.reshape(x=conv(pooled, "embedding_projection"), shape=(batch, cfg["embedding_dim"]))
        sq = mb.reduce_sum(x=mb.mul(x=emb, y=emb), axes=[1], keep_dims=True)
        return mb.mul(x=emb, y=mb.rsqrt(x=mb.add(x=sq, y=np.float16(1e-5))))

    return program


def export_eg2_coreml_ane(
    out_dir: str | Path = _DEFAULT_ARTIFACTS_DIR,
    snapshot_dir: str | Path | None = None,
    batches: tuple[int, ...] = (1, 4),
    seq_len: int = 128,
    auto_download: bool = True,
) -> dict[str, str]:
    """Export google/embeddinggemma-2 safetensors (auto-fetched anonymously if absent) to Core ML CPU_AND_NE MLPrograms."""
    if not batches or any(type(n) is not int or n < 1 for n in (*batches, seq_len)):
        raise ValueError("Expected positive integer batches and sequence length")
    out = Path(out_dir).expanduser().resolve()
    if snapshot_dir:
        snap = Path(snapshot_dir).expanduser().resolve()
        if not (snap / "model.safetensors").is_file() or not (snap / "config.json").is_file():
            raise FileNotFoundError(f"Missing model.safetensors/config.json in snapshot_dir={snap}")
    else:
        snap = ensure_eg2_snapshot("model.safetensors", "config.json", auto_download=auto_download)
    cfg = json.loads((snap / "config.json").read_text())["text_config"]
    if seq_len > cfg["sliding_window"]:
        raise ValueError("Sequence length exceeds EmbeddingGemma-2 sliding attention window")

    import coremltools as ct
    import numpy as np
    import torch
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    from safetensors import safe_open

    out.mkdir(parents=True, exist_ok=True)
    names = {f"b{b}_mlpackage": f"eg2_text_ane_b{b}_s{seq_len}.mlpackage" for b in batches}
    weights: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        with safe_open(str(snap / "model.safetensors"), framework="pt", device="cpu") as source:
            for key in source.keys():
                if not key.startswith("language_model."):
                    continue
                name = key.removeprefix("language_model.")
                tensor = source.get_tensor(key)
                if name == "embed_tokens.weight":
                    table = tensor.to(torch.float32, copy=True).numpy()
                    table *= cfg["hidden_size"] ** 0.5
                    np.save(staging / _TABLE, table.astype(np.float16))
                    del table
                else:
                    weights[name] = tensor.to(torch.float16).numpy()

        for batch in dict.fromkeys(batches):
            program = _program(mb, types.fp16, cfg, weights, batch, seq_len)
            ct.convert(
                program,
                convert_to="mlprogram",
                minimum_deployment_target=ct.target.macOS15,
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                package_dir=str(staging / names[f"b{batch}_mlpackage"]),
                skip_model_load=True,
            )

        names["embed_table_path"] = _TABLE
        if (snap / "tokenizer.json").is_file():
            shutil.copy2(snap / "tokenizer.json", staging / "tokenizer.json")
            names["tokenizer_path"] = "tokenizer.json"

        for filename in names.values():
            dest = out / filename
            if dest.is_symlink():
                raise ValueError(f"Refusing to overwrite symlink {dest}")
            if dest.is_dir():
                dest.rename(staging / ("previous-" + filename))
            (staging / filename).replace(dest)

    return {key: str(out / filename) for key, filename in names.items()}
