"""Lazy-loaded pure-MLX EmbeddingGemma-2 vision encoder for shared text+image retrieval.

Encodes local `.png`, `.jpg`, `.jpeg`, `.webp` files directly into the exact same 768D / 256D
embedding space used by the isolated Core ML ANE text encoder, then evicts the 170M vision
tower (~320 MiB) back to macOS immediately after indexing.

Text queries NEVER touch Metal GPU—they stay 100% on Core ML ANE (`CPU_AND_NE`).
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .coreml_eg2 import ensure_eg2_snapshot, hf_snapshots, is_apple_silicon
from .metal_gallery import metal_available
from .turbo_embed import IndexingCancelled, build_eg2_lm

IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
MIN_IMAGE_BYTES = 2_048
MAX_IMAGE_BYTES = 10_000_000
MIN_IMAGE_EDGE = 64
MAX_IMAGE_PIXELS = 40_000_000
_TERM = re.compile(r"\w+")


def vision_available() -> bool:
    """Return True if Pillow, MLX, and mlx-vlm Gemma-4 vision modules are available without loading mlx-vlm."""
    if not is_apple_silicon() or not metal_available():
        return False
    if importlib.util.find_spec("PIL") is None:
        return False
    vlm_spec = importlib.util.find_spec("mlx_vlm")
    if vlm_spec is None or not vlm_spec.submodule_search_locations:
        return False
    return any(
        (Path(loc) / "models" / "gemma4" / "vision.py").is_file()
        for loc in vlm_spec.submodule_search_locations
    )


def mlx_memory_stats() -> dict[str, float]:
    """Report live MLX GPU active/cache MiB without lazily initializing Metal if MLX isn't loaded."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return {"active_mib": 0.0, "cache_mib": 0.0}
    try:
        return {
            "active_mib": round(float(mx.get_active_memory()) / (1024 * 1024), 2),
            "cache_mib": round(float(mx.get_cache_memory()) / (1024 * 1024), 2),
        }
    except Exception:
        return {"active_mib": 0.0, "cache_mib": 0.0}


def resolve_eg2_snapshot(explicit: str | Path | None = None, *, auto_download: bool = False) -> Path:
    """Locate a local Hugging Face `google/embeddinggemma-2` snapshot (strictly offline by default)."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    for env_key in ("EG2_SNAPSHOT_DIR", "EG2_SNAP"):
        val = os.getenv(env_key, "").strip()
        if val:
            candidates.append(Path(val).expanduser())
    candidates.extend(hf_snapshots("google/embeddinggemma-2"))
    for p in candidates:
        if (p / "model.safetensors").is_file() and (p / "config.json").is_file():
            return p.resolve()
    return ensure_eg2_snapshot("model.safetensors", "config.json", auto_download=auto_download)


def inspect_image_header(path: Path) -> tuple[int, int, str] | None:
    """Return (width, height, format) cleanly, rejecting corrupt or oversized (>64 MP) images."""
    try:
        from PIL import Image
    except ImportError:
        # Minimal fallback header probe for PNG when Pillow is not installed
        try:
            head = path.read_bytes()[:32]
            if head.startswith(b"\x89PNG\r\n\x1a\n") and len(head) >= 24:
                w = int.from_bytes(head[16:20], "big")
                h = int.from_bytes(head[20:24], "big")
                if w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
                    return None
                return w, h, "PNG"
        except OSError:
            pass
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as im:
                w, h = int(im.size[0]), int(im.size[1])
                if w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
                    return None
                fmt = (im.format or path.suffix.lstrip(".")).upper()
                return w, h, fmt
    except Exception:
        # Reject corrupt, truncated, unreadable, or DecompressionBombError files — never fall back to raw header bytes
        return None


def _mock_encode_images(paths: list[Path], rel_paths: list[str]) -> np.ndarray:
    """Deterministic offline image embeddings (for explicit backend='mock' tests only)."""
    rows = np.zeros((len(paths), 768), dtype=np.float32)
    for row, _p, rel in zip(rows, paths, rel_paths, strict=True):
        words = _TERM.findall(rel.replace("/", " ").replace("_", " ").replace("-", " ").casefold()) or [rel]
        for word in words:
            seed = hashlib.sha256(word.encode("utf-8")).digest()
            for block in range(24):
                digest = hashlib.sha256(seed + bytes([block])).digest()
                row[block * 32 : (block + 1) * 32] += (
                    np.frombuffer(digest, dtype=np.uint8).astype(np.float32) - 127.5
                )
        nrm = float(np.linalg.norm(row))
        if nrm > 0:
            row /= nrm
    return rows


class LazyEG2VisionEncoder:
    """Pure-MLX EmbeddingGemma-2 vision encoder that loads lazily and evicts cleanly after indexing."""

    def __init__(
        self,
        snapshot_dir: str | Path | None = None,
        *,
        soft_tokens: int = 70,
        gpu_cache_limit_mb: int = 256,
        cpu_only: bool = False,
    ) -> None:
        self.snapshot_dir = resolve_eg2_snapshot(snapshot_dir)
        self.soft_tokens = soft_tokens
        self.gpu_cache_limit_mb = max(32, int(gpu_cache_limit_mb))
        self.cpu_only = bool(cpu_only)
        self._prev_cache_limit: int | None = None
        self._loaded = False
        self._cfg: dict[str, Any] = {}
        self._lm: Any = None
        self._vt: Any = None
        self._ev: Any = None

    def _build_lm(self, tc: dict[str, Any]) -> Any:
        return build_eg2_lm(tc)

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import mlx.core as mx
        from mlx_vlm.models.gemma4.config import VisionConfig
        from mlx_vlm.models.gemma4.gemma4 import MultimodalEmbedder
        from mlx_vlm.models.gemma4.vision import VisionModel

        self._cfg = json.loads((self.snapshot_dir / "config.json").read_text(encoding="utf-8"))
        tc = self._cfg["text_config"]
        vc_dict = dict(self._cfg["vision_config"])
        vc_dict["default_output_length"] = self.soft_tokens

        lm = self._build_lm(tc)
        vt = VisionModel(VisionConfig.from_dict(vc_dict))
        ev = MultimodalEmbedder(
            embedding_dim=vc_dict["hidden_size"],
            text_hidden_size=tc["hidden_size"],
            eps=vc_dict["rms_norm_eps"],
        )

        if not self.cpu_only and hasattr(mx, "set_cache_limit"):
            self._prev_cache_limit = int(mx.set_cache_limit(self.gpu_cache_limit_mb * 1024 * 1024))

        all_w = mx.load(str(self.snapshot_dir / "model.safetensors"))
        lm.load_weights([(k[15:], v.astype(mx.bfloat16)) for k, v in all_w.items() if k.startswith("language_model.")], strict=True)
        vt.load_weights([(k[13:], v.astype(mx.bfloat16)) for k, v in all_w.items() if k.startswith("vision_tower.")], strict=True)
        ev.load_weights([(k[13:], v.astype(mx.bfloat16)) for k, v in all_w.items() if k.startswith("embed_vision.")], strict=True)
        if self.cpu_only:
            with mx.stream(mx.cpu):
                mx.eval(lm.parameters(), vt.parameters(), ev.parameters())
        else:
            mx.eval(lm.parameters(), vt.parameters(), ev.parameters())
        del all_w
        mx.clear_cache()

        self._lm, self._vt, self._ev = lm, vt, ev
        self._loaded = True

    def _preprocess(self, img: Any) -> np.ndarray:
        from PIL import Image

        tw, th = (480, 336) if self.soft_tokens <= 70 else (672, 480)
        im = img.convert("RGB").resize((tw, th), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        return np.transpose(arr, (2, 0, 1))

    def encode_image_paths(
        self,
        paths: list[Path],
        *,
        batch_size: int = 4,
        progress_cb: Callable[[int, int, float], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        skipped_out: list[int] | None = None,
    ) -> np.ndarray:
        if not paths:
            return np.zeros((0, 768), dtype=np.float32)
        self._ensure_loaded()
        import mlx.core as mx
        from PIL import Image

        tc = self._cfg["text_config"]
        bos_id, eos_id = int(tc["bos_token_id"]), int(tc["eos_token_id"])
        boi_id, eoi_id = int(self._cfg["boi_token_id"]), int(self._cfg["eoi_token_id"])
        stream_ctx = mx.stream(mx.cpu) if self.cpu_only else mx.stream(mx.default_device())
        t0 = time.perf_counter()
        total = len(paths)
        out = np.zeros((total, 768), dtype=np.float32)
        with stream_ctx:
            pref_e = self._lm.embed_tokens(mx.array([[bos_id, boi_id]], dtype=mx.int32)) * self._lm.embed_scale
            suff_e = self._lm.embed_tokens(mx.array([[eoi_id, eos_id]], dtype=mx.int32)) * self._lm.embed_scale
            mx.eval(pref_e, suff_e)

            v_hidden = int(self._cfg["vision_config"]["hidden_size"])
            for start in range(0, total, batch_size):
                if cancel_check is not None and cancel_check():
                    raise IndexingCancelled("Indexing cancelled by user")
                batch_paths = paths[start : start + batch_size]
                pil_batch: list[np.ndarray] = []
                valid_offsets: list[int] = []
                for rel_i, p in enumerate(batch_paths):
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                            with Image.open(p) as im:
                                w, h = int(im.size[0]), int(im.size[1])
                                if w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
                                    raise ValueError("image pixel count exceeds MAX_IMAGE_PIXELS")
                                pil_batch.append(self._preprocess(im))
                                valid_offsets.append(rel_i)
                    except Exception:
                        if skipped_out is not None:
                            skipped_out.append(start + rel_i)
                if pil_batch:
                    bs = len(pil_batch)
                    pix = mx.array(np.stack(pil_batch, axis=0), dtype=mx.bfloat16)
                    v_feat = self._vt(pix).reshape(bs, -1, v_hidden)
                    v_proj = self._ev(v_feat).astype(mx.bfloat16)
                    p_b = mx.broadcast_to(pref_e, (bs, 2, v_proj.shape[-1]))
                    s_b = mx.broadcast_to(suff_e, (bs, 2, v_proj.shape[-1]))
                    emb = self._lm.forward_embeds(mx.concatenate([p_b, v_proj, s_b], axis=1))
                    mx.eval(emb)
                    arr = np.asarray(emb, dtype=np.float32)
                    for row_i, rel_i in enumerate(valid_offsets):
                        out[start + rel_i] = arr[row_i]
                    mx.clear_cache()
                if progress_cb is not None:
                    done = min(start + len(batch_paths), total)
                    el = max(1e-6, time.perf_counter() - t0)
                    progress_cb(done, total, done / el)
        return out

    def unload(self) -> None:
        if not self._loaded:
            return
        import mlx.core as mx

        self._lm = None
        self._vt = None
        self._ev = None
        self._loaded = False
        gc.collect()
        mx.clear_cache()
        if self._prev_cache_limit is not None and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(self._prev_cache_limit)
            self._prev_cache_limit = None


def encode_images(
    paths: list[Path],
    rel_paths: list[str],
    *,
    backend: str = "auto",
    snapshot_dir: str | Path | None = None,
    batch_size: int = 4,
    gpu_cache_limit_mb: int = 256,
    cpu_only: bool = False,
    progress_cb: Callable[[int, int, float], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    skipped_out: list[int] | None = None,
) -> tuple[np.ndarray, str]:
    """Encode a list of images into normalized 768D vectors, unloading vision weights immediately after."""
    if not paths:
        return np.zeros((0, 768), dtype=np.float32), "none"
    if backend == "mock":
        if cancel_check is not None and cancel_check():
            raise IndexingCancelled("Indexing cancelled by user")
        vecs = _mock_encode_images(paths, rel_paths)
        if progress_cb is not None:
            progress_cb(len(paths), len(paths), float(len(paths)))
        return vecs, "mock_image"
    if not vision_available():
        raise RuntimeError("Image indexing requires optional vision extras: `pip install 'ane-semantic[vision]'`")
    enc = LazyEG2VisionEncoder(
        snapshot_dir=snapshot_dir,
        gpu_cache_limit_mb=gpu_cache_limit_mb,
        cpu_only=cpu_only,
    )
    try:
        vecs = enc.encode_image_paths(
            paths,
            batch_size=batch_size,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            skipped_out=skipped_out,
        )
        return vecs, "mlx_eg2_vision_cpu" if cpu_only else "mlx_eg2_vision"
    finally:
        enc.unload()
