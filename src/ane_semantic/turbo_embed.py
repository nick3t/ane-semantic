"""Opt-in Full-Silicon Turbo bulk text encoder for EmbeddingGemma-2 indexing.

Normal steady-state queries and background indexing stay politely isolated on Core ML ANE
(`ComputeUnit.CPU_AND_NE`, `metal_gpu_touched: false`). When the user explicitly opts into
Turbo Indexing (`--turbo` or the dashboard toggle), bulk text embedding shifts to:

  Tier 1 (fastest, ~900–1,000+ chunks/s on Apple Silicon):
    Lazy-loaded pure-MLX Metal GPU EmbeddingGemma-2 text encoder (`bfloat16`, `mx.compile`
    across 4 length buckets, `mx.async_eval` double-buffering). Keeps Core ML ANE 100% free
    for 4 ms interactive searches while indexing, matches Core ML CPU_ONLY to >=0.999 cosine,
    and evicts all GPU weights & cache back to ~0 MiB immediately on completion/cancellation.

  Tier 2 (automatic fallback for `--prebuilt` Core ML bundles without safetensors/MLX):
    Dedicated short-lived Core ML `ComputeUnit.ALL` (`b4`, `batch_size=64`) burst worker
    (~2.4x faster than `CPU_AND_NE`), closed immediately after the indexing run finishes.

Runtime snapshot resolution is strictly offline by default (honoring zero-network runtime).
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .ane_worker import AneEmbedderClient
from .coreml_eg2 import is_apple_silicon, resolve_ane_artifacts
from .metal_gallery import metal_available


class IndexingCancelled(RuntimeError):
    """Raised cooperatively when a user cancels an in-flight background indexing job."""


def build_eg2_lm(tc: dict[str, Any]) -> Any:
    """Build the pure-MLX EmbeddingGemma-2 Gemma-4 language tower (shared by Turbo text & Vision)."""
    import mlx.core as mx
    import mlx.nn as nn

    class RMSZero(nn.Module):
        def __init__(self, dims: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = mx.ones((dims,), dtype=mx.bfloat16)
            self.eps = eps

        def __call__(self, x: mx.array) -> mx.array:
            return mx.fast.rms_norm(x, self.weight, self.eps)

    class RMSNoScale(nn.Module):
        def __init__(self, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps

        def __call__(self, x: mx.array) -> mx.array:
            return mx.fast.rms_norm(x, None, self.eps)

    class Attn(nn.Module):
        def __init__(self, h: int, nh: int, nkv: int, hd: int, theta: float, eps: float) -> None:
            super().__init__()
            self.nh, self.nkv, self.hd = nh, nkv, hd
            self.q_proj = nn.Linear(h, nh * hd, bias=False)
            self.k_proj = nn.Linear(h, nkv * hd, bias=False)
            self.v_proj = nn.Linear(h, nkv * hd, bias=False)
            self.o_proj = nn.Linear(nh * hd, h, bias=False)
            self.q_norm = RMSZero(hd, eps)
            self.k_norm = RMSZero(hd, eps)
            self.v_norm = RMSNoScale(eps)
            self.rope = nn.RoPE(hd, traditional=False, base=theta)

        def __call__(self, x: mx.array, mask: mx.array | None = None) -> mx.array:
            bs, seq, _ = x.shape
            q = self.rope(self.q_norm(self.q_proj(x).reshape(bs, seq, self.nh, self.hd)).transpose(0, 2, 1, 3))
            k = self.rope(self.k_norm(self.k_proj(x).reshape(bs, seq, self.nkv, self.hd)).transpose(0, 2, 1, 3))
            v = self.v_norm(self.v_proj(x).reshape(bs, seq, self.nkv, self.hd)).transpose(0, 2, 1, 3)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(bs, seq, self.nh * self.hd))

    class MLP(nn.Module):
        def __init__(self, h: int, inter: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(h, inter, bias=False)
            self.up_proj = nn.Linear(h, inter, bias=False)
            self.down_proj = nn.Linear(inter, h, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.down_proj(nn.gelu_approx(self.gate_proj(x)) * self.up_proj(x))

    class PLEBlock(nn.Module):
        def __init__(self, h: int, pdim: int, eps: float) -> None:
            super().__init__()
            self.per_layer_input_gate = nn.Linear(h, pdim, bias=False)
            self.per_layer_projection = nn.Linear(pdim, h, bias=False)
            self.post_per_layer_input_norm = RMSZero(h, eps)

        def __call__(self, h: mx.array, pli: mx.array) -> mx.array:
            return h + self.post_per_layer_input_norm(
                self.per_layer_projection(nn.gelu_approx(self.per_layer_input_gate(h)) * pli)
            )

    class Layer(nn.Module):
        def __init__(
            self,
            h: int,
            inter: int,
            nh: int,
            nkv: int,
            hd: int,
            theta: float,
            pdim: int,
            is_sl: bool,
            eps: float,
        ) -> None:
            super().__init__()
            self.is_sliding = is_sl
            self.self_attn = Attn(h, nh, nkv, hd, theta, eps)
            self.mlp = MLP(h, inter)
            self.input_layernorm = RMSZero(h, eps)
            self.post_attention_layernorm = RMSZero(h, eps)
            self.pre_feedforward_layernorm = RMSZero(h, eps)
            self.post_feedforward_layernorm = RMSZero(h, eps)
            self.ple_block = PLEBlock(h, pdim, eps)
            self.layer_scalar = mx.ones((1,), dtype=mx.bfloat16)

        def __call__(self, x: mx.array, pli: mx.array, mask: mx.array | None = None) -> mx.array:
            h = x + self.post_attention_layernorm(self.self_attn(self.input_layernorm(x), mask=mask))
            h = h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))
            return self.ple_block(h, pli) * self.layer_scalar

    class PLEProj(nn.Module):
        def __init__(self, h: int, nl: int, pdim: int, eps: float) -> None:
            super().__init__()
            self.nl, self.pdim, self.scale = nl, pdim, h**-0.5
            self.per_layer_model_projection = nn.Linear(h, nl * pdim, bias=False)
            self.per_layer_projection_norm = RMSZero(pdim, eps)

        def __call__(self, x: mx.array) -> mx.array:
            p = self.per_layer_model_projection(x) * self.scale
            return self.per_layer_projection_norm(p.reshape(*x.shape[:-1], self.nl, self.pdim))

    class LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            h = tc["hidden_size"]
            inter = tc["intermediate_size"]
            nl = tc["num_hidden_layers"]
            nh = tc["num_attention_heads"]
            pdim = tc["hidden_size_per_layer_input"]
            eps = tc["rms_norm_eps"]
            self.sliding_window = tc.get("sliding_window", 512)
            self.embed_scale = h**0.5
            self.embed_tokens = nn.Embedding(tc["vocab_size"], h)
            self.ple = PLEProj(h, nl, pdim, eps)
            plc = tc.get("per_layer_config", {})
            rope_cfg = tc["rope_parameters"]
            self.layers = []
            for i in range(nl):
                ltype = tc["layer_types"][i]
                ov = plc.get(f"{i:02d}", {})
                hd = ov.get("head_dim", tc["head_dim"])
                nkv = ov.get("num_key_value_heads", tc["num_key_value_heads"])
                self.layers.append(
                    Layer(h, inter, nh, nkv, hd, rope_cfg[ltype]["rope_theta"], pdim, ltype == "sliding_attention", eps)
                )
            self.norm = RMSZero(h, eps)
            self.embedding_projection = nn.Linear(h, tc["embedding_dim"], bias=False)

        def forward_embeds(self, inputs_embeds: mx.array) -> mx.array:
            _, seq, _ = inputs_embeds.shape
            pli_all = self.ple(inputs_embeds)
            slide_mask = None
            if seq > self.sliding_window:
                pos = mx.arange(seq)
                allow = mx.abs(pos[:, None] - pos[None, :]) <= self.sliding_window
                slide_mask = mx.where(
                    allow[None, None, :, :],
                    mx.array(0.0, dtype=inputs_embeds.dtype),
                    mx.array(-1e4, dtype=inputs_embeds.dtype),
                )
            h = inputs_embeds
            for idx, layer in enumerate(self.layers):
                h = layer(h, pli_all[:, :, idx, :], mask=(slide_mask if layer.is_sliding else None))
            pooled = mx.mean(self.norm(h).astype(mx.float32), axis=1)
            proj = self.embedding_projection(pooled.astype(h.dtype)).astype(mx.float32)
            return proj / mx.maximum(mx.sqrt(mx.sum(proj * proj, axis=-1, keepdims=True)), 1e-12)

        def forward_text_ids(self, ids_mx: mx.array, mask_mx: mx.array) -> mx.array:
            inputs_embeds = self.embed_tokens(ids_mx) * self.embed_scale
            pli_all = self.ple(inputs_embeds)
            add_mask = ((mask_mx - 1.0) * 1e4).astype(inputs_embeds.dtype)[:, None, None, :]
            h = inputs_embeds
            for idx, layer in enumerate(self.layers):
                h = layer(h, pli_all[:, :, idx, :], mask=add_mask)
            pool_w = mask_mx / mx.maximum(mx.sum(mask_mx, axis=1, keepdims=True), 1.0)
            pooled = mx.sum(self.norm(h).astype(mx.float32) * pool_w[:, :, None], axis=1)
            proj = self.embedding_projection(pooled.astype(h.dtype)).astype(mx.float32)
            return proj / mx.maximum(mx.sqrt(mx.sum(proj * proj, axis=-1, keepdims=True)), 1e-12)

    return LM()


def _resolve_local_eg2_text_snapshot(explicit: str | Path | None = None) -> Path | None:
    """Locate a local google/embeddinggemma-2 snapshot with model.safetensors, config.json, tokenizer.json (strictly offline)."""
    from .vision import resolve_eg2_snapshot

    try:
        snap = resolve_eg2_snapshot(explicit, auto_download=False)
    except Exception:
        return None
    if (snap / "model.safetensors").is_file() and (snap / "config.json").is_file() and (snap / "tokenizer.json").is_file():
        return snap
    return None


def _mlx_metal_ready() -> bool:
    if not is_apple_silicon() or not metal_available():
        return False
    if importlib.util.find_spec("tokenizers") is None:
        return False
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


def _torch_gpu_ready(snapshot_dir: str | Path | None = None) -> bool:
    from .torch_eg2 import probe_torch_gpu_environment

    info = probe_torch_gpu_environment(snapshot_dir)
    return bool(info["packages_ready"] and info["cuda_build"] and info["gpu_device_present"] and info["snapshot_cached"])


def turbo_probe(
    artifacts_dir: str | Path | None = None,
    snapshot_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect available Full-Silicon Turbo bulk indexing tiers without loading weights."""
    mlx_ready = _mlx_metal_ready() and (_resolve_local_eg2_text_snapshot(snapshot_dir) is not None)
    torch_gpu_ready = _torch_gpu_ready(snapshot_dir or artifacts_dir)
    art = resolve_ane_artifacts(artifacts_dir)
    coreml_all_ready = bool(is_apple_silicon() and art.ready and art.b4_mlpackage)
    engine = (
        "mlx_gpu_turbo"
        if mlx_ready
        else ("torch_gpu_turbo" if torch_gpu_ready else ("coreml_all_turbo" if coreml_all_ready else None))
    )
    return {
        "available": engine is not None,
        "engine": engine,
        "mlx_gpu_ready": mlx_ready,
        "torch_gpu_ready": torch_gpu_ready,
        "coreml_all_ready": coreml_all_ready,
    }


class LazyEG2TurboTextEncoder:
    """Compiled pure-MLX Metal GPU bulk text encoder for EmbeddingGemma-2 (`~900-1,000+ chunks/s`)."""

    def __init__(
        self,
        snapshot_dir: str | Path | None = None,
        *,
        seq_len: int = 128,
        batch_size: int = 16,
        gpu_cache_limit_mb: int = 1024,
    ) -> None:
        snap = _resolve_local_eg2_text_snapshot(snapshot_dir)
        if snap is None:
            raise FileNotFoundError(
                "Local google/embeddinggemma-2 safetensors snapshot not found for MLX GPU Turbo."
            )
        self.snapshot_dir = snap
        self.seq_len = max(32, min(512, int(seq_len)))
        self.batch_size = max(4, min(64, int(batch_size)))
        self.gpu_cache_limit_mb = max(256, int(gpu_cache_limit_mb))
        self._prev_cache_limit: int | None = None
        self._loaded = False
        self._lm: Any = None
        self._cfwd: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import mlx.core as mx
        import tokenizers

        cfg = json.loads((self.snapshot_dir / "config.json").read_text(encoding="utf-8"))
        tc = cfg["text_config"]

        if hasattr(mx, "set_cache_limit"):
            self._prev_cache_limit = int(mx.set_cache_limit(self.gpu_cache_limit_mb * 1024 * 1024))

        lm = build_eg2_lm(tc)
        all_w = mx.load(str(self.snapshot_dir / "model.safetensors"))
        lm.load_weights(
            [(k[15:], v.astype(mx.bfloat16)) for k, v in all_w.items() if k.startswith("language_model.")],
            strict=True,
        )
        mx.eval(lm.parameters())
        del all_w
        mx.clear_cache()

        tok = tokenizers.Tokenizer.from_file(str(self.snapshot_dir / "tokenizer.json"))
        if hasattr(tok, "enable_truncation"):
            tok.enable_truncation(max_length=self.seq_len)
            tok.no_padding()
            self._tokenizer = tok
        else:
            tok.truncation = tokenizers.Truncation(max_length=self.seq_len)
            self._tokenizer = tok.compile()

        self._lm = lm
        self._cfwd = mx.compile(lambda ids_mx, mask_mx: lm.forward_text_ids(ids_mx, mask_mx))
        self._loaded = True

    def _bucket_len(self, raw_len: int) -> int:
        for b in (32, 64, 96, self.seq_len):
            if raw_len <= b:
                return min(b, self.seq_len)
        return self.seq_len

    def encode_texts(
        self,
        texts: list[str],
        *,
        out: np.ndarray | None = None,
        out_indices: list[int] | None = None,
        window_size: int = 2048,
        progress_cb: Callable[[int, int, float], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        """Encode prompts into unit-normalized 768D vectors using bucketed async MLX Metal GPU batches."""
        total = len(texts)
        if out is None:
            out = np.zeros((total, 768), dtype=np.float32)
        if total == 0:
            return out

        self._ensure_loaded()
        import mlx.core as mx

        bs = self.batch_size
        t0 = time.perf_counter()
        done_count = 0

        for w_start in range(0, total, window_size):
            if cancel_check is not None and cancel_check():
                raise IndexingCancelled("Indexing cancelled by user")

            w_end = min(total, w_start + window_size)
            w_texts = texts[w_start:w_end]
            encoded = self._tokenizer.encode_batch(w_texts)
            lengths = [len(e.ids) for e in encoded]
            order = sorted(range(len(w_texts)), key=lambda i: lengths[i])

            pending: tuple[list[int], int, Any] | None = None
            for s in range(0, len(order), bs):
                if cancel_check is not None and cancel_check():
                    if pending is not None:
                        mx.eval(pending[2])
                    raise IndexingCancelled("Indexing cancelled by user")

                local_idxs = order[s : s + bs]
                real_n = len(local_idxs)
                raw_ml = max((lengths[i] for i in local_idxs), default=1)
                ml = self._bucket_len(raw_ml)

                # Pad final partial batch up to `bs` so mx.compile reuses the exact cached graph shape
                pad_bs = bs if real_n < bs and total >= bs else real_n
                ids_b = np.zeros((pad_bs, ml), dtype=np.int32)
                msk_b = np.zeros((pad_bs, ml), dtype=np.float32)
                for r, li in enumerate(local_idxs):
                    sq = encoded[li].ids[:ml]
                    n_tok = len(sq)
                    if n_tok:
                        ids_b[r, :n_tok] = sq
                        msk_b[r, :n_tok] = 1.0
                if pad_bs > real_n:
                    msk_b[real_n:, 0] = 1.0

                emb = self._cfwd(mx.array(ids_b), mx.array(msk_b))
                mx.async_eval(emb)

                if pending is not None:
                    p_idxs, p_n, p_emb = pending
                    arr = np.asarray(p_emb[:p_n], dtype=out.dtype)
                    for r, li in enumerate(p_idxs):
                        dst = out_indices[w_start + li] if out_indices is not None else (w_start + li)
                        out[dst] = arr[r]
                    done_count += p_n
                    if progress_cb is not None and (done_count % 256 < bs or done_count == total):
                        el = max(1e-6, time.perf_counter() - t0)
                        progress_cb(done_count, total, done_count / el)

                pending = (local_idxs, real_n, emb)

            if pending is not None:
                p_idxs, p_n, p_emb = pending
                arr = np.asarray(p_emb[:p_n], dtype=out.dtype)
                for r, li in enumerate(p_idxs):
                    dst = out_indices[w_start + li] if out_indices is not None else (w_start + li)
                    out[dst] = arr[r]
                done_count += p_n
                if progress_cb is not None:
                    el = max(1e-6, time.perf_counter() - t0)
                    progress_cb(done_count, total, done_count / el)

        return out

    def unload(self) -> None:
        if not self._loaded:
            return
        import mlx.core as mx

        self._cfwd = None
        self._lm = None
        self._tokenizer = None
        self._loaded = False
        gc.collect()
        mx.clear_cache()
        if self._prev_cache_limit is not None and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(self._prev_cache_limit)
            self._prev_cache_limit = None


class LazyTorchGpuTurboTextEncoder:
    """Lazy PyTorch CUDA/ROCm bulk text encoder for EmbeddingGemma-2 with immediate VRAM eviction."""

    def __init__(
        self,
        snapshot_dir: str | Path | None = None,
        *,
        seq_len: int = 128,
        batch_size: int | None = None,
        device: str | None = None,
    ) -> None:
        snap = _resolve_local_eg2_text_snapshot(snapshot_dir)
        if snap is None:
            raise FileNotFoundError(
                "Local google/embeddinggemma-2 safetensors snapshot not found for Torch GPU Turbo."
            )
        self.snapshot_dir = snap
        self.seq_len = max(32, min(512, int(seq_len)))
        raw_bs = batch_size
        if raw_bs is None:
            env_bs = os.getenv("ANE_SEMANTIC_TURBO_BATCH_SIZE", "").strip()
            raw_bs = int(env_bs) if env_bs.isdecimal() else 32
        self.batch_size = max(4, min(128, int(raw_bs)))
        self.device = device
        self._enc: Any = None

    def _ensure_loaded(self) -> None:
        if self._enc is not None:
            return
        from .torch_eg2 import TorchGpuEg2Encoder

        self._enc = TorchGpuEg2Encoder(
            snapshot_dir=self.snapshot_dir,
            seq_len=self.seq_len,
            auto_download=False,
            device=self.device,
        )

    def encode_texts(
        self,
        texts: list[str],
        *,
        out: np.ndarray | None = None,
        out_indices: list[int] | None = None,
        window_size: int = 2048,
        progress_cb: Callable[[int, int, float], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        """Encode prompts into unit-normalized 768D vectors using length-sorted CUDA/ROCm batches."""
        total = len(texts)
        if out is None:
            out = np.zeros((total, 768), dtype=np.float32)
        if total == 0:
            return out

        self._ensure_loaded()
        import torch

        bs = self.batch_size
        t0 = time.perf_counter()
        done_count = 0

        for w_start in range(0, total, window_size):
            if cancel_check is not None and cancel_check():
                raise IndexingCancelled("Indexing cancelled by user")

            w_end = min(total, w_start + window_size)
            w_texts = texts[w_start:w_end]
            # Sort by character length within the window so batch-local padding stays tight.
            order = sorted(range(len(w_texts)), key=lambda i: len(w_texts[i]))

            for s in range(0, len(order), bs):
                if cancel_check is not None and cancel_check():
                    raise IndexingCancelled("Indexing cancelled by user")

                local_idxs = order[s : s + bs]
                batch_texts = [w_texts[i] for i in local_idxs]
                arr = self._enc(batch_texts).astype(out.dtype, copy=False)
                for r, li in enumerate(local_idxs):
                    dst = out_indices[w_start + li] if out_indices is not None else (w_start + li)
                    out[dst] = arr[r]
                done_count += len(local_idxs)
                if progress_cb is not None and (done_count % 256 < bs or done_count == total):
                    el = max(1e-6, time.perf_counter() - t0)
                    progress_cb(done_count, total, done_count / el)

            if torch.cuda.is_initialized():
                torch.cuda.synchronize(self._enc.device)

        return out

    def unload(self) -> None:
        if self._enc is None:
            return
        self._enc.unload()
        self._enc = None


def encode_texts_turbo(
    prompts: list[str],
    *,
    out: np.ndarray,
    out_indices: list[int],
    artifacts_dir: str | Path | None = None,
    snapshot_dir: str | Path | None = None,
    gpu_cache_limit_mb: int = 1024,
    progress_cb: Callable[[int, int, float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Attempt Full-Silicon Turbo text encoding (Tier 1: MLX/Torch GPU, Tier 2: Core ML ALL).

    Returns `(accelerator_name, telemetry_dict)` if Turbo ran, or `None` if unavailable so caller
    falls back cleanly to the configured steady-state worker.
    """
    if not prompts:
        return "none", {"chunks_per_s": 0.0, "engine": "none"}

    info = turbo_probe(artifacts_dir=artifacts_dir, snapshot_dir=snapshot_dir)

    # Tier 1a: Pure-MLX Metal GPU compiled bulk encoder (~900-1,000+ chunks/s, ANE stays 100% free)
    if info["mlx_gpu_ready"]:
        t0 = time.perf_counter()
        enc = LazyEG2TurboTextEncoder(
            snapshot_dir=snapshot_dir,
            batch_size=16,
            gpu_cache_limit_mb=max(512, int(gpu_cache_limit_mb)),
        )
        try:
            enc.encode_texts(
                prompts,
                out=out,
                out_indices=out_indices,
                progress_cb=(
                    (lambda done, total, cps: progress_cb(done, total, cps, "mlx_gpu_turbo"))
                    if progress_cb is not None
                    else None
                ),
                cancel_check=cancel_check,
            )
            el = max(1e-6, time.perf_counter() - t0)
            return "mlx_gpu_turbo", {"engine": "mlx_gpu_turbo", "chunks_per_s": round(len(prompts) / el, 1)}
        finally:
            enc.unload()

    # Tier 1b: PyTorch CUDA/ROCm GPU bulk encoder on Linux (evicts VRAM to 0 MiB when done)
    if info["torch_gpu_ready"]:
        t0 = time.perf_counter()
        enc_gpu = LazyTorchGpuTurboTextEncoder(snapshot_dir=snapshot_dir or artifacts_dir)
        try:
            enc_gpu.encode_texts(
                prompts,
                out=out,
                out_indices=out_indices,
                progress_cb=(
                    (lambda done, total, cps: progress_cb(done, total, cps, "torch_gpu_turbo"))
                    if progress_cb is not None
                    else None
                ),
                cancel_check=cancel_check,
            )
            el = max(1e-6, time.perf_counter() - t0)
            return "torch_gpu_turbo", {"engine": "torch_gpu_turbo", "chunks_per_s": round(len(prompts) / el, 1)}
        finally:
            enc_gpu.unload()

    # Tier 2: Short-lived Core ML ComputeUnit.ALL (`b4`, `batch_size=64`) fallback for prebuilt-only installs
    if info["coreml_all_ready"]:
        t0 = time.perf_counter()
        total = len(prompts)
        bs = 64
        with AneEmbedderClient(
            backend="coreml_ane",
            artifacts_dir=artifacts_dir,
            compute_units="ALL",
            shared=False,
        ) as client:
            for start in range(0, total, bs):
                if cancel_check is not None and cancel_check():
                    raise IndexingCancelled("Indexing cancelled by user")
                batch = prompts[start : start + bs]
                vecs, _ = client.encode(batch, dim=768)
                casted = vecs.astype(out.dtype, copy=False)
                for r, dst in enumerate(out_indices[start : start + len(batch)]):
                    out[dst] = casted[r]
                done = min(start + len(batch), total)
                if progress_cb is not None:
                    el = max(1e-6, time.perf_counter() - t0)
                    progress_cb(done, total, done / el, "coreml_all_turbo")
        el = max(1e-6, time.perf_counter() - t0)
        return "coreml_all_turbo", {"engine": "coreml_all_turbo", "chunks_per_s": round(total / el, 1)}

    return None
