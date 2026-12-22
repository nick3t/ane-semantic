"""EmbeddingGemma-2 text inference on isolated PyTorch CPU or CUDA/ROCm GPU. Keep probes import-light."""

from __future__ import annotations

import gc
import importlib.metadata
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .coreml_eg2 import _offline_mode, _snapshot, ensure_eg2_snapshot

if TYPE_CHECKING:
    import numpy as np

__all__ = [
    "TorchCpuEg2Encoder",
    "TorchGpuEg2Encoder",
    "parse_cpu_cores",
    "probe_torch_cpu_environment",
    "probe_torch_gpu_environment",
    "torch_gpu_memory_stats",
]

_FILES = ("model.safetensors", "config.json", "tokenizer.json")
_DISABLED_GPU_ENV = frozenset({"", "-1", "none", "nodevfiles"})


def parse_cpu_cores(spec: str) -> set[int]:
    """Parse a Linux CPU list such as 0,2,4-7."""
    cores: set[int] = set()
    if not spec.strip():
        return cores
    for item in spec.split(","):
        start, sep, end = item.strip().partition("-")
        first = int(start)
        last = int(end) if sep else first
        if first < 0 or last < first:
            raise ValueError(f"Invalid CPU range {item!r}")
        cores.update(range(first, last + 1))
    return cores


def _explicit_snapshot(directory: str | Path | None) -> Path | None:
    if directory:
        path = Path(directory).expanduser()
        if all((path / name).is_file() for name in _FILES):
            return path.resolve()
    return None


# Distribution metadata is stable for the process lifetime. Read it once when
# this optional module is loaded, keeping file and offline checks live on each probe.
try:
    _TORCH_VERSION = importlib.metadata.version("torch")
except importlib.metadata.PackageNotFoundError:
    _TORCH_VERSION = None


def _gpu_env_disabled(var_name: str) -> bool:
    raw = os.getenv(var_name)
    if raw is None:
        return False
    return raw.strip().lower() in _DISABLED_GPU_ENV


def probe_torch_cpu_environment(snapshot_dir: str | Path | None = None) -> dict[str, Any]:
    """Check package metadata and local files without importing any model runtime."""
    torch = importlib.util.find_spec("torch") is not None
    safetensors = importlib.util.find_spec("safetensors") is not None
    tokenizers = importlib.util.find_spec("tokenizers") is not None
    hub = importlib.util.find_spec("huggingface_hub") is not None
    packages = torch and safetensors and tokenizers
    snap = _explicit_snapshot(snapshot_dir) or _snapshot(*_FILES)
    download = hub and not _offline_mode()
    return {
        "ready": packages and (snap is not None or download),
        "packages_ready": packages,
        "snapshot_cached": snap is not None,
        "snapshot_dir": str(snap) if snap else None,
        "can_auto_download": download,
        "torch_version": _TORCH_VERSION if torch else None,
        "safetensors_installed": safetensors,
        "tokenizers_installed": tokenizers,
        "huggingface_hub_installed": hub,
        "cpu_count": os.cpu_count(),
        "cuda_gpu_touched": False,
        "metal_gpu_touched": False,
    }


def probe_torch_gpu_environment(snapshot_dir: str | Path | None = None) -> dict[str, Any]:
    """Check CUDA/ROCm PyTorch readiness without importing torch or initializing a GPU context."""
    torch_spec = importlib.util.find_spec("torch") is not None
    safetensors = importlib.util.find_spec("safetensors") is not None
    tokenizers = importlib.util.find_spec("tokenizers") is not None
    hub = importlib.util.find_spec("huggingface_hub") is not None
    packages = torch_spec and safetensors and tokenizers
    snap = _explicit_snapshot(snapshot_dir) or _snapshot(*_FILES)
    download = hub and not _offline_mode()

    cuda_build = False
    gpu_device_present = False
    device_backend: str | None = None
    torch_ver = _TORCH_VERSION if torch_spec else None

    if sys.platform != "darwin":
        nvidia_disabled = _gpu_env_disabled("CUDA_VISIBLE_DEVICES")
        rocm_disabled = _gpu_env_disabled("ROCR_VISIBLE_DEVICES") or _gpu_env_disabled("HIP_VISIBLE_DEVICES")
        loaded_torch = sys.modules.get("torch")
        if loaded_torch is not None:
            torch_ver = str(getattr(loaded_torch, "__version__", torch_ver or "")) or torch_ver
            ver_obj = getattr(loaded_torch, "version", None)
            cuda_ver = getattr(ver_obj, "cuda", None)
            hip_ver = getattr(ver_obj, "hip", None)
            cuda_build = bool(cuda_ver or hip_ver)
            if hip_ver:
                device_backend = "rocm"
                masked = rocm_disabled
            elif cuda_ver:
                device_backend = "cuda"
                masked = nvidia_disabled
            else:
                masked = True
            cuda_mod = getattr(loaded_torch, "cuda", None)
            if cuda_build and not masked and cuda_mod is not None:
                try:
                    gpu_device_present = bool(cuda_mod.is_available())
                except Exception:
                    gpu_device_present = False
        elif torch_spec:
            ver_low = (torch_ver or "").lower()
            is_cpu_wheel = "+cpu" in ver_low
            is_rocm_wheel = "+rocm" in ver_low
            cuda_build = not is_cpu_wheel
            nvidia_present = (not nvidia_disabled) and (
                Path("/dev/nvidiactl").exists() or Path("/dev/nvidia0").exists()
            )
            rocm_present = (not rocm_disabled) and Path("/dev/kfd").exists()
            if is_rocm_wheel:
                gpu_device_present = rocm_present
                device_backend = "rocm" if rocm_present else None
            else:
                gpu_device_present = nvidia_present or rocm_present
                device_backend = "cuda" if nvidia_present else ("rocm" if rocm_present else None)

    device_str = os.getenv("ANE_SEMANTIC_GPU_DEVICE", "cuda:0").strip() or "cuda:0"
    return {
        "ready": bool(packages and cuda_build and gpu_device_present and (snap is not None or download)),
        "packages_ready": packages,
        "cuda_build": cuda_build,
        "gpu_device_present": gpu_device_present,
        "device_backend": device_backend,
        "device": device_str,
        "snapshot_cached": snap is not None,
        "snapshot_dir": str(snap) if snap else None,
        "can_auto_download": download,
        "torch_version": torch_ver,
        "safetensors_installed": safetensors,
        "tokenizers_installed": tokenizers,
        "huggingface_hub_installed": hub,
        "cuda_gpu_touched": False,
        "metal_gpu_touched": False,
    }


def torch_gpu_memory_stats() -> dict[str, float]:
    """Report live PyTorch CUDA/ROCm allocated/reserved MiB without initializing CUDA."""
    torch = sys.modules.get("torch")
    if torch is None:
        return {"active_mib": 0.0, "cache_mib": 0.0}
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return {"active_mib": 0.0, "cache_mib": 0.0}
    try:
        if not cuda.is_initialized():
            return {"active_mib": 0.0, "cache_mib": 0.0}
        return {
            "active_mib": round(float(cuda.memory_allocated()) / (1024 * 1024), 2),
            "cache_mib": round(float(cuda.memory_reserved()) / (1024 * 1024), 2),
        }
    except Exception:
        return {"active_mib": 0.0, "cache_mib": 0.0}


def _configure_cpu(torch: Any) -> tuple[int, list[int]]:
    cores = parse_cpu_cores(os.getenv("ANE_SEMANTIC_CPU_CORES", ""))
    if cores and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cores)
    else:
        cores.clear()
    threads = os.getenv("ANE_SEMANTIC_CPU_THREADS", "").strip()
    if threads:
        count = int(threads)
        if count <= 0:
            raise ValueError("ANE_SEMANTIC_CPU_THREADS must be positive")
        torch.set_num_threads(count)
    elif torch.get_num_threads() > 8:
        torch.set_num_threads(min(8, max(1, (os.cpu_count() or 4) // 2)))
    return torch.get_num_threads(), sorted(cores)


def _has_hw_bf16(cpuinfo_text: str | None = None) -> bool:
    """Return True only when the host CPU advertises native hardware BF16 instructions.

    PyTorch CPU silently emulates bfloat16 in software on older x86_64 CPUs (e.g. AVX2 /
    Cascade Lake AVX-512 without avx512_bf16), which runs ~5x slower than float32.
    """
    if cpuinfo_text is None:
        cpuinfo = Path("/proc/cpuinfo")
        if not cpuinfo.is_file():
            return False
        try:
            cpuinfo_text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False
    hw_tokens = frozenset({"avx512_bf16", "amx_bf16", "bf16", "asimdbf16"})
    for line in cpuinfo_text.splitlines():
        low = line.lower()
        if low.startswith(("flags", "features")):
            _, _, rhs = low.partition(":")
            if hw_tokens.intersection(rhs.split()):
                return True
    return False


def _cpu_dtype(torch: Any) -> Any:
    choice = os.getenv("ANE_SEMANTIC_TORCH_DTYPE", "auto").strip().lower()
    if choice == "auto":
        if not _has_hw_bf16():
            return torch.float32
        try:
            x = torch.ones((2, 2), dtype=torch.bfloat16, device="cpu")
            torch.nn.functional.linear(x, x)
        except (RuntimeError, TypeError):
            return torch.float32
        return torch.bfloat16
    if choice == "bf16":
        return torch.bfloat16
    if choice == "fp32":
        return torch.float32
    raise ValueError("ANE_SEMANTIC_TORCH_DTYPE must be auto, bf16 or fp32")


def _resolve_gpu_device(torch: Any, device: str | None = None) -> tuple[Any, str]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch CUDA/ROCm GPU is not available. Install a GPU-enabled PyTorch wheel and ensure a GPU is visible."
        )
    spec = (device or os.getenv("ANE_SEMANTIC_GPU_DEVICE", "cuda:0")).strip() or "cuda:0"
    if spec == "cuda":
        spec = "cuda:0"
    dev = torch.device(spec)
    if dev.type != "cuda":
        raise ValueError(f"ANE_SEMANTIC_GPU_DEVICE must be a CUDA/ROCm device (e.g. 'cuda:0'), got {spec!r}")
    idx = 0 if dev.index is None else int(dev.index)
    count = int(torch.cuda.device_count())
    if idx < 0 or idx >= count:
        raise ValueError(f"GPU device index {idx} out of range (detected {count} CUDA/ROCm device(s))")
    dev = torch.device(f"cuda:{idx}")
    try:
        name = str(torch.cuda.get_device_name(idx))
    except Exception:
        name = f"cuda:{idx}"
    return dev, name


def _gpu_dtype(torch: Any, device: Any) -> Any:
    choice = os.getenv("ANE_SEMANTIC_TORCH_DTYPE", "auto").strip().lower()
    if choice == "auto":
        candidates: list[Any] = []
        bf16_ok = False
        try:
            bf16_ok = bool(torch.cuda.is_bf16_supported())
        except Exception:
            bf16_ok = False
        if bf16_ok:
            candidates.append(torch.bfloat16)
        candidates.append(torch.float16)
        for cand in candidates:
            try:
                x = torch.ones((2, 2), dtype=cand, device=device)
                torch.nn.functional.linear(x, x)
                return cand
            except (RuntimeError, TypeError):
                continue
        return torch.float32
    if choice == "bf16":
        return torch.bfloat16
    if choice == "fp16":
        return torch.float16
    if choice == "fp32":
        return torch.float32
    raise ValueError("ANE_SEMANTIC_TORCH_DTYPE must be auto, bf16, fp16 or fp32")


def _dtype_label(torch: Any, dtype: Any) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == getattr(torch, "float16", None):
        return "fp16"
    return "fp32"


class _BaseTorchEg2Encoder:
    """Shared bidirectional Gemma-4 EG2 tower supporting CPU and CUDA/ROCm execution."""

    def __init__(
        self,
        *,
        snapshot_dir: str | Path | None = None,
        seq_len: int = 128,
        auto_download: bool = True,
        device: Any,
        dtype: Any,
    ) -> None:
        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        import tokenizers
        import torch
        from safetensors import safe_open

        self.device = torch.device(device)
        self.dtype = dtype
        self.torch_dtype = _dtype_label(torch, dtype)
        self.seq_len = seq_len
        self._is_cuda = self.device.type == "cuda"
        self._all_valid_hint: bool | None = None

        snap = _explicit_snapshot(snapshot_dir) or ensure_eg2_snapshot(*_FILES, auto_download=auto_download)
        self.snapshot_dir = snap
        self.cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))["text_config"]
        tok = tokenizers.Tokenizer.from_file(str(snap / "tokenizer.json"))
        if hasattr(tok, "enable_truncation"):
            tok.enable_truncation(max_length=seq_len)
            tok.enable_padding(pad_id=0, pad_token="<pad>")
            self.tokenizer = tok
        else:
            tok.truncation = tokenizers.Truncation(max_length=seq_len)
            tok.padding = tokenizers.Padding(pad_id=0, pad_token="<pad>")
            self.tokenizer = tok.compile()

        with torch.inference_mode():
            self.weights: dict[str, Any] = {}
            with safe_open(str(snap / "model.safetensors"), framework="pt", device="cpu") as source:
                for key in source.keys():
                    if key.startswith("language_model."):
                        name = key.removeprefix("language_model.")
                        self.weights[name] = source.get_tensor(key).to(
                            device=self.device, dtype=dtype, non_blocking=self._is_cuda
                        )
            self._layer_scalars: list[float] = [
                float(self.weights[f"layers.{i}.layer_scalar"].item())
                for i in range(len(self.cfg["layer_types"]))
            ]
            self._rope: dict[tuple[str, int], tuple[Any, Any]] = {}
            for i, kind in enumerate(self.cfg["layer_types"]):
                q = self.weights[f"layers.{i}.self_attn.q_proj.weight"]
                dim = q.shape[0] // self.cfg["num_attention_heads"]
                if (kind, dim) not in self._rope:
                    theta = self.cfg["rope_parameters"][kind]["rope_theta"]
                    freq = theta ** (-torch.arange(0, dim, 2, device="cpu", dtype=torch.float32) / dim)
                    pos = torch.arange(seq_len, device="cpu", dtype=torch.float32)
                    angles = torch.outer(pos, freq).repeat(1, 2)
                    self._rope[kind, dim] = (
                        angles.cos().to(device=self.device, dtype=dtype),
                        angles.sin().to(device=self.device, dtype=dtype),
                    )
            if self._is_cuda:
                torch.cuda.synchronize(self.device)

    def __call__(self, texts: list[str]) -> np.ndarray:
        import numpy as np
        import torch

        if not texts:
            return np.empty((0, self.weights["embedding_projection.weight"].shape[0]), dtype=np.float32)
        encoded = self.tokenizer.encode_batch(texts)
        all_valid = len(encoded) == 1 and bool(encoded[0].attention_mask) and all(encoded[0].attention_mask)
        with torch.inference_mode():
            ids = torch.tensor([e.ids or [0] for e in encoded], device=self.device, dtype=torch.long)
            mask = torch.tensor([e.attention_mask or [0] for e in encoded], device=self.device, dtype=torch.float32)
            self._all_valid_hint = all_valid
            try:
                out = self._forward(ids, mask)
            finally:
                self._all_valid_hint = None
            return out.detach().cpu().numpy() if self._is_cuda else out.numpy()

    def _forward(self, ids: Any, mask: Any) -> Any:
        import torch
        import torch.nn.functional as F

        cfg, weights = self.cfg, self.weights
        batch, seq = ids.shape
        heads = cfg["num_attention_heads"]
        eps = cfg.get("rms_norm_eps", 1e-6)
        use_sdpa = self._is_cuda and hasattr(F, "scaled_dot_product_attention")

        def linear(x: Any, name: str) -> Any:
            return F.linear(x, weights[name + ".weight"])

        def rms(x: Any, name: str | None = None) -> Any:
            y = x.float()
            y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
            if name:
                y = y * weights[name + ".weight"].float()
            return y.to(x.dtype)

        def rotate(x: Any, kind: str) -> Any:
            cos, sin = self._rope[kind, x.shape[-1]]
            left, right = x.chunk(2, dim=-1)
            return x * cos[:seq] + torch.cat((-right, left), dim=-1) * sin[:seq]

        x = F.embedding(ids, weights["embed_tokens.weight"]) * cfg["hidden_size"] ** 0.5
        ple = linear(x, "ple.per_layer_model_projection") * cfg["hidden_size"] ** -0.5
        slices = ple.chunk(cfg["num_hidden_layers"], dim=-1)
        window = cfg.get("sliding_window", self.seq_len)

        hint = self._all_valid_hint
        if hint is None:
            all_valid = batch == 1 and seq <= window and bool(mask.min().item() >= 0.5) if use_sdpa else False
        else:
            all_valid = bool(hint and use_sdpa and seq <= window)
        if all_valid:
            add_mask = None
            slide_mask = None
        else:
            add_mask = ((mask - 1.0) * 10000.0)[:, None, None, :]
            slide_mask = add_mask
            if seq > window:
                pos = torch.arange(seq, device=self.device)
                slide_mask = add_mask - 10000.0 * ((pos[:, None] - pos[None, :]).abs() > window)
            if use_sdpa:
                add_mask = add_mask.to(dtype=x.dtype)
                slide_mask = slide_mask.to(dtype=x.dtype)

        for i, kind in enumerate(cfg["layer_types"]):
            layer = f"layers.{i}."
            att = layer + "self_attn."
            dim = weights[att + "q_proj.weight"].shape[0] // heads
            kv_heads = weights[att + "k_proj.weight"].shape[0] // dim
            h = rms(x, layer + "input_layernorm")
            q = linear(h, att + "q_proj").view(batch, seq, heads, dim).transpose(1, 2)
            k = linear(h, att + "k_proj").view(batch, seq, kv_heads, dim).transpose(1, 2)
            v = linear(h, att + "v_proj").view(batch, seq, kv_heads, dim).transpose(1, 2)
            q = rotate(rms(q, att + "q_norm"), kind)
            k = rotate(rms(k, att + "k_norm"), kind).repeat_interleave(heads // kv_heads, dim=1)
            v = rms(v).repeat_interleave(heads // kv_heads, dim=1)
            # EG2 uses unscaled dot products (scale=1), including for grouped-query attention.
            if use_sdpa:
                attn_mask = slide_mask if kind == "sliding_attention" else add_mask
                ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=1.0)
            else:
                scores = (q @ k.transpose(-1, -2)).float()
                scores = scores + (slide_mask if kind == "sliding_attention" else add_mask)
                ctx = F.softmax(scores, dim=-1).to(v.dtype) @ v
            ctx = ctx.transpose(1, 2).reshape(batch, seq, heads * dim)
            x = x + rms(linear(ctx, att + "o_proj"), layer + "post_attention_layernorm")

            h = rms(x, layer + "pre_feedforward_layernorm")
            mlp = layer + "mlp."
            ff = F.gelu(linear(h, mlp + "gate_proj"), approximate="tanh") * linear(h, mlp + "up_proj")
            x = x + rms(linear(ff, mlp + "down_proj"), layer + "post_feedforward_layernorm")

            block = layer + "ple_block."
            pi = rms(slices[i], "ple.per_layer_projection_norm")
            gated = F.gelu(linear(x, block + "per_layer_input_gate"), approximate="tanh") * pi
            po = rms(linear(gated, block + "per_layer_projection"), block + "post_per_layer_input_norm")
            x = (x + po) * self._layer_scalars[i]

        pool_weights = mask / mask.sum(1, keepdim=True).clamp_min(1.0)
        pooled = (rms(x.float(), "norm") * pool_weights.unsqueeze(-1)).sum(1)
        return F.normalize(linear(pooled.to(x.dtype), "embedding_projection").float(), dim=-1)

    def unload(self) -> None:
        """Release model weights and clear GPU cache when applicable."""
        self.weights.clear()
        self._rope.clear()
        self.tokenizer = None
        gc.collect()
        if self._is_cuda:
            torch = sys.modules.get("torch")
            if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_initialized():
                torch.cuda.empty_cache()


class TorchCpuEg2Encoder(_BaseTorchEg2Encoder):
    """Bidirectional Gemma-4 tower with batch-local padding and CPU-only tensors."""

    def __init__(
        self, snapshot_dir: str | Path | None = None, *, seq_len: int = 128, auto_download: bool = True
    ) -> None:
        try:
            import tokenizers  # noqa: F401
            import torch
            from safetensors import safe_open  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Install ane-semantic[linux] to use torch_cpu") from exc

        self.cpu_threads, self.cpu_cores = _configure_cpu(torch)
        with torch.inference_mode():
            dtype = _cpu_dtype(torch)
        super().__init__(
            snapshot_dir=snapshot_dir,
            seq_len=seq_len,
            auto_download=auto_download,
            device="cpu",
            dtype=dtype,
        )


class TorchGpuEg2Encoder(_BaseTorchEg2Encoder):
    """Bidirectional Gemma-4 tower running on a CUDA/ROCm GPU with BF16/FP16/FP32 and SDPA."""

    def __init__(
        self,
        snapshot_dir: str | Path | None = None,
        *,
        seq_len: int = 128,
        auto_download: bool = True,
        device: str | None = None,
    ) -> None:
        try:
            import tokenizers  # noqa: F401
            import torch
            from safetensors import safe_open  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Install a GPU PyTorch wheel + ane-semantic[linux] to use torch_gpu") from exc

        gpu_dev, gpu_name = _resolve_gpu_device(torch, device)
        self.gpu_device = str(gpu_dev)
        self.gpu_name = gpu_name
        with torch.inference_mode():
            dtype = _gpu_dtype(torch, gpu_dev)
        super().__init__(
            snapshot_dir=snapshot_dir,
            seq_len=seq_len,
            auto_download=auto_download,
            device=gpu_dev,
            dtype=dtype,
        )

    def gpu_memory_mib(self) -> dict[str, float]:
        torch = sys.modules.get("torch")
        if torch is None or not hasattr(torch, "cuda") or not torch.cuda.is_initialized():
            return {"allocated_mib": 0.0, "reserved_mib": 0.0}
        return {
            "allocated_mib": round(float(torch.cuda.memory_allocated(self.device)) / (1024 * 1024), 2),
            "reserved_mib": round(float(torch.cuda.memory_reserved(self.device)) / (1024 * 1024), 2),
        }
