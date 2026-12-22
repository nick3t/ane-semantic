"""Native Apple Silicon Metal `char4` and Linux CUDA/ROCm INT8 exact cosine gallery.

Computes exact mean-centered 256D INT8 cosine similarity:
    score[row] = float(sum_i32(g_i8[row, d] * q_i8[d])) * (q_scale * g_scales[row])

Design highlights:
  - Apple Silicon: 8-lane-per-row SIMD-cooperative Metal `char4` kernel (`mx.fast.metal_kernel`)
  - Linux CUDA/ROCm: INT8 VRAM storage (256 B/row) with `torch._int_mm` Tensor Core IMMA
    (exact int32 accumulation) and exact chunked float32 fallback (256 * 127^2 = 4.13M < 2^24)
  - O(1) live append delta buffer + O(1) tombstone masking
  - Exact pure-NumPy INT8 CPU fallback when Metal/CUDA is unavailable or disabled (0% GPU)
"""

from __future__ import annotations

import gc
import importlib.util
import os
import sys
import time
from functools import cache
from typing import Any

import numpy as np

from .coreml_eg2 import is_apple_silicon

mx = None


@cache
def metal_available() -> bool:
    """Return True if MLX Metal is importable in the current environment."""
    global mx
    if not is_apple_silicon():
        return False
    if importlib.util.find_spec("mlx") is None:
        return False
    try:
        import mlx.core as _mx
    except Exception:
        return False
    mx = _mx
    return True


def cuda_available() -> bool:
    """Return True if a PyTorch CUDA/ROCm GPU appears available (import-light when torch isn't loaded)."""
    if sys.platform == "darwin":
        return False
    from .torch_eg2 import probe_torch_gpu_environment

    info = probe_torch_gpu_environment()
    return bool(info["cuda_build"] and info["gpu_device_present"])


@cache
def _cuda_int_mm_supported(device_str: str) -> bool:
    try:
        import torch

        if not hasattr(torch, "_int_mm"):
            return False
        dev = torch.device(device_str)
        a = torch.ones((32, DIM), dtype=torch.int8, device=dev)
        b = torch.ones((DIM, 16), dtype=torch.int8, device=dev)
        out = torch._int_mm(a, b)
        return out.dtype == torch.int32 and tuple(out.shape) == (32, 16)
    except Exception:
        return False


def _resolve_cuda_device(device: str | None = None) -> Any | None:
    if sys.platform == "darwin":
        return None
    if importlib.util.find_spec("torch") is None:
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        spec = (device or os.getenv("ANE_SEMANTIC_GPU_DEVICE", "cuda:0")).strip() or "cuda:0"
        if spec == "cuda":
            spec = "cuda:0"
        dev = torch.device(spec)
        if dev.type != "cuda":
            return None
        idx = 0 if dev.index is None else int(dev.index)
        if idx < 0 or idx >= int(torch.cuda.device_count()):
            return None
        return torch.device(f"cuda:{idx}")
    except Exception:
        return None


DIM = 256
_CUDA_FP32_CHUNK_ROWS = 65_536
_METAL_COSINE_KERNEL = None


def quantize_vec_i8(vec: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize a 256D vector to signed int8 [-127, 127] with reciprocal L2 scale."""
    v = np.nan_to_num(np.asarray(vec, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nrm = float(np.linalg.norm(v))
    u = v / max(nrm, 1e-12)
    q = np.rint(u * 127.0).clip(-127, 127).astype(np.int8)
    qs = float(1.0 / max(float(np.linalg.norm(q.astype(np.float32))), 1e-12))
    return q, qs


def quantize_matrix_centered(mat256: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean-center unit 256D float32 rows and quantize to (int8 [N, 256], scales [N], mean [256])."""
    if len(mat256) == 0:
        return (
            np.zeros((0, DIM), dtype=np.int8),
            np.zeros((0,), dtype=np.float32),
            np.zeros((DIM,), dtype=np.float32),
        )
    m = np.nan_to_num(np.asarray(mat256, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    u = m / norms
    mean256 = u.mean(axis=0).astype(np.float32)
    c = u - mean256[None, :]
    cn = np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    cu = c / cn
    qi8 = np.rint(cu * 127.0).clip(-127, 127).astype(np.int8)
    qnorms = np.maximum(np.linalg.norm(qi8.astype(np.float32), axis=1), 1e-12)
    scales = (1.0 / qnorms).astype(np.float32)
    return np.ascontiguousarray(qi8), np.ascontiguousarray(scales), mean256


def _get_metal_cosine_kernel():
    global _METAL_COSINE_KERNEL
    if _METAL_COSINE_KERNEL is not None or mx is None:
        return _METAL_COSINE_KERNEL

    source = """
        // 8 lanes cooperatively process one 256D int8 row (64 x char4 -> 8 x char4 per lane).
        // 4 rows per 32-lane Apple Silicon SIMDgroup -> coalesced burst loads, zero shmem.
        uint gid = thread_position_in_grid.x;
        uint row = gid >> 3;
        uint lane = gid & 7;
        uint n = n_rows[0];
        if (row >= n) return;

        const device char4* g4 = (const device char4*)(gallery + (size_t)row * 256u);
        const device char4* q4 = (const device char4*)query;

        int acc = 0;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            uint idx = j * 8u + lane;
            char4 gv = g4[idx];
            char4 qv = q4[idx];
            acc += int(gv.x) * int(qv.x)
                 + int(gv.y) * int(qv.y)
                 + int(gv.z) * int(qv.z)
                 + int(gv.w) * int(qv.w);
        }

        acc += simd_shuffle_down(acc, 4);
        acc += simd_shuffle_down(acc, 2);
        acc += simd_shuffle_down(acc, 1);

        if (lane == 0) {
            scores[row] = float(acc) * (q_scale[0] * g_scales[row]);
        }
    """
    _METAL_COSINE_KERNEL = mx.fast.metal_kernel(
        name="metal_char4_cosine_256",
        input_names=["gallery", "g_scales", "query", "q_scale", "n_rows"],
        output_names=["scores"],
        source=source,
    )
    return _METAL_COSINE_KERNEL


class MetalInt8Gallery:
    """Exact mean-centered 256D INT8 cosine gallery with O(1) appends and tombstones."""

    def __init__(
        self,
        name: str = "default",
        g_i8: np.ndarray | None = None,
        g_scales: np.ndarray | None = None,
        mean256: np.ndarray | None = None,
        global_ids: list[int] | np.ndarray | None = None,
        use_metal: bool = True,
        use_cuda: bool = False,
        cuda_device: str | None = None,
        compact_threshold: int | None = None,
    ) -> None:
        self.name = name
        self.use_metal = bool(use_metal and metal_available())
        self._cuda_dev = _resolve_cuda_device(cuda_device) if (use_cuda and not self.use_metal) else None
        self.use_cuda = self._cuda_dev is not None
        base_n = 0 if g_i8 is None else len(g_i8)
        self.compact_threshold = (
            int(compact_threshold)
            if compact_threshold is not None
            else max(256, min(32_768, base_n // 128))
        )

        if g_i8 is None or len(g_i8) == 0:
            self.base_i8_np = np.zeros((0, DIM), dtype=np.int8)
            self.base_scales_np = np.zeros((0,), dtype=np.float32)
            self.mean256 = np.zeros((DIM,), dtype=np.float32) if mean256 is None else np.asarray(mean256, dtype=np.float32)
            self.base_gids = np.zeros((0,), dtype=np.int32)
        else:
            self.base_i8_np = np.ascontiguousarray(g_i8, dtype=np.int8)
            self.base_scales_np = np.ascontiguousarray(g_scales, dtype=np.float32)
            self.mean256 = np.zeros((DIM,), dtype=np.float32) if mean256 is None else np.asarray(mean256, dtype=np.float32)
            self.base_gids = (
                np.asarray(global_ids, dtype=np.int32)
                if global_ids is not None
                else np.arange(len(self.base_i8_np), dtype=np.int32)
            )

        self._gid_to_base: dict[int, int] | None = None
        self.delta_i8: list[np.ndarray] = []
        self.delta_scales: list[float] = []
        self.delta_gids: list[int] = []
        self.tombstoned_gids: set[int] = set()

        self._base_g_mx = None
        self._base_s_mx = None
        self._base_g_cuda = None
        self._base_g_cuda_pad = None
        self._base_s_cuda = None
        self._q_pad_cuda = None
        self._scales_dirty = False
        self._upload_base()

    @property
    def backend_name(self) -> str:
        if self.use_metal:
            return "metal_char4"
        if self.use_cuda:
            return "cuda_int8"
        return "cpu_int8"

    @classmethod
    def from_float32(
        cls,
        mat256: np.ndarray,
        *,
        name: str = "default",
        global_ids: list[int] | np.ndarray | None = None,
        use_metal: bool = True,
        use_cuda: bool = False,
        cuda_device: str | None = None,
    ) -> MetalInt8Gallery:
        qi8, scales, mean256 = quantize_matrix_centered(mat256)
        return cls(
            name=name,
            g_i8=qi8,
            g_scales=scales,
            mean256=mean256,
            global_ids=global_ids,
            use_metal=use_metal,
            use_cuda=use_cuda,
            cuda_device=cuda_device,
        )

    def _upload_base(self) -> None:
        if len(self.base_i8_np) == 0:
            self._base_g_mx = None
            self._base_s_mx = None
            self._base_g_cuda = None
            self._base_g_cuda_pad = None
            self._base_s_cuda = None
            self._q_pad_cuda = None
            self._scales_dirty = False
            return
        if self.use_metal:
            self._base_g_mx = mx.array(self.base_i8_np.reshape(-1), dtype=mx.int8)
            self._base_s_mx = mx.array(self.base_scales_np, dtype=mx.float32)
            mx.eval(self._base_g_mx, self._base_s_mx)
            self._scales_dirty = False
            return
        if self.use_cuda:
            import torch

            with torch.inference_mode():
                g_t = torch.from_numpy(self.base_i8_np).to(device=self._cuda_dev, dtype=torch.int8, non_blocking=True)
                s_t = torch.from_numpy(self.base_scales_np).to(
                    device=self._cuda_dev, dtype=torch.float32, non_blocking=True
                )
                n = len(self.base_i8_np)
                if n > 16 and _cuda_int_mm_supported(str(self._cuda_dev)):
                    rem = n % 8
                    if rem:
                        pad = torch.zeros((8 - rem, DIM), dtype=torch.int8, device=self._cuda_dev)
                        self._base_g_cuda_pad = torch.cat((g_t, pad), dim=0)
                    else:
                        self._base_g_cuda_pad = g_t
                    self._q_pad_cuda = torch.zeros((DIM, 16), dtype=torch.int8, device=self._cuda_dev)
                else:
                    self._base_g_cuda_pad = None
                    self._q_pad_cuda = None
                self._base_g_cuda = g_t
                self._base_s_cuda = s_t
                torch.cuda.synchronize(self._cuda_dev)
            self._scales_dirty = False

    def close(self) -> None:
        """Release GPU gallery buffers cleanly."""
        self._base_g_mx = None
        self._base_s_mx = None
        had_cuda = self._base_g_cuda is not None or self._base_g_cuda_pad is not None
        self._base_g_cuda = None
        self._base_g_cuda_pad = None
        self._base_s_cuda = None
        self._q_pad_cuda = None
        if had_cuda:
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    @property
    def count(self) -> int:
        return len(self.base_gids) + len(self.delta_gids)

    @property
    def active_count(self) -> int:
        if not self.tombstoned_gids:
            return self.count
        tomb_in_base = sum(1 for g in self.tombstoned_gids if g in self._ensure_gid_map())
        tomb_in_delta = sum(1 for g in self.delta_gids if g in self.tombstoned_gids)
        return max(0, self.count - tomb_in_base - tomb_in_delta)

    def _ensure_gid_map(self) -> dict[int, int]:
        if self._gid_to_base is None:
            self._gid_to_base = {int(g): i for i, g in enumerate(self.base_gids.tolist())}
        return self._gid_to_base

    @property
    def approx_bytes(self) -> int:
        return self.count * (DIM + 4)

    def _sync_dirty_scales_cuda(self) -> None:
        if self._scales_dirty and self.use_cuda and len(self.base_scales_np) > 0:
            import torch

            with torch.inference_mode():
                self._base_s_cuda = torch.from_numpy(self.base_scales_np).to(
                    device=self._cuda_dev, dtype=torch.float32
                )
            self._scales_dirty = False

    def compact(self) -> None:
        if not self.delta_i8:
            if self._scales_dirty and len(self.base_scales_np) > 0:
                if self.use_metal:
                    self._base_s_mx = mx.array(self.base_scales_np, dtype=mx.float32)
                    mx.eval(self._base_s_mx)
                    self._scales_dirty = False
                elif self.use_cuda:
                    self._sync_dirty_scales_cuda()
            return
        d_i8 = np.stack(self.delta_i8, axis=0).astype(np.int8)
        d_sc = np.asarray(self.delta_scales, dtype=np.float32)
        d_gids = np.asarray(self.delta_gids, dtype=np.int32)
        if len(self.base_i8_np) > 0:
            self.base_i8_np = np.ascontiguousarray(np.concatenate([self.base_i8_np, d_i8], axis=0))
            self.base_scales_np = np.ascontiguousarray(np.concatenate([self.base_scales_np, d_sc], axis=0))
            offset = len(self.base_gids)
            self.base_gids = np.ascontiguousarray(np.concatenate([self.base_gids, d_gids], axis=0))
        else:
            self.base_i8_np = np.ascontiguousarray(d_i8)
            self.base_scales_np = np.ascontiguousarray(d_sc)
            offset = 0
            self.base_gids = np.ascontiguousarray(d_gids)
        if self._gid_to_base is not None:
            for i, gid in enumerate(self.delta_gids):
                self._gid_to_base[int(gid)] = offset + i
        self.delta_i8.clear()
        self.delta_scales.clear()
        self.delta_gids.clear()
        self._upload_base()

    def append_centered(self, vec256: np.ndarray, global_id: int) -> float:
        """O(1) live append of a single 256D embedding (returns elapsed microseconds)."""
        t0 = time.perf_counter()
        v = np.asarray(vec256, dtype=np.float32)
        v_unit = v / max(float(np.linalg.norm(v)), 1e-12)
        ri8, rs = quantize_vec_i8(v_unit - self.mean256)
        self.delta_i8.append(ri8)
        self.delta_scales.append(rs)
        self.delta_gids.append(int(global_id))
        if len(self.delta_i8) >= self.compact_threshold:
            self.compact()
        return (time.perf_counter() - t0) * 1e6

    def tombstone(self, gids: list[int]) -> int:
        count = 0
        gid_map = self._ensure_gid_map()
        for g in gids:
            gi = int(g)
            self.tombstoned_gids.add(gi)
            bidx = gid_map.get(gi)
            if bidx is not None:
                self.base_scales_np[bidx] = 0.0
                self._scales_dirty = True
                count += 1
        for i, dg in enumerate(self.delta_gids):
            if dg in self.tombstoned_gids and self.delta_scales[i] != 0.0:
                self.delta_scales[i] = 0.0
                count += 1
        return count

    def _score_base_metal(self, qi8: np.ndarray, qs: float) -> tuple[np.ndarray, float]:
        n = len(self.base_gids)
        if n == 0:
            return np.zeros((0,), dtype=np.float32), 0.0
        if self._scales_dirty:
            self._base_s_mx = mx.array(self.base_scales_np, dtype=mx.float32)
            mx.eval(self._base_s_mx)
            self._scales_dirty = False

        kernel = _get_metal_cosine_kernel()
        q_mx = mx.array(qi8, dtype=mx.int8)
        qs_mx = mx.array([qs], dtype=mx.float32)
        n_mx = mx.array([n], dtype=mx.uint32)

        total_threads = ((n * 8 + 255) // 256) * 256
        t0 = time.perf_counter()
        (scores_mx,) = kernel(
            inputs=[self._base_g_mx, self._base_s_mx, q_mx, qs_mx, n_mx],
            grid=(total_threads, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n,)],
            output_dtypes=[mx.float32],
        )
        mx.eval(scores_mx)
        gpu_ms = (time.perf_counter() - t0) * 1000.0
        return np.asarray(scores_mx, dtype=np.float32), gpu_ms

    def _scores_tensor_cuda(self, qi8: np.ndarray, qs: float) -> Any:
        import torch

        n = len(self.base_gids)
        self._sync_dirty_scales_cuda()
        if self._base_g_cuda_pad is not None:
            if self._q_pad_cuda is None:
                self._q_pad_cuda = torch.zeros((DIM, 16), dtype=torch.int8, device=self._cuda_dev)
            self._q_pad_cuda[:, 0].copy_(torch.from_numpy(qi8))
            dots = torch._int_mm(self._base_g_cuda_pad, self._q_pad_cuda)[:n, 0].to(torch.float32)
        else:
            q_f = torch.from_numpy(qi8).to(device=self._cuda_dev, dtype=torch.float32)
            if n <= _CUDA_FP32_CHUNK_ROWS:
                dots = self._base_g_cuda.to(torch.float32) @ q_f
            else:
                dots = torch.empty((n,), dtype=torch.float32, device=self._cuda_dev)
                for start in range(0, n, _CUDA_FP32_CHUNK_ROWS):
                    end = min(n, start + _CUDA_FP32_CHUNK_ROWS)
                    dots[start:end] = self._base_g_cuda[start:end].to(torch.float32) @ q_f
        return dots * (float(qs) * self._base_s_cuda)

    def _score_base_cuda(self, qi8: np.ndarray, qs: float) -> tuple[np.ndarray, float]:
        n = len(self.base_gids)
        if n == 0:
            return np.zeros((0,), dtype=np.float32), 0.0
        import torch

        with torch.inference_mode():
            t0 = time.perf_counter()
            scores_t = self._scores_tensor_cuda(qi8, qs)
            torch.cuda.synchronize(self._cuda_dev)
            gpu_ms = (time.perf_counter() - t0) * 1000.0
            return scores_t.detach().cpu().numpy(), gpu_ms

    def _score_base_cpu(self, qi8: np.ndarray, qs: float) -> tuple[np.ndarray, float]:
        n = len(self.base_gids)
        if n == 0:
            return np.zeros((0,), dtype=np.float32), 0.0
        t0 = time.perf_counter()
        dots = self.base_i8_np.astype(np.int32) @ qi8.astype(np.int32)
        scores = dots.astype(np.float32) * (np.float32(qs) * self.base_scales_np)
        return scores, (time.perf_counter() - t0) * 1000.0

    def search_centered(self, q256: np.ndarray, k: int = 16) -> tuple[list[int], list[float], float, float]:
        """Exact top-K cosine search over base Metal/CUDA/CPU buffer + live delta rows."""
        if self.count == 0:
            return [], [], 0.0, 0.0

        t_wall = time.perf_counter()
        q = np.asarray(q256, dtype=np.float32)
        q_unit = q / max(float(np.linalg.norm(q)), 1e-12)
        qi8, qs = quantize_vec_i8(q_unit - self.mean256)

        cand: list[tuple[float, int]] = []
        gpu_ms = 0.0

        n_base = len(self.base_gids)
        if n_base > 0:
            fetch_k = min(n_base, max(k * 2, k + len(self.tombstoned_gids) + 8))
            if self.use_metal:
                if self._scales_dirty:
                    self._base_s_mx = mx.array(self.base_scales_np, dtype=mx.float32)
                    mx.eval(self._base_s_mx)
                    self._scales_dirty = False
                kernel = _get_metal_cosine_kernel()
                q_mx = mx.array(qi8, dtype=mx.int8)
                qs_mx = mx.array([qs], dtype=mx.float32)
                n_mx = mx.array([n_base], dtype=mx.uint32)
                total_threads = ((n_base * 8 + 255) // 256) * 256

                t_gpu = time.perf_counter()
                (scores_mx,) = kernel(
                    inputs=[self._base_g_mx, self._base_s_mx, q_mx, qs_mx, n_mx],
                    grid=(total_threads, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(n_base,)],
                    output_dtypes=[mx.float32],
                )
                if fetch_k < n_base:
                    top_idx_mx = mx.argpartition(-scores_mx, kth=fetch_k - 1)[:fetch_k]
                    top_sc_mx = scores_mx[top_idx_mx]
                    mx.eval(top_idx_mx, top_sc_mx)
                    gpu_ms = (time.perf_counter() - t_gpu) * 1000.0
                    idxs = np.asarray(top_idx_mx, dtype=np.int64)
                    scs = np.asarray(top_sc_mx, dtype=np.float32)
                else:
                    mx.eval(scores_mx)
                    gpu_ms = (time.perf_counter() - t_gpu) * 1000.0
                    idxs = np.arange(n_base, dtype=np.int64)
                    scs = np.asarray(scores_mx, dtype=np.float32)
            elif self.use_cuda:
                import torch

                with torch.inference_mode():
                    t_gpu = time.perf_counter()
                    scores_t = self._scores_tensor_cuda(qi8, qs)
                    if fetch_k < n_base:
                        top_sc_t, top_idx_t = torch.topk(scores_t, k=fetch_k, largest=True, sorted=False)
                        torch.cuda.synchronize(self._cuda_dev)
                        gpu_ms = (time.perf_counter() - t_gpu) * 1000.0
                        idxs = top_idx_t.detach().cpu().numpy().astype(np.int64, copy=False)
                        scs = top_sc_t.detach().cpu().numpy().astype(np.float32, copy=False)
                    else:
                        torch.cuda.synchronize(self._cuda_dev)
                        gpu_ms = (time.perf_counter() - t_gpu) * 1000.0
                        idxs = np.arange(n_base, dtype=np.int64)
                        scs = scores_t.detach().cpu().numpy().astype(np.float32, copy=False)
            else:
                scs_all, gpu_ms = self._score_base_cpu(qi8, qs)
                if fetch_k < n_base:
                    idxs = np.argpartition(-scs_all, fetch_k - 1)[:fetch_k]
                    scs = scs_all[idxs]
                else:
                    idxs = np.arange(n_base, dtype=np.int64)
                    scs = scs_all

            for lidx, sc in zip(idxs, scs, strict=True):
                gid = int(self.base_gids[int(lidx)])
                if gid in self.tombstoned_gids:
                    continue
                cand.append((float(sc), gid))

        if self.delta_i8:
            d_mat = np.stack(self.delta_i8, axis=0).astype(np.int32)
            d_dots = d_mat @ qi8.astype(np.int32)
            d_sc = d_dots.astype(np.float32) * (np.float32(qs) * np.asarray(self.delta_scales, dtype=np.float32))
            for dg, sc in zip(self.delta_gids, d_sc, strict=True):
                if dg in self.tombstoned_gids:
                    continue
                cand.append((float(sc), dg))

        cand.sort(key=lambda x: (-x[0], x[1]))
        cand = cand[:k]
        wall_ms = (time.perf_counter() - t_wall) * 1000.0
        return [gid for _, gid in cand], [sc for sc, _ in cand], wall_ms, gpu_ms

    def scores_all_exact(self, q256: np.ndarray) -> tuple[np.ndarray, float]:
        """Return full dense score vector over base rows (useful for parity checks & benchmarks)."""
        self.compact()
        q = np.asarray(q256, dtype=np.float32)
        q_unit = q / max(float(np.linalg.norm(q)), 1e-12)
        qi8, qs = quantize_vec_i8(q_unit - self.mean256)
        if self.use_metal:
            return self._score_base_metal(qi8, qs)
        if self.use_cuda:
            return self._score_base_cuda(qi8, qs)
        return self._score_base_cpu(qi8, qs)


class MultiSlotGallery:
    """Manages multiple named INT8 galleries (e.g., code, docs, notes)."""

    def __init__(
        self,
        namespaces: tuple[str, ...] = ("code", "doc"),
        use_metal: bool = True,
        use_cuda: bool = False,
        cuda_device: str | None = None,
    ) -> None:
        self.use_metal = bool(use_metal and metal_available())
        self.cuda_device = cuda_device
        self.use_cuda = bool(use_cuda and not self.use_metal and _resolve_cuda_device(cuda_device) is not None)
        self.slots: dict[str, MetalInt8Gallery] = {
            ns: MetalInt8Gallery(ns, use_metal=self.use_metal, use_cuda=self.use_cuda, cuda_device=cuda_device)
            for ns in namespaces
        }

    @property
    def backend_name(self) -> str:
        if self.use_metal:
            return "metal_char4"
        if self.use_cuda:
            return "cuda_int8"
        return "cpu_int8"

    def load_slot(
        self,
        ns: str,
        g_i8: np.ndarray,
        g_scales: np.ndarray,
        mean256: np.ndarray,
        global_ids: list[int] | np.ndarray,
    ) -> None:
        old = self.slots.get(ns)
        if old is not None:
            old.close()
        self.slots[ns] = MetalInt8Gallery(
            ns,
            g_i8,
            g_scales,
            mean256,
            global_ids,
            use_metal=self.use_metal,
            use_cuda=self.use_cuda,
            cuda_device=self.cuda_device,
        )

    def append(self, ns: str, v256: np.ndarray, global_id: int) -> float:
        slot = self.slots.get(ns)
        if slot is None:
            slot = MetalInt8Gallery(ns, use_metal=self.use_metal, use_cuda=self.use_cuda, cuda_device=self.cuda_device)
            self.slots[ns] = slot
        return slot.append_centered(v256, global_id)

    def tombstone_all(self, gids: list[int]) -> int:
        if not gids:
            return 0
        return sum(slot.tombstone(gids) for slot in self.slots.values())

    def tombstone(self, gids: list[int]) -> int:
        return self.tombstone_all(gids)

    def search(self, ns: str, q256: np.ndarray, k: int = 16) -> dict[str, Any]:
        if ns not in self.slots:
            return {"namespace": ns, "backend": "empty", "ids": [], "scores": [], "wall_ms": 0.0, "gpu_ms": 0.0}
        ids, scores, wall_ms, gpu_ms = self.slots[ns].search_centered(q256, k=k)
        return {
            "namespace": ns,
            "backend": self.slots[ns].backend_name,
            "ids": ids,
            "scores": scores,
            "wall_ms": round(wall_ms, 4),
            "gpu_ms": round(gpu_ms, 4),
        }

    def close(self) -> None:
        for slot in self.slots.values():
            slot.close()

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "counts": {k: s.active_count for k, s in self.slots.items()},
            "total_slots_bytes": sum(s.approx_bytes for s in self.slots.values()),
        }
