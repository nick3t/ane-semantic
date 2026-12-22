"""Isolated Core ML ANE or PyTorch CPU embedding worker, shared Unix-socket daemon, and thread-safe IPC client.

Running Core ML in an isolated Python process gives it its own GIL and keeps steady-state text
encoding on `ComputeUnit.CPU_AND_NE` (or `ALL` in elastic mode). By default, real Core ML clients
automatically share ONE user-private Unix-domain-socket daemon (`0600`) across Claude Code, Codex,
Antigravity, and the local control panel—cutting cross-client RAM to 1x and giving new MCP sessions
0 ms worker cold start.

CLI usage:
    python -m ane_semantic.ane_worker --backend coreml_ane
    python -m ane_semantic.ane_worker --backend coreml_ane --socket /path/to/worker.sock
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import resource
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import numpy as np

from . import __version__
from .coreml_eg2 import (
    detect_ane_python_cmd,
    is_apple_silicon,
    isolated_command,
    resolve_ane_artifacts,
    resolve_backend,
)

Record = dict[str, Any]
_TERM = re.compile(r"\w+")
_CLOCK = time.perf_counter
_BACKENDS = ("auto", "coreml_ane", "torch_cpu", "torch_gpu", "mock")
_COMPUTE_UNITS = ("CPU_AND_NE", "ALL", "CPU_ONLY")
_DEFAULT_IDLE_TIMEOUT_S = 1800.0


def _rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1048576 if sys.platform == "darwin" else 1024)


def _unit(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Expected finite nonzero embedding vectors")
    return rows / norms


def _mock_encode(texts: list[str]) -> np.ndarray:
    """Deterministic SHA-256 feature hashing (for explicit offline/CI mock testing only)."""
    rows = np.zeros((len(texts), 768), dtype=np.float32)
    for row, text in zip(rows, texts, strict=True):
        for word in _TERM.findall(text.casefold()) or [text]:
            seed = hashlib.sha256(word.encode("utf-8")).digest()
            for block in range(24):
                digest = hashlib.sha256(seed + bytes([block])).digest()
                row[block * 32 : (block + 1) * 32] += (
                    np.frombuffer(digest, dtype=np.uint8).astype(np.float32) - 127.5
                )
    return rows


def daemon_socket_path(
    *,
    backend: str = "auto",
    artifacts_dir: str | Path | None = None,
    compute_units: str = "CPU_AND_NE",
) -> Path:
    """Return a user-private Unix socket path guaranteed to fit within macOS's 104-byte sun_path limit."""
    cache_base = Path(os.getenv("ANE_SEMANTIC_CACHE_DIR", str(Path.home() / ".cache" / "ane-semantic"))).expanduser()
    art_key = str(Path(artifacts_dir).expanduser().resolve()) if artifacts_dir else "default"
    norm_be = resolve_backend(backend)
    norm_cu = "CPU_ONLY" if norm_be == "torch_cpu" else ("GPU" if norm_be == "torch_gpu" else compute_units)
    gpu_dev = (os.getenv("ANE_SEMANTIC_GPU_DEVICE", "").strip() or "cuda:0") if norm_be == "torch_gpu" else ""
    key = f"{norm_be}|{norm_cu}|{art_key}|{cache_base}" + (f"|{gpu_dev}" if gpu_dev and gpu_dev != "cuda:0" else "")
    digest = hashlib.sha256(key.encode()).hexdigest()[:10]
    run_dir = cache_base / "run"
    candidate = run_dir / f"ane-{norm_cu.lower()}-{digest}.sock"
    if len(str(candidate).encode("utf-8")) <= 94:
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(run_dir, 0o700)
        except OSError:
            pass
        return candidate
    # Fallback for deep temp paths (e.g. pytest tmp_path on macOS)
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path("/tmp") / f"ane-sem-{uid}-{digest}.sock"


def _unix_rpc(sock_path: Path, payload: Record, timeout_s: float = 120.0) -> Record:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_s)
        sock.connect(str(sock_path))
        sock.sendall((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
        sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            buf = sock.recv(65536)
            if not buf:
                break
            chunks.append(buf)
    raw = b"".join(chunks).decode("utf-8").strip()
    if not raw:
        raise ConnectionError("Shared ANE daemon closed connection without reply")
    reply = json.loads(raw.splitlines()[0])
    if not reply.get("ok"):
        raise RuntimeError(reply.get("error", "Shared ANE daemon error"))
    return reply["result"]


def daemon_status(
    *,
    backend: str = "auto",
    artifacts_dir: str | Path | None = None,
    compute_units: str = "CPU_AND_NE",
) -> Record:
    sock_path = daemon_socket_path(backend=backend, artifacts_dir=artifacts_dir, compute_units=compute_units)
    if not sock_path.exists():
        return {"running": False, "socket": str(sock_path)}
    try:
        st = _unix_rpc(sock_path, {"op": "status"}, timeout_s=5.0)
        return {"running": True, "socket": str(sock_path), **st}
    except Exception:
        return {"running": False, "socket": str(sock_path), "stale": True}


def stop_daemon(
    *,
    backend: str = "auto",
    artifacts_dir: str | Path | None = None,
    compute_units: str = "CPU_AND_NE",
) -> Record:
    sock_path = daemon_socket_path(backend=backend, artifacts_dir=artifacts_dir, compute_units=compute_units)
    if not sock_path.exists():
        return {"stopped": False, "socket": str(sock_path), "reason": "not_running"}
    try:
        _unix_rpc(sock_path, {"op": "shutdown"}, timeout_s=5.0)
        deadline = time.monotonic() + 3.0
        while sock_path.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        return {"stopped": True, "socket": str(sock_path)}
    except Exception:
        try:
            sock_path.unlink(missing_ok=True)
        except OSError:
            pass
        return {"stopped": True, "socket": str(sock_path), "cleaned_stale": True}


class _CoreMLAneEncoder:
    """CPU token embedding lookup + Core ML transformer encoder (CPU_AND_NE default, ALL optional)."""

    def __init__(self, artifacts_dir: str | Path | None, compute_units: str = "CPU_AND_NE") -> None:
        if compute_units not in _COMPUTE_UNITS:
            raise ValueError(f"compute_units must be one of {_COMPUTE_UNITS}")
        art = resolve_ane_artifacts(artifacts_dir)
        if not art.ready:
            raise FileNotFoundError(
                f"Missing Core ML ANE bundle in {art.artifacts_dir}. Run `ane-semantic export` first."
            )
        if not is_apple_silicon():
            raise RuntimeError("Core ML execution requires Apple Silicon (macOS arm64)")

        import coremltools as ct
        import tokenizers

        self.compute_units = compute_units
        self._ct_cu = getattr(ct.ComputeUnit, compute_units)
        tok = tokenizers.Tokenizer.from_file(str(art.tokenizer_path))
        if hasattr(tok, "enable_truncation"):
            tok.enable_truncation(max_length=art.seq_len)
            tok.enable_padding(pad_id=0, pad_token="<pad>", length=art.seq_len)
            self.tokenizer = tok
        else:
            tok.truncation = tokenizers.Truncation(max_length=art.seq_len)
            tok.padding = tokenizers.Padding(pad_id=0, pad_token="<pad>", length=art.seq_len)
            self.tokenizer = tok.compile()
        self.table = np.load(str(art.embed_table_path), mmap_mode="r", allow_pickle=False)
        if self.table.dtype != np.float16 or self.table.ndim != 2 or self.table.shape[1] != 512:
            raise ValueError("Expected scaled FP16 embedding table with shape [vocab, 512]")

        self.b1 = ct.models.MLModel(str(art.b1_mlpackage), compute_units=self._ct_cu)
        self.b4 = None
        self.b4_path = art.b4_mlpackage
        _unit(self(["warmup"]))

    def __call__(self, texts: list[str]) -> np.ndarray:
        if len(texts) >= 4 and self.b4_path and self.b4 is None:
            import coremltools as ct

            self.b4 = ct.models.MLModel(str(self.b4_path), compute_units=self._ct_cu)

        out = np.empty((len(texts), 768), dtype=np.float32)
        start = 0
        while start < len(texts):
            size = 4 if self.b4 is not None and len(texts) - start >= 4 else 1
            model = self.b4 if size == 4 else self.b1
            encoded = self.tokenizer.encode_batch(texts[start : start + size])
            ids = np.array([e.ids for e in encoded], dtype=np.int32)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.float32)
            inputs = {
                "inputs_embeds": self.table[ids].transpose(0, 2, 1)[:, :, None, :].astype(np.float32),
                "attn_mask": ((mask - 1.0) * 10000.0)[:, None, None, :],
                "pool_weights": (mask / mask.sum(1, keepdims=True).clip(min=1.0))[:, None, None, :],
            }
            out[start : start + size] = next(iter(model.predict(inputs).values()))
            start += size
        return out


class _WorkerRuntime:
    def __init__(self, backend: str, artifacts_dir: str | None, compute_units: str = "CPU_AND_NE") -> None:
        t0 = _CLOCK()
        self.requested = backend
        self.compute_units = compute_units if compute_units in _COMPUTE_UNITS else "CPU_AND_NE"
        self.active = "unavailable"
        self.errors: list[str] = []
        self.encoder: Callable[[list[str]], np.ndarray] | None = None
        self.started_at = time.monotonic()
        self.requests_served = 0

        choice = resolve_backend(backend)
        try:
            if choice == "coreml_ane":
                self.encoder = _CoreMLAneEncoder(artifacts_dir, compute_units=self.compute_units)
                self.active = "coreml_ane"
            elif choice == "torch_cpu":
                from .torch_eg2 import TorchCpuEg2Encoder

                self.encoder = TorchCpuEg2Encoder(snapshot_dir=artifacts_dir)
                self.active = "torch_cpu"
            elif choice == "torch_gpu":
                from .torch_eg2 import TorchGpuEg2Encoder

                self.encoder = TorchGpuEg2Encoder(snapshot_dir=artifacts_dir)
                self.active = "torch_gpu"
            elif choice == "mock":
                self.encoder = _mock_encode
                self.active = "mock_deterministic"
            else:
                raise ValueError(f"Unsupported backend: {choice}")
        except Exception as exc:
            self.errors.append(f"{choice}: {type(exc).__name__}: {exc}")
        self.load_ms = (_CLOCK() - t0) * 1000.0

    def status(self, *, shared_daemon: bool = False, socket_path: str | None = None) -> Record:
        active_cu = (
            self.compute_units
            if self.active == "coreml_ane"
            else ("GPU" if self.active == "torch_gpu" else "CPU_ONLY")
        )
        metal_gpu = self.active == "coreml_ane" and active_cu == "ALL"
        cuda_gpu = self.active == "torch_gpu"
        gpu = metal_gpu or cuda_gpu
        status = {
            "ready": self.encoder is not None,
            "error": None if self.encoder else " | ".join(self.errors),
            "worker_pid": os.getpid(),
            "active_backend": self.active,
            "requested_backend": self.requested,
            "compute_units": active_cu,
            "metal_gpu_touched": metal_gpu,
            "cuda_gpu_touched": cuda_gpu,
            "gpu_touched": gpu,
            "is_real_ane": self.active == "coreml_ane" and active_cu in ("CPU_AND_NE", "ALL"),
            "shared_daemon": shared_daemon,
            "daemon_socket": socket_path,
            "requests_served": self.requests_served,
            "uptime_s": round(time.monotonic() - self.started_at, 1),
            "load_ms": round(self.load_ms, 3),
            "rss_mib": round(_rss_mib(), 2),
        }
        if self.active == "torch_cpu":
            status.update(
                torch_dtype=self.encoder.torch_dtype,
                cpu_threads=self.encoder.cpu_threads,
                cpu_cores=self.encoder.cpu_cores,
            )
        elif self.active == "torch_gpu":
            status.update(
                torch_dtype=self.encoder.torch_dtype,
                gpu_device=self.encoder.gpu_device,
                gpu_name=self.encoder.gpu_name,
                gpu_memory_mib=self.encoder.gpu_memory_mib(),
            )
        return status

    def encode(self, texts: list[str], dim: int = 768, task_prefix: str | None = None) -> Record:
        if self.encoder is None:
            raise RuntimeError(" | ".join(self.errors))
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise ValueError("texts must be a list of strings")
        if not 1 <= dim <= 768:
            raise ValueError("dim must be in [1, 768]")
        self.requests_served += 1
        if not texts:
            return {
                "encode_ms": 0.0,
                "vectors": [],
                "dim": dim,
                "backend": self.active,
                "is_real_ane": self.active == "coreml_ane",
            }
        t0 = _CLOCK()
        payload = [task_prefix + t for t in texts] if task_prefix else texts
        vecs = _unit(self.encoder(payload)[:, :dim])
        return {
            "encode_ms": round((_CLOCK() - t0) * 1000.0, 4),
            "vectors": vecs.tolist(),
            "dim": dim,
            "backend": self.active,
            "is_real_ane": self.active == "coreml_ane",
        }


def _build_worker_cmd(
    backend: str,
    artifacts_dir: str | None,
    compute_units: str,
    *,
    socket_path: Path | None = None,
    idle_timeout_s: float = _DEFAULT_IDLE_TIMEOUT_S,
) -> tuple[list[str], dict[str, str]]:
    cmd = [sys.executable]
    resolved = resolve_backend(backend)
    if resolved == "coreml_ane":
        detected = detect_ane_python_cmd(check_availability=True)
        if detected:
            cmd = isolated_command(detected)

    args = [
        *cmd,
        "-u",
        "-m",
        "ane_semantic.ane_worker",
        "--backend",
        backend,
        "--compute-units",
        compute_units,
    ]
    if artifacts_dir:
        args.extend(["--artifacts-dir", artifacts_dir])
    if socket_path is not None:
        args.extend(["--socket", str(socket_path), "--idle-timeout", str(idle_timeout_s)])

    env = os.environ.copy()
    if resolved == "torch_cpu":
        env.update(CUDA_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    src_root = str(Path(__file__).resolve().parents[1])
    existing_pp = env.get("PYTHONPATH", "")
    if src_root not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root
    env["UV_NO_PROJECT"] = "1"
    env["UV_PYTHON_DOWNLOADS"] = "never"
    return args, env


class AneEmbedderClient:
    """Thread-safe IPC client for Core ML ANE embeddings (shared Unix daemon by default, direct stdio fallback)."""

    def __init__(
        self,
        backend: str = "auto",
        *,
        artifacts_dir: str | Path | None = None,
        compute_units: str = "CPU_AND_NE",
        shared: bool | None = None,
        idle_timeout_s: float | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        if backend not in _BACKENDS:
            raise ValueError(f"backend must be one of {_BACKENDS}")
        if compute_units not in _COMPUTE_UNITS:
            raise ValueError(f"compute_units must be one of {_COMPUTE_UNITS}")
        self.backend = backend
        self.compute_units = compute_units
        self.artifacts_dir = str(Path(artifacts_dir).expanduser()) if artifacts_dir else None
        env_shared = os.getenv("ANE_SEMANTIC_SHARED_DAEMON", "1").strip().lower() not in ("0", "false", "no")
        if shared is None:
            self.shared = bool(env_shared and backend != "mock" and hasattr(socket, "AF_UNIX"))
        else:
            self.shared = bool(shared and hasattr(socket, "AF_UNIX"))
        self.idle_timeout_s = float(
            idle_timeout_s
            if idle_timeout_s is not None
            else os.getenv("ANE_SEMANTIC_DAEMON_IDLE_S", str(_DEFAULT_IDLE_TIMEOUT_S))
        )
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._sock_path: Path | None = (
            daemon_socket_path(backend=self.backend, artifacts_dir=self.artifacts_dir, compute_units=self.compute_units)
            if self.shared
            else None
        )
        self._warm = False

    @property
    def is_warm(self) -> bool:
        if self.shared and self._sock_path is not None:
            return self._warm or self._sock_path.exists()
        return bool(self._warm and self._proc is not None and self._proc.poll() is None)

    def _ensure_shared_daemon_locked(self) -> tuple[Path, bool]:
        assert self._sock_path is not None
        sock_path = self._sock_path
        # Fast path: daemon already listening (retry once briefly for transient listen-queue bursts)!
        if sock_path.exists():
            for attempt in range(2):
                try:
                    _unix_rpc(sock_path, {"op": "ping"}, timeout_s=2.0)
                    return sock_path, False
                except Exception:
                    if attempt == 0:
                        time.sleep(0.05)

        lock_path = sock_path.with_suffix(".lock")
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lfh_ctx = open(lock_path, "a+", encoding="utf-8")
        except PermissionError as exc:
            raise PermissionError(
                f"Read-only sandbox cannot spawn shared ANE daemon (lock={lock_path}); "
                "start it outside the sandbox with `ane-semantic daemon start`."
            ) from exc
        with lfh_ctx as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                if sock_path.exists():
                    try:
                        _unix_rpc(sock_path, {"op": "ping"}, timeout_s=2.0)
                        return sock_path, False
                    except Exception:
                        sock_path.unlink(missing_ok=True)

                args, env = _build_worker_cmd(
                    self.backend,
                    self.artifacts_dir,
                    self.compute_units,
                    socket_path=sock_path,
                    idle_timeout_s=self.idle_timeout_s,
                )
                proc = subprocess.Popen(
                    args,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                    env=env,
                )
                deadline = time.monotonic() + min(120.0, self.timeout_s)
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f"Shared ANE daemon exited early (code={proc.returncode})")
                    if sock_path.exists():
                        try:
                            _unix_rpc(sock_path, {"op": "ping"}, timeout_s=2.0)
                            return sock_path, True
                        except Exception:
                            pass
                    time.sleep(0.05)
                raise TimeoutError(f"Timed out waiting for shared ANE daemon at {sock_path}")
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def _start_stdio_locked(self) -> tuple[subprocess.Popen[str], bool]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc, False
        args, env = _build_worker_cmd(self.backend, self.artifacts_dir, self.compute_units)
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        return self._proc, True

    def _request(self, payload: Record) -> tuple[Record, bool]:
        if self.shared and self._sock_path is not None:
            try:
                # Try direct socket first without acquiring client lock for spawn
                res = _unix_rpc(self._sock_path, payload, timeout_s=self.timeout_s)
                self._warm = True
                return res, False
            except Exception:
                pass
            with self._lock:
                sock_path, spawned = self._ensure_shared_daemon_locked()
                res = _unix_rpc(sock_path, payload, timeout_s=self.timeout_s)
                self._warm = True
                return res, spawned

        with self._lock:
            proc, spawned = self._start_stdio_locked()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"ANE worker exited unexpectedly (code={proc.poll()}): {err.strip()}")
            reply = json.loads(line)
            if not reply.get("ok"):
                raise RuntimeError(reply.get("error", "ANE worker error"))
            self._warm = True
            return reply["result"], spawned

    def status(self) -> Record:
        res, _ = self._request({"op": "status"})
        return res

    def encode(
        self,
        texts: list[str],
        *,
        dim: int = 768,
        task_prefix: str | None = None,
    ) -> tuple[np.ndarray, Record]:
        res, spawned = self._request({"op": "encode", "texts": texts, "dim": dim, "task_prefix": task_prefix})
        arr = np.asarray(res["vectors"], dtype=np.float32)
        if arr.ndim == 1 and len(texts) == 0:
            arr = arr.reshape(0, dim)
        meta = {k: v for k, v in res.items() if k != "vectors"}
        meta["client_spawned_worker"] = spawned
        return arr, meta

    def close(self) -> None:
        with self._lock:
            if self._proc is None:
                return
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None
                self._warm = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _serve_stdio(backend: str, artifacts_dir: str | None, compute_units: str = "CPU_AND_NE") -> int:
    worker = _WorkerRuntime(backend, artifacts_dir, compute_units=compute_units)
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            op = req.get("op")
            if op in ("quit", "shutdown"):
                sys.stdout.write(json.dumps({"ok": True, "result": {"bye": True}}) + "\n")
                sys.stdout.flush()
                return 0
            if op == "ping":
                res = {"pong": True, "ready": worker.encoder is not None}
            elif op == "status":
                res = worker.status(shared_daemon=False)
            elif op == "encode":
                res = worker.encode(req["texts"], int(req.get("dim", 768)), req.get("task_prefix"))
            else:
                raise ValueError(f"Unknown op: {op}")
            sys.stdout.write(json.dumps({"ok": True, "result": res}) + "\n")
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        sys.stdout.flush()
    return 0


class _DirectWorkerEmbedder:
    """In-process embedder adapter so daemon-hosted context calls skip recursive Unix IPC."""

    def __init__(self, worker: _WorkerRuntime, work_lock: threading.Lock) -> None:
        self._worker = worker
        self._work_lock = work_lock
        self.backend = worker.requested
        self.compute_units = worker.compute_units

    @property
    def is_warm(self) -> bool:
        return self._worker.encoder is not None

    def status(self) -> Record:
        return self._worker.status(shared_daemon=True)

    def encode(
        self,
        texts: list[str],
        *,
        dim: int = 768,
        task_prefix: str | None = None,
    ) -> tuple[np.ndarray, Record]:
        with self._work_lock:
            res = self._worker.encode(texts, dim=dim, task_prefix=task_prefix)
        arr = np.asarray(res["vectors"], dtype=np.float32)
        if arr.ndim == 1 and len(texts) == 0:
            arr = arr.reshape(0, dim)
        meta = {k: v for k, v in res.items() if k != "vectors"}
        meta["client_spawned_worker"] = False
        return arr, meta

    def close(self) -> None:
        pass


class _DaemonContextHub:
    """Lazy, thread-safe in-RAM cache of SemanticMCPServer instances inside the shared ANE daemon."""

    def __init__(
        self,
        worker: _WorkerRuntime,
        work_lock: threading.Lock,
        artifacts_dir: str | None,
    ) -> None:
        self._embedder = _DirectWorkerEmbedder(worker, work_lock)
        self._artifacts_dir = artifacts_dir
        self._lock = threading.Lock()
        self._servers: dict[tuple[str | None, bool], Any] = {}

    def _get_server(self, repo_root: str | None, use_metal: bool) -> Any:
        use_metal = use_metal and resolve_backend(self._embedder.backend) != "torch_cpu"
        key = (str(Path(repo_root).expanduser().resolve()) if repo_root else None, bool(use_metal))
        with self._lock:
            srv = self._servers.get(key)
            if srv is not None:
                return srv
            from .mcp_server import SemanticMCPServer

            srv = SemanticMCPServer(
                repo_root=key[0],
                backend=self._embedder.backend,
                artifacts_dir=self._artifacts_dir,
                use_metal=key[1],
                embedder=self._embedder,
            )
            if len(self._servers) >= 6:
                oldest_key = next(iter(self._servers))
                oldest = self._servers.pop(oldest_key)
                oldest.close()
            self._servers[key] = srv
            return srv

    def context(self, req: Record) -> Record:
        srv = self._get_server(req.get("repo_root"), bool(req.get("use_metal", True)))
        res = srv.tool_context(dict(req.get("args") or {}))
        res.pop("_mcp_raw_text", None)
        res["via_daemon"] = True
        return res

    def packet(self, req: Record) -> Record:
        srv = self._get_server(req.get("repo_root"), bool(req.get("use_metal", True)))
        res = srv.tool_packet(dict(req.get("args") or {}))
        res.pop("_mcp_raw_text", None)
        res["via_daemon"] = True
        return res

    def loaded_roots(self) -> list[str]:
        with self._lock:
            roots: list[str] = []
            for srv in self._servers.values():
                for name in srv.loaded_roots():
                    if name not in roots:
                        roots.append(name)
            return roots

    def close(self) -> None:
        with self._lock:
            for srv in self._servers.values():
                srv.close()
            self._servers.clear()


def _serve_unix_socket(
    backend: str,
    artifacts_dir: str | None,
    compute_units: str,
    socket_path: str,
    idle_timeout_s: float,
) -> int:
    sock_file = Path(socket_path)
    sock_file.parent.mkdir(parents=True, exist_ok=True)
    sock_file.unlink(missing_ok=True)

    # Load the model before binding the socket so connecting clients get instant 0 ms replies!
    worker = _WorkerRuntime(backend, artifacts_dir, compute_units=compute_units)
    work_lock = threading.Lock()
    context_hub = _DaemonContextHub(worker, work_lock, artifacts_dir)
    activity_lock = threading.Lock()
    last_activity = [time.monotonic()]
    stop_event = threading.Event()

    class _UnixHandler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            raw = self.rfile.readline()
            if not raw:
                return
            with activity_lock:
                last_activity[0] = time.monotonic()
            try:
                req = json.loads(raw.decode("utf-8"))
                op = req.get("op")
                if op == "ping":
                    res: Record = {"pong": True, "ready": worker.encoder is not None, "worker_pid": os.getpid()}
                elif op == "status":
                    res = worker.status(shared_daemon=True, socket_path=str(sock_file))
                    res["daemon_version"] = __version__
                    res["cached_roots"] = context_hub.loaded_roots()
                    res["supports_context"] = True
                    res["supports_packet"] = True
                elif op == "encode":
                    with work_lock:
                        res = worker.encode(req["texts"], int(req.get("dim", 768)), req.get("task_prefix"))
                elif op == "context":
                    res = context_hub.context(req)
                elif op == "packet":
                    res = context_hub.packet(req)
                elif op == "shutdown":
                    res = {"bye": True}
                    self.wfile.write((json.dumps({"ok": True, "result": res}, separators=(",", ":")) + "\n").encode("utf-8"))
                    self.wfile.flush()
                    stop_event.set()
                    threading.Thread(target=server.shutdown, daemon=True).start()
                    return
                else:
                    raise ValueError(f"Unknown op: {op}")
                self.wfile.write((json.dumps({"ok": True, "result": res}, separators=(",", ":")) + "\n").encode("utf-8"))
            except Exception as exc:
                err_payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                self.wfile.write((json.dumps(err_payload, separators=(",", ":")) + "\n").encode("utf-8"))
            self.wfile.flush()

    class _Server(socketserver.ThreadingUnixStreamServer):
        allow_reuse_address = True
        daemon_threads = True
        request_queue_size = 64

    old_umask = os.umask(0o177)
    try:
        server = _Server(str(sock_file), _UnixHandler)
    finally:
        os.umask(old_umask)
    try:
        os.chmod(sock_file, 0o600)
    except OSError:
        pass

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    if idle_timeout_s > 0:
        def _idle_watchdog() -> None:
            while not stop_event.wait(timeout=min(10.0, max(0.5, idle_timeout_s / 4.0))):
                with activity_lock:
                    idle = time.monotonic() - last_activity[0]
                if idle >= idle_timeout_s:
                    stop_event.set()
                    server.shutdown()
                    return

        threading.Thread(target=_idle_watchdog, name="ane-idle-watchdog", daemon=True).start()

    try:
        server.serve_forever()
    finally:
        server.server_close()
        context_hub.close()
        sock_file.unlink(missing_ok=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated Core ML ANE embedding worker / shared Unix-socket daemon.")
    parser.add_argument("--backend", choices=_BACKENDS, default="auto")
    parser.add_argument("--artifacts-dir", default=None)
    parser.add_argument("--compute-units", choices=_COMPUTE_UNITS, default="CPU_AND_NE")
    parser.add_argument("--socket", default=None, help="Bind as a shared user-private Unix-domain-socket daemon.")
    parser.add_argument("--idle-timeout", type=float, default=_DEFAULT_IDLE_TIMEOUT_S)
    args = parser.parse_args()
    if args.socket:
        return _serve_unix_socket(args.backend, args.artifacts_dir, args.compute_units, args.socket, args.idle_timeout)
    return _serve_stdio(args.backend, args.artifacts_dir, compute_units=args.compute_units)


if __name__ == "__main__":
    raise SystemExit(main())
