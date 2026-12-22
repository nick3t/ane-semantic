"""Fast BM25 retrieval and SimHash deduplication with optional C99 fastpath."""

from __future__ import annotations

import ctypes as ct
import hashlib
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

DocId = int | str
_CACHE_DIR = Path.home() / ".cache" / "ane-semantic" / "native"
_WORD = re.compile(r"\w+", re.UNICODE)
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+|[0-9]+")


def _find_c_compiler() -> str | None:
    if override := os.getenv("ANE_SEMANTIC_CC"):
        return shutil.which(override)
    return shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")


def _load_native(cache_dir: str | Path | None = None, compiler: str | None = None) -> ct.CDLL | None:
    if os.getenv("ANE_SEMANTIC_PURE_PYTHON") == "1":
        return None
    source = Path(__file__).with_name("native") / "l1d_fast.c"
    if not source.is_file():
        return None
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    target = (Path(cache_dir) if cache_dir else _CACHE_DIR) / f"libl1d_fast{ext}"
    try:
        if not target.exists() or source.stat().st_mtime_ns > target.stat().st_mtime_ns:
            compiler = compiler or _find_c_compiler()
            if not compiler:
                return None
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                built = Path(tmp) / target.name
                subprocess.run(
                    [compiler, "-O3", "-shared", "-fPIC", "-std=c99", str(source), "-o", str(built)],
                    check=True,
                    capture_output=True,
                    timeout=30,
                )
                os.replace(built, target)
        lib = ct.CDLL(str(target))
        p, f, i, u = ct.c_void_p, ct.c_float, ct.c_int32, ct.c_uint64
        lib.fnv1a_hash64.argtypes = [ct.c_char_p, ct.c_size_t]
        lib.fnv1a_hash64.restype = u
        lib.simhash64_tokens.argtypes = [p, ct.c_size_t]
        lib.simhash64_tokens.restype = u
        lib.popcount64_xor.argtypes = [u, u]
        lib.popcount64_xor.restype = i
        lib.bm25_accumulate.argtypes = [p, p, i, f, p, f, f, f, p]
        lib.bm25_accumulate.restype = None
        lib.topk_indices.argtypes = [p, i, i, p, p]
        lib.topk_indices.restype = i
        return lib
    except (AttributeError, OSError, subprocess.SubprocessError) as exc:
        logging.debug("Falling back to NumPy/Python BM25 kernels: %s", exc)
        return None


_lib = _load_native()
using_c99_fastpath: bool = _lib is not None


@lru_cache(maxsize=32768)
def _parts(word: str) -> tuple[str, ...]:
    folded = word.casefold()
    return tuple(p.casefold() for p in _PART.findall(word) if p.casefold() != folded)


def tokenize(text: str) -> list[str]:
    """Tokenize prose and code identifiers (splits CamelCase and snake_case tokens)."""
    result: list[str] = []
    for word in _WORD.findall(text):
        if not word.strip("_"):
            continue
        folded = word.casefold()
        result.append(folded)
        if word.isascii() and not (word.isdecimal() or (word.isalpha() and word.islower())):
            result.extend(_parts(word))
    return result


def fnv1a_hash64(data: bytes) -> int:
    if _lib is not None:
        return int(_lib.fnv1a_hash64(data, len(data)))
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value


def simhash64_tokens(hashes: NDArray[np.uint64]) -> int:
    values = np.ascontiguousarray(hashes, dtype=np.uint64).ravel()
    if values.size == 0:
        return 0
    if _lib is not None:
        return int(_lib.simhash64_tokens(values.ctypes.data, values.size))
    bits = np.unpackbits(values.astype("<u8", copy=False).view(np.uint8), bitorder="little")
    majority = bits.reshape(-1, 64).sum(axis=0) > values.size // 2
    return int.from_bytes(np.packbits(majority, bitorder="little").tobytes(), "little")


def popcount64_xor(a: int, b: int) -> int:
    return int(_lib.popcount64_xor(a, b)) if _lib is not None else (a ^ b).bit_count()


@dataclass(frozen=True, slots=True)
class DedupeDecision:
    is_unique: bool
    reason: str
    similarity: float
    nearest_id: DocId | None
    simhash64: int
    elapsed_ms: float


class SimHashDeduplicator:
    """Rolling near-duplicate filter combining FNV-1a/SHA-256 exact match with 64-bit SimHash."""

    def __init__(
        self, window_size: int = 512, hamming_threshold: int = 4, jaccard_threshold: float = 0.88
    ) -> None:
        if window_size <= 0 or not 0 <= hamming_threshold <= 64 or not 0 <= jaccard_threshold <= 1:
            raise ValueError("Invalid deduplicator window or threshold")
        self.window_size = window_size
        self.hamming_threshold = hamming_threshold
        self.jaccard_threshold = jaccard_threshold
        self._recent: deque[tuple[tuple[int, bytes], int, set[str], DocId]] = deque()
        self._exact: dict[tuple[int, bytes], tuple[DocId, int]] = {}
        self._lock = threading.Lock()
        self._serial = 0

    def check(self, text: str, doc_id: DocId | None = None) -> DedupeDecision:
        start = time.perf_counter()

        def result(reason: str, similarity: float, nearest: DocId | None, fp: int) -> DedupeDecision:
            return DedupeDecision(
                reason == "unique",
                reason,
                similarity,
                nearest,
                fp,
                (time.perf_counter() - start) * 1000.0,
            )

        data = text.strip().encode("utf-8")
        if not data:
            return result("empty", 1.0, None, 0)
        key = (fnv1a_hash64(data), hashlib.sha256(data).digest())
        with self._lock:
            if key in self._exact:
                prev_id, prev_fp = self._exact[key]
                return result("exact_duplicate", 1.0, prev_id, prev_fp)

            tokens = tokenize(text)
            tok_set = set(tokens)
            hashes = np.fromiter((fnv1a_hash64(t.encode("utf-8")) for t in tok_set), dtype=np.uint64)
            fp = simhash64_tokens(hashes)

            best_sim = 0.0
            nearest: DocId | None = None
            for _, other_fp, other_toks, other_id in self._recent:
                hamming = popcount64_xor(fp, other_fp)
                if hamming <= self.hamming_threshold:
                    union = len(tok_set | other_toks)
                    jaccard = len(tok_set & other_toks) / union if union else 1.0
                    if jaccard >= self.jaccard_threshold:
                        return result("near_duplicate", jaccard, other_id, fp)
                    if jaccard > best_sim:
                        best_sim = jaccard
                        nearest = other_id

            assigned = self._serial if doc_id is None else doc_id
            self._serial += 1
            if len(self._recent) >= self.window_size:
                old_key, _, _, _ = self._recent.popleft()
                self._exact.pop(old_key, None)
            self._recent.append((key, fp, tok_set, assigned))
            self._exact[key] = (assigned, fp)
            return result("unique", best_sim, nearest, fp)


class FastBM25Index:
    """Append-only inverted BM25 index accelerated by C99 posting accumulation and Top-K heap."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self._doc_ids: list[DocId] = []
        self._doc_lens: list[float] = []
        self._postings: dict[str, tuple[list[int], list[float]]] = {}
        self._compiled: dict[str, tuple[NDArray[np.int32], NDArray[np.float32]]] = {}
        self._doc_lens_arr: NDArray[np.float32] | None = None
        self._avgdl = 0.0
        self._dirty = False

    @property
    def count(self) -> int:
        return len(self._doc_ids)

    def add(self, doc_id: DocId, text: str) -> None:
        idx = len(self._doc_ids)
        tokens = tokenize(text)
        self._doc_ids.append(doc_id)
        self._doc_lens.append(float(len(tokens)))
        counts = Counter(tokens)
        for term, tf in counts.items():
            entry = self._postings.get(term)
            if entry is None:
                self._postings[term] = ([idx], [float(tf)])
            else:
                entry[0].append(idx)
                entry[1].append(float(tf))
        self._dirty = True

    def _ensure_compiled(self) -> None:
        if not self._dirty:
            return
        n = len(self._doc_lens)
        self._doc_lens_arr = np.asarray(self._doc_lens, dtype=np.float32)
        self._avgdl = float(self._doc_lens_arr.mean()) if n else 0.0
        self._compiled = {
            term: (np.asarray(ids, dtype=np.int32), np.asarray(tfs, dtype=np.float32))
            for term, (ids, tfs) in self._postings.items()
        }
        self._dirty = False

    def search(self, query: str, k: int = 16) -> list[tuple[DocId, float]]:
        n = len(self._doc_ids)
        if n == 0 or k <= 0:
            return []
        self._ensure_compiled()
        assert self._doc_lens_arr is not None
        scores = np.zeros(n, dtype=np.float32)
        terms = sorted(set(tokenize(query)))
        for term in terms:
            posting = self._compiled.get(term)
            if posting is None:
                continue
            d_ids, tfs = posting
            idf = math.log((n - d_ids.size + 0.5) / (d_ids.size + 0.5) + 1.0)
            if _lib is not None:
                _lib.bm25_accumulate(
                    d_ids.ctypes.data,
                    tfs.ctypes.data,
                    int(d_ids.size),
                    float(idf),
                    self._doc_lens_arr.ctypes.data,
                    float(self._avgdl),
                    self.k1,
                    self.b,
                    scores.ctypes.data,
                )
            else:
                norm = self.k1 * (1.0 - self.b + self.b * self._doc_lens_arr[d_ids] / max(self._avgdl, 1e-6))
                scores[d_ids] += np.float32(idf) * tfs * np.float32(self.k1 + 1.0) / (tfs + norm)

        k_eff = min(k, n)
        if _lib is not None:
            out_ids = np.empty(k_eff, dtype=np.int32)
            out_scores = np.empty(k_eff, dtype=np.float32)
            found = int(_lib.topk_indices(scores.ctypes.data, n, k_eff, out_ids.ctypes.data, out_scores.ctypes.data))
            return [
                (self._doc_ids[int(out_ids[i])], float(out_scores[i]))
                for i in range(found)
                if out_scores[i] > 0.0
            ]
        order = np.argsort(-scores, kind="stable")[:k_eff]
        return [(self._doc_ids[int(i)], float(scores[int(i)])) for i in order if scores[int(i)] > 0.0]
