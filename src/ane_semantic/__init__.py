"""ane-semantic: Local semantic search on Apple Silicon (ANE/Metal) and Linux (CPU/CUDA/ROCm)."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.6.4"

_EXPORTS: dict[str, str] = {
    "AneEmbedderClient": ".ane_worker",
    "daemon_status": ".ane_worker",
    "stop_daemon": ".ane_worker",
    "FastBM25Index": ".bm25",
    "SimHashDeduplicator": ".bm25",
    "using_c99_fastpath": ".bm25",
    "export_eg2_coreml_ane": ".coreml_eg2",
    "probe_ane_environment": ".coreml_eg2",
    "probe_environment": ".coreml_eg2",
    "TorchCpuEg2Encoder": ".torch_eg2",
    "TorchGpuEg2Encoder": ".torch_eg2",
    "probe_torch_cpu_environment": ".torch_eg2",
    "probe_torch_gpu_environment": ".torch_eg2",
    "fsevents_available": ".watcher",
    "inotify_available": ".watcher",
    "watcher_available": ".watcher",
    "resolve_ane_artifacts": ".coreml_eg2",
    "HybridSemanticEngine": ".engine",
    "LOG_EXTS": ".engine",
    "build_index": ".engine",
    "chunk_jsonl_tail": ".engine",
    "compact_index": ".engine",
    "extract_file_symbols": ".engine",
    "maintain_index": ".engine",
    "scan_directory": ".engine",
    "sync_index_incremental": ".engine",
    "sync_paths_delta": ".engine",
    "run_impact": ".coding_loop",
    "run_verify": ".coding_loop",
    "SemanticMCPServer": ".mcp_server",
    "serve_stdio": ".mcp_server",
    "MetalInt8Gallery": ".metal_gallery",
    "MultiSlotGallery": ".metal_gallery",
    "cuda_available": ".metal_gallery",
    "metal_available": ".metal_gallery",
    "quantize_matrix_centered": ".metal_gallery",
    "quantize_vec_i8": ".metal_gallery",
    "RootEntry": ".roots",
    "add_home_root": ".roots",
    "add_root": ".roots",
    "list_roots": ".roots",
    "remove_root": ".roots",
    "build_systemd_units": ".scheduler",
    "install_schedule": ".scheduler",
    "uninstall_schedule": ".scheduler",
    "install_systemd_schedule": ".scheduler",
    "uninstall_systemd_schedule": ".scheduler",
    "systemd_schedule_status": ".scheduler",
    "install_launchd_schedule": ".scheduler",
    "maintain_all_roots": ".scheduler",
    "schedule_status": ".scheduler",
    "uninstall_launchd_schedule": ".scheduler",
    "create_ui_server": ".ui_server",
    "serve_ui": ".ui_server",
    "LazyEG2VisionEncoder": ".vision",
    "encode_images": ".vision",
    "vision_available": ".vision",
}

__all__ = sorted([*list(_EXPORTS), "__version__"])


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val
