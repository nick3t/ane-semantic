"""Overnight maintenance via macOS launchd or Linux systemd user timers.

Keeps all registered workspace indexes fresh while your Mac is idle overnight:
  1. Checks AC power by default (`--ac-only`) so MacBooks on battery skip cleanly.
  2. Runs incremental mtime+size sync over every registered root on zero-GPU Core ML ANE.
  3. Vacuums dead tombstones and recomputes exact mean-centered INT8 quantization from
     existing FP16 embeddings (zero re-embedding of unchanged chunks).
  4. Writes a clean maintenance receipt to `~/.cache/ane-semantic/maintenance_report.json`.
"""

from __future__ import annotations

import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .ane_worker import AneEmbedderClient
from .engine import default_index_dir, maintain_index
from .roots import list_roots

LAUNCHD_LABEL = "com.ane-semantic.maintain"
SYSTEMD_UNIT_NAME = "ane-semantic-maintain"


def report_path() -> Path:
    base = Path(os.getenv("ANE_SEMANTIC_CACHE_DIR", str(Path.home() / ".cache" / "ane-semantic"))).expanduser()
    return base / "maintenance_report.json"


def _linux_on_ac_power(power_supply_dir: str | Path = "/sys/class/power_supply") -> bool:
    """Prefer external supply indicators, then battery status. Desktops may expose neither."""

    def read(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8").strip().lower()
        except OSError:
            return ""

    online = []
    discharging = False
    try:
        for supply in Path(power_supply_dir).iterdir():
            kind = read(supply / "type")
            if kind == "battery":
                discharging |= read(supply / "status") == "discharging"
            elif kind in ("", "mains") or kind.startswith("usb"):
                value = read(supply / "online")
                if value in ("0", "1"):
                    online.append(value == "1")
    except OSError:
        return True
    return any(online) if online else not discharging


def on_ac_power() -> bool:
    """Allow maintenance on desktops and laptops connected to external power."""
    if sys.platform == "linux":
        return _linux_on_ac_power()
    if sys.platform != "darwin":
        return True
    pmset = shutil.which("pmset")
    if not pmset:
        return True
    try:
        out = subprocess.run([pmset, "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
        return "Battery Power" not in out
    except (OSError, subprocess.SubprocessError):
        return True


def maintain_all_roots(
    *,
    backend: str = "auto",
    artifacts_dir: str | Path | None = None,
    ac_only: bool = True,
    force_compact: bool = True,
    compact_threshold: float = 0.15,
    turbo: bool = False,
) -> dict[str, Any]:
    """Incrementally sync and vacuum-compact every registered root using ONE shared ANE worker."""
    t0 = time.perf_counter()
    if ac_only and not on_ac_power():
        summary: dict[str, Any] = {
            "skipped": True,
            "reason": "on_battery_power",
            "timestamp": int(time.time()),
            "roots": {},
        }
        rp = report_path()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    entries = list_roots()
    root_reports: dict[str, Any] = {}
    if entries:
        with AneEmbedderClient(backend=backend, artifacts_dir=artifacts_dir) as shared_embedder:
            for entry in entries:
                resolved = entry.resolved_path()
                if not resolved.is_dir():
                    root_reports[entry.name] = {"skipped": True, "reason": "directory_missing", "path": str(resolved)}
                    continue
                idx_dir = default_index_dir(resolved)
                try:
                    root_reports[entry.name] = maintain_index(
                        resolved,
                        idx_dir,
                        backend=backend,
                        artifacts_dir=artifacts_dir,
                        is_home=entry.is_home,
                        include_logs=bool(entry.include_logs),
                        turbo=turbo,
                        embedder=shared_embedder,
                        compact_threshold=compact_threshold,
                        force_compact=force_compact,
                    )
                except Exception as exc:
                    root_reports[entry.name] = {"error": f"{type(exc).__name__}: {exc}", "path": str(resolved)}

    summary = {
        "skipped": False,
        "timestamp": int(time.time()),
        "total_s": round(time.perf_counter() - t0, 3),
        "backend": backend,
        "roots_processed": len(root_reports),
        "roots": root_reports,
    }
    rp = report_path()
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_last_maintenance_report() -> dict[str, Any] | None:
    rp = report_path()
    if not rp.is_file():
        return None
    try:
        return json.loads(rp.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _default_plist_dir() -> Path:
    return Path.home() / "Library" / "LaunchAgents"


def _plist_path(plist_dir: str | Path | None = None) -> Path:
    return Path(plist_dir).expanduser().resolve() / f"{LAUNCHD_LABEL}.plist" if plist_dir else _default_plist_dir() / f"{LAUNCHD_LABEL}.plist"


def build_launchd_plist(
    *,
    hour: int = 3,
    minute: int = 0,
    backend: str = "coreml_ane",
    ac_only: bool = True,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Generate a low-priority macOS LaunchAgent plist dictionary for quiet overnight index maintenance."""
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError("hour must be 0..23 and minute must be 0..59")
    exe = python_exe or sys.executable
    args = [exe, "-m", "ane_semantic.cli", "maintain", "--backend", backend]
    if not ac_only:
        args.append("--allow-battery")
    log_dir = report_path().parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": args,
        "StartCalendarInterval": {"Hour": hour, "Minute": minute},
        "Nice": 15,
        "LowPriorityIO": True,
        "ProcessType": "Background",
        "RunAtLoad": False,
        "StandardOutPath": str(log_dir / "maintain.out.log"),
        "StandardErrorPath": str(log_dir / "maintain.err.log"),
    }


def install_launchd_schedule(
    *,
    hour: int = 3,
    minute: int = 0,
    backend: str = "coreml_ane",
    ac_only: bool = True,
    plist_dir: str | Path | None = None,
    load_agent: bool = True,
) -> dict[str, Any]:
    """Write and optionally load the macOS LaunchAgent plist for nightly ANE index maintenance."""
    target = _plist_path(plist_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    plist = build_launchd_plist(hour=hour, minute=minute, backend=backend, ac_only=ac_only)
    with target.open("wb") as fh:
        plistlib.dump(plist, fh)

    loaded = False
    if load_agent and sys.platform == "darwin" and plist_dir is None and shutil.which("launchctl"):
        subprocess.run(["launchctl", "unload", str(target)], capture_output=True)
        res = subprocess.run(["launchctl", "load", str(target)], capture_output=True)
        loaded = res.returncode == 0

    return {
        "installed": True,
        "loaded": loaded,
        "label": LAUNCHD_LABEL,
        "plist_path": str(target),
        "schedule": f"{hour:02d}:{minute:02d} daily",
        "ac_only": ac_only,
    }


def uninstall_launchd_schedule(*, plist_dir: str | Path | None = None, unload_agent: bool = True) -> dict[str, Any]:
    target = _plist_path(plist_dir)
    existed = target.is_file()
    if existed and unload_agent and sys.platform == "darwin" and plist_dir is None and shutil.which("launchctl"):
        subprocess.run(["launchctl", "unload", str(target)], capture_output=True)
    if existed:
        target.unlink()
    return {"uninstalled": existed, "label": LAUNCHD_LABEL, "plist_path": str(target)}


def build_systemd_units(
    *,
    hour: int = 3,
    minute: int = 0,
    backend: str = "auto",
    ac_only: bool = True,
    python_exe: str | None = None,
) -> tuple[str, str]:
    """Return the user service and timer contents, in that order."""
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError("hour must be 0..23 and minute must be 0..59")
    if backend not in ("auto", "torch_cpu", "torch_gpu", "coreml_ane", "mock"):
        raise ValueError("Invalid maintenance backend")
    # Preserve virtualenv paths and escape systemd specifiers and environment references.
    exe = json.dumps(str(python_exe or sys.executable), ensure_ascii=False)
    exe = exe.replace("%", "%%").replace("$", "$$")
    args = f"{exe} -m ane_semantic.cli maintain --backend {backend}"
    if not ac_only:
        args += " --allow-battery"
    env_line = "" if backend == "torch_gpu" else "Environment=CUDA_VISIBLE_DEVICES=\n"
    service = f"""[Unit]
Description=Maintain ane-semantic indexes

[Service]
Type=oneshot
Nice=15
IOSchedulingClass=idle
{env_line}ExecStart={args}
"""
    timer = f"""[Unit]
Description=Nightly ane-semantic maintenance

[Timer]
OnCalendar=*-*-* {hour:02d}:{minute:02d}:00
Persistent=true
Unit={SYSTEMD_UNIT_NAME}.service

[Install]
WantedBy=timers.target
"""
    return service, timer


def _unit_paths(unit_dir: str | Path | None) -> tuple[Path, Path]:
    base = Path(unit_dir).expanduser() if unit_dir is not None else Path.home() / ".config/systemd/user"
    return base / f"{SYSTEMD_UNIT_NAME}.service", base / f"{SYSTEMD_UNIT_NAME}.timer"


def _systemctl(*args: str) -> bool:
    if sys.platform != "linux" or not shutil.which("systemctl"):
        return False
    try:
        result = subprocess.run(["systemctl", "--user", *args], capture_output=True, timeout=10)
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def install_systemd_schedule(
    *,
    hour: int = 3,
    minute: int = 0,
    backend: str = "auto",
    ac_only: bool = True,
    unit_dir: str | Path | None = None,
    load_agent: bool = True,
) -> dict[str, Any]:
    service, timer = _unit_paths(unit_dir)
    contents = build_systemd_units(hour=hour, minute=minute, backend=backend, ac_only=ac_only)
    service.parent.mkdir(parents=True, exist_ok=True)
    for path, content in zip((service, timer), contents, strict=True):
        if path.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink {path}")
        path.write_text(content, encoding="utf-8")
    loaded = False
    if load_agent and unit_dir is None:
        loaded = _systemctl("daemon-reload") and _systemctl("enable", "--now", timer.name)
    return {
        "scheduler": "systemd_user",
        "installed": True,
        "loaded": loaded,
        "service_path": str(service),
        "timer_path": str(timer),
        "schedule": f"{hour:02d}:{minute:02d} daily",
        "ac_only": ac_only,
    }


def uninstall_systemd_schedule(
    *, unit_dir: str | Path | None = None, unload_agent: bool = True
) -> dict[str, Any]:
    service, timer = _unit_paths(unit_dir)
    existed = service.is_file() or timer.is_file()
    disable = existed and unload_agent and unit_dir is None
    if disable:
        _systemctl("disable", "--now", timer.name)
    timer.unlink(missing_ok=True)
    service.unlink(missing_ok=True)
    if disable:
        _systemctl("daemon-reload")
    return {
        "scheduler": "systemd_user",
        "uninstalled": existed,
        "service_path": str(service),
        "timer_path": str(timer),
    }


def systemd_schedule_status(*, unit_dir: str | Path | None = None) -> dict[str, Any]:
    service, timer = _unit_paths(unit_dir)
    installed = service.is_file() and timer.is_file()
    info: dict[str, Any] = {
        "scheduler": "systemd_user",
        "installed": installed,
        "loaded": installed and unit_dir is None and _systemctl("is-active", "--quiet", timer.name),
        "service_path": str(service),
        "timer_path": str(timer),
        "last_report": load_last_maintenance_report(),
    }
    if installed:
        try:
            text = service.read_text(encoding="utf-8")
            calendar = timer.read_text(encoding="utf-8")
        except OSError:
            return info
        if match := re.search(r"^OnCalendar=\*-\*-\* (\d\d:\d\d):00$", calendar, re.MULTILINE):
            info["schedule"] = match[1] + " daily"
        info["low_priority_io"] = "IOSchedulingClass=idle" in text
        info["ac_only"] = "--allow-battery" not in text
        if match := re.search(r"^Nice=(-?\d+)$", text, re.MULTILINE):
            info["nice"] = int(match[1])
    return info


def _use_systemd(plist_dir: str | Path | None, unit_dir: str | Path | None) -> bool:
    return plist_dir is None and (unit_dir is not None or sys.platform == "linux")


def install_schedule(
    *,
    hour: int = 3,
    minute: int = 0,
    backend: str = "auto",
    ac_only: bool = True,
    plist_dir: str | Path | None = None,
    unit_dir: str | Path | None = None,
    load_agent: bool = True,
) -> dict[str, Any]:
    if _use_systemd(plist_dir, unit_dir):
        return install_systemd_schedule(
            hour=hour, minute=minute, backend=backend, ac_only=ac_only, unit_dir=unit_dir, load_agent=load_agent
        )
    return install_launchd_schedule(
        hour=hour, minute=minute, backend=backend, ac_only=ac_only, plist_dir=plist_dir, load_agent=load_agent
    )


def uninstall_schedule(
    *, plist_dir: str | Path | None = None, unit_dir: str | Path | None = None, unload_agent: bool = True
) -> dict[str, Any]:
    if _use_systemd(plist_dir, unit_dir):
        return uninstall_systemd_schedule(unit_dir=unit_dir, unload_agent=unload_agent)
    return uninstall_launchd_schedule(plist_dir=plist_dir, unload_agent=unload_agent)


def schedule_status(
    *, plist_dir: str | Path | None = None, unit_dir: str | Path | None = None
) -> dict[str, Any]:
    if _use_systemd(plist_dir, unit_dir):
        return systemd_schedule_status(unit_dir=unit_dir)

    target = _plist_path(plist_dir)
    info: dict[str, Any] = {
        "scheduler": "launchd",
        "installed": target.is_file(),
        "label": LAUNCHD_LABEL,
        "plist_path": str(target),
        "last_report": load_last_maintenance_report(),
    }
    if target.is_file():
        try:
            data = plistlib.loads(target.read_bytes())
            cal = data.get("StartCalendarInterval", {})
            info["schedule"] = f"{int(cal.get('Hour', 0)):02d}:{int(cal.get('Minute', 0)):02d} daily"
            info["low_priority_io"] = bool(data.get("LowPriorityIO", False))
            info["nice"] = data.get("Nice")
        except Exception:
            pass
    return info
