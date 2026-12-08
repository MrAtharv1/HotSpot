"""Lightweight JSONL stage telemetry for HOTSPOT / CausalTwin (@traced + peak RSS + LLM usage)."""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import datetime as dt
import functools
import inspect
import json
import os
import platform
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]

VALID_STAGES: frozenset[str] = frozenset(
    {"load", "twin", "discovery", "ladder", "probe", "llm", "api", "agent"}
)
TELEMETRY_ENV_VAR = "HOTSPOT_TELEMETRY_PATH"
DEFAULT_TELEMETRY_PATH = Path("results/telemetry.jsonl")
_DISABLED_VALUES: frozenset[str] = frozenset({"", "none", "off", "false", "0", "disabled"})

_WRITE_LOCK = threading.Lock()
_SPAN_STACK: contextvars.ContextVar[tuple[dict[str, Any], ...]] = contextvars.ContextVar(
    "_hotspot_span_stack", default=()
)

P = ParamSpec("P")
R = TypeVar("R")


def get_telemetry_path() -> Path | None:
    """Resolve active telemetry JSONL file path, or None when disabled via env var."""
    raw = os.environ.get(TELEMETRY_ENV_VAR)
    if raw is None:
        return DEFAULT_TELEMETRY_PATH
    cleaned = raw.strip()
    if cleaned.lower() in _DISABLED_VALUES:
        return None
    return Path(cleaned)


def get_peak_rss_mb() -> float:
    """Measure process peak resident set size in MiB cleanly on Windows and POSIX."""
    try:
        import psutil  # type: ignore[import-not-found]

        return round(float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0), 2)
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import ctypes.wintypes as wt

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wt.DWORD),
                    ("PageFaultCount", wt.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wt.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [
                wt.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wt.DWORD,
            ]
            k32.K32GetProcessMemoryInfo.restype = wt.BOOL
            pmc = _ProcessMemoryCounters()
            pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
        except Exception:
            return 0.0

    if resource is not None:
        try:
            ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            divisor = (1024.0 * 1024.0) if platform.system() == "Darwin" else 1024.0
            return round(ru / divisor, 2)
        except Exception:
            return 0.0

    return 0.0


def has_active_span(stage: str | None = None) -> bool:
    """Return True if a traced span (optionally matching `stage`) is active in context."""
    stack = _SPAN_STACK.get()
    if stage is None:
        return len(stack) > 0
    return any(span["stage"] == stage for span in stack)


def record_llm_usage(tokens_in: int, tokens_out: int, model_id: str) -> bool:
    """Attach token usage and model_id onto the innermost active @traced('llm'|'agent') span."""
    stack = _SPAN_STACK.get()
    for span in reversed(stack):
        if span["stage"] in {"llm", "agent"}:
            prev_in = span["tokens_in"] or 0
            prev_out = span["tokens_out"] or 0
            span["tokens_in"] = prev_in + int(tokens_in)
            span["tokens_out"] = prev_out + int(tokens_out)
            span["model_id"] = str(model_id)
            return True
    return False


def _emit_span_record(span: dict[str, Any], wall_ms: float, status: str) -> None:
    path = get_telemetry_path()
    if path is None:
        return
    record = {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "stage": span["stage"],
        "function": span["function"],
        "wall_ms": round(float(wall_ms), 3),
        "peak_rss_mb": get_peak_rss_mb(),
        "tokens_in": span["tokens_in"],
        "tokens_out": span["tokens_out"],
        "model_id": span["model_id"],
        "status": status,
    }
    line = json.dumps(record) + "\n"
    with _WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


@contextlib.contextmanager
def traced_span(stage: str, function_name: str) -> Iterator[dict[str, Any]]:
    """Context manager opening and emitting one telemetry span."""
    if stage not in VALID_STAGES:
        raise ValueError(
            f"Invalid telemetry stage {stage!r}; expected one of {sorted(VALID_STAGES)}"
        )
    span: dict[str, Any] = {
        "stage": stage,
        "function": function_name,
        "tokens_in": None,
        "tokens_out": None,
        "model_id": None,
    }
    token = _SPAN_STACK.set((*_SPAN_STACK.get(), span))
    t0 = time.perf_counter()
    status = "ok"
    try:
        yield span
    except Exception:
        status = "error"
        raise
    finally:
        _SPAN_STACK.reset(token)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        _emit_span_record(span, wall_ms=wall_ms, status=status)


def traced(stage: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator recording stage timing, peak RSS, status, and optional LLM usage to JSONL."""
    if stage not in VALID_STAGES:
        raise ValueError(
            f"Invalid telemetry stage {stage!r}; expected one of {sorted(VALID_STAGES)}"
        )

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        fn_name = f"{fn.__module__}.{fn.__qualname__}"

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                with traced_span(stage, fn_name):
                    return await fn(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with traced_span(stage, fn_name):
                return fn(*args, **kwargs)

        return sync_wrapper

    return decorator


def read_telemetry_records(path: Path | None = None) -> list[dict[str, Any]]:
    """Load all valid JSONL telemetry records from `path` (or active path)."""
    target = path if path is not None else (get_telemetry_path() or DEFAULT_TELEMETRY_PATH)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def summarize_telemetry(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-stage count, p50/p95 wall_ms, max RSS, and per-function LLM usage."""
    import numpy as np

    by_stage: dict[str, dict[str, Any]] = {}
    for stage in sorted(VALID_STAGES):
        stage_rows = [r for r in records if r.get("stage") == stage and r.get("status") == "ok"]
        if not stage_rows:
            continue
        vals = np.asarray([float(r["wall_ms"]) for r in stage_rows], dtype=np.float64)
        rss_vals = [float(r.get("peak_rss_mb", 0.0)) for r in stage_rows]
        by_stage[stage] = {
            "count": len(stage_rows),
            "p50_ms": round(float(np.percentile(vals, 50.0)), 3),
            "p95_ms": round(float(np.percentile(vals, 95.0)), 3),
            "max_ms": round(float(np.max(vals)), 3),
            "max_peak_rss_mb": round(max(rss_vals), 2),
        }

    llm_by_fn: dict[str, dict[str, Any]] = {}
    for r in records:
        if r.get("stage") != "llm" or r.get("status") != "ok":
            continue
        if r.get("tokens_in") is None or r.get("tokens_out") is None:
            continue
        fn_key = str(r.get("function", "unknown"))
        short_key = fn_key.rsplit(".", 1)[-1]
        bucket = llm_by_fn.setdefault(
            short_key,
            {
                "function": fn_key,
                "count": 0,
                "tokens_in_total": 0,
                "tokens_out_total": 0,
                "model_ids": set(),
                "wall_ms_samples": [],
            },
        )
        bucket["count"] += 1
        bucket["tokens_in_total"] += int(r["tokens_in"])
        bucket["tokens_out_total"] += int(r["tokens_out"])
        if r.get("model_id"):
            bucket["model_ids"].add(str(r["model_id"]))
        bucket["wall_ms_samples"].append(float(r["wall_ms"]))

    llm_summary: dict[str, dict[str, Any]] = {}
    for k, b in llm_by_fn.items():
        c = max(int(b["count"]), 1)
        llm_summary[k] = {
            "function": b["function"],
            "count": b["count"],
            "mean_tokens_in": round(b["tokens_in_total"] / c, 1),
            "mean_tokens_out": round(b["tokens_out_total"] / c, 1),
            "model_ids": sorted(b["model_ids"]),
            "p50_ms": round(float(np.percentile(b["wall_ms_samples"], 50.0)), 3),
        }

    return {"total_records": len(records), "stages": by_stage, "llm_by_function": llm_summary}
