"""Generate docs/AI_TRACK_FORM.md from measured results, telemetry.jsonl, and hardware."""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

from engine.telemetry import VALID_STAGES, read_telemetry_records, summarize_telemetry


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _inspect_hardware() -> tuple[str, str]:
    """Return (cpu_model, total_ram_gb_str) measured directly from the host OS."""
    cpu = "NOT MEASURED"
    ram = "NOT MEASURED"

    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    cpu = val.strip()
        except Exception:
            pass
        try:
            import ctypes.wintypes as wt

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wt.DWORD),
                    ("dwMemoryLoad", wt.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            ms = _MemoryStatusEx()
            ms.dwLength = ctypes.sizeof(_MemoryStatusEx)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
            k32.GlobalMemoryStatusEx.restype = wt.BOOL
            if k32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                ram = f"{ms.ullTotalPhys / (1024.0**3):.2f} GB"
        except Exception:
            pass
    else:
        proc = platform.processor()
        if proc:
            cpu = proc
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("model name") and ":" in line:
                    cpu = line.split(":", 1)[1].strip()
                    break
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:") and ":" in line:
                    kb = float(line.split(":", 1)[1].strip().split()[0])
                    ram = f"{kb / (1024.0 * 1024.0):.2f} GB"
                    break

    if cpu == "NOT MEASURED" and platform.processor():
        cpu = platform.processor()
    return cpu, ram


def _stage_latencies_rows(records: list[dict[str, Any]]) -> list[str]:
    summary = summarize_telemetry(records)
    stages = summary["stages"]
    ordered = ("load", "twin", "discovery", "ladder", "probe", "llm", "api")
    assert set(ordered) == VALID_STAGES
    rows = [
        "| Stage | Samples | p50 Latency (ms) | p95 Latency (ms) | Max Peak RSS (MiB) |",
        "|---|---:|---:|---:|---:|",
    ]
    for st in ordered:
        info = stages.get(st)
        if info is None:
            rows.append(f"| `{st}` | 0 | NOT MEASURED | NOT MEASURED | NOT MEASURED |")
        else:
            rows.append(
                f"| `{st}` | {info['count']} | {info['p50_ms']:.3f} | "
                f"{info['p95_ms']:.3f} | {info['max_peak_rss_mb']:.2f} |"
            )
    return rows


def _llm_scenario_rows(records: list[dict[str, Any]]) -> list[str]:
    summary = summarize_telemetry(records)["llm_by_function"]
    scenarios = [
        ("Explain an alert", "explain_recommendation"),
        ("English work order", "generate_work_order_en"),
        ("Hindi work order", "generate_work_order_hi"),
    ]
    rows = [
        "| Scenario | Function | Samples | Mean Tokens In | Mean Tokens Out | "
        "Model ID | p50 Latency (ms) |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for label, fn_short in scenarios:
        info = summary.get(fn_short)
        if info is None:
            rows.append(
                f"| {label} | `{fn_short}` | 0 | NOT MEASURED | NOT MEASURED | "
                "NOT MEASURED | NOT MEASURED |"
            )
        else:
            model_ids = list(info.get("model_ids", []))
            models = ", ".join(model_ids) if model_ids else "NOT MEASURED"
            is_offline_only = model_ids == ["offline-template-v1"]
            if is_offline_only and float(info["mean_tokens_in"]) == 0.0:
                tok_in_str = "0 (offline template; live LLM NOT MEASURED)"
                tok_out_str = "0 (offline template; live LLM NOT MEASURED)"
            else:
                tok_in_str = str(info["mean_tokens_in"])
                tok_out_str = str(info["mean_tokens_out"])
            rows.append(
                f"| {label} | `{fn_short}` | {info['count']} | "
                f"{tok_in_str} | {tok_out_str} | "
                f"`{models}` | {info['p50_ms']:.3f} |"
            )
    return rows


def render_ai_track_form(
    results_dir: Path = Path("results"),
    telemetry_path: Path = Path("results/telemetry.jsonl"),
    data_report_path: Path = Path("docs/DATA_REPORT.md"),
) -> str:
    """Build the complete AI Track compliance markdown strictly from observed files."""
    preflight = _read_json_if_exists(results_dir / "preflight_report.json")
    twin_val = _read_json_if_exists(results_dir / "twin_validation.json")
    causal_val = _read_json_if_exists(results_dir / "causal_validation.json")
    records = read_telemetry_records(telemetry_path)
    summary = summarize_telemetry(records)

    versions = preflight.get("versions", {}) if preflight else {}
    tig_ver = versions.get("tigramite", {}).get("dist_version") or "NOT MEASURED"
    cl_ver = versions.get("causal-learn", {}).get("dist_version") or "NOT MEASURED"
    lgbm_ver = versions.get("lightgbm", {}).get("dist_version") or "NOT MEASURED"
    skl_ver = versions.get("scikit-learn", {}).get("dist_version") or "NOT MEASURED"

    causal_method = causal_val.get("method_used", "NOT MEASURED") if causal_val else "NOT MEASURED"
    llm_funcs = summary["llm_by_function"]
    observed_llm_models = sorted({m for v in llm_funcs.values() for m in v.get("model_ids", [])})
    llm_model_str = ", ".join(observed_llm_models) if observed_llm_models else "NOT MEASURED"
    llm_provider_env = os.environ.get("LLM_PROVIDER", "none")

    cpu_model, ram_str = _inspect_hardware()
    gpu_line = f"none; CPU: {cpu_model}, RAM: {ram_str}"

    # Training / calibration timings strictly from telemetry.jsonl
    fit_times_lines: list[str] = []
    twin_records = [r for r in records if r.get("stage") == "twin" and r.get("status") == "ok"]
    fit_records = [r for r in twin_records if str(r.get("function", "")).endswith(".fit")]
    disc_records = [r for r in records if r.get("stage") == "discovery" and r.get("status") == "ok"]

    if fit_records:
        for fn_name in sorted({str(r["function"]) for r in fit_records}):
            vals = [float(r["wall_ms"]) for r in fit_records if r.get("function") == fn_name]
            mean_ms = sum(vals) / len(vals)
            fit_times_lines.append(
                f"  - `{fn_name}` ({len(vals)} run(s)): mean `{mean_ms:.3f} ms`, "
                f"max `{max(vals):.3f} ms`"
            )
    else:
        fit_times_lines.append(
            "  - Thermal Twin / LightGBM fit: NOT MEASURED (no `.fit` span in telemetry.jsonl)"
        )

    if disc_records:
        vals = [float(r["wall_ms"]) for r in disc_records]
        fit_times_lines.append(
            f"  - Causal discovery (`discovery` stage, {len(vals)} run(s)): "
            f"mean `{sum(vals) / len(vals):.3f} ms`, max `{max(vals):.3f} ms`"
        )
    else:
        fit_times_lines.append(
            "  - Causal discovery fit: NOT MEASURED (no `discovery` span in telemetry.jsonl)"
        )

    cal_note = "NOT MEASURED"
    if twin_val and isinstance(twin_val.get("calibrated_physics_params"), dict):
        cp = twin_val["calibrated_physics_params"]
        cal_note = (
            f"tau_o={cp.get('tau_o_min')} min, delta_theta_or={cp.get('delta_theta_or_k')} K, "
            f"train_oil_rmse={cp.get('train_oil_rmse_c')} C"
        )

    # Dataset lines strictly from preflight_report.json & docs/DATA_REPORT.md
    dataset_lines: list[str] = []
    if preflight and isinstance(preflight.get("datasets"), list) and preflight["datasets"]:
        for ds in preflight["datasets"]:
            kind = "SYNTHETIC_STANDIN" if ds.get("is_synthetic_standin") else "REAL_CSV"
            tp = ds.get("time_profile", {})
            mode_s = tp.get("mode_interval_seconds", "NOT MEASURED")
            dataset_lines.append(
                f"  - `{ds.get('file')}` [{kind}]: {ds.get('row_count')} rows x "
                f"{ds.get('column_count')} cols, mode sampling interval `{mode_s} s`"
            )
    else:
        dataset_lines.append("  - NOT MEASURED (`results/preflight_report.json` missing or empty)")
    data_report_status = (
        "Present ([DATA_REPORT.md](docs/DATA_REPORT.md))"
        if data_report_path.exists()
        else "NOT MEASURED"
    )

    lines = [
        "# HOTSPOT (`CausalTwin`) — AI Track Technical Disclosure Form",
        "",
        f"- **Generated UTC:** `{dt.datetime.now(dt.UTC).isoformat()}`",
        f"- **Platform:** `{platform.platform()}` (`Python {platform.python_version()}`)",
        f"- **Telemetry Source:** `{telemetry_path}` (`{len(records)}` recorded span(s))",
        "",
        "## 1. Models & Provider",
        "",
        (
            f"- **LLM (Text-Only Word Layer):** `{llm_model_str}` "
            f"(configured `LLM_PROVIDER={llm_provider_env}`; zero causal authority, "
            "strictly gated by `engine/llm/guard.py` Number Guard)"
        ),
        (
            f"- **Causal Discovery:** `{causal_method}` (`tigramite=={tig_ver}`) + "
            f"CD-NOD (`causal-learn=={cl_ver}`) + Chow structural-break F-test"
        ),
        (
            "- **Physics Twin & ML Baselines:** IEC 60076-7 / IEEE C57.91 ZOH physics core + "
            f"`scikit-learn=={skl_ver}` + `lightgbm=={lgbm_ver}`"
        ),
        "",
        "## 2. Datasets",
        "",
        f"- **Data Report:** {data_report_status}",
        "- **Profiled CSVs (`results/preflight_report.json`):**",
        *dataset_lines,
        "",
        "## 3. Fine-Tuning",
        "",
        "- none",
        "",
        "## 4. Training & Calibration Times",
        "",
        f"- **Calibrated Physics Summary (`twin_validation.json`):** `{cal_note}`",
        *fit_times_lines,
        "",
        "## 5. Token Usage (3 Representative Scenarios)",
        "",
        *_llm_scenario_rows(records),
        "",
        "## 6. End-to-End Latency Split by Stage",
        "",
        *_stage_latencies_rows(records),
        "",
        "## 7. Hardware / GPU",
        "",
        f"- {gpu_line}",
        "",
        "## 8. Embedding / Vector DB",
        "",
        "- not used",
        "",
        "## 9. Pipeline Description",
        "",
        (
            "1. **Zero-Sensor Thermal Twin (`engine/twin`):** Infers top-oil and winding hot-spot "
            "temperatures strictly from observable 3-phase smart-meter currents, neutral current, "
            "and ambient temperature using ZOH IEC 60076-7 thermal dynamics plus time-blocked "
            "split-conformal uncertainty intervals (test-time oil/winding sensors masked).\n"
            "2. **Non-Circular Causal & Epistemic Layer (`engine/causal`):** Fixes known physics "
            "edges (`load -> temp`, `ambient -> temp`) and runs block-bootstrapped Tigramite "
            "`LPCMCI` + `CD-NOD` on physics residuals. Enforces Truth Rule 7 via Bayesian "
            "identifiability: unidentifiable latent defects (`moisture`, bad rewinding) return "
            "`CANNOT_TELL` and propose the cheapest separating field probe.\n"
            "3. **Decision & Crew Allocator (`engine/decide`):** Evaluates a 7-action Tier 0/1/2 "
            "intervention ladder over `B=30` block-bootstrap x hypothesis-posterior draws, gates "
            "diagnostic probes by VOI vs lifecycle loss and hot-spot safety, and allocates fleet "
            "crew-hours greedily under `net_value_per_hour` (skipping negative net-value actions)."
            "\n"
            "4. **Words-Only LLM Layer (`engine/llm`):** Translates validated recommendations into "
            "bilingual English/Hindi field work orders and 2-sentence explanations gated by a "
            "strict regex Number Guard that falls back deterministically on unmatched numbers.\n"
            "5. **Contracts & API (`engine/api`):** FastAPI service validating all responses "
            "against frozen `/contracts/schemas/` (`v1.0.0`) with live & `DEMO_OFFLINE=1` parity."
        ),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate docs/AI_TRACK_FORM.md from artifacts")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--telemetry", type=Path, default=Path("results/telemetry.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("docs/AI_TRACK_FORM.md"))
    args = parser.parse_args(argv)

    md = render_ai_track_form(
        results_dir=args.results_dir,
        telemetry_path=args.telemetry,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
