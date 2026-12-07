"""Phase 0 preflight check: library inspection, causal smoke tests, and CSV profiling.

Truth Rule 3 enforcement: never assume third-party signatures, edge-type strings,
or dataset units — inspect the installed code and actual CSV files directly.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import importlib.metadata
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TARGET_PACKAGES: tuple[tuple[str, str], ...] = (
    ("tigramite", "tigramite"),
    ("causal-learn", "causallearn"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("lightgbm", "lightgbm"),
    ("shap", "shap"),
)

# Regex to capture candidate Tigramite edge-type tokens in docstrings/source
EDGE_TOKEN_PATTERN = re.compile(r"['\"]([-o<x?][-\?][->o?])['\"]")


@dataclasses.dataclass(frozen=True)
class SmokeTestResult:
    name: str
    passed: bool
    detail: str
    error: str | None = None


def get_git_hash() -> str:
    """Return short HEAD commit hash, or 'uncommitted' if outside a git repo."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def inspect_versions() -> dict[str, dict[str, str | None]]:
    """Collect installed distribution versions and import status."""
    versions: dict[str, dict[str, str | None]] = {}
    for dist_name, import_name in TARGET_PACKAGES:
        dist_ver: str | None = None
        mod_ver: str | None = None
        err: str | None = None
        try:
            dist_ver = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            dist_ver = None
        try:
            mod = __import__(import_name)
            mod_ver = getattr(mod, "__version__", dist_ver)
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        versions[dist_name] = {
            "import_name": import_name,
            "dist_version": dist_ver,
            "module_version": str(mod_ver) if mod_ver is not None else None,
            "import_error": err,
        }
    return versions


def inspect_lpcmci_api() -> dict[str, Any]:
    """Inspect LPCMCI.__init__ and LPCMCI.run_lpcmci signatures and link_assumptions docs."""
    report: dict[str, Any] = {
        "available": False,
        "init_signature": None,
        "run_lpcmci_signature": None,
        "link_assumptions_location": "unknown",
        "link_assumptions_doc_lines": [],
        "detected_edge_strings": [],
        "error": None,
    }
    try:
        from tigramite.lpcmci import LPCMCI
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report

    report["available"] = True
    init_sig = inspect.signature(LPCMCI.__init__)
    run_sig = inspect.signature(LPCMCI.run_lpcmci)
    report["init_signature"] = str(init_sig)
    report["run_lpcmci_signature"] = str(run_sig)

    in_init = "link_assumptions" in init_sig.parameters
    in_run = "link_assumptions" in run_sig.parameters
    if in_init and in_run:
        report["link_assumptions_location"] = "both"
    elif in_init:
        report["link_assumptions_location"] = "constructor (__init__)"
    elif in_run:
        report["link_assumptions_location"] = "run_lpcmci"
    else:
        report["link_assumptions_location"] = "not_found"

    # Extract docstring lines referencing link_assumptions and nearby context
    doc_lines: list[str] = []
    edge_tokens: set[str] = set()
    for label, obj in [
        ("LPCMCI", LPCMCI),
        ("LPCMCI.__init__", LPCMCI.__init__),
        ("LPCMCI.run_lpcmci", LPCMCI.run_lpcmci),
    ]:
        doc = inspect.getdoc(obj) or ""
        lines = doc.splitlines()
        for idx, line in enumerate(lines):
            if "link_assumptions" in line.lower():
                window = lines[max(0, idx - 1) : min(len(lines), idx + 15)]
                doc_lines.append(f"[{label}] " + "\n".join(window))
        for tok in EDGE_TOKEN_PATTERN.findall(doc):
            edge_tokens.add(tok)

    # Also inspect source of LPCMCI module for explicit edge strings / validation helpers
    try:
        src = inspect.getsource(LPCMCI)
        for tok in EDGE_TOKEN_PATTERN.findall(src):
            edge_tokens.add(tok)
    except OSError:
        pass

    report["link_assumptions_doc_lines"] = doc_lines
    report["detected_edge_strings"] = sorted(edge_tokens)
    return report


def run_lpcmci_smoke_test(seed: int, lpcmci_api: dict[str, Any]) -> SmokeTestResult:
    """Run a tiny deterministic LPCMCI smoke test on a 3-variable synthetic VAR(1)."""
    try:
        from tigramite import data_processing as pp
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.lpcmci import LPCMCI

        rng = np.random.default_rng(seed)
        n_steps = 120
        data = np.zeros((n_steps, 3), dtype=float)
        noise = rng.normal(0.0, 0.5, size=(n_steps, 3))
        for t in range(1, n_steps):
            data[t, 0] = 0.6 * data[t - 1, 0] + noise[t, 0]
            data[t, 1] = 0.7 * data[t - 1, 0] + 0.4 * data[t - 1, 1] + noise[t, 1]
            data[t, 2] = 0.7 * data[t - 1, 1] + 0.3 * data[t - 1, 2] + noise[t, 2]

        dataframe = pp.DataFrame(data, var_names=["X0", "X1", "X2"])
        lpcmci = LPCMCI(dataframe=dataframe, cond_ind_test=ParCorr(), verbosity=0)

        run_kwargs: dict[str, Any] = {"tau_max": 1, "pc_alpha": 0.05}
        if lpcmci_api.get("link_assumptions_location") == "run_lpcmci":
            run_kwargs["link_assumptions"] = None

        result = lpcmci.run_lpcmci(**run_kwargs)
        graph = result["graph"]
        unique_edges = sorted({str(x) for x in graph.ravel() if str(x) != ""})
        return SmokeTestResult(
            name="tigramite.LPCMCI",
            passed=True,
            detail=f"graph_shape={graph.shape}, observed_edges={unique_edges}",
        )
    except Exception as exc:  # noqa: BLE001
        return SmokeTestResult(
            name="tigramite.LPCMCI",
            passed=False,
            detail="LPCMCI smoke test failed; evaluate PCMCI+ fallback per DEVIATIONS.md.",
            error=f"{type(exc).__name__}: {exc}",
        )


def run_cdnod_smoke_test(seed: int) -> tuple[dict[str, Any], SmokeTestResult]:
    """Inspect causal-learn cdnod signature and run a tiny regime-shift smoke test."""
    sig_info: dict[str, Any] = {"available": False, "signature": None, "error": None}
    try:
        from causallearn.search.ConstraintBased.CDNOD import cdnod

        sig_info["available"] = True
        sig_info["signature"] = str(inspect.signature(cdnod))

        rng = np.random.default_rng(seed)
        n_steps = 120
        c_indx = np.arange(n_steps, dtype=float).reshape(-1, 1)
        x0 = rng.normal(0.0, 1.0, size=n_steps) + 0.03 * c_indx[:, 0]
        x1 = 0.8 * x0 + rng.normal(0.0, 0.4, size=n_steps)
        x2 = 0.7 * x1 + rng.normal(0.0, 0.4, size=n_steps)
        data = np.column_stack([x0, x1, x2])

        cg = cdnod(data, c_indx, alpha=0.05, indep_test="fisherz", show_progress=False)
        adj = cg.G.graph
        return (
            sig_info,
            SmokeTestResult(
                name="causallearn.CDNOD",
                passed=True,
                detail=f"graph_shape={adj.shape}, non_zero_entries={int(np.count_nonzero(adj))}",
            ),
        )
    except Exception as exc:  # noqa: BLE001
        sig_info["error"] = f"{type(exc).__name__}: {exc}"
        return (
            sig_info,
            SmokeTestResult(
                name="causallearn.CDNOD",
                passed=False,
                detail="CD-NOD smoke test failed; evaluate Chow / structural-break fallback.",
                error=f"{type(exc).__name__}: {exc}",
            ),
        )


def _detect_time_column(df: pd.DataFrame) -> dict[str, Any]:
    """Attempt parsing candidate columns as timestamps by content, never by column name."""
    best: dict[str, Any] | None = None
    sample_size = min(len(df), 500)
    if sample_size < 3:
        return {"detected_column": None, "reason": "fewer_than_3_rows"}

    for col in df.columns:
        series = df[col]
        # Skip pure floating-point columns (likely physical measurements, not timestamps)
        if pd.api.types.is_float_dtype(series):
            continue
        # Skip low-cardinality integer columns (flags, IDs, small counters)
        if pd.api.types.is_integer_dtype(series):
            non_null = series.dropna()
            if non_null.empty:
                continue
            # Only test integers in plausible Unix epoch ranges (seconds or milliseconds)
            med = float(non_null.median())
            if not (
                1_000_000_000 <= med <= 2_500_000_000
                or 1_000_000_000_000 <= med <= 2_500_000_000_000
            ):
                continue
            unit = "ms" if med >= 1_000_000_000_000 else "s"
            parsed_sample = pd.to_datetime(series.iloc[:sample_size], unit=unit, errors="coerce")
        else:
            parsed_sample = pd.to_datetime(
                series.iloc[:sample_size],
                errors="coerce",
                format="mixed",
            )

        valid_ratio = float(parsed_sample.notna().mean())
        if valid_ratio < 0.8:
            continue

        # Re-parse full column to measure true sampling intervals
        if pd.api.types.is_integer_dtype(series):
            unit = "ms" if float(series.dropna().median()) >= 1_000_000_000_000 else "s"
            parsed_full = pd.to_datetime(series, unit=unit, errors="coerce")
        else:
            parsed_full = pd.to_datetime(series, errors="coerce", format="mixed")

        valid_ts = parsed_full.dropna()
        if len(valid_ts) < 3 or valid_ts.nunique() < 3:
            continue

        # Sort only for span check; preserve raw order for diff mode (also report sorted diff)
        diffs_raw = valid_ts.diff().dropna()
        positive_diffs = diffs_raw[diffs_raw > pd.Timedelta(0)]
        if positive_diffs.empty:
            sorted_diffs = valid_ts.sort_values().diff().dropna()
            positive_diffs = sorted_diffs[sorted_diffs > pd.Timedelta(0)]
        if positive_diffs.empty:
            continue

        mode_series = positive_diffs.mode()
        mode_delta = mode_series.iloc[0] if not mode_series.empty else positive_diffs.median()
        candidate = {
            "detected_column": str(col),
            "parse_success_pct": round(float(parsed_full.notna().mean() * 100.0), 2),
            "start": str(valid_ts.min()),
            "end": str(valid_ts.max()),
            "mode_interval_seconds": float(mode_delta.total_seconds()),
            "median_interval_seconds": float(positive_diffs.median().total_seconds()),
            "min_interval_seconds": float(positive_diffs.min().total_seconds()),
            "max_interval_seconds": float(positive_diffs.max().total_seconds()),
            "is_monotonic_increasing": bool(valid_ts.is_monotonic_increasing),
        }
        if best is None or candidate["parse_success_pct"] > best["parse_success_pct"]:
            best = candidate

    return best or {"detected_column": None, "reason": "no_parseable_timestamp_column"}


def profile_csv(csv_path: Path) -> dict[str, Any]:
    """Profile a single CSV file: schema, missingness, sampling interval, numeric ranges."""
    df = pd.read_csv(csv_path, low_memory=False)
    time_info = _detect_time_column(df)

    numeric_summary: dict[str, dict[str, float | None]] = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            clean = pd.to_numeric(df[col], errors="coerce").dropna()
            if clean.empty:
                numeric_summary[str(col)] = {"min": None, "median": None, "max": None}
            else:
                numeric_summary[str(col)] = {
                    "min": round(float(clean.min()), 6),
                    "median": round(float(clean.median()), 6),
                    "max": round(float(clean.max()), 6),
                }

    missing_pct = {str(col): round(float(df[col].isna().mean() * 100.0), 2) for col in df.columns}
    return {
        "file": str(csv_path),
        "is_synthetic_standin": "_SYNTHETIC" in csv_path.name.upper(),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(dt_val) for c, dt_val in df.dtypes.items()},
        "missing_pct": missing_pct,
        "time_profile": time_info,
        "numeric_summary": numeric_summary,
    }


def profile_data_dir(data_dir: Path) -> list[dict[str, Any]]:
    """Profile every CSV file under data_dir sorted deterministically by path."""
    if not data_dir.exists():
        return []
    csv_files = sorted(data_dir.rglob("*.csv"))
    profiles: list[dict[str, Any]] = []
    for path in csv_files:
        try:
            profiles.append(profile_csv(path))
        except Exception as exc:  # noqa: BLE001
            profiles.append({"file": str(path), "error": f"{type(exc).__name__}: {exc}"})
    return profiles


def render_data_report_markdown(payload: dict[str, Any]) -> str:
    """Render docs/DATA_REPORT.md with real printed evidence from preflight."""
    lines: list[str] = [
        "# HOTSPOT (`CausalTwin`) — Phase 0 Data & Preflight Report",
        "",
        "- **Provenance:** `MEASURED` (generated by `scripts/preflight.py`)",
        f"- **Generated UTC:** `{payload['generated_utc']}`",
        f"- **Git Hash:** `{payload['git_hash']}`",
        f"- **Seed:** `{payload['seed']}`",
        f"- **Python:** `{payload['python_version']}`",
        "",
        "## 1. Installed Library Versions",
        "",
        "| Package | Dist Version | Module Version | Import Error |",
        "|---|---|---|---|",
    ]
    for pkg, info in payload["versions"].items():
        lines.append(
            f"| `{pkg}` | `{info['dist_version']}` | `{info['module_version']}` | "
            f"`{info['import_error'] or 'none'}` |"
        )

    lp = payload["lpcmci_api"]
    lines.extend(
        [
            "",
            "## 2. Causal Library API Inspection & Smoke Tests",
            "",
            f"- **`LPCMCI.__init__` signature:** `{lp['init_signature']}`",
            f"- **`LPCMCI.run_lpcmci` signature:** `{lp['run_lpcmci_signature']}`",
            f"- **`link_assumptions` location:** `{lp['link_assumptions_location']}`",
            f"- **Detected edge-type strings:** `{lp['detected_edge_strings']}`",
            f"- **`causallearn.CDNOD.cdnod` signature:** `{payload['cdnod_api']['signature']}`",
            "",
            "| Smoke Test | Passed | Detail | Error |",
            "|---|---|---|---|",
        ]
    )
    for sm in payload["smoke_tests"]:
        lines.append(
            f"| `{sm['name']}` | `{sm['passed']}` | `{sm['detail']}` | `{sm['error'] or 'none'}` |"
        )

    lines.extend(["", "## 3. Dataset Profiles (`./data/**/*.csv`)", ""])
    profiles = payload["datasets"]
    if not profiles:
        lines.append(
            "_No CSV files found in `./data`. Run `make fetch-data` and re-run `make preflight`._"
        )
    else:
        for prof in profiles:
            lines.append(f"### `{prof['file']}`")
            if "error" in prof:
                lines.append(f"- **Read Error:** `{prof['error']}`\n")
                continue
            tag = (
                "SYNTHETIC STAND-IN (NOT FOR VALIDATION)"
                if prof["is_synthetic_standin"]
                else "REAL DATA"
            )
            tp = prof["time_profile"]
            lines.extend(
                [
                    f"- **Status:** `{tag}`",
                    (
                        f"- **Rows / Columns:** `{prof['row_count']}` rows × "
                        f"`{prof['column_count']}` columns"
                    ),
                    f"- **Detected Time Column:** `{tp.get('detected_column')}` "
                    f"(mode interval: `{tp.get('mode_interval_seconds')}` s, "
                    f"monotonic: `{tp.get('is_monotonic_increasing')}`)",
                    f"- **Time Span:** `{tp.get('start')}` → `{tp.get('end')}`",
                    "",
                    "| Column | Dtype | Missing % | Min | Median | Max |",
                    "|---|---|---|---|---|---|",
                ]
            )
            for col in prof["columns"]:
                num = prof["numeric_summary"].get(col, {})
                lines.append(
                    f"| `{col}` | `{prof['dtypes'][col]}` | `{prof['missing_pct'][col]}` | "
                    f"`{num.get('min', '-')}` | `{num.get('median', '-')}` | "
                    f"`{num.get('max', '-')}` |"
                )
            lines.append("")

    # Automated Tier-A thermal validation readiness check
    real_files = [p for p in profiles if not p.get("is_synthetic_standin") and "error" not in p]
    kaggle_candidates = [
        p for p in real_files if {"OTI", "ATI"}.issubset(set(p.get("columns", [])))
    ]
    ettm1_candidates = [p for p in real_files if {"OT", "HUFL"}.issubset(set(p.get("columns", [])))]

    lines.extend(["## 4. Tier-A Thermal Validation Verdict & Claim Constraints", ""])
    if kaggle_candidates:
        verdict = (
            f"**Tier-A Candidate Present (Kaggle IoT):** `{kaggle_candidates[0]['file']}`. "
            "Verify physical units (°C for OTI/ATI/WTI, Volts/Amps for VL/IL/INUT) and sensor "
            "stagnation/zero-dropouts in the table above before locking Phase 1."
        )
    elif ettm1_candidates:
        verdict = (
            f"**Fallback Active (ETTm1):** `{ettm1_candidates[0]['file']}`. "
            "Kaggle Indian IoT CSV not present in `./data`; use ETTm1 as Tier-A thermal "
            "validation set. Soften claims: ETTm1 lacks ambient temperature (`ATI`), 3-phase "
            "current unbalance (`IL1-IL3`, `INUT`), and Indian ambient heatwave profiles."
        )
    else:
        verdict = (
            "**BLOCKED — No real Tier-A dataset present in `./data`.** Only synthetic stand-ins "
            "or unverified files exist. Download Kaggle IoT or ETTm1 via `scripts/fetch_data.py` "
            "before Verifier signs the Phase 0 gate."
        )
    lines.extend(
        [
            verdict,
            "",
            "### Mandatory Claim Softening Rules (Truth Rules 6 & 7)",
            (
                "- Meter data alone cannot identify oil moisture, poor rewinding, or theft; "
                "system outputs must return `cannot_tell` and propose a safe diagnostic."
            ),
            (
                "- Failure-hazard curves and counterfactual outcomes are "
                "**SIMULATOR ASSUMPTIONS**, not field-proven utility results."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HOTSPOT Phase 0 preflight check")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=Path("results/preflight_report.json"))
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--report-path", type=Path, default=Path("docs/DATA_REPORT.md"))
    args = parser.parse_args(argv)

    versions = inspect_versions()
    lpcmci_api = inspect_lpcmci_api()
    lpcmci_smoke = run_lpcmci_smoke_test(args.seed, lpcmci_api)
    cdnod_api, cdnod_smoke = run_cdnod_smoke_test(args.seed)
    datasets = profile_data_dir(args.data_dir)

    payload: dict[str, Any] = {
        "provenance": "MEASURED",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_hash": get_git_hash(),
        "seed": args.seed,
        "python_version": sys.version.split()[0],
        "versions": versions,
        "lpcmci_api": lpcmci_api,
        "cdnod_api": cdnod_api,
        "smoke_tests": [dataclasses.asdict(lpcmci_smoke), dataclasses.asdict(cdnod_smoke)],
        "datasets": datasets,
    }

    # Print crisp human-readable summary to stdout
    print("=== HOTSPOT PHASE 0 PREFLIGHT ===")
    print(f"Python: {payload['python_version']} | Git: {payload['git_hash']} | Seed: {args.seed}")
    print("\n[1] Library Versions:")
    for pkg, info in versions.items():
        print(
            f"  - {pkg}: dist={info['dist_version']} mod={info['module_version']} "
            f"err={info['import_error']}"
        )

    print("\n[2] LPCMCI API Inspection:")
    print(f"  - __init__:   {lpcmci_api['init_signature']}")
    print(f"  - run_lpcmci: {lpcmci_api['run_lpcmci_signature']}")
    print(f"  - link_assumptions belongs in: {lpcmci_api['link_assumptions_location']}")
    print(f"  - detected edge strings: {lpcmci_api['detected_edge_strings']}")
    for snippet in lpcmci_api["link_assumptions_doc_lines"][:3]:
        print("  --- docstring excerpt ---")
        for line in snippet.splitlines()[:10]:
            print(f"    {line}")

    print("\n[3] Smoke Tests:")
    for sm in payload["smoke_tests"]:
        status = "PASS" if sm["passed"] else "FAIL"
        print(f"  - {sm['name']}: {status} | {sm['detail']} | err={sm['error']}")

    print(f"\n[4] CSV Profiles in {args.data_dir}: {len(datasets)} file(s)")
    for prof in datasets:
        if "error" in prof:
            print(f"  - {prof['file']}: ERROR {prof['error']}")
        else:
            tp = prof["time_profile"]
            print(
                f"  - {prof['file']}: rows={prof['row_count']} cols={prof['column_count']} "
                f"synthetic={prof['is_synthetic_standin']} time_col={tp.get('detected_column')} "
                f"mode_dt_s={tp.get('mode_interval_seconds')}"
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote JSON evidence: {args.out_json}")

    if args.write_report:
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        args.report_path.write_text(render_data_report_markdown(payload), encoding="utf-8")
        print(f"Wrote Markdown report: {args.report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
