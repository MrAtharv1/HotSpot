"""Unit tests for Phase 0 preflight CSV profiler and synthetic stand-in detection."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd


def _load_preflight_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "preflight.py"
    spec = importlib.util.spec_from_file_location("preflight", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_profile_csv_detects_time_column_without_name_matching(tmp_path: Path) -> None:
    preflight = _load_preflight_module()
    csv_file = tmp_path / "sample_real.csv"
    ts = pd.date_range("2025-01-01 00:00:00", periods=10, freq="15min")
    pd.DataFrame(
        {
            "col_a": [10.0, 20.0, 30.0, None, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0],
            "obscure_field": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "flag": [0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
        }
    ).to_csv(csv_file, index=False)

    prof = preflight.profile_csv(csv_file)
    assert prof["row_count"] == 10
    assert prof["is_synthetic_standin"] is False
    assert prof["time_profile"]["detected_column"] == "obscure_field"
    assert prof["time_profile"]["mode_interval_seconds"] == 900.0
    assert prof["missing_pct"]["col_a"] == 10.0
    assert prof["numeric_summary"]["col_a"] == {"min": 10.0, "median": 60.0, "max": 100.0}


def test_profile_csv_flags_synthetic_standin(tmp_path: Path) -> None:
    preflight = _load_preflight_module()
    csv_file = tmp_path / "kaggle_iot_SYNTHETIC.csv"
    pd.DataFrame({"x": [1, 2, 3]}).to_csv(csv_file, index=False)

    prof = preflight.profile_csv(csv_file)
    assert prof["is_synthetic_standin"] is True
