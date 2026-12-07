"""Unit tests for Phase 10 telemetry decorator, RSS measurement, and AI Track form generator."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.telemetry import (
    get_peak_rss_mb,
    read_telemetry_records,
    record_llm_usage,
    summarize_telemetry,
    traced,
)
from scripts.make_form import render_ai_track_form


def test_traced_invalid_stage_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid telemetry stage"):

        @traced("not_a_real_stage")
        def _bad() -> None:
            pass


def test_traced_disabled_vs_enabled_and_llm_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Disabled by default in tests via conftest.py
    t_path = tmp_path / "telemetry.jsonl"
    monkeypatch.setenv("HOTSPOT_TELEMETRY_PATH", "")

    @traced("llm")
    def _noop_llm() -> str:
        record_llm_usage(12, 8, "unit-model")
        return "ok"

    assert _noop_llm() == "ok"
    assert not t_path.exists()

    # Enabled when HOTSPOT_TELEMETRY_PATH points to a real file
    monkeypatch.setenv("HOTSPOT_TELEMETRY_PATH", str(t_path))
    assert _noop_llm() == "ok"
    rows = read_telemetry_records(t_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["stage"] == "llm"
    assert row["status"] == "ok"
    assert row["tokens_in"] == 12
    assert row["tokens_out"] == 8
    assert row["model_id"] == "unit-model"
    assert row["wall_ms"] >= 0.0
    assert row["peak_rss_mb"] > 0.0
    assert get_peak_rss_mb() > 0.0

    summary = summarize_telemetry(rows)
    assert summary["stages"]["llm"]["count"] == 1


def test_make_form_prints_not_measured_when_missing(tmp_path: Path) -> None:
    md = render_ai_track_form(
        results_dir=tmp_path / "missing_results",
        telemetry_path=tmp_path / "missing_telemetry.jsonl",
        data_report_path=tmp_path / "missing_report.md",
    )
    assert "NOT MEASURED" in md
    assert "- none" in md
    assert "- not used" in md


def test_make_form_prints_honest_zero_for_offline_template(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    t_path = tmp_path / "telemetry.jsonl"
    monkeypatch.setenv("HOTSPOT_TELEMETRY_PATH", str(t_path))
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    from engine.llm import generate_work_order

    generate_work_order(
        {
            "dt_id": "DT-SCEN-SHAP",
            "recommended_action": "phase_rebalance",
            "target_phase": "R",
            "target_shift_amps": 20.0,
            "window_hours": [13, 23],
            "options": [
                {
                    "action": "phase_rebalance",
                    "reversible": True,
                    "cost_inr": 3500.0,
                    "crew_hours": 3.0,
                    "expected_peak_hotspot_c": 95.7,
                    "expected_failure_prob": 0.001,
                    "failure_risk_reduction": 0.12,
                }
            ],
        },
        dt_id="DT-SCEN-SHAP",
        validate_contract=False,
    )
    md = render_ai_track_form(
        results_dir=tmp_path / "missing_results",
        telemetry_path=t_path,
        data_report_path=tmp_path / "missing_report.md",
    )
    assert "0 (offline template; live LLM NOT MEASURED)" in md


def test_make_form_never_averages_offline_zeros_with_live_llm_tokens(tmp_path: Path) -> None:
    import json

    t_path = tmp_path / "mixed_telemetry.jsonl"
    spans = [
        {
            "timestamp_utc": "2026-12-08T00:00:00Z",
            "stage": "llm",
            "function": "engine.llm.generator.explain_recommendation",
            "wall_ms": 0.4,
            "peak_rss_mb": 120.0,
            "tokens_in": 0,
            "tokens_out": 0,
            "model_id": "offline-template-v1",
            "status": "ok",
        },
        {
            "timestamp_utc": "2026-12-08T00:00:01Z",
            "stage": "llm",
            "function": "engine.llm.generator.explain_recommendation",
            "wall_ms": 0.6,
            "peak_rss_mb": 120.0,
            "tokens_in": 0,
            "tokens_out": 0,
            "model_id": "offline-template-v1",
            "status": "ok",
        },
        {
            "timestamp_utc": "2026-12-08T00:00:02Z",
            "stage": "llm",
            "function": "engine.llm.generator.explain_recommendation",
            "wall_ms": 210.0,
            "peak_rss_mb": 125.0,
            "tokens_in": 180,
            "tokens_out": 42,
            "model_id": "llama-3.3-70b-versatile",
            "status": "ok",
        },
    ]
    t_path.write_text("\n".join(json.dumps(s) for s in spans) + "\n", encoding="utf-8")
    md = render_ai_track_form(
        results_dir=tmp_path / "missing_results",
        telemetry_path=t_path,
        data_report_path=tmp_path / "missing_report.md",
    )
    expected_row = (
        "| Explain an alert | `explain_recommendation` | 1 | 180.0 | 42.0 | "
        "`llama-3.3-70b-versatile` | 210.000 |"
    )
    assert expected_row in md
    assert "Offline Fallback Baseline" in md
    assert "| 60.0 |" not in md
