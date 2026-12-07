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
