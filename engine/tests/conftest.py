"""Pytest configuration: disable default telemetry file writes unless explicitly overridden."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _disable_default_telemetry_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from writing to committed results/telemetry.jsonl."""
    monkeypatch.setenv("HOTSPOT_TELEMETRY_PATH", "")
