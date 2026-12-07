"""Measure all 3 AI-Track LLM scenarios on DT-SCEN-SHAP and refresh docs/AI_TRACK_FORM.md."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from engine.llm import (
    LLMClient,
    explain_recommendation,
    generate_work_order_en,
    generate_work_order_hi,
)
from engine.telemetry import read_telemetry_records
from scripts.make_form import render_ai_track_form

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dt_scen_shap_decision() -> dict[str, Any]:
    fixture_path = REPO_ROOT / "contracts" / "fixtures" / "InterventionLadder.fixture.json"
    decision = json.loads(fixture_path.read_text(encoding="utf-8"))
    decision.setdefault("target_phase", "R")
    decision.setdefault("target_shift_amps", 20.0)
    decision.setdefault("window_hours", [13, 23])
    return decision


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure 3 LLM scenarios and refresh AI_TRACK_FORM"
    )
    parser.add_argument(
        "--telemetry",
        type=Path,
        default=REPO_ROOT / "results" / "telemetry.jsonl",
    )
    parser.add_argument(
        "--out-form",
        type=Path,
        default=REPO_ROOT / "docs" / "AI_TRACK_FORM.md",
    )
    args = parser.parse_args(argv)

    os.environ["HOTSPOT_TELEMETRY_PATH"] = str(args.telemetry)
    client = LLMClient()
    decision = _load_dt_scen_shap_decision()
    dt_id = str(decision.get("dt_id", "DT-SCEN-SHAP"))

    print(
        f"Provider={client.config.provider} | Model={client.config.model_id} | "
        f"Telemetry={args.telemetry}"
    )

    before_len = len(read_telemetry_records(args.telemetry))

    explanation, guard_exp = explain_recommendation(decision, client=client)
    en_lines, guard_en = generate_work_order_en(decision, dt_id=dt_id, client=client)
    hi_lines, guard_hi = generate_work_order_hi(decision, dt_id=dt_id, client=client)

    after_rows = read_telemetry_records(args.telemetry)[before_len:]
    by_fn = {str(r["function"]).rsplit(".", 1)[-1]: r for r in after_rows}

    scenarios = [
        ("explain_recommendation", guard_exp, explanation),
        ("generate_work_order_en", guard_en, " / ".join(en_lines)),
        ("generate_work_order_hi", guard_hi, " / ".join(hi_lines)),
    ]
    for fn_name, guard_res, preview in scenarios:
        rec = by_fn.get(fn_name, {})
        print(
            f"  [{fn_name}] model={rec.get('model_id')} | "
            f"tokens=({rec.get('tokens_in')}, {rec.get('tokens_out')}) | "
            f"guard_passed={guard_res.passed} | guard_fallback={guard_res.used_fallback}"
        )
        print(f"    -> {preview}")

    md = render_ai_track_form(
        results_dir=REPO_ROOT / "results",
        telemetry_path=args.telemetry,
        data_report_path=REPO_ROOT / "docs" / "DATA_REPORT.md",
    )
    args.out_form.parent.mkdir(parents=True, exist_ok=True)
    args.out_form.write_text(md, encoding="utf-8")
    print(f"Refreshed {args.out_form}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
