"""Run Phase 5 decision validation on HiddenWorld and save results/decide_validation.json."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

from engine.bench.decide_eval import evaluate_decisions_on_world


def _git_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
            or "uncommitted"
        )
    except Exception:
        return "uncommitted"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Phase 5 Decision Engine on HiddenWorld")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-transformers", type=int, default=24)
    parser.add_argument("--n-days", type=int, default=30)
    parser.add_argument("--out-json", type=Path, default=Path("results/decide_validation.json"))
    args = parser.parse_args(argv)

    rep = evaluate_decisions_on_world(
        seed=args.seed,
        n_transformers=args.n_transformers,
        n_days=args.n_days,
    )
    rep["generated_utc"] = dt.datetime.now(dt.UTC).isoformat()
    rep["git_hash"] = _git_hash()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print("=== PHASE 5 DECISION VALIDATION ===")
    print(
        f"Mean true fail prob: {rep['mean_baseline_true_fail_prob']:.5f} -> "
        f"{rep['mean_recommended_true_fail_prob']:.5f} "
        f"(reduction: {rep['mean_true_risk_reduction']:+.5f})"
    )
    print(
        f"Mean peak hot-spot: {rep['mean_baseline_peak_hotspot_c']:.2f} C -> "
        f"{rep['mean_recommended_peak_hotspot_c']:.2f} C"
    )
    print(
        f"Validated frozen contracts: {rep['contracts_validated_ladders']} ladders, "
        f"{rep['contracts_validated_probes']} probes | Saved: {args.out_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
