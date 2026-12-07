"""Run Phase 4 causal discovery & identifiability validation and commit gate artifacts.

Writes:
    - results/causal_graph.json         (validated against CAUSAL_GRAPH_JSON_SCHEMA)
    - results/causal_validation.json    (P/R/F1/SHD + failure setups + probe verification)
    - docs/IDENTIFIABILITY_TABLE.md     (analytical + simulation-verified separability table)
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
from pathlib import Path

from engine.bench.causal_eval import evaluate_discovery_on_simulator
from engine.causal import analytical_identifiability_table, validate_causal_graph_dict


def render_identifiability_markdown(
    probe_checks: list[dict[str, object]], git_hash: str, seed: int
) -> str:
    rows = analytical_identifiability_table()
    lines = [
        "# HOTSPOT (`CausalTwin`) — Hypothesis Identifiability Table",
        "",
        (
            "- **Provenance:** Analytical physics derivation + `MEASURED` simulation "
            f"verification (`git={git_hash}`, `seed={seed}`)"
        ),
        (
            "- **Rule (Truth Rule 7):** Meter data cannot identify internal moisture, "
            "bad rewinding, or theft. Whenever two active hypotheses share identical likelihood "
            "on available channels, `engine/causal/hypotheses.py` returns `status = CANNOT_TELL` "
            "and proposes the cheapest separating field probe."
        ),
        "",
        "## 1. Analytical Separability Matrix",
        "",
        (
            "| Hypothesis Pair | Meter Only (V, I, I_n, Ambient) | With Oil Temp / "
            "Thermal Residual | Cheapest Separating Probe | Probe Cost (SCENARIO INR) | "
            "Physical Reason |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        pair_str = f"`{r.pair[0].value}` vs `{r.pair[1].value}`"
        lines.append(
            f"| {pair_str} | **{r.meter_only}** | **{r.with_thermal_residual}** | "
            f"`{r.separating_probe}` | Rs {r.probe_cost_inr:,.0f} | {r.physical_mechanism} |"
        )

    lines.extend(
        [
            "",
            "## 2. Simulation Verification on Phase 2 Canonical Scenarios",
            "",
            (
                "| Scenario | True Hypothesis | Meter-Only Status | Meter-Only P(True) | "
                "Proposed Probe | Probe Executed | Post-Probe P(True) | Post-Probe MAP |"
            ),
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for c in probe_checks:
        ap = c["after_probe"]
        if isinstance(ap, dict):
            p_exec = f"`{ap['probe_executed']}`"
            p_after = f"{ap['p_true_hypothesis_after']:.3f}"
            map_after = f"`{ap['map_hypothesis_after']}`"
        else:
            p_exec, p_after, map_after = "-", "-", "-"
        lines.append(
            f"| `{c['scenario_id']}` | `{c['true_hypothesis']}` | `{c['meter_only_status']}` | "
            f"{c['meter_only_p_true']:.3f} | `{c['meter_only_recommended_probe']}` | "
            f"{p_exec} | {p_after} | {map_after} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Phase 4 Causal Layer on simulator")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=15)
    parser.add_argument("--out-graph", type=Path, default=Path("results/causal_graph.json"))
    parser.add_argument("--out-val", type=Path, default=Path("results/causal_validation.json"))
    parser.add_argument("--out-table", type=Path, default=Path("docs/IDENTIFIABILITY_TABLE.md"))
    args = parser.parse_args(argv)

    graph, metrics_list, probe_checks = evaluate_discovery_on_simulator(
        seed=args.seed,
        n_bootstrap=args.n_bootstrap,
    )
    graph_dict = graph.to_dict()
    validate_causal_graph_dict(graph_dict)

    validation_payload = {
        "provenance": "MEASURED",
        "simulator_assumption": True,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_hash": graph.git_hash,
        "seed": args.seed,
        "method_used": graph.method_used,
        "fallback_triggered": graph.fallback_triggered,
        "fallback_reason": graph.fallback_reason,
        "regime_invariance": graph_dict["regime_invariance"],
        "edge_recovery_benchmarks": [dataclasses.asdict(m) for m in metrics_list],
        "failure_setups_summary": [
            dataclasses.asdict(m)
            for m in metrics_list
            if m.setup_id.startswith("failure_") or "moisture" in m.setup_id
        ],
        "identifiability_simulation_checks": probe_checks,
    }

    args.out_graph.parent.mkdir(parents=True, exist_ok=True)
    args.out_graph.write_text(json.dumps(graph_dict, indent=2) + "\n", encoding="utf-8")
    args.out_val.write_text(json.dumps(validation_payload, indent=2) + "\n", encoding="utf-8")
    args.out_table.parent.mkdir(parents=True, exist_ok=True)
    args.out_table.write_text(
        render_identifiability_markdown(probe_checks, git_hash=graph.git_hash, seed=args.seed),
        encoding="utf-8",
    )

    print("=== PHASE 4 CAUSAL LAYER VALIDATION ===")
    print(
        f"Method: {graph.method_used} | Fallback: {graph.fallback_triggered} | "
        f"Chow p={graph.regime_invariance.chow_p_value}"
    )
    for m in metrics_list:
        print(
            f"  {m.setup_id:36s} | P={m.precision:.2f} R={m.recall:.2f} F1={m.f1:.2f} SHD={m.shd} "
            f"| true={list(m.true_drivers)} found={list(m.discovered_drivers)}"
        )
    print(f"Saved: {args.out_graph}, {args.out_val}, {args.out_table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
