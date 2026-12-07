"""Contract serializers validating Phase 5 outputs against frozen v1.0.0 JSON Schemas."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from engine.decide.probes import ProbePlan
from engine.decide.selector import ActionRecommendation

CONTRACT_VERSION = "1.0.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"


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


def validate_against_frozen_contract(schema_name: str, payload: dict[str, Any]) -> None:
    """Validate payload against frozen v1.0.0 JSON Schema under /contracts/schemas."""
    schema_path = SCHEMAS_DIR / f"{schema_name}.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    validator.validate(payload)


def to_intervention_ladder_contract(
    rec: ActionRecommendation,
    seed: int = 42,
    git_hash: str | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Serialize ActionRecommendation into frozen v1.0.0 InterventionLadder schema."""
    winner = rec.evaluations[0]
    options: list[dict[str, Any]] = []
    for rank, ev in enumerate(rec.evaluations, start=1):
        options.append(
            {
                "rank": rank,
                "action": ev.spec.contract_action_enum,
                "reversible": ev.spec.reversible,
                "cost_inr": round(ev.spec.cost_inr, 2),
                "crew_hours": round(ev.spec.crew_hours, 2),
                "expected_peak_hotspot_c": round(ev.peak_hotspot_ucb90_c, 2),
                "expected_failure_prob": round(ev.risk_ucb90, 6),
                "failure_risk_reduction": round(ev.risk_reduction_mean, 6),
                "risk_reduction_ci90": [
                    round(float(ev.risk_reduction_ci90[0]), 6),
                    round(float(ev.risk_reduction_ci90[1]), 6),
                ],
                "rationale": (
                    f"[{ev.spec.action_id.value} | Tier {ev.spec.tier} | {ev.spec.provenance}] "
                    f"{ev.rationale}"
                ),
            }
        )

    payload: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "provenance": "SCENARIO",
        "simulator_assumption": True,
        "assumption_notice": (
            f"{rec.selection_mode}: {rec.selection_reason} {rec.assumption_notice}"
        ),
        "git_hash": git_hash or _git_hash(),
        "seed": seed,
        "dt_id": rec.dt_id,
        "recommended_action": winner.spec.contract_action_enum,
        "options": options,
    }
    if validate:
        validate_against_frozen_contract("InterventionLadder", payload)
    return payload


def to_probe_proposal_contract(
    plan: ProbePlan,
    seed: int = 42,
    git_hash: str | None = None,
    validate: bool = True,
) -> dict[str, Any] | None:
    """Serialize a positive ProbePlan into frozen v1.0.0 ProbeProposal schema."""
    if not plan.propose_probe or plan.selected_probe is None:
        return None
    chosen = plan.selected_probe
    competing = [
        f"{h.value} -> prefers {act.value}"
        for h, act in plan.best_action_by_plausible_hypothesis.items()
    ]
    if len(competing) < 2:
        competing = [f"{name} hypothesis" for name in chosen.spec.separates[:2]]

    rule_parts = [
        (
            f"If {b.outcome} (p={b.outcome_probability:.2f}) -> "
            f"execute {b.recommended_action_after.value}"
        )
        for b in chosen.branches
    ]
    payload: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "provenance": "SCENARIO",
        "simulator_assumption": True,
        "git_hash": git_hash or _git_hash(),
        "seed": seed,
        "dt_id": plan.dt_id,
        "status": "cannot_tell",
        "competing_hypotheses": competing,
        "why_meter_cannot_separate": (
            f"Best action diverges across plausible hypotheses; {chosen.spec.probe_id} "
            f"yields VOI Rs {chosen.voi_inr:,.0f} vs cost Rs {chosen.spec.cost_inr:,.0f} "
            f"(hot-spot UCB {chosen.peak_hotspot_ucb_during_probe_c:.1f} C <= safety limit)."
        ),
        "proposed_probe": chosen.spec.contract_probe_enum,
        "estimated_cost_inr": round(chosen.spec.cost_inr, 2),
        "estimated_crew_hours": round(chosen.spec.crew_hours, 2),
        "decision_rule_after_probe": "; ".join(rule_parts) + ".",
    }
    if validate:
        validate_against_frozen_contract("ProbeProposal", payload)
    return payload
