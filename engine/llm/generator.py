"""Text-only work order, explanation, and unverified-log extractor (zero causal authority)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import re
from typing import Any

from engine.decide.contracts import validate_against_frozen_contract
from engine.llm.client import LLMClient
from engine.llm.guard import NumberGuardResult, verify_numbers_against_source
from engine.telemetry import traced

HINDI_REVIEW_STATUS = "PENDING_NATIVE_SPEAKER_REVIEW"
CONTRACT_VERSION = "1.0.0"

_VALID_WORKORDER_ACTIONS = frozenset(
    {
        "phase_rebalance",
        "load_transfer",
        "cooling_service",
        "emergency_derate",
        "probe_oil_moisture",
        "probe_ct_clamp",
        "probe_ir_thermography",
    }
)


@dataclasses.dataclass(frozen=True)
class WorkOrderBundle:
    """Generated bilingual work order + Number-Guard metadata + v1.0.0 WorkOrder payload."""

    dt_id: str
    work_order: dict[str, Any]
    english_lines: tuple[str, str, str]
    hindi_lines: tuple[str, str, str]
    explanation: str
    hindi_review_status: str
    guard_english: NumberGuardResult
    guard_hindi: NumberGuardResult
    guard_explanation: NumberGuardResult


def _extract_decision_fields(decision_json: dict[str, Any], dt_id: str) -> dict[str, Any]:
    """Pull canonical action fields cleanly from InterventionLadder / Probe / summary JSON."""
    options = decision_json.get("options", [])
    rec_action = str(decision_json.get("recommended_action", "phase_rebalance"))
    selected_opt: dict[str, Any] = options[0] if options else {}

    if rec_action not in _VALID_WORKORDER_ACTIONS:
        non_noop = [o for o in options if o.get("action") in _VALID_WORKORDER_ACTIONS]
        if non_noop:
            selected_opt = non_noop[0]
            action_type = str(selected_opt["action"])
            priority = "routine"
        else:
            action_type = "emergency_derate"
            priority = "routine"
    else:
        action_type = rec_action
        risk_prob = float(selected_opt.get("expected_failure_prob", 0.0))
        if action_type.startswith("probe_"):
            priority = "diagnostic_probe"
        elif risk_prob >= 0.04:
            priority = "urgent"
        else:
            priority = "elevated"

    cost_inr = float(selected_opt.get("cost_inr", decision_json.get("estimated_cost_inr", 0.0)))
    crew_hours = float(
        selected_opt.get("crew_hours", decision_json.get("estimated_crew_hours", 1.0))
    )
    peak_hot = float(
        selected_opt.get("expected_peak_hotspot_c", decision_json.get("peak_hotspot_c", 95.0))
    )
    fail_prob = float(selected_opt.get("expected_failure_prob", 0.0))
    risk_red = float(selected_opt.get("failure_risk_reduction", 0.0))
    reversible = bool(selected_opt.get("reversible", True))

    phase = str(decision_json.get("target_phase", "R"))
    target_amps = float(
        decision_json.get("target_shift_amps", decision_json.get("target_amps", 20.0))
    )
    win_hours = decision_json.get("window_hours", [13, 23])
    start_h = (
        int(win_hours[0]) if isinstance(win_hours, (list, tuple)) and len(win_hours) >= 2 else 13
    )
    end_h = (
        int(win_hours[1]) if isinstance(win_hours, (list, tuple)) and len(win_hours) >= 2 else 23
    )

    # Build grounded source dict so every number cited in templates/LLM exists in source JSON
    grounded = dict(decision_json)
    grounded.update(
        {
            "dt_id": dt_id,
            "action_type": action_type,
            "estimated_cost_inr": cost_inr,
            "estimated_crew_hours": crew_hours,
            "expected_peak_hotspot_c": peak_hot,
            "expected_failure_prob": fail_prob,
            "failure_risk_reduction": risk_red,
            "target_phase": phase,
            "target_shift_amps": target_amps,
            "window_hours": [start_h, end_h],
        }
    )
    return {
        "dt_id": dt_id,
        "action_type": action_type,
        "priority": priority,
        "reversible": reversible,
        "cost_inr": cost_inr,
        "crew_hours": crew_hours,
        "peak_hot": peak_hot,
        "fail_prob": fail_prob,
        "risk_red": risk_red,
        "phase": phase,
        "target_amps": target_amps,
        "start_h": start_h,
        "end_h": end_h,
        "grounded_source": grounded,
        "claim_id": str(
            decision_json.get("claim_id", "bench_headline_p4_vs_p2_failures_prevented")
        ),
    }


_HINDI_ACTION_LABELS: dict[str, str] = {
    "phase_rebalance": "फेज री-बैलेंसिंग (R/Y/B लोड संतुलन)",
    "load_transfer": "फीडर लोड ट्रांसफर",
    "emergency_derate": "पीक लोड कटौती",
    "cooling_service": "रेडिएटर/कूलिंग सर्विस",
    "probe_oil_moisture": "ऑयल नमी (BDV) जांच",
    "probe_ct_clamp": "क्लैम्प मीटर (CT) जांच",
    "probe_ir_thermography": "थर्मल (IR) जांच",
}


def _fmt_pct(prob: float) -> str:
    pct = prob * 100.0
    if abs(pct) <= 1e-9:
        return "0.00%"
    if abs(pct) >= 1.0:
        return f"{pct:.2f}%"
    if abs(pct) >= 0.1:
        return f"{pct:.3f}%"
    if abs(pct) >= 0.01:
        return f"{pct:.4f}%"
    return f"{pct:.5f}%"


def _template_work_order_english(f: dict[str, Any]) -> str:
    if f["action_type"] == "phase_rebalance":
        window_line = (
            f"Complete before {f['start_h']:02d}:00 peak "
            f"({f['start_h']:02d}:00-{f['end_h']:02d}:00 stress window, "
            f"{f['crew_hours']:.1f} crew-h, est. Rs {f['cost_inr']:,.0f})."
        )
    else:
        window_line = (
            f"Window {f['start_h']:02d}:00-{f['end_h']:02d}:00 "
            f"({f['crew_hours']:.1f} crew-h, est. Rs {f['cost_inr']:,.0f})."
        )
    return "\n".join(
        [
            (
                f"Pole/DT {f['dt_id']}: execute {f['action_type']} relieving "
                f"Phase {f['phase']} by {f['target_amps']:.1f} A."
            ),
            window_line,
            (
                f"Target peak hot-spot <= {f['peak_hot']:.1f} C; "
                "abort immediately if meter vs clamp diverges."
            ),
        ]
    )


def _template_work_order_hindi(f: dict[str, Any]) -> str:
    hi_action = _HINDI_ACTION_LABELS.get(f["action_type"], f["action_type"])
    if f["action_type"] == "phase_rebalance":
        window_line = (
            f"{f['start_h']:02d}:00 पीक से पहले पूरा करें "
            f"({f['start_h']:02d}:00-{f['end_h']:02d}:00 तनाव अवधि, "
            f"{f['crew_hours']:.1f} घंटे, अनुमानित लागत Rs {f['cost_inr']:,.0f})।"
        )
    else:
        window_line = (
            f"कार्य समय {f['start_h']:02d}:00-{f['end_h']:02d}:00 "
            f"({f['crew_hours']:.1f} घंटे, अनुमानित लागत Rs {f['cost_inr']:,.0f})।"
        )
    return "\n".join(
        [
            (
                f"पोल/डीटी {f['dt_id']}: Phase {f['phase']} पर "
                f"{f['target_amps']:.1f} A लोड कम करने हेतु {hi_action} करें।"
            ),
            window_line,
            (
                f"लक्षित हॉट-स्पॉट तापमान {f['peak_hot']:.1f} C के भीतर रखें; "
                "क्लैम्प रीडिंग भिन्न होने पर कार्य रोकें।"
            ),
        ]
    )


def _template_explanation(f: dict[str, Any]) -> str:
    return (
        f"Recommended action {f['action_type']} for {f['dt_id']} targets peak hot-spot "
        f"{f['peak_hot']:.1f} C and reduces rollout risk by {_fmt_pct(f['risk_red'])} "
        f"(remaining prob {_fmt_pct(f['fail_prob'])}). Estimated crew effort is "
        f"{f['crew_hours']:.1f} hours at SCENARIO cost Rs {f['cost_inr']:,.0f}."
    )


@traced("llm")
def generate_work_order_en(
    decision_json: dict[str, Any],
    dt_id: str,
    client: LLMClient | None = None,
) -> tuple[tuple[str, str, str], NumberGuardResult]:
    """Generate and Number-Guard a 3-line English lineman instruction."""
    fields = _extract_decision_fields(decision_json, dt_id)
    fallback = _template_work_order_english(fields)
    llm = client or LLMClient()
    prompt = (
        f"Write exactly 3 concise numbered lineman work-order lines in English for {dt_id} "
        f"using ONLY facts from JSON: {json.dumps(fields['grounded_source'], default=str)}"
    )
    resp = llm.complete(
        prompt=prompt,
        fallback_text=fallback,
        system_prompt="You write factual utility field instructions. Never invent any numbers.",
    )
    guard = verify_numbers_against_source(
        resp.text, fields["grounded_source"], fallback_text=fallback
    )
    raw_lines = [ln.strip() for ln in guard.text.splitlines() if ln.strip()]
    while len(raw_lines) < 3:
        raw_lines.extend([ln.strip() for ln in fallback.splitlines() if ln.strip()])
    return (raw_lines[0], raw_lines[1], raw_lines[2]), guard


@traced("llm")
def generate_work_order_hi(
    decision_json: dict[str, Any],
    dt_id: str,
    client: LLMClient | None = None,
) -> tuple[tuple[str, str, str], NumberGuardResult]:
    """Generate and Number-Guard a 3-line Hindi lineman instruction."""
    fields = _extract_decision_fields(decision_json, dt_id)
    fallback = _template_work_order_hindi(fields)
    llm = client or LLMClient()
    prompt = (
        f"Write 3 concise numbered Hindi (Devanagari, ASCII digits) lineman lines for "
        f"{dt_id} using ONLY JSON: {json.dumps(fields['grounded_source'], default=str)}"
    )
    resp = llm.complete(
        prompt=prompt,
        fallback_text=fallback,
        system_prompt="You translate utility work orders to Hindi. Never invent any numbers.",
    )
    guard = verify_numbers_against_source(
        resp.text, fields["grounded_source"], fallback_text=fallback
    )
    raw_lines = [ln.strip() for ln in guard.text.splitlines() if ln.strip()]
    while len(raw_lines) < 3:
        raw_lines.extend([ln.strip() for ln in fallback.splitlines() if ln.strip()])
    return (raw_lines[0], raw_lines[1], raw_lines[2]), guard


@traced("llm")
def explain_recommendation(
    decision_json: dict[str, Any],
    client: LLMClient | None = None,
) -> tuple[str, NumberGuardResult]:
    """Generate a concise 2-sentence explanation strictly verified by Number Guard."""
    dt_id = str(decision_json.get("dt_id", "DT-UNKNOWN"))
    fields = _extract_decision_fields(decision_json, dt_id)
    fallback = _template_explanation(fields)
    llm = client or LLMClient()
    prompt = (
        f"Summarize this transformer recommendation in exactly 2 concise sentences using ONLY "
        f"numbers present in JSON: {json.dumps(fields['grounded_source'], default=str)}"
    )
    resp = llm.complete(
        prompt=prompt,
        fallback_text=fallback,
        system_prompt="Summarize engineering decisions faithfully. Never fabricate numbers.",
    )
    guard = verify_numbers_against_source(
        resp.text, fields["grounded_source"], fallback_text=fallback
    )
    return guard.text, guard


def generate_work_order(
    decision_json: dict[str, Any],
    dt_id: str,
    client: LLMClient | None = None,
    validate_contract: bool = True,
) -> WorkOrderBundle:
    """Produce EN + HI 3-line work orders, 2-sentence explanation, and frozen v1.0.0 WorkOrder."""
    fields = _extract_decision_fields(decision_json, dt_id)
    en_lines, guard_en = generate_work_order_en(decision_json, dt_id, client=client)
    hi_lines, guard_hi = generate_work_order_hi(decision_json, dt_id, client=client)
    explanation, guard_exp = explain_recommendation(fields["grounded_source"], client=client)

    now_utc = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    clean_id_part = re.sub(r"[^A-Za-z0-9_-]", "", dt_id) or "UNIT"
    work_order_payload: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "provenance": "SCENARIO",
        "simulator_assumption": True,
        "work_order_id": f"WO-{clean_id_part}-001",
        "dt_id": dt_id,
        "created_utc": now_utc,
        "action_type": fields["action_type"],
        "priority": fields["priority"],
        "reversible": fields["reversible"],
        "estimated_cost_inr": round(fields["cost_inr"], 2),
        "estimated_crew_hours": round(fields["crew_hours"], 2),
        "field_steps": [
            f"[EN] {en_lines[0]}",
            f"[EN] {en_lines[1]}",
            f"[EN] {en_lines[2]}",
            f"[HI | {HINDI_REVIEW_STATUS}] {hi_lines[0]}",
            f"[HI | {HINDI_REVIEW_STATUS}] {hi_lines[1]}",
            f"[HI | {HINDI_REVIEW_STATUS}] {hi_lines[2]}",
        ],
        "safety_checks": [
            f"Summary: {explanation}",
            (
                "Confirm LT feeder isolation / permit-to-work before changing "
                "service taps or oil sampling."
            ),
            f"Hindi template status: {HINDI_REVIEW_STATUS}.",
        ],
        "stop_conditions": [
            (
                "Abort if clamp meter diverges from smart meter current or hot-spot "
                f"exceeds {fields['peak_hot']:.1f} C."
            ),
            (
                "Stop and request oil BDV / IR probe if physical degradation differs "
                "from meter diagnosis."
            ),
        ],
        "claim_ids": [fields["claim_id"]],
    }
    if validate_contract:
        validate_against_frozen_contract("WorkOrder", work_order_payload)

    return WorkOrderBundle(
        dt_id=dt_id,
        work_order=work_order_payload,
        english_lines=en_lines,
        hindi_lines=hi_lines,
        explanation=explanation,
        hindi_review_status=HINDI_REVIEW_STATUS,
        guard_english=guard_en,
        guard_hindi=guard_hi,
        guard_explanation=guard_exp,
    )


_COVARIATE_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "prior_local_rewind",
        re.compile(
            r"\b(rewound|rewind|rewinding|repaired\s+locally|coil\s+replaced)\b", re.IGNORECASE
        ),
        "Maintenance note mentions prior winding rewind/repair; may affect hazard.",
    ),
    (
        "oil_top_up",
        re.compile(
            r"\b(oil\s+top(?:ped)?[\s-]*up|oil\s+replenished|leakage|seepage|oil\s+level)\b",
            re.IGNORECASE,
        ),
        "Maintenance note mentions oil topping-up/seepage; verify moisture/BDV.",
    ),
    (
        "radiator_fouling_or_cleaning",
        re.compile(r"\b(radiator|fin|sludge|blocked\s+cooling|fan\s+fault)\b", re.IGNORECASE),
        "Maintenance note mentions radiator cooling hardware; verify IR thermal scan.",
    ),
    (
        "loose_bushing_or_lug",
        re.compile(r"\b(bushing|loose\s+lug|termination|sparking|burnt\s+clamp)\b", re.IGNORECASE),
        "Maintenance note mentions LV termination/bushing contact issue.",
    ),
    (
        "suspected_theft_or_bypass",
        re.compile(r"\b(theft|hooking|bypass|illegal\s+tap|tamper)\b", re.IGNORECASE),
        "Maintenance note mentions unmetered tapping/bypass.",
    ),
)


@traced("llm")
def extract_log_covariates(maintenance_text: str) -> list[dict[str, Any]]:
    """Extract candidate covariates from maintenance logs strictly tagged UNVERIFIED_PRIOR.

    NEVER modifies causal graphs or asserts causal edges directly.
    """
    candidates: list[dict[str, Any]] = []
    for name, pattern, note in _COVARIATE_PATTERNS:
        m = pattern.search(maintenance_text)
        if m:
            candidates.append(
                {
                    "covariate": name,
                    "matched_phrase": m.group(0),
                    "status": "UNVERIFIED_PRIOR",
                    "causal_authority": False,
                    "edge_created": False,
                    "note": note,
                }
            )
    return candidates
