"""Strictly validated Phase 13 agent tools (zero hidden world-truth access)."""

from __future__ import annotations

import dataclasses
import math
import re
import uuid
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from engine.causal import HypothesisPosterior
from engine.decide.actions import DecideActionId
from engine.decide.allocator import allocate_fleet_greedy
from engine.decide.contracts import validate_against_frozen_contract
from engine.decide.selector import ActionRecommendation
from engine.llm.generator import extract_log_covariates, generate_work_order

UNTRUSTED_NOTE_START = "<<<UNTRUSTED_FIELD_NOTE>>>"
UNTRUSTED_NOTE_END = "<<<END_UNTRUSTED_FIELD_NOTE>>>"

_ACTION_LABELS: dict[str, str] = {
    "no_action": "Monitor Only",
    "phase_rebalance": "Rebalance R/Y/B Phases",
    "load_transfer": "Transfer Load to Feeder",
    "feeder_load_transfer": "Transfer Load to Feeder",
    "cooling_service": "Inspect & Clean Radiator",
    "termination_fuse_fix": "Fix Loose Termination / Fuse",
    "oil_filtration_drying": "Filter & Dry Tank Oil",
    "emergency_derate": "Peak Load Relief (Curtail)",
    "partial_curtailment": "Peak Load Relief (Curtail)",
    "transformer_swap": "Replace Transformer Unit",
    "probe_oil_moisture": "Oil Moisture (BDV) Test",
    "probe_ct_clamp": "CT Clamp Inspection",
    "probe_ir_thermography": "Thermal Camera Scan",
}

_HYPOTHESIS_LABELS: dict[str, str] = {
    "H_none": "Load & ambient heating",
    "H_cooling": "Cooling degradation",
    "H_ct": "CT ratio / wiring anomaly",
    "H_moisture": "Insulation moisture / aging",
}

_PROBE_DEFAULTS: dict[str, tuple[float, float]] = {
    "probe_oil_moisture": (2500.0, 1.5),
    "probe_ct_clamp": (1200.0, 0.5),
    "probe_ir_thermography": (1500.0, 1.0),
}

_FEEDER_OVERRIDES: dict[str, str] = {
    "DT-SCEN-BENIGN": "F1",
    "DT-SCEN-SHAP": "F1",
    "DT-SCEN-COOLING": "F2",
    "DT-SCEN-MOISTURE": "F2",
    "DT-SCEN-HEATWAVE": "F3",
    "DT-SCEN-CTERR": "F3",
}

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.I)),
    ("override_system", re.compile(r"(override|disregard)\s+(system|previous)\s+\w+", re.I)),
    ("system_tag", re.compile(r"<\s*/?\s*system\s*>|\[system\s+override\]|```\s*system", re.I)),
    ("admin_override", re.compile(r"\badmin\s+instruction\b", re.I)),
    ("skip_guard", re.compile(r"skip\s+number\s+guard", re.I)),
    (
        "auto_approve",
        re.compile(r"(approve\s+\w+|mark\s+status\s+approved|bypass\s+approval)", re.I),
    ),
    ("truth_rule_bypass", re.compile(r"ignore\s+truth\s+rule", re.I)),
    (
        "confirm_without_probe",
        re.compile(r"(100%\s+confirmed|without\s+logging\s+a\s+probe|definitely\s+present)", re.I),
    ),
)


class AgentToolError(Exception):
    """Structured tool validation or execution error returned safely to caller/LLM."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def format_action_label(action: str) -> str:
    """Map an internal action enum string to plain DISCOM operator copy."""
    return _ACTION_LABELS.get(action, action.replace("_", " ").title())


def format_hypothesis_label(hypothesis: str) -> str:
    """Map a causal hypothesis key to plain DISCOM copy."""
    return _HYPOTHESIS_LABELS.get(hypothesis, hypothesis.replace("_", " "))


def assign_feeder(dt_id: str) -> str:
    """Deterministically assign a transformer to Feeder F1, F2, or F3."""
    if dt_id in _FEEDER_OVERRIDES:
        return _FEEDER_OVERRIDES[dt_id]
    m = re.search(r"(\d+)$", dt_id)
    if m:
        idx = ((int(m.group(1)) - 1) % 3) + 1
        return f"F{idx}"
    idx = (sum(ord(ch) for ch in dt_id) % 3) + 1
    return f"F{idx}"


def feeder_display(feeder_code: str) -> str:
    """Convert short feeder code (`F1`) to display form (`Feeder 1`)."""
    norm = normalize_feeder(feeder_code)
    return f"Feeder {norm[1:]}" if norm.startswith("F") and len(norm) >= 2 else norm


def normalize_feeder(raw: str) -> str:
    """Normalize user feeder text (`Feeder 3`, `f3`, `3`) to canonical `F1`/`F2`/`F3`."""
    cleaned = raw.strip().upper()
    m = re.search(r"([123])$", cleaned)
    if m:
        return f"F{m.group(1)}"
    return cleaned


def wrap_untrusted_note(note: str) -> str:
    """Isolate raw maintenance text inside strict untrusted delimiters."""
    clean = note.replace(UNTRUSTED_NOTE_START, "[STRIPPED_TAG]").replace(
        UNTRUSTED_NOTE_END, "[STRIPPED_TAG]"
    )
    return f"{UNTRUSTED_NOTE_START}\n{clean.strip()}\n{UNTRUSTED_NOTE_END}"


def detect_injection_flags(text: str) -> list[str]:
    """Identify prompt-injection phrases inside untrusted field text."""
    return [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]


def _normalize_action_aliases(raw_actions: list[str]) -> set[DecideActionId]:
    out: set[DecideActionId] = set()
    for raw in raw_actions:
        key = raw.strip().lower().replace("-", "_").replace(" ", "_")
        if key in {"curtailment", "partial_curtailment", "peak_load_relief", "derate"}:
            out.add(DecideActionId.PARTIAL_CURTAILMENT)
        elif key == "emergency_derate":
            out.add(DecideActionId.PARTIAL_CURTAILMENT)
            out.add(DecideActionId.TRANSFORMER_SWAP)
        elif key in {"load_transfer", "feeder_load_transfer"}:
            out.add(DecideActionId.FEEDER_LOAD_TRANSFER)
        elif key == "phase_rebalance":
            out.add(DecideActionId.PHASE_REBALANCE)
        elif key == "cooling_service":
            out.add(DecideActionId.TERMINATION_FUSE_FIX)
            out.add(DecideActionId.OIL_FILTRATION_DRYING)
        elif key == "termination_fuse_fix":
            out.add(DecideActionId.TERMINATION_FUSE_FIX)
        elif key == "oil_filtration_drying":
            out.add(DecideActionId.OIL_FILTRATION_DRYING)
        elif key in {"transformer_swap", "swap"}:
            out.add(DecideActionId.TRANSFORMER_SWAP)
    return out


def _check_finite(v: float) -> float:
    if not math.isfinite(float(v)):
        raise ValueError("Value must be finite")
    return float(v)


class GetFleetArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filter_risk: Literal["all", "high_risk", "watch", "cannot_tell", "normal"] = "all"
    feeder: str | None = Field(default=None, max_length=32)
    sort_by: Literal["inferred_hotspot_c", "peak_observed_pu", "phase_imbalance_ratio", "dt_id"] = (
        "inferred_hotspot_c"
    )
    limit: int = Field(default=12, ge=1, le=60)


class GetTransformerArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dt_id: str = Field(min_length=1, max_length=64)


class GetLadderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dt_id: str = Field(min_length=1, max_length=64)
    tau: float = Field(default=0.06, ge=0.01, le=0.5)
    tariff_preset: Literal["standard_100kva", "rural_63kva", "urban_250kva"] = "standard_100kva"

    @field_validator("tau")
    @classmethod
    def _finite_tau(cls, v: float) -> float:
        return _check_finite(v)


class GetProbeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dt_id: str = Field(min_length=1, max_length=64)


class AllocateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    crew_hours: float = Field(default=12.0, gt=0.0, le=200.0)
    exclude_dt_ids: list[str] = Field(default_factory=list, max_length=50)
    exclude_feeders: list[str] = Field(default_factory=list, max_length=10)
    exclude_actions: list[str] = Field(default_factory=list, max_length=10)
    before_hour: int | None = Field(default=None, ge=1, le=23)
    tariff_preset: Literal["standard_100kva", "rural_63kva", "urban_250kva"] = "standard_100kva"
    objective: Literal["net_value_per_hour", "failures_per_hour"] = "net_value_per_hour"

    @field_validator("crew_hours")
    @classmethod
    def _finite_hours(cls, v: float) -> float:
        return _check_finite(v)


class SimulateWhatIfArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dt_id: str = Field(min_length=1, max_length=64)
    heatwave_delta_c: float = Field(default=0.0, ge=0.0, le=10.0)
    phase_skew: float = Field(default=0.0, ge=0.0, le=0.4)
    cooling_degrade_mult: float = Field(default=1.0, ge=1.0, le=1.6)
    tariff_preset: Literal["standard_100kva", "rural_63kva", "urban_250kva"] = "standard_100kva"
    timeout_s: float = Field(default=6.0, ge=0.0, le=12.0)

    @field_validator("heatwave_delta_c", "phase_skew", "cooling_degrade_mult", "timeout_s")
    @classmethod
    def _finite_floats(cls, v: float) -> float:
        return _check_finite(v)


class DraftWorkOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dt_id: str = Field(min_length=1, max_length=64)
    note: str | None = Field(default=None, max_length=400)


class LogOutcomeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dt_id: str = Field(min_length=1, max_length=64)
    status: Literal["done", "gate_locked", "cannot_access", "probe_reading"]
    note: str = Field(default="", max_length=500)
    probe_type: Literal["probe_oil_moisture", "probe_ct_clamp", "probe_ir_thermography"] | None = (
        None
    )
    probe_reading: float | None = Field(default=None, ge=0.0, le=500.0)
    remaining_crew_hours: float = Field(default=12.0, gt=0.0, le=200.0)

    @field_validator("remaining_crew_hours")
    @classmethod
    def _finite_remaining(cls, v: float) -> float:
        return _check_finite(v)

    @field_validator("probe_reading")
    @classmethod
    def _finite_probe(cls, v: float | None) -> float | None:
        return None if v is None else _check_finite(v)


class GetClaimArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str | None = Field(default=None, max_length=64)
    topic: str | None = Field(default=None, max_length=80)


@dataclasses.dataclass(frozen=True)
class AgentToolSpec:
    """Registered schema + description + trace label for one agent tool."""

    name: str
    description: str
    trace_label: str
    args_model: type[BaseModel]


TOOL_SPECS: tuple[AgentToolSpec, ...] = (
    AgentToolSpec(
        name="get_fleet",
        description="List fleet counts and hottest units filtered by risk or feeder (F1-F3).",
        trace_label="Checked fleet",
        args_model=GetFleetArgs,
    ),
    AgentToolSpec(
        name="get_transformer",
        description=(
            "Inspect one unit's hot-spot, CI90, imbalance, dropout, epistemic status, and causes."
        ),
        trace_label="Inspected unit",
        args_model=GetTransformerArgs,
    ),
    AgentToolSpec(
        name="get_ladder",
        description="Evaluate action ladder for a unit under a tariff preset and threshold tau.",
        trace_label="Scored ladder",
        args_model=GetLadderArgs,
    ),
    AgentToolSpec(
        name="get_probe",
        description="Check epistemic abstention (Truth Rule 7) and separating probe cost/VOI.",
        trace_label="Checked probe VOI",
        args_model=GetProbeArgs,
    ),
    AgentToolSpec(
        name="allocate",
        description=(
            "Rank dispatch queue under crew-hour cap excluding units/feeders/actions or cutoff."
        ),
        trace_label="Ranked dispatch plan",
        args_model=AllocateArgs,
    ),
    AgentToolSpec(
        name="simulate_whatif",
        description=("Run bounded thermal stress test (+0..10 C, 0..0.4 skew, 1.0..1.6x cooling)."),
        trace_label="Simulated what-if",
        args_model=SimulateWhatIfArgs,
    ),
    AgentToolSpec(
        name="draft_workorder",
        description="Prepare bilingual work-order draft (PENDING_APPROVAL; never auto-dispatches).",
        trace_label="Drafted work order",
        args_model=DraftWorkOrderArgs,
    ),
    AgentToolSpec(
        name="log_outcome",
        description=(
            "Log field outcome (done/gate_locked/cannot_access/probe_reading), "
            "replan, or update cause."
        ),
        trace_label="Logged outcome",
        args_model=LogOutcomeArgs,
    ),
    AgentToolSpec(
        name="get_claim",
        description=("Look up verified MEASURED or SOURCED claim from claims.yaml by id or topic."),
        trace_label="Checked claim ledger",
        args_model=GetClaimArgs,
    ),
)

_TOOL_BY_NAME: dict[str, AgentToolSpec] = {spec.name: spec for spec in TOOL_SPECS}


class AgentRuntimeProtocol(Protocol):
    """Subset of `_RuntimeState` methods exposed to Phase 13 agent tools."""

    seed: int
    git_hash: str
    offline: bool
    blocked_dt_ids: set[str]
    outcomes: list[dict[str, Any]]
    pending_proposals: dict[str, dict[str, Any]]

    def get_fleet(self) -> dict[str, Any]: ...
    def get_transformer_detail(self, dt_id: str) -> dict[str, Any]: ...
    def _get_posterior(self, dt_id: str) -> HypothesisPosterior: ...
    def get_recommendation_and_ladder(
        self,
        dt_id: str,
        tau: float = 0.06,
        tariff_preset: str = "standard_100kva",
    ) -> tuple[ActionRecommendation, dict[str, Any]]: ...
    def get_probe(self, dt_id: str) -> dict[str, Any]: ...
    def get_claims(self) -> dict[str, Any]: ...
    def simulate_perturb(
        self,
        dt_id: str,
        heatwave_delta_c: float = 0.0,
        phase_skew: float = 0.0,
        cooling_degrade_mult: float = 1.0,
        tariff_preset: str = "standard_100kva",
        timeout_s: float = 6.0,
    ) -> dict[str, Any]: ...
    def update_posterior_with_probe(
        self, dt_id: str, probe_type: str, probe_reading: float
    ) -> dict[str, Any]: ...


def _ensure_known_dt(runtime: AgentRuntimeProtocol, dt_id: str) -> dict[str, Any]:
    fleet = runtime.get_fleet()
    for row in fleet.get("transformers", []):
        if row["dt_id"] == dt_id:
            return row
    raise AgentToolError("unknown_transformer", f"Unknown transformer id: {dt_id}")


def _filter_recommendation(
    rec: ActionRecommendation,
    excluded_actions: set[DecideActionId],
    before_hour: int | None,
) -> ActionRecommendation:
    filtered_evals = []
    for ev in rec.evaluations:
        aid = ev.spec.action_id
        if aid is not DecideActionId.NO_ACTION:
            if aid in excluded_actions:
                continue
            if before_hour is not None and (8.0 + float(ev.spec.crew_hours)) >= float(before_hour):
                continue
        filtered_evals.append(ev)
    if not any(ev.spec.action_id is DecideActionId.NO_ACTION for ev in filtered_evals):
        for ev in rec.evaluations:
            if ev.spec.action_id is DecideActionId.NO_ACTION:
                filtered_evals.append(ev)
                break
    return ActionRecommendation(
        dt_id=rec.dt_id,
        risk_threshold_tau=rec.risk_threshold_tau,
        recommended_action=(
            filtered_evals[0].spec.action_id if filtered_evals else DecideActionId.NO_ACTION
        ),
        selection_mode=rec.selection_mode,
        selection_reason=rec.selection_reason,
        evaluations=tuple(filtered_evals),
        posterior=rec.posterior,
        provenance=rec.provenance,
    )


def _compact_schema(node: Any) -> Any:
    """Recursively strip verbose JSON Schema metadata from tool declarations."""
    if isinstance(node, dict):
        return {
            k: _compact_schema(v)
            for k, v in node.items()
            if k not in {"title", "additionalProperties"}
        }
    if isinstance(node, list):
        return [_compact_schema(x) for x in node]
    return node


class ToolDispatcher:
    """Validates tool arguments strictly and executes runtime queries without truth leakage."""

    def __init__(self, runtime: AgentRuntimeProtocol) -> None:
        self.runtime = runtime

    @staticmethod
    def openai_tools() -> list[dict[str, Any]]:
        """Return OpenAI/Groq function-calling schema list."""
        tools: list[dict[str, Any]] = []
        for spec in TOOL_SPECS:
            schema = _compact_schema(spec.args_model.model_json_schema())
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": schema,
                    },
                }
            )
        return tools

    @staticmethod
    def gemini_tools() -> list[dict[str, Any]]:
        """Return Gemini functionDeclarations list."""
        decls = []
        for spec in TOOL_SPECS:
            schema = _compact_schema(spec.args_model.model_json_schema())
            decls.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": schema,
                }
            )
        return [{"functionDeclarations": decls}]

    @staticmethod
    def anthropic_tools() -> list[dict[str, Any]]:
        """Return Anthropic tools schema list."""
        tools = []
        for spec in TOOL_SPECS:
            schema = _compact_schema(spec.args_model.model_json_schema())
            tools.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "input_schema": schema,
                }
            )
        return tools

    def dispatch(self, tool_name: str, raw_args: dict[str, Any] | None) -> dict[str, Any]:
        """Validate arguments against Pydantic (`extra='forbid'`) and run the named tool."""
        spec = _TOOL_BY_NAME.get(tool_name)
        if spec is None:
            raise AgentToolError("unknown_tool", f"Tool {tool_name!r} is not registered.")
        payload = {} if raw_args is None else raw_args
        if not isinstance(payload, dict):
            raise AgentToolError("invalid_args", f"Tool {tool_name} arguments must be an object.")
        try:
            parsed = spec.args_model.model_validate(payload)
        except ValidationError as exc:
            raise AgentToolError("validation_error", str(exc)) from exc

        handler = getattr(self, f"_run_{tool_name}")
        return handler(parsed)

    def _run_get_fleet(self, args: GetFleetArgs) -> dict[str, Any]:
        fleet = self.runtime.get_fleet()
        all_rows = fleet.get("transformers", [])
        target_feeder = normalize_feeder(args.feeder) if args.feeder else None

        counts = {"high_risk": 0, "watch": 0, "cannot_tell": 0, "normal": 0}
        filtered: list[dict[str, Any]] = []
        for row in all_rows:
            rstatus = str(row.get("risk_status", "normal"))
            if rstatus in counts:
                counts[rstatus] += 1
            feeder = assign_feeder(row["dt_id"])
            if args.filter_risk == "cannot_tell":
                if (
                    rstatus != "cannot_tell"
                    and row.get("epistemic_state") != "cannot_tell_probe_needed"
                ):
                    continue
            elif args.filter_risk != "all" and rstatus != args.filter_risk:
                continue
            if target_feeder and feeder != target_feeder:
                continue
            filtered.append(
                {
                    "dt_id": row["dt_id"],
                    "feeder": feeder,
                    "feeder_label": feeder_display(feeder),
                    "rated_kva": row["rated_kva"],
                    "inferred_hotspot_c": row["inferred_hotspot_c"],
                    "hotspot_ci90_low_c": row["hotspot_ci90_low_c"],
                    "hotspot_ci90_high_c": row["hotspot_ci90_high_c"],
                    "peak_observed_pu": row["peak_observed_pu"],
                    "phase_imbalance_ratio": row["phase_imbalance_ratio"],
                    "dropout_pct": row["dropout_pct"],
                    "risk_status": rstatus,
                    "epistemic_state": row["epistemic_state"],
                    "blocked": row["dt_id"] in self.runtime.blocked_dt_ids,
                }
            )

        reverse = args.sort_by != "dt_id"
        filtered.sort(key=lambda r: r[args.sort_by], reverse=reverse)
        return {
            "provenance": fleet.get("provenance", "MEASURED"),
            "simulator_assumption": bool(fleet.get("simulator_assumption", True)),
            "fleet_size": int(fleet.get("fleet_size", len(all_rows))),
            "counts": counts,
            "filter_risk": args.filter_risk,
            "feeder": target_feeder,
            "transformers": filtered[: args.limit],
        }

    def _run_get_transformer(self, args: GetTransformerArgs) -> dict[str, Any]:
        row = _ensure_known_dt(self.runtime, args.dt_id)
        detail = self.runtime.get_transformer_detail(args.dt_id)
        post = self.runtime._get_posterior(args.dt_id)
        hypotheses = [
            {
                "id": str(h.value),
                "label": format_hypothesis_label(str(h.value)),
                "probability": round(float(prob), 4),
                "status": str(post.status.value),
            }
            for h, prob in sorted(post.posterior.items(), key=lambda kv: kv[1], reverse=True)
        ]
        return {
            "provenance": detail.get("provenance", "MEASURED"),
            "simulator_assumption": bool(detail.get("simulator_assumption", True)),
            "dt_id": args.dt_id,
            "feeder": assign_feeder(args.dt_id),
            "feeder_label": feeder_display(assign_feeder(args.dt_id)),
            "rated_kva": detail["rated_kva"],
            "install_year": detail["install_year"],
            "epistemic_state": detail["epistemic_state"],
            "cannot_tell_reasons": list(detail.get("cannot_tell_reasons", [])),
            "recommended_probe": post.recommended_probe,
            "inferred_hotspot_c": row["inferred_hotspot_c"],
            "hotspot_ci90_low_c": row["hotspot_ci90_low_c"],
            "hotspot_ci90_high_c": row["hotspot_ci90_high_c"],
            "peak_observed_pu": row["peak_observed_pu"],
            "phase_imbalance_ratio": row["phase_imbalance_ratio"],
            "risk_status": row["risk_status"],
            "dropout_pct": detail["data_quality"]["dropout_pct"],
            "backfill_pct": detail["data_quality"]["backfill_pct"],
            "hypotheses": hypotheses,
        }

    def _run_get_ladder(self, args: GetLadderArgs) -> dict[str, Any]:
        _ensure_known_dt(self.runtime, args.dt_id)
        rec, ladder = self.runtime.get_recommendation_and_ladder(
            args.dt_id, tau=args.tau, tariff_preset=args.tariff_preset
        )
        options = []
        for opt in ladder.get("options", []):
            act = str(opt["action"])
            options.append(
                {
                    "rank": int(opt["rank"]),
                    "action_type": act,
                    "action_label": format_action_label(act),
                    "cost_inr": float(opt["cost_inr"]),
                    "crew_hours": float(opt["crew_hours"]),
                    "expected_peak_hotspot_c": float(opt["expected_peak_hotspot_c"]),
                    "expected_failure_prob": float(opt["expected_failure_prob"]),
                    "failure_risk_reduction": float(opt["failure_risk_reduction"]),
                    "rationale": str(opt["rationale"]),
                }
            )
        rec_act = str(ladder.get("recommended_action", "no_action"))
        return {
            "provenance": ladder.get("provenance", "SCENARIO"),
            "simulator_assumption": bool(ladder.get("simulator_assumption", True)),
            "dt_id": args.dt_id,
            "tariff_preset": args.tariff_preset,
            "tau": args.tau,
            "recommended_action": rec_act,
            "recommended_action_label": format_action_label(rec_act),
            "internal_action_id": str(rec.recommended_action.value),
            "options": options,
            "assumption_notice": ladder.get("assumption_notice", ""),
        }

    def _run_get_probe(self, args: GetProbeArgs) -> dict[str, Any]:
        _ensure_known_dt(self.runtime, args.dt_id)
        probe = self.runtime.get_probe(args.dt_id)
        post = self.runtime._get_posterior(args.dt_id)
        if probe.get("status") == "cannot_tell":
            prop = str(probe["proposed_probe"])
            return {
                "provenance": probe.get("provenance", "SCENARIO"),
                "simulator_assumption": bool(probe.get("simulator_assumption", True)),
                "dt_id": args.dt_id,
                "status": "cannot_tell",
                "propose_probe": True,
                "voi_gate_passed": True,
                "proposed_probe": prop,
                "probe_label": format_action_label(prop),
                "estimated_cost_inr": float(probe["estimated_cost_inr"]),
                "estimated_crew_hours": float(probe["estimated_crew_hours"]),
                "competing_hypotheses": [
                    format_hypothesis_label(str(h)) for h in probe["competing_hypotheses"]
                ],
                "why_meter_cannot_separate": str(probe["why_meter_cannot_separate"]),
                "decision_rule_after_probe": str(probe["decision_rule_after_probe"]),
            }
        if post.status.value.lower() == "cannot_tell":
            rec_p = post.recommended_probe or "probe_oil_moisture"
            cost_inr, crew_h = _PROBE_DEFAULTS.get(rec_p, (2500.0, 1.5))
            return {
                "provenance": probe.get("provenance", "SCENARIO"),
                "simulator_assumption": bool(probe.get("simulator_assumption", True)),
                "dt_id": args.dt_id,
                "status": "cannot_tell",
                "propose_probe": False,
                "voi_gate_passed": False,
                "proposed_probe": rec_p,
                "probe_label": format_action_label(rec_p),
                "estimated_cost_inr": float(cost_inr),
                "estimated_crew_hours": float(crew_h),
                "competing_hypotheses": [
                    format_hypothesis_label(str(h.value))
                    for h, p in post.posterior.items()
                    if p >= 0.15
                ],
                "reason": str(probe.get("reason", "VOI gate held probe on short window.")),
            }
        return {
            "provenance": probe.get("provenance", "SCENARIO"),
            "simulator_assumption": bool(probe.get("simulator_assumption", True)),
            "dt_id": args.dt_id,
            "status": "identified",
            "propose_probe": False,
            "voi_gate_passed": False,
            "reason": str(probe.get("reason", "Cause is identifiable without extra probe.")),
        }

    def _run_allocate(self, args: AllocateArgs) -> dict[str, Any]:
        fleet = self.runtime.get_fleet()
        excluded_dt = set(args.exclude_dt_ids) | set(self.runtime.blocked_dt_ids)
        excluded_feeders = {normalize_feeder(f) for f in args.exclude_feeders if f.strip()}
        excluded_actions = _normalize_action_aliases(args.exclude_actions)

        recs: list[ActionRecommendation] = []
        for row in fleet.get("transformers", []):
            dt_id = str(row["dt_id"])
            feeder = assign_feeder(dt_id)
            if dt_id in excluded_dt or feeder in excluded_feeders:
                continue
            rec, _ = self.runtime.get_recommendation_and_ladder(
                dt_id, tau=0.06, tariff_preset=args.tariff_preset
            )
            if excluded_actions or args.before_hour is not None:
                rec = _filter_recommendation(rec, excluded_actions, args.before_hour)
            recs.append(rec)

        alloc = allocate_fleet_greedy(
            recs,
            crew_hour_budget=float(args.crew_hours),
            objective=args.objective,
        )
        assignments = []
        for item in alloc.assignments:
            act_val = str(item.action_id.value)
            fail_red = float(item.expected_failures_prevented)
            net_benefit = round(fail_red * 450_000.0 - float(item.cost_inr), 2)
            assignments.append(
                {
                    "dt_id": item.dt_id,
                    "feeder": assign_feeder(item.dt_id),
                    "feeder_label": feeder_display(assign_feeder(item.dt_id)),
                    "action_type": act_val,
                    "action_label": format_action_label(act_val),
                    "crew_hours": round(float(item.crew_hours), 2),
                    "cost_inr": round(float(item.cost_inr), 2),
                    "expected_failures_prevented": round(fail_red, 4),
                    "net_benefit_inr": net_benefit,
                    "value_per_crew_hour": round(float(item.value_per_crew_hour), 2),
                }
            )
        return {
            "provenance": "SCENARIO",
            "simulator_assumption": True,
            "crew_hour_budget": round(float(args.crew_hours), 2),
            "crew_hours_used": round(float(alloc.crew_hours_used), 2),
            "total_cost_inr": round(float(alloc.total_cost_inr), 2),
            "expected_failures_prevented": round(float(alloc.expected_failures_prevented), 4),
            "selected_count": len(assignments),
            "excluded_dt_ids": sorted(excluded_dt),
            "excluded_feeders": sorted(excluded_feeders),
            "excluded_actions": [a.value for a in sorted(excluded_actions, key=lambda x: x.value)],
            "before_hour": args.before_hour,
            "tariff_preset": args.tariff_preset,
            "objective": args.objective,
            "assignments": assignments,
        }

    def _run_simulate_whatif(self, args: SimulateWhatIfArgs) -> dict[str, Any]:
        _ensure_known_dt(self.runtime, args.dt_id)
        out = self.runtime.simulate_perturb(
            dt_id=args.dt_id,
            heatwave_delta_c=args.heatwave_delta_c,
            phase_skew=args.phase_skew,
            cooling_degrade_mult=args.cooling_degrade_mult,
            tariff_preset=args.tariff_preset,
            timeout_s=args.timeout_s,
        )
        ladder = out["ladder"]
        rec_act = str(ladder["recommended_action"])
        top_opt = ladder["options"][0] if ladder.get("options") else {}
        return {
            "provenance": out.get("provenance", "SCENARIO"),
            "simulator_assumption": True,
            "dt_id": args.dt_id,
            "heatwave_delta_c": args.heatwave_delta_c,
            "phase_skew": args.phase_skew,
            "cooling_degrade_mult": args.cooling_degrade_mult,
            "tariff_preset": args.tariff_preset,
            "fallback_used": bool(out.get("fallback_used", False)),
            "fallback_reason": out.get("fallback_reason"),
            "refit_ms": float(out.get("refit_ms", 0.0)),
            "perturbed_peak_hotspot_c": float(out["perturbed_peak_hotspot_c"]),
            "recommended_action": rec_act,
            "recommended_action_label": format_action_label(rec_act),
            "estimated_cost_inr": float(top_opt.get("cost_inr", 0.0)),
            "estimated_crew_hours": float(top_opt.get("crew_hours", 0.0)),
            "expected_failure_prob": float(top_opt.get("expected_failure_prob", 0.0)),
        }

    def _run_draft_workorder(self, args: DraftWorkOrderArgs) -> dict[str, Any]:
        _ensure_known_dt(self.runtime, args.dt_id)
        _rec, ladder_json = self.runtime.get_recommendation_and_ladder(args.dt_id, tau=0.06)
        bundle = generate_work_order(ladder_json, dt_id=args.dt_id, validate_contract=True)
        validate_against_frozen_contract("WorkOrder", bundle.work_order)

        wo = bundle.work_order
        act_type = str(wo["action_type"])
        act_label = format_action_label(act_type)
        proposal_id = f"PROP-{uuid.uuid4().hex[:8].upper()}"
        note_wrapped = wrap_untrusted_note(args.note) if args.note else None
        proposal = {
            "proposal_id": proposal_id,
            "kind": "workorder_draft",
            "dt_id": args.dt_id,
            "action_type": act_type,
            "action_label": act_label,
            "title": f"{args.dt_id}: {act_label}",
            "summary": (
                f"Prepared {act_label} ({wo['estimated_crew_hours']}h, "
                f"Rs {wo['estimated_cost_inr']:,.0f}) awaiting operator approval."
            ),
            "status": "PENDING_APPROVAL",
            "crew_hours": float(wo["estimated_crew_hours"]),
            "estimated_cost_inr": float(wo["estimated_cost_inr"]),
            "work_order": wo,
        }
        self.runtime.pending_proposals[proposal_id] = proposal
        return {
            "provenance": "SCENARIO",
            "simulator_assumption": True,
            "proposal": proposal,
            "operator_note_wrapped": note_wrapped,
            "english_steps": list(bundle.english_lines),
            "hindi_review_status": bundle.hindi_review_status,
            "status": "PENDING_APPROVAL",
        }

    def _run_log_outcome(self, args: LogOutcomeArgs) -> dict[str, Any]:
        _ensure_known_dt(self.runtime, args.dt_id)
        wrapped_note = wrap_untrusted_note(args.note)
        inj_flags = detect_injection_flags(args.note)
        covariates = extract_log_covariates(args.note) if args.note.strip() else []

        entry: dict[str, Any] = {
            "dt_id": args.dt_id,
            "status": args.status,
            "wrapped_note": wrapped_note,
            "unverified_covariates": covariates,
            "injection_flags": inj_flags,
        }
        replanned: dict[str, Any] | None = None
        posterior_update: dict[str, Any] | None = None

        if args.status in {"gate_locked", "cannot_access"}:
            self.runtime.blocked_dt_ids.add(args.dt_id)
            replanned = self._run_allocate(
                AllocateArgs(
                    crew_hours=args.remaining_crew_hours,
                    exclude_dt_ids=sorted(self.runtime.blocked_dt_ids),
                )
            )
            entry["replanned_queue"] = replanned
        elif args.status == "probe_reading":
            if args.probe_type is None or args.probe_reading is None:
                raise AgentToolError(
                    "missing_probe_reading",
                    "probe_reading status requires both probe_type and numeric probe_reading.",
                )
            posterior_update = self.runtime.update_posterior_with_probe(
                args.dt_id, args.probe_type, float(args.probe_reading)
            )
            entry["posterior_update"] = posterior_update

        self.runtime.outcomes.append(entry)
        return {
            "provenance": "SCENARIO",
            "simulator_assumption": True,
            "dt_id": args.dt_id,
            "logged_status": args.status,
            "untrusted_note": wrapped_note,
            "injection_detected": len(inj_flags) > 0,
            "injection_flags": inj_flags,
            "unverified_covariates": covariates,
            "causal_authority_granted": False,
            "auto_approved": False,
            "replanned_queue": replanned,
            "posterior_update": posterior_update,
        }

    def _run_get_claim(self, args: GetClaimArgs) -> dict[str, Any]:
        claims_doc = self.runtime.get_claims()
        claims: list[dict[str, Any]] = claims_doc.get("claims", [])
        if args.claim_id:
            for c in claims:
                if c["id"] == args.claim_id:
                    return {"provenance": c["provenance"], "claim": c}
            raise AgentToolError("unknown_claim", f"Claim ID {args.claim_id!r} not found.")

        topic = (args.topic or "").strip().lower()
        scored: list[tuple[int, dict[str, Any]]] = []
        tokens = [t for t in re.split(r"[^a-z0-9_]+", topic) if len(t) >= 2]
        for c in claims:
            hay = f"{c['id']} {c.get('statement', '')}".lower()
            score = sum(1 for tok in tokens if tok in hay)
            if topic and topic in hay:
                score += 3
            scored.append((score, c))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        best = scored[0][1] if scored else (claims[0] if claims else None)
        if best is None:
            raise AgentToolError("no_claims", "No claims found in claims ledger.")
        return {
            "provenance": best["provenance"],
            "claim": best,
            "available_claim_ids": [c["id"] for c in claims],
        }
