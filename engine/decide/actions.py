"""Three-tier intervention action ladder with configurable SCENARIO cost assumptions.

Provenance rule (Truth Rule 1):
    All action costs (INR), crew-hour requirements, and outage/replacement failure
    costs are labelled SCENARIO assumptions unless a verified external source is
    added to claims.yaml.
"""

from __future__ import annotations

import dataclasses
from enum import StrEnum
from typing import Any


class DecideActionId(StrEnum):
    """Full Phase 5 tiered intervention ladder."""

    NO_ACTION = "no_action"
    # Tier 0 — remote / SCADA / switching (no truck roll)
    PARTIAL_CURTAILMENT = "partial_curtailment"
    FEEDER_LOAD_TRANSFER = "feeder_load_transfer"
    # Tier 1 — micro-roll (light LT crew, fast & reversible)
    PHASE_REBALANCE = "phase_rebalance"
    TERMINATION_FUSE_FIX = "termination_fuse_fix"
    # Tier 2 — major maintenance / capital intervention
    OIL_FILTRATION_DRYING = "oil_filtration_drying"
    TRANSFORMER_SWAP = "transformer_swap"


@dataclasses.dataclass(frozen=True)
class ActionSpec:
    """Specification for one candidate intervention on the action ladder."""

    action_id: DecideActionId
    tier: int  # 0=remote, 1=micro-roll, 2=major
    label: str
    cost_inr: float
    crew_hours: float
    truck_roll: bool
    reversible: bool
    contract_action_enum: str  # Maps cleanly to frozen v1.0.0 InterventionLadder schema
    constraints: dict[str, Any]
    provenance: str = "SCENARIO"
    cost_note: str = "SCENARIO assumption (Indian DISCOM crew & material estimate; not SOURCED)."


@dataclasses.dataclass(frozen=True)
class ProbeSpec:
    """Specification for one discrete field/remote diagnostic probe."""

    probe_id: str  # "probe_curtailment_step" | "probe_ir_scan" | "probe_oil_bdv"
    label: str
    cost_inr: float
    crew_hours: float
    truck_roll: bool
    contract_probe_enum: str  # Maps cleanly to frozen v1.0.0 ProbeProposal schema
    separates: tuple[str, ...]
    outcomes: tuple[str, ...]
    provenance: str = "SCENARIO"
    cost_note: str = "SCENARIO assumption (diagnostic crew/lab test cost; not SOURCED)."


@dataclasses.dataclass(frozen=True)
class DecisionConfig:
    """Configurable costs, uncertainty settings, and safety limits for engine.decide."""

    # Utility risk threshold tau (UI slider): pick cheapest action with risk_ucb_90 <= tau
    risk_threshold_tau: float = 0.06
    # Conformal / bootstrap UCB quantile level (90% upper confidence bound)
    ucb_quantile: float = 0.90
    # Block-bootstrap ensemble size
    n_bootstrap: int = 30
    block_hours: float = 5.0
    seed: int = 42

    # Prior baseline annual failure rate used by decision engine's internal hazard proxy
    # (SIMULATOR ASSUMPTION — never reads ground truth from engine.world.truth)
    prior_annual_failure_rate: float = 0.10
    # SCENARIO cost of an unplanned DTR failure (replacement + crane + unserved energy)
    failure_cost_inr: float = 450_000.0
    # Asset lifecycle horizon & temporary Tier-0 relief window for VOI / regret loss_matrix
    planning_horizon_years: float = 4.0
    temporary_action_days: float = 30.0

    # Discrete phase-rebalancing field constraints
    consumer_step_amps: float = 10.0  # Discrete single-phase consumer drop granularity [A]
    max_rebalance_fraction: float = 0.85  # Cannot rebalance beyond 85% of excess phase delta
    max_curtailment_fraction: float = 0.30
    max_transfer_fraction: float = 0.22

    # Probe planner gating & safety limits
    plausible_hypothesis_min_prob: float = 0.12
    max_probe_hotspot_ucb_c: float = 125.0

    # SCENARIO action costs (INR) — easily overridden per DISCOM
    cost_partial_curtailment_inr: float = 2_000.0
    cost_feeder_load_transfer_inr: float = 4_500.0
    cost_phase_rebalance_inr: float = 3_500.0
    cost_termination_fuse_fix_inr: float = 5_500.0
    cost_oil_filtration_drying_inr: float = 45_000.0
    cost_transformer_swap_inr: float = 320_000.0

    # SCENARIO probe costs (INR)
    cost_probe_curtailment_step_inr: float = 800.0
    cost_probe_ir_scan_inr: float = 1_500.0
    cost_probe_oil_bdv_inr: float = 2_500.0

    def action_ladder(self) -> tuple[ActionSpec, ...]:
        """Return the complete ordered Tier 0 -> Tier 1 -> Tier 2 action ladder."""
        return (
            ActionSpec(
                action_id=DecideActionId.NO_ACTION,
                tier=0,
                label="No action (continue monitoring)",
                cost_inr=0.0,
                crew_hours=0.0,
                truck_roll=False,
                reversible=True,
                contract_action_enum="no_action",
                constraints={},
            ),
            ActionSpec(
                action_id=DecideActionId.PARTIAL_CURTAILMENT,
                tier=0,
                label="Tier 0 Remote: Partial peak load curtailment window (13:00-23:00)",
                cost_inr=self.cost_partial_curtailment_inr,
                crew_hours=0.5,
                truck_roll=False,
                reversible=True,
                contract_action_enum="emergency_derate",
                constraints={
                    "window_hours": [13, 23],
                    "default_curtailment_frac": 0.20,
                    "max_curtailment_frac": self.max_curtailment_fraction,
                },
            ),
            ActionSpec(
                action_id=DecideActionId.FEEDER_LOAD_TRANSFER,
                tier=0,
                label="Tier 0 Remote: Feeder load transfer to adjacent ring DTR",
                cost_inr=self.cost_feeder_load_transfer_inr,
                crew_hours=1.0,
                truck_roll=False,
                reversible=True,
                contract_action_enum="load_transfer",
                constraints={
                    "default_transfer_frac": self.max_transfer_fraction,
                    "max_transfer_frac": 0.25,
                },
            ),
            ActionSpec(
                action_id=DecideActionId.PHASE_REBALANCE,
                tier=1,
                label="Tier 1 Micro-roll: Phase rebalancing (discrete consumer drops)",
                cost_inr=self.cost_phase_rebalance_inr,
                crew_hours=3.0,
                truck_roll=True,
                reversible=True,
                contract_action_enum="phase_rebalance",
                constraints={
                    "consumer_step_amps": self.consumer_step_amps,
                    "max_rebalance_fraction": self.max_rebalance_fraction,
                    "min_imbalance_ratio_to_apply": 1.06,
                },
            ),
            ActionSpec(
                action_id=DecideActionId.TERMINATION_FUSE_FIX,
                tier=1,
                label="Tier 1 Micro-roll: LV termination tightening, fuse & fin cleaning",
                cost_inr=self.cost_termination_fuse_fix_inr,
                crew_hours=3.5,
                truck_roll=True,
                reversible=True,
                contract_action_enum="cooling_service",
                constraints={
                    "restores_cooling_fraction": 0.55,
                    "reduces_contact_gradient_k": 3.0,
                },
            ),
            ActionSpec(
                action_id=DecideActionId.OIL_FILTRATION_DRYING,
                tier=2,
                label="Tier 2 Major: Mobile oil filtration, dehydration & radiator flush",
                cost_inr=self.cost_oil_filtration_drying_inr,
                crew_hours=12.0,
                truck_roll=True,
                reversible=False,
                contract_action_enum="cooling_service",
                constraints={
                    "restores_cooling_fraction": 0.85,
                    "moisture_reduction_range": [0.35, 0.80],
                    "uncertainty_note": "Paper dry-out efficacy is inherently uncertain.",
                },
            ),
            ActionSpec(
                action_id=DecideActionId.TRANSFORMER_SWAP,
                tier=2,
                label="Tier 2 Major: Transformer replacement / upsize (+1 rating step)",
                cost_inr=self.cost_transformer_swap_inr,
                crew_hours=24.0,
                truck_roll=True,
                reversible=False,
                contract_action_enum="cooling_service",
                constraints={
                    "upsize_kva_factor": 1.6,
                    "resets_cooling_and_moisture": True,
                },
            ),
        )

    def probe_candidates(self) -> tuple[ProbeSpec, ...]:
        """Return discrete safe diagnostic probe candidates."""
        return (
            ProbeSpec(
                probe_id="probe_curtailment_step",
                label="15-minute controlled curtailment step (voltage/current ratio check)",
                cost_inr=self.cost_probe_curtailment_step_inr,
                crew_hours=0.5,
                truck_roll=False,
                contract_probe_enum="probe_ct_clamp",
                separates=("H_ct", "H_none", "H_cooling"),
                outcomes=("ct_ratio_nominal", "ct_ratio_miscalibrated"),
            ),
            ProbeSpec(
                probe_id="probe_ir_scan",
                label="Non-invasive IR thermography scan of tank & radiator fins",
                cost_inr=self.cost_probe_ir_scan_inr,
                crew_hours=1.0,
                truck_roll=True,
                contract_probe_enum="probe_ir_thermography",
                separates=("H_cooling", "H_none", "H_moisture"),
                outcomes=("tank_temp_nominal", "tank_temp_elevated"),
            ),
            ProbeSpec(
                probe_id="probe_oil_bdv",
                label="Oil dielectric BDV & Karl-Fischer moisture lab sample",
                cost_inr=self.cost_probe_oil_bdv_inr,
                crew_hours=1.5,
                truck_roll=True,
                contract_probe_enum="probe_oil_moisture",
                separates=("H_moisture", "H_none", "H_cooling"),
                outcomes=("oil_dry_normal", "oil_wet_elevated"),
            ),
        )


TARIFF_PRESETS: dict[str, dict[str, Any]] = {
    "rural_63kva": {
        "label": "63 kVA Rural",
        "provenance": "SCENARIO",
        "claim_ids": ("discom_cost_data_msedcl_2024", "discom_cost_data_pvvnl_2025"),
        "failure_cost_inr": 260_000.0,
        "cost_transformer_swap_inr": 170_000.0,
        "cost_oil_filtration_drying_inr": 32_000.0,
        "cost_phase_rebalance_inr": 4_500.0,
        "cost_feeder_load_transfer_inr": 6_500.0,
        "cost_partial_curtailment_inr": 1_200.0,
        "cost_probe_oil_bdv_inr": 3_000.0,
    },
    "standard_100kva": {
        "label": "100 kVA",
        "provenance": "SCENARIO",
        "claim_ids": ("contrast_rebalance_vs_swap",),
    },
    "urban_250kva": {
        "label": "250 kVA Urban",
        "provenance": "SCENARIO",
        "claim_ids": ("discom_cost_data_pvvnl_2025", "discom_cost_data_msedcl_2024"),
        "failure_cost_inr": 950_000.0,
        "cost_transformer_swap_inr": 652_000.0,
        "cost_oil_filtration_drying_inr": 68_000.0,
        "cost_phase_rebalance_inr": 3_000.0,
        "cost_feeder_load_transfer_inr": 4_000.0,
        "cost_partial_curtailment_inr": 4_500.0,
        "cost_probe_oil_bdv_inr": 2_500.0,
    },
}


def build_decision_config_for_tariff(
    tariff_preset: str = "standard_100kva",
    *,
    risk_threshold_tau: float = 0.06,
    n_bootstrap: int = 30,
    seed: int = 42,
) -> DecisionConfig:
    """Return DecisionConfig matching the chosen DISCOM rating/tariff preset.

    ``standard_100kva`` returns exact unchanged DecisionConfig defaults used by
    results/benchmark.json.
    """
    if tariff_preset not in TARIFF_PRESETS:
        raise ValueError(f"Unsupported tariff_preset {tariff_preset!r}")
    base = DecisionConfig(
        risk_threshold_tau=risk_threshold_tau,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    if tariff_preset == "standard_100kva":
        return base
    preset = TARIFF_PRESETS[tariff_preset]
    return dataclasses.replace(
        base,
        failure_cost_inr=float(preset["failure_cost_inr"]),
        cost_transformer_swap_inr=float(preset["cost_transformer_swap_inr"]),
        cost_oil_filtration_drying_inr=float(preset["cost_oil_filtration_drying_inr"]),
        cost_phase_rebalance_inr=float(preset["cost_phase_rebalance_inr"]),
        cost_feeder_load_transfer_inr=float(preset["cost_feeder_load_transfer_inr"]),
        cost_partial_curtailment_inr=float(preset["cost_partial_curtailment_inr"]),
        cost_probe_oil_bdv_inr=float(preset["cost_probe_oil_bdv_inr"]),
    )
