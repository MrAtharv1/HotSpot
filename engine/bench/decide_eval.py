"""Benchmark-side Phase 5 decision validation against true HiddenWorld rollouts."""

from __future__ import annotations

from typing import Any

import numpy as np

from engine.causal import DiagnosticEvidence, infer_hypothesis_posterior
from engine.decide import (
    DecideActionId,
    DecisionConfig,
    allocate_fleet_greedy,
    evaluate_action_ladder,
    plan_diagnostic_probe,
    precompute_response_grids,
    to_intervention_ladder_contract,
    to_probe_proposal_contract,
)
from engine.twin import MeterInputs
from engine.world import ActionEvent, ActionSchedule, ActionType, FleetConfig, HiddenWorld


def _map_decide_action_to_world_schedule(action_id: DecideActionId) -> ActionSchedule:
    """Translate Phase 5 DecideActionId onto HiddenWorld counterfactual ActionSchedule."""
    if action_id is DecideActionId.NO_ACTION:
        return ActionSchedule()
    if action_id is DecideActionId.PARTIAL_CURTAILMENT:
        return ActionSchedule(
            events=(ActionEvent(ActionType.EMERGENCY_DERATE, start_step=0, magnitude=0.67),)
        )
    if action_id is DecideActionId.FEEDER_LOAD_TRANSFER:
        return ActionSchedule(
            events=(ActionEvent(ActionType.LOAD_TRANSFER, start_step=0, magnitude=1.0),)
        )
    if action_id is DecideActionId.PHASE_REBALANCE:
        return ActionSchedule(
            events=(ActionEvent(ActionType.PHASE_REBALANCE, start_step=0, magnitude=1.0),)
        )
    if action_id is DecideActionId.TERMINATION_FUSE_FIX:
        return ActionSchedule(
            events=(ActionEvent(ActionType.COOLING_SERVICE, start_step=0, magnitude=0.60),)
        )
    if action_id is DecideActionId.OIL_FILTRATION_DRYING:
        return ActionSchedule(
            events=(ActionEvent(ActionType.COOLING_SERVICE, start_step=0, magnitude=1.0),)
        )
    if action_id is DecideActionId.TRANSFORMER_SWAP:
        return ActionSchedule(
            events=(
                ActionEvent(ActionType.COOLING_SERVICE, start_step=0, magnitude=1.0),
                ActionEvent(ActionType.LOAD_TRANSFER, start_step=0, magnitude=1.0),
            )
        )
    raise ValueError(f"Unsupported action_id: {action_id}")


def evaluate_decisions_on_world(
    seed: int = 42,
    n_transformers: int = 24,
    n_days: int = 30,
    crew_hour_budget: float = 20.0,
) -> dict[str, Any]:
    """Evaluate Phase 5 decisions on HiddenWorld via strictly utility-observable inputs."""
    world = HiddenWorld.build(FleetConfig(n_transformers=n_transformers, n_days=n_days, seed=seed))
    dcfg = DecisionConfig(risk_threshold_tau=0.04, n_bootstrap=30, seed=seed)

    recommendations = []
    unit_reports: list[dict[str, Any]] = []
    validated_ladders: list[dict[str, Any]] = []
    validated_probes: list[dict[str, Any]] = []
    sample_grid: dict[str, Any] | None = None

    for idx, dt_id in enumerate(world.dt_ids):
        obs = world.observe(dt_id)
        meter = MeterInputs(
            timestamps_utc=obs.timestamps_utc,
            i_r_a=obs.i_r_a,
            i_y_a=obs.i_y_a,
            i_b_a=obs.i_b_a,
            i_n_a=obs.i_n_a,
            ambient_c=obs.ambient_c,
            rated_kva=obs.rated_kva,
            dt_min=obs.dt_min,
            rated_v_ll=obs.rated_v_ll,
        )
        ev = DiagnosticEvidence(
            install_year=obs.install_year,
            rated_kva=obs.rated_kva,
            i_r_a=obs.i_r_a,
            i_y_a=obs.i_y_a,
            i_b_a=obs.i_b_a,
            v_r_v=obs.v_r_v,
            v_y_v=obs.v_y_v,
            v_b_v=obs.v_b_v,
            rated_v_ll=obs.rated_v_ll,
        )
        post = infer_hypothesis_posterior(ev)
        rec = evaluate_action_ladder(dt_id=dt_id, meter_inputs=meter, posterior=post, cfg=dcfg)
        probe_plan = plan_diagnostic_probe(rec, cfg=dcfg)
        recommendations.append(rec)

        # Validate frozen v1.0.0 contracts on every recommendation
        ladder_json = to_intervention_ladder_contract(rec, seed=seed, validate=True)
        validated_ladders.append(ladder_json)
        probe_json = to_probe_proposal_contract(probe_plan, seed=seed, validate=True)
        if probe_json is not None:
            validated_probes.append(probe_json)

        if dt_id == world.scenario_dt_ids["shap_trap"]:
            sample_grid = precompute_response_grids(dt_id, meter, post, cfg=dcfg).to_dict()

        # Score true counterfactual rollout vs do-nothing
        do_nothing = world.rollout(dt_id, ActionSchedule(), seed=seed + idx)
        sched = _map_decide_action_to_world_schedule(rec.recommended_action)
        acted = world.rollout(dt_id, sched, seed=seed + idx)

        unit_reports.append(
            {
                "dt_id": dt_id,
                "recommended_action": rec.recommended_action.value,
                "selection_mode": rec.selection_mode,
                "propose_probe": probe_plan.propose_probe,
                "selected_probe": probe_plan.selected_probe.spec.probe_id
                if probe_plan.selected_probe
                else None,
                "baseline_true_fail_prob": do_nothing.failure_probability,
                "acted_true_fail_prob": acted.failure_probability,
                "true_risk_reduction": round(
                    do_nothing.failure_probability - acted.failure_probability, 6
                ),
                "baseline_peak_hotspot_c": do_nothing.peak_hotspot_c,
                "acted_peak_hotspot_c": acted.peak_hotspot_c,
            }
        )

    alloc = allocate_fleet_greedy(recommendations, crew_hour_budget=crew_hour_budget)
    mean_base_risk = float(np.mean([u["baseline_true_fail_prob"] for u in unit_reports]))
    mean_acted_risk = float(np.mean([u["acted_true_fail_prob"] for u in unit_reports]))
    mean_base_hot = float(np.mean([u["baseline_peak_hotspot_c"] for u in unit_reports]))
    mean_acted_hot = float(np.mean([u["acted_peak_hotspot_c"] for u in unit_reports]))

    return {
        "provenance": "MEASURED",
        "simulator_assumption": True,
        "seed": seed,
        "n_transformers": n_transformers,
        "n_days": n_days,
        "mean_baseline_true_fail_prob": round(mean_base_risk, 6),
        "mean_recommended_true_fail_prob": round(mean_acted_risk, 6),
        "mean_true_risk_reduction": round(mean_base_risk - mean_acted_risk, 6),
        "mean_baseline_peak_hotspot_c": round(mean_base_hot, 2),
        "mean_recommended_peak_hotspot_c": round(mean_acted_hot, 2),
        "contracts_validated_ladders": len(validated_ladders),
        "contracts_validated_probes": len(validated_probes),
        "fleet_allocation_summary": {
            "crew_hour_budget": alloc.crew_hour_budget,
            "crew_hours_used": alloc.crew_hours_used,
            "total_cost_inr": alloc.total_cost_inr,
            "expected_failures_prevented": alloc.expected_failures_prevented,
            "n_units_dispatched": len(alloc.assignments),
        },
        "unit_reports": unit_reports,
        "sample_response_grid_shap_trap": sample_grid,
    }
