"""Phase 5 verification tests for engine.decide."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from engine.bench.decide_eval import evaluate_decisions_on_world
from engine.causal import EpistemicStatus, Hypothesis, HypothesisPosterior
from engine.decide import (
    DecideActionId,
    DecisionConfig,
    allocate_fleet_brute_force,
    allocate_fleet_greedy,
    apply_discrete_phase_rebalance,
    evaluate_action_ladder,
    plan_diagnostic_probe,
    precompute_response_grids,
    to_intervention_ladder_contract,
    to_probe_proposal_contract,
)
from engine.physics import rated_lv_current_amps
from engine.twin import MeterInputs


def _make_meter_window(
    n_days: int = 5,
    peak_pu: float = 1.15,
    phase_shares: tuple[float, float, float] = (0.52, 0.25, 0.23),
    ambient_peak_c: float = 43.0,
    rated_kva: float = 100.0,
) -> MeterInputs:
    n_steps = n_days * 96
    ts = pd.date_range("2025-05-10 00:00:00", periods=n_steps, freq="15min").to_numpy(
        dtype="datetime64[ns]"
    )
    hours = np.arange(n_steps, dtype=np.float64) * 0.25
    amb = (ambient_peak_c - 6.0) + 6.0 * np.sin((hours % 24.0 - 9.0) * math.pi / 12.0)

    i_rated = float(rated_lv_current_amps(rated_kva, 415.0))
    diurnal = 0.55 + 0.45 * np.exp(-0.5 * ((hours % 24.0 - 20.0) / 3.0) ** 2)
    s = np.asarray(phase_shares, dtype=np.float64)
    s = s / s.sum()
    scale = (peak_pu * i_rated) / (float(np.max(diurnal)) * float(np.max(s) * 3.0))

    i_r = diurnal * (s[0] * 3.0) * scale
    i_y = diurnal * (s[1] * 3.0) * scale
    i_b = diurnal * (s[2] * 3.0) * scale
    i_n = np.abs(i_r - 0.5 * (i_y + i_b))
    return MeterInputs(
        timestamps_utc=ts,
        i_r_a=i_r,
        i_y_a=i_y,
        i_b_a=i_b,
        i_n_a=i_n,
        ambient_c=amb,
        rated_kva=rated_kva,
        dt_min=15.0,
    )


def _make_posterior(probs: dict[Hypothesis, float]) -> HypothesisPosterior:
    map_h = max(probs.keys(), key=lambda h: probs[h])
    return HypothesisPosterior(
        status=EpistemicStatus.CANNOT_TELL if probs[map_h] < 0.7 else EpistemicStatus.IDENTIFIED,
        posterior=probs,
        map_hypothesis=map_h,
        unseparable_pairs=(),
        recommended_probe=None,
        probe_cost_inr=None,
        diagnostics={"apparent_sag_slope_v_per_pu": 14.0},
        explanation="unit test posterior",
    )


def test_discrete_phase_rebalance_respects_consumer_granularity_and_bounds() -> None:
    meter = _make_meter_window(peak_pu=1.15, phase_shares=(0.54, 0.24, 0.22))
    r2, y2, b2, shifted = apply_discrete_phase_rebalance(
        meter.i_r_a, meter.i_y_a, meter.i_b_a, consumer_step_amps=10.0, max_rebalance_fraction=0.85
    )
    assert shifted > 0.0
    assert math.isclose(shifted % 10.0, 0.0, abs_tol=1e-9)
    # Total current is conserved across the 3 phases
    assert np.allclose(r2 + y2 + b2, meter.i_r_a + meter.i_y_a + meter.i_b_a, atol=1e-9)
    assert float(np.max(r2)) < float(np.max(meter.i_r_a))


def test_moisture_hypothesis_produces_wider_uncertainty_intervals_than_h_none() -> None:
    meter = _make_meter_window(peak_pu=0.92, phase_shares=(0.35, 0.33, 0.32), ambient_peak_c=40.0)
    cfg = DecisionConfig(n_bootstrap=30, seed=42)

    p_dry = _make_posterior(
        {
            Hypothesis.H_NONE: 0.97,
            Hypothesis.H_COOLING: 0.01,
            Hypothesis.H_CT: 0.01,
            Hypothesis.H_MOISTURE: 0.01,
        }
    )
    p_wet = _make_posterior(
        {
            Hypothesis.H_NONE: 0.01,
            Hypothesis.H_COOLING: 0.01,
            Hypothesis.H_CT: 0.01,
            Hypothesis.H_MOISTURE: 0.97,
        }
    )
    rec_dry = evaluate_action_ladder("DT-DRY", meter, p_dry, cfg=cfg)
    rec_wet = evaluate_action_ladder("DT-WET", meter, p_wet, cfg=cfg)

    no_dry = next(e for e in rec_dry.evaluations if e.spec.action_id is DecideActionId.NO_ACTION)
    no_wet = next(e for e in rec_wet.evaluations if e.spec.action_id is DecideActionId.NO_ACTION)
    width_dry = no_dry.risk_ucb90 - no_dry.risk_p10
    width_wet = no_wet.risk_ucb90 - no_wet.risk_p10
    assert width_wet > width_dry * 2.0


def test_cheapest_under_tau_vs_minimax_regret_fallback_and_contracts() -> None:
    meter = _make_meter_window(peak_pu=1.18, phase_shares=(0.54, 0.24, 0.22), ambient_peak_c=44.0)
    post = _make_posterior(
        {
            Hypothesis.H_NONE: 0.85,
            Hypothesis.H_COOLING: 0.05,
            Hypothesis.H_CT: 0.05,
            Hypothesis.H_MOISTURE: 0.05,
        }
    )

    # Relaxed tau -> picks cheapest qualifying action (not swap)
    rec_ok = evaluate_action_ladder(
        "DT-SHAP", meter, post, cfg=DecisionConfig(risk_threshold_tau=0.05, seed=42)
    )
    assert rec_ok.selection_mode == "cheapest_under_tau"
    assert rec_ok.recommended_action in (
        DecideActionId.NO_ACTION,
        DecideActionId.PARTIAL_CURTAILMENT,
        DecideActionId.PHASE_REBALANCE,
        DecideActionId.FEEDER_LOAD_TRANSFER,
    )
    # Frozen v1.0.0 contract validation succeeds
    ladder_json = to_intervention_ladder_contract(rec_ok, seed=42, validate=True)
    assert ladder_json["contract_version"] == "1.0.0"
    assert ladder_json["simulator_assumption"] is True

    # Impossibly tight tau -> must fall back explicitly to minimax_regret_fallback
    rec_fb = evaluate_action_ladder(
        "DT-SHAP", meter, post, cfg=DecisionConfig(risk_threshold_tau=1e-7, seed=42)
    )
    assert rec_fb.selection_mode == "minimax_regret_fallback"
    assert "minimax regret" in rec_fb.selection_reason.lower()


def test_fleet_allocator_greedy_matches_brute_force_closely_on_small_instance() -> None:
    cfg = DecisionConfig(n_bootstrap=10, seed=42)
    post = _make_posterior(
        {
            Hypothesis.H_NONE: 0.70,
            Hypothesis.H_COOLING: 0.15,
            Hypothesis.H_CT: 0.05,
            Hypothesis.H_MOISTURE: 0.10,
        }
    )
    recs = []
    for idx, (pu, shares) in enumerate(
        [
            (1.18, (0.54, 0.24, 0.22)),
            (1.10, (0.48, 0.28, 0.24)),
            (1.05, (0.36, 0.33, 0.31)),
            (0.95, (0.45, 0.30, 0.25)),
            (0.60, (0.34, 0.33, 0.33)),
        ]
    ):
        meter = _make_meter_window(n_days=3, peak_pu=pu, phase_shares=shares, ambient_peak_c=43.0)
        recs.append(evaluate_action_ladder(f"DT-{idx}", meter, post, cfg=cfg))

    budget = 6.0
    greedy = allocate_fleet_greedy(recs, crew_hour_budget=budget)
    exact = allocate_fleet_brute_force(recs, crew_hour_budget=budget)

    assert greedy.crew_hours_used <= budget + 1e-9
    assert exact.crew_hours_used <= budget + 1e-9
    # Greedy achieves at least 85% of exact brute-force optimum on small instance
    assert greedy.expected_failures_prevented >= exact.expected_failures_prevented * 0.85

    # Explicit check comparing failures_per_hour vs net_value_per_hour gating
    pure_fp = allocate_fleet_greedy(recs, crew_hour_budget=budget, objective="failures_per_hour")
    assert pure_fp.expected_failures_prevented >= greedy.expected_failures_prevented
    assert greedy.total_cost_inr <= pure_fp.total_cost_inr
    assert greedy.method == "greedy_net_value_per_hour"
    assert pure_fp.method == "greedy_value_per_crew_hour"


def test_probe_planner_voi_gating_safety_and_contract_validation() -> None:
    # Uncertain aged unit split between H_none (dry) and H_moisture (wet -> drying/swap)
    meter = _make_meter_window(
        n_days=4, peak_pu=0.92, phase_shares=(0.35, 0.33, 0.32), ambient_peak_c=41.0
    )
    post_ambig = _make_posterior(
        {
            Hypothesis.H_NONE: 0.50,
            Hypothesis.H_COOLING: 0.05,
            Hypothesis.H_CT: 0.05,
            Hypothesis.H_MOISTURE: 0.40,
        }
    )
    cfg = DecisionConfig(n_bootstrap=20, max_probe_hotspot_ucb_c=135.0, seed=42)
    rec = evaluate_action_ladder("DT-AMBIG", meter, post_ambig, cfg=cfg)
    plan = plan_diagnostic_probe(rec, cfg=cfg)

    assert plan.plausible_actions_diverge is True
    assert plan.propose_probe is True
    assert plan.selected_probe is not None
    assert plan.selected_probe.spec.probe_id == "probe_oil_bdv"
    assert plan.selected_probe.net_voi_inr > 0.0
    assert plan.selected_probe.safety_passed is True

    # Must validate against frozen v1.0.0 ProbeProposal schema
    probe_json = to_probe_proposal_contract(plan, seed=42, validate=True)
    assert probe_json is not None
    assert probe_json["proposed_probe"] == "probe_oil_moisture"

    # Safety gate test: if max_probe_hotspot_ucb_c < predicted hot-spot, probe MUST be rejected
    unsafe_plan = plan_diagnostic_probe(rec, cfg=DecisionConfig(max_probe_hotspot_ucb_c=50.0))
    assert unsafe_plan.propose_probe is False
    assert all(not c.safety_passed for c in unsafe_plan.candidates)


def test_response_grids_monotone_in_curtailment_and_transfer() -> None:
    meter = _make_meter_window(
        n_days=3, peak_pu=1.15, phase_shares=(0.50, 0.26, 0.24), ambient_peak_c=43.0
    )
    post = _make_posterior(
        {
            Hypothesis.H_NONE: 0.80,
            Hypothesis.H_COOLING: 0.10,
            Hypothesis.H_CT: 0.05,
            Hypothesis.H_MOISTURE: 0.05,
        }
    )
    grids = precompute_response_grids("DT-GRID", meter, post, n_ensemble_draws=10)
    payload = grids.to_dict()

    assert set(payload["grids"].keys()) == {
        "phase_rebalance",
        "partial_curtailment",
        "feeder_load_transfer",
    }
    curt_pts = grids.grids["partial_curtailment"]
    assert curt_pts[-1].peak_hotspot_mean_c < curt_pts[0].peak_hotspot_mean_c
    assert curt_pts[-1].risk_mean <= curt_pts[0].risk_mean


def test_simulator_gate_recommended_actions_improve_true_rollout_outcomes_over_do_nothing() -> None:
    report = evaluate_decisions_on_world(
        seed=42, n_transformers=14, n_days=15, crew_hour_budget=16.0
    )
    assert report["mean_recommended_true_fail_prob"] < report["mean_baseline_true_fail_prob"]
    assert report["mean_recommended_peak_hotspot_c"] < report["mean_baseline_peak_hotspot_c"]
    assert report["contracts_validated_ladders"] == 14
