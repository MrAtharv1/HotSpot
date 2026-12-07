"""Phase 2 tests for HiddenWorld simulator, hazard calibration, realism, and scenarios."""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.world import (
    CANONICAL_SCENARIO_IDS,
    ActionEvent,
    ActionSchedule,
    ActionType,
    FleetConfig,
    HazardConfig,
    HiddenWorld,
)
from engine.world.loads import complex_phasor_neutral_current


def test_phasor_neutral_current_balanced_vs_unbalanced() -> None:
    # Balanced currents with equal PF cancel identically to 0 A
    i_eq = np.array([100.0, 120.0])
    i_n_zero = complex_phasor_neutral_current(i_eq, i_eq, i_eq, phase_pf=(0.95, 0.95, 0.95))
    assert np.allclose(i_n_zero, 0.0, atol=1e-10)

    # Pure single-phase load returns full phase current in neutral
    i_n_single = complex_phasor_neutral_current(np.array([100.0]), np.array([0.0]), np.array([0.0]))
    assert math.isclose(float(i_n_single[0]), 100.0, rel_tol=1e-12)


@pytest.mark.parametrize("target_rate", [0.05, 0.10, 0.15])
def test_baseline_failure_rate_calibration_sensitivity(target_rate: float) -> None:
    cfg = FleetConfig(
        n_transformers=40,
        n_days=30,
        seed=42,
        hazard=HazardConfig(target_annual_failure_rate=target_rate),
    )
    world = HiddenWorld.build(cfg)
    assert math.isclose(
        world.calibration.achieved_annual_failure_rate,
        target_rate,
        abs_tol=1e-4,
    )
    assert world.calibration.calibrated_base_per_yr > 0.0


def test_full_200_by_120_fleet_and_observation_realism() -> None:
    cfg = FleetConfig(n_transformers=200, n_days=120, seed=7)
    world = HiddenWorld.build(cfg)

    assert len(world.dt_ids) == 200
    assert world.n_steps == 120 * 96
    assert math.isclose(world.calibration.achieved_annual_failure_rate, 0.10, abs_tol=1e-4)

    # Check hard boundary & dropout bounds (5-20%) on sampled units
    forbidden_fields = {"moisture_pct", "cooling_rise_mult", "repair_history", "ct_ratio_error"}
    for dt_id in world.dt_ids[:15]:
        obs = world.observe(dt_id)
        assert not (forbidden_fields & set(vars(obs).keys()))
        dropout_rate = float(obs.is_dropout.mean())
        assert 0.04 <= dropout_rate <= 0.22
        assert np.all(np.isnan(obs.i_r_a[obs.is_dropout]))
        assert np.all(np.isfinite(obs.ambient_c))


def test_canonical_scenarios_and_counterfactual_rollouts() -> None:
    world = HiddenWorld.build(FleetConfig(n_transformers=20, n_days=30, seed=42))
    assert set(world.scenario_dt_ids.keys()) == set(CANONICAL_SCENARIO_IDS)

    # 1. shap_trap: cheap phase_rebalance must strictly lower peak hot-spot & failure probability
    shap_id = world.scenario_dt_ids["shap_trap"]
    out_none = world.rollout(shap_id, ActionSchedule(), seed=10)
    out_rebal = world.rollout(
        shap_id,
        ActionSchedule(events=(ActionEvent(ActionType.PHASE_REBALANCE, start_step=0),)),
        seed=10,
    )
    assert out_rebal.peak_hotspot_c < out_none.peak_hotspot_c - 3.0
    assert out_rebal.failure_probability < out_none.failure_probability

    # 2. cooling_degraded: cooling_service must substantially reduce peak hot-spot
    cool_id = world.scenario_dt_ids["cooling_degraded"]
    cool_base = world.rollout(cool_id, ActionSchedule(), seed=11)
    cool_fix = world.rollout(
        cool_id,
        ActionSchedule(events=(ActionEvent(ActionType.COOLING_SERVICE, start_step=0),)),
        seed=11,
    )
    assert cool_fix.peak_hotspot_c < cool_base.peak_hotspot_c - 8.0

    # 3. moisture_silent: oil probe reveals elevated moisture (>= 2.2%)
    moist_id = world.scenario_dt_ids["moisture_silent"]
    moist_probe = world.rollout(
        moist_id,
        ActionSchedule(events=(ActionEvent(ActionType.PROBE_OIL_MOISTURE, start_step=10),)),
        seed=12,
    )
    assert len(moist_probe.probe_readings) == 1
    assert moist_probe.probe_readings[0].measured_value >= 2.2

    # 4. ct_error: clamp probe detects miscalibration (ratio ~ 0.72)
    ct_id = world.scenario_dt_ids["ct_error"]
    ct_probe = world.rollout(
        ct_id,
        ActionSchedule(events=(ActionEvent(ActionType.PROBE_CT_CLAMP, start_step=10),)),
        seed=13,
    )
    assert ct_probe.probe_readings[0].interpretation == "ct_miscalibration_detected"

    # 5. Determinism check: identical seed -> identical rollout outcome
    out_rebal_repeat = world.rollout(
        shap_id,
        ActionSchedule(events=(ActionEvent(ActionType.PHASE_REBALANCE, start_step=0),)),
        seed=10,
    )
    assert out_rebal == out_rebal_repeat
