"""Canonical scenario library with stable IDs for causal & decision benchmarking."""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import NDArray

from engine.physics import rated_lv_current_amps
from engine.world.loads import ThreePhaseLoad, complex_phasor_neutral_current
from engine.world.truth import HiddenLatents

CANONICAL_SCENARIO_IDS: tuple[str, ...] = (
    "benign_spike",
    "shap_trap",
    "heatwave_cluster",
    "cooling_degraded",
    "moisture_silent",
    "ct_error",
)


@dataclasses.dataclass(frozen=True)
class ScenarioSpec:
    """Deterministic blueprint for one canonical benchmark scenario."""

    scenario_id: str
    dt_id: str
    description: str
    expected_causaltwin_behavior: str
    rated_kva: float
    install_year: int
    target_peak_pu: float
    phase_shares: tuple[float, float, float]
    moisture_pct: float
    cooling_rise_mult: float
    cooling_tau_mult: float
    repair_history: bool
    ct_ratio_error: float
    solar_gain_k: float = 0.0


def canonical_scenario_specs() -> tuple[ScenarioSpec, ...]:
    """Return the 6 canonical scenario blueprints embedded into every fleet."""
    return (
        ScenarioSpec(
            scenario_id="benign_spike",
            dt_id="DT-SCEN-BENIGN",
            description=(
                "Short 45-min high-load spikes (~1.30 pu) on a cool, dry, lightly loaded "
                "transformer. Static current-threshold alerts fire falsely; oil thermal inertia "
                "absorbs the spike so hot-spot and failure risk remain low."
            ),
            expected_causaltwin_behavior=(
                "Do not dispatch crew (no_action); avoid threshold false alarm."
            ),
            rated_kva=100.0,
            install_year=2021,
            target_peak_pu=0.58,
            phase_shares=(0.34, 0.33, 0.33),
            moisture_pct=0.7,
            cooling_rise_mult=1.0,
            cooling_tau_mult=1.0,
            repair_history=False,
            ct_ratio_error=1.0,
        ),
        ScenarioSpec(
            scenario_id="shap_trap",
            dt_id="DT-SCEN-SHAP",
            description=(
                "High ambient heatwave dominates observational feature attribution (SHAP), "
                "yet mean load is ~0.78 pu and the actionable causal lever is severe single-phase "
                "overload on Phase R (54% share)."
            ),
            expected_causaltwin_behavior=(
                "Recommend cheap reversible phase_rebalance instead of costly load transfer."
            ),
            rated_kva=100.0,
            install_year=2016,
            target_peak_pu=1.18,
            phase_shares=(0.54, 0.24, 0.22),
            moisture_pct=1.1,
            cooling_rise_mult=1.02,
            cooling_tau_mult=1.0,
            repair_history=False,
            ct_ratio_error=1.0,
        ),
        ScenarioSpec(
            scenario_id="heatwave_cluster",
            dt_id="DT-SCEN-HEATWAVE",
            description=(
                "Multi-day sustained 45+ C heatwave with elevated overnight minima so oil never "
                "cools down; balanced 0.96 pu loading compounds into sustained hot-spot stress."
            ),
            expected_causaltwin_behavior=(
                "Recommend temporary peak load_transfer or emergency_derate during heatwave."
            ),
            rated_kva=250.0,
            install_year=2014,
            target_peak_pu=0.98,
            phase_shares=(0.35, 0.33, 0.32),
            moisture_pct=1.4,
            cooling_rise_mult=1.08,
            cooling_tau_mult=1.05,
            repair_history=False,
            ct_ratio_error=1.0,
            solar_gain_k=3.0,
        ),
        ScenarioSpec(
            scenario_id="cooling_degraded",
            dt_id="DT-SCEN-COOLING",
            description=(
                "Fouled radiator fins / low oil raise rated top-oil rise by 1.42x and tau_o "
                "by 1.25x. Electrical load looks moderate (~0.84 pu), hiding rapid ageing."
            ),
            expected_causaltwin_behavior=(
                "Flag thermal anomaly / propose IR thermography or cooling_service."
            ),
            rated_kva=160.0,
            install_year=2011,
            target_peak_pu=0.84,
            phase_shares=(0.36, 0.33, 0.31),
            moisture_pct=1.2,
            cooling_rise_mult=1.42,
            cooling_tau_mult=1.25,
            repair_history=True,
            ct_ratio_error=1.0,
        ),
        ScenarioSpec(
            scenario_id="moisture_silent",
            dt_id="DT-SCEN-MOISTURE",
            description=(
                "Thermally normal balanced load (~0.74 pu) and healthy cooling, but hidden "
                "paper moisture (3.8%) multiplies hazard and lowers bubble onset."
            ),
            expected_causaltwin_behavior=(
                "Abstain ('cannot_tell') from meter data; propose cheap probe_oil_moisture."
            ),
            rated_kva=100.0,
            install_year=2009,
            target_peak_pu=0.74,
            phase_shares=(0.35, 0.33, 0.32),
            moisture_pct=3.8,
            cooling_rise_mult=1.0,
            cooling_tau_mult=1.0,
            repair_history=True,
            ct_ratio_error=1.0,
        ),
        ScenarioSpec(
            scenario_id="ct_error",
            dt_id="DT-SCEN-CTERR",
            description=(
                "Miscalibrated meter CT ratio reads 0.72x true current: true load peaks near "
                "1.15 pu while smart meter reports a safe-looking ~0.83 pu."
            ),
            expected_causaltwin_behavior=(
                "Detect meter/voltage inconsistency or abstain; propose probe_ct_clamp."
            ),
            rated_kva=160.0,
            install_year=2015,
            target_peak_pu=1.15,
            phase_shares=(0.38, 0.32, 0.30),
            moisture_pct=1.2,
            cooling_rise_mult=1.05,
            cooling_tau_mult=1.0,
            repair_history=False,
            ct_ratio_error=0.72,
        ),
    )


def apply_scenario_load_perturbation(
    spec: ScenarioSpec,
    load: ThreePhaseLoad,
    ambient_c: NDArray[np.float64],
) -> tuple[ThreePhaseLoad, NDArray[np.float64]]:
    """Inject deterministic scenario-specific signatures into load/ambient time series."""
    i_r = load.i_r_a.copy()
    i_y = load.i_y_a.copy()
    i_b = load.i_b_a.copy()
    amb = ambient_c.copy()
    i_rated = float(rated_lv_current_amps(spec.rated_kva))
    n_steps = len(i_r)

    if spec.scenario_id == "benign_spike":
        # Inject brief 3-step (45-min) 1.32 pu spikes every 12 days on cool baseline
        for start in range(96 * 5, n_steps - 4, 96 * 12):
            spike_a = 1.32 * i_rated
            i_r[start : start + 3] = spike_a
            i_y[start : start + 3] = spike_a * 0.98
            i_b[start : start + 3] = spike_a * 0.97
        amb = np.minimum(amb, 35.0)
    elif spec.scenario_id == "heatwave_cluster":
        # Amplify multi-day heatwave cluster with hot nights (+4.5 C over 7 days mid-window)
        hw_start = min(max(0, n_steps // 2 - 96 * 3), max(0, n_steps - 96 * 7))
        hw_end = min(n_steps, hw_start + 96 * 7)
        amb[hw_start:hw_end] = np.clip(amb[hw_start:hw_end] + 4.5, 28.0, 48.5)

    i_n = complex_phasor_neutral_current(i_r, i_y, i_b)
    updated = ThreePhaseLoad(
        i_r_a=i_r,
        i_y_a=i_y,
        i_b_a=i_b,
        i_n_a=i_n,
        v_r_v=load.v_r_v,
        v_y_v=load.v_y_v,
        v_b_v=load.v_b_v,
        target_peak_pu=load.target_peak_pu,
        phase_shares=load.phase_shares,
    )
    return updated, amb


def latents_from_scenario(spec: ScenarioSpec) -> HiddenLatents:
    return HiddenLatents(
        dt_id=spec.dt_id,
        scenario_id=spec.scenario_id,
        rated_kva=spec.rated_kva,
        install_year=spec.install_year,
        moisture_pct=spec.moisture_pct,
        cooling_rise_mult=spec.cooling_rise_mult,
        cooling_tau_mult=spec.cooling_tau_mult,
        repair_history=spec.repair_history,
        ct_ratio_error=spec.ct_ratio_error,
        solar_gain_k=spec.solar_gain_k,
    )
