"""Action effect model & internal hazard proxy (SIMULATOR ASSUMPTION; zero truth leakage).

Models how each action modifies:
    - 3-phase and neutral currents (with discrete consumer-drop granularity for phase_rebalance)
    - effective thermal parameters (cooling rise/tau, contact gradient, nameplate kVA)
    - failure hazard multipliers (with intentionally wide epistemic intervals for moisture)
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from numpy.typing import NDArray

from engine.causal import Hypothesis
from engine.decide.actions import DecideActionId, DecisionConfig
from engine.physics import (
    AgeingLaw,
    ThermalParams,
    effective_load_pu,
    estimate_neutral_current_phasor,
    rated_lv_current_amps,
    relative_ageing_rate,
)
from engine.twin import MeterInputs, fast_zoh_iec_oil_and_hotspot

MINUTES_PER_YEAR = 60.0 * 24.0 * 365.0
DECIDE_ASSUMPTION_NOTICE = (
    "SIMULATOR ASSUMPTION: Decision-layer failure probabilities, moisture hazard "
    "multipliers, and counterfactual intervention effects use stated physics/cost "
    "assumptions — NOT field-proven utility outcomes."
)


@dataclasses.dataclass(frozen=True)
class EnsembleDrawParams:
    """One (bootstrap b, hypothesis h) physical + latent parameter realization."""

    tau_o_min: float
    delta_theta_or_k: float
    r_loss_ratio: float
    h_g_r_k: float
    gamma_neutral: float
    ct_scale_inv: float  # True current / observed current (= 1/c; 1.0 except under H_ct)
    moisture_pct: float  # Sampled paper moisture (wide distribution under H_moisture)
    drying_efficacy: float  # Sampled oil_filtration_drying moisture reduction (wide!)
    residual_bias_c: float  # Unmodelled thermal bias draw [deg C]
    base_hazard_per_yr: float  # Prior base hazard [1/yr]


def apply_discrete_phase_rebalance(
    i_r: NDArray[np.float64],
    i_y: NDArray[np.float64],
    i_b: NDArray[np.float64],
    consumer_step_amps: float = 10.0,
    max_rebalance_fraction: float = 0.85,
    requested_shift_amps: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Shift discrete single-phase consumer drops from hottest phase to coolest phase.

    Enforces:
        - Discrete consumer granularity (integer multiples of consumer_step_amps).
        - Bounded total shift <= max_rebalance_fraction of peak-to-mean phase gap.
    Returns (new_ir, new_iy, new_ib, actual_shifted_peak_amps).
    """
    means = np.array(
        [float(np.mean(i_r)), float(np.mean(i_y)), float(np.mean(i_b))], dtype=np.float64
    )
    overall_mean = float(np.mean(means))
    hot_idx = int(np.argmax(means))
    cold_idx = int(np.argmin(means))

    excess_mean = max(0.0, means[hot_idx] - overall_mean)
    if excess_mean <= 1e-6 or hot_idx == cold_idx:
        return i_r.copy(), i_y.copy(), i_b.copy(), 0.0

    # Peak-hour excess scales roughly proportionally with mean phase share
    phases = [i_r.copy(), i_y.copy(), i_b.copy()]
    hot_p95 = float(np.percentile(phases[hot_idx], 95.0))
    mean_p95 = float(np.percentile((i_r + i_y + i_b) / 3.0, 95.0))
    max_shift_amps = max(0.0, (hot_p95 - mean_p95) * max_rebalance_fraction)

    if max_shift_amps < consumer_step_amps * 0.5:
        return i_r.copy(), i_y.copy(), i_b.copy(), 0.0

    target_amps = (
        max_shift_amps
        if requested_shift_amps is None
        else min(max(0.0, requested_shift_amps), max_shift_amps)
    )
    n_consumers = int(math.floor((target_amps + 1e-9) / max(consumer_step_amps, 1e-6)))
    if n_consumers <= 0:
        return i_r.copy(), i_y.copy(), i_b.copy(), 0.0

    actual_shift_amps = n_consumers * consumer_step_amps
    # Fraction of hottest phase's load moved onto the two cooler phases (weighted by deficit)
    shift_frac = min(max_rebalance_fraction * 0.65, actual_shift_amps / max(hot_p95, 1e-6))
    moved_series = phases[hot_idx] * shift_frac
    phases[hot_idx] = phases[hot_idx] - moved_series

    other_indices = [idx for idx in range(3) if idx != hot_idx]
    deficits = np.array(
        [max(0.0, overall_mean - means[idx]) for idx in other_indices], dtype=np.float64
    )
    if float(np.sum(deficits)) <= 1e-6:
        weights = np.array([0.5, 0.5], dtype=np.float64)
    else:
        weights = deficits / float(np.sum(deficits))

    phases[other_indices[0]] = phases[other_indices[0]] + moved_series * weights[0]
    phases[other_indices[1]] = phases[other_indices[1]] + moved_series * weights[1]
    return phases[0], phases[1], phases[2], round(actual_shift_amps, 2)


def _proxy_failure_probability(
    theta_h_c: NDArray[np.float64],
    moisture_pct: float,
    base_hazard_per_yr: float,
    dt_min: float,
) -> float:
    """Internal SIMULATOR ASSUMPTION failure-risk model (mirrors IEC ageing + bubble onset)."""
    ageing = relative_ageing_rate(theta_h_c, law=AgeingLaw.IEC_NON_UPGRADED)
    moisture_mult = math.exp(0.75 * (moisture_pct - 1.0))

    # Bubble-onset term depressed by moisture
    t_bubble = 142.0 - 9.0 * max(0.0, moisture_pct - 1.0)
    z = (theta_h_c - t_bubble) / 2.5
    z_floor = -18.0 / 2.5
    sig_floor = 1.0 / (1.0 + math.exp(-z_floor))
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    bubble = 1.5 * np.where(
        z > z_floor, np.maximum(0.0, (sig - sig_floor) / (1.0 - sig_floor)), 0.0
    )

    lam = base_hazard_per_yr * moisture_mult * ageing + bubble
    cum_h = float(np.sum(lam) * (dt_min / MINUTES_PER_YEAR))
    return float(1.0 - math.exp(-cum_h))


def simulate_action_draw(
    clean_inputs: MeterInputs,
    draw: EnsembleDrawParams,
    hypothesis: Hypothesis,
    action_id: DecideActionId,
    cfg: DecisionConfig,
    magnitude: float | None = None,
) -> tuple[float, float]:
    """Simulate one (bootstrap b, hypothesis h) draw under `action_id` and optional magnitude.

    Returns:
        (peak_hotspot_c, window_failure_probability)
    """
    # Recover implied true currents under hypothesis (under H_ct, ct_scale_inv != 1)
    i_r = clean_inputs.i_r_a * draw.ct_scale_inv
    i_y = clean_inputs.i_y_a * draw.ct_scale_inv
    i_b = clean_inputs.i_b_a * draw.ct_scale_inv
    i_n = clean_inputs.i_n_a * draw.ct_scale_inv

    rated_kva = clean_inputs.rated_kva
    delta_theta_or = draw.delta_theta_or_k
    tau_o = draw.tau_o_min
    h_g_r = draw.h_g_r_k
    moisture = draw.moisture_pct
    res_bias = draw.residual_bias_c

    if action_id is DecideActionId.PARTIAL_CURTAILMENT:
        frac = float(
            np.clip(0.20 if magnitude is None else magnitude, 0.0, cfg.max_curtailment_fraction)
        )
        secs = clean_inputs.timestamps_utc.astype("datetime64[s]").astype(np.int64)
        hours = (secs % 86_400) / 3600.0
        peak_mask = (hours >= 13.0) & (hours <= 23.0)
        scale = np.where(peak_mask, 1.0 - frac, 1.0)
        i_r = i_r * scale
        i_y = i_y * scale
        i_b = i_b * scale
        i_n = i_n * scale

    elif action_id is DecideActionId.FEEDER_LOAD_TRANSFER:
        frac = float(
            np.clip(cfg.max_transfer_fraction if magnitude is None else magnitude, 0.0, 0.30)
        )
        scale = 1.0 - frac
        i_r = i_r * scale
        i_y = i_y * scale
        i_b = i_b * scale
        i_n = i_n * scale

    elif action_id is DecideActionId.PHASE_REBALANCE:
        i_r, i_y, i_b, _shifted = apply_discrete_phase_rebalance(
            i_r,
            i_y,
            i_b,
            consumer_step_amps=cfg.consumer_step_amps,
            max_rebalance_fraction=cfg.max_rebalance_fraction,
            requested_shift_amps=magnitude,
        )
        # Recompute neutral current after phase drops are re-terminated
        i_n = estimate_neutral_current_phasor(i_r, i_y, i_b)

    elif action_id is DecideActionId.TERMINATION_FUSE_FIX:
        # Tightening loose LV terminations & basic fin clearing recovers part of cooling excess
        # and cuts local bushing/contact gradient (~2.5-3 K)
        excess_rise = max(0.0, delta_theta_or - 55.0)
        delta_theta_or = 55.0 + excess_rise * (1.0 - 0.55)
        excess_tau = max(0.0, tau_o - 180.0)
        tau_o = 180.0 + excess_tau * (1.0 - 0.45)
        h_g_r = max(16.0, h_g_r - 2.5)
        res_bias = res_bias * 0.7

    elif action_id is DecideActionId.OIL_FILTRATION_DRYING:
        # Restores ~85% of radiator/oil cooling degradation and dries paper with UNCERTAIN efficacy
        excess_rise = max(0.0, delta_theta_or - 55.0)
        delta_theta_or = 55.0 + excess_rise * (1.0 - 0.85)
        excess_tau = max(0.0, tau_o - 180.0)
        tau_o = 180.0 + excess_tau * (1.0 - 0.80)
        excess_m = max(0.0, moisture - 1.0)
        moisture = 1.0 + excess_m * (1.0 - draw.drying_efficacy)
        res_bias = res_bias * 0.4

    elif action_id is DecideActionId.TRANSFORMER_SWAP:
        # Upsize rating +1 step (1.6x kVA) with new dry oil & clean radiators
        rated_kva = clean_inputs.rated_kva * 1.6
        delta_theta_or = 53.0
        tau_o = 180.0
        h_g_r = 22.0
        moisture = 0.8
        res_bias = 0.0

    i_rated = float(rated_lv_current_amps(rated_kva, clean_inputs.rated_v_ll))
    k_eff = effective_load_pu(i_r, i_y, i_b, i_rated, i_neutral=i_n, gamma=draw.gamma_neutral)
    _oil, hot = fast_zoh_iec_oil_and_hotspot(
        k_eff=k_eff,
        ambient_c=clean_inputs.ambient_c,
        dt_min=clean_inputs.dt_min,
        tau_o_min=tau_o,
        delta_theta_or_k=delta_theta_or,
        r_loss_ratio=draw.r_loss_ratio,
        h_g_r_k=h_g_r,
    )
    hot_adj = hot + res_bias
    peak_hot = float(np.max(hot_adj))
    fail_prob = _proxy_failure_probability(
        theta_h_c=hot_adj,
        moisture_pct=moisture,
        base_hazard_per_yr=draw.base_hazard_per_yr,
        dt_min=clean_inputs.dt_min,
    )
    return peak_hot, fail_prob


def build_hypothesis_bootstrap_ensemble(
    base_params: ThermalParams,
    cfg: DecisionConfig,
    apparent_sag_slope_v_per_pu: float | None = None,
    residual_std_c: float = 2.0,
) -> dict[Hypothesis, tuple[EnsembleDrawParams, ...]]:
    """Generate B=30 parameter draws per hypothesis for joint epistemic + parameter uncertainty.

    Note:
        - Under H_moisture, moisture_pct and drying_efficacy span a WIDE epistemic range
          by design so moisture interventions carry honestly wider uncertainty intervals.
        - Under H_ct, ct_scale_inv reflects apparent sag slope when informative, else samples
          both under-reporting and over-reporting CT error regimes.
    """
    rng = np.random.default_rng(cfg.seed)
    b_count = cfg.n_bootstrap

    # Calibrate internal prior base hazard [1/yr] from target annual rate (~0.10/yr)
    base_haz = -math.log(max(1e-6, 1.0 - cfg.prior_annual_failure_rate)) * 0.55

    ensemble: dict[Hypothesis, tuple[EnsembleDrawParams, ...]] = {}
    for hyp in Hypothesis:
        draws: list[EnsembleDrawParams] = []
        for _ in range(b_count):
            tau_o = float(
                np.clip(float(base_params.tau_o_min) * rng.normal(1.0, 0.08), 60.0, 380.0)
            )
            d_or = float(
                np.clip(float(base_params.delta_theta_or_k) * rng.normal(1.0, 0.06), 35.0, 95.0)
            )
            r_ratio = float(
                np.clip(float(base_params.r_loss_ratio) * rng.normal(1.0, 0.10), 2.5, 10.0)
            )
            h_g_r = float(np.clip(float(base_params.h_g_r_k) * rng.normal(1.0, 0.08), 14.0, 38.0))
            gamma = float(
                np.clip(float(base_params.gamma_neutral) + rng.normal(0.0, 0.08), 0.1, 1.2)
            )
            res_bias = float(rng.normal(0.0, residual_std_c))

            ct_scale_inv = 1.0
            moisture = float(np.clip(rng.normal(1.05, 0.20), 0.5, 1.6))
            drying_eff = float(rng.uniform(0.45, 0.75))

            if hyp is Hypothesis.H_COOLING:
                d_or = float(np.clip(d_or * rng.uniform(1.22, 1.48), 55.0, 98.0))
                tau_o = float(np.clip(tau_o * rng.uniform(1.12, 1.32), 120.0, 420.0))
            elif hyp is Hypothesis.H_CT:
                if apparent_sag_slope_v_per_pu is not None and apparent_sag_slope_v_per_pu > 16.5:
                    # Steep apparent sag -> meter under-reports current (c < 1 -> true/obs > 1)
                    est_inv = float(np.clip(apparent_sag_slope_v_per_pu / 14.0, 1.12, 1.55))
                    ct_scale_inv = float(np.clip(rng.normal(est_inv, 0.07), 1.05, 1.60))
                elif apparent_sag_slope_v_per_pu is not None and apparent_sag_slope_v_per_pu < 11.5:
                    est_inv = float(np.clip(apparent_sag_slope_v_per_pu / 14.0, 0.68, 0.90))
                    ct_scale_inv = float(np.clip(rng.normal(est_inv, 0.06), 0.65, 0.95))
                else:
                    ct_scale_inv = float(
                        rng.choice([rng.uniform(1.18, 1.42), rng.uniform(0.75, 0.88)])
                    )
            elif hyp is Hypothesis.H_MOISTURE:
                # INTENTIONALLY WIDE moisture severity & drying efficacy intervals (Step 2)
                moisture = float(np.clip(rng.uniform(2.2, 4.6), 2.0, 4.8))
                drying_eff = float(rng.uniform(0.25, 0.82))

            draws.append(
                EnsembleDrawParams(
                    tau_o_min=tau_o,
                    delta_theta_or_k=d_or,
                    r_loss_ratio=r_ratio,
                    h_g_r_k=h_g_r,
                    gamma_neutral=gamma,
                    ct_scale_inv=ct_scale_inv,
                    moisture_pct=moisture,
                    drying_efficacy=drying_eff,
                    residual_bias_c=res_bias,
                    base_hazard_per_yr=base_haz,
                )
            )
        ensemble[hyp] = tuple(draws)
    return ensemble
