"""Failure hazard model and fleet-level annual failure-rate calibration.

SIMULATOR ASSUMPTION NOTICE (Truth Rule 6):
    The hazard equation:
        lambda(t) = base * exp(beta * moisture) * ageing(theta_h)
                    + bubble_onset(theta_h, moisture)
    and all resulting failure probabilities / counterfactual survival deltas are
    SIMULATOR ASSUMPTIONS. They are NOT field-proven utility failure rates.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from engine.physics import AgeingLaw, relative_ageing_rate

MINUTES_PER_YEAR = 60.0 * 24.0 * 365.0
HAZARD_PROVENANCE = "SIMULATOR_ASSUMPTION"


@dataclasses.dataclass(frozen=True)
class HazardConfig:
    """Parameters for the SIMULATOR ASSUMPTION failure-hazard function."""

    target_annual_failure_rate: float = 0.10  # Default 10%/yr; test sensitivity at 0.05/0.10/0.15
    beta_moisture: float = 0.75  # Exponential hazard sensitivity per % paper moisture
    moisture_ref_pct: float = 1.0  # Dry-paper reference moisture [%]
    repair_hazard_mult: float = 1.35  # Multiplier for prior poor-rewind/repair history
    bubble_dry_temp_c: float = 142.0  # Dry-paper bubble-evolution onset [deg C]
    bubble_moisture_slope_k: float = 9.0  # Drop in bubble onset per % moisture above ref
    bubble_scale_k: float = 2.5  # Logistic steepness [K]
    bubble_max_rate_per_yr: float = 1.5  # Peak instantaneous bubble hazard [1/yr]
    ageing_law: AgeingLaw = AgeingLaw.IEC_NON_UPGRADED
    provenance: str = HAZARD_PROVENANCE


@dataclasses.dataclass(frozen=True)
class HazardCalibrationResult:
    """Calibrated base hazard and verified expected annualized fleet failure rate."""

    target_annual_failure_rate: float
    calibrated_base_per_yr: float
    achieved_annual_failure_rate: float
    mean_window_failure_prob: float
    bubble_only_annual_rate: float
    duration_years: float
    provenance: str = HAZARD_PROVENANCE


def bubble_onset_hazard(
    theta_h_c: NDArray[np.float64],
    moisture_pct: NDArray[np.float64] | float,
    cfg: HazardConfig,
) -> NDArray[np.float64]:
    """SIMULATOR ASSUMPTION: moisture-depressed bubble evolution hazard [1/yr].

    Zero below (T_bubble - 18 K) so normal temperatures carry zero bubble artifact;
    rises smoothly above onset as hot-spot approaches T_bubble(moisture).
    """
    m = np.asarray(moisture_pct, dtype=np.float64)
    t_bubble = cfg.bubble_dry_temp_c - cfg.bubble_moisture_slope_k * np.maximum(
        0.0, m - cfg.moisture_ref_pct
    )
    z = (theta_h_c - t_bubble) / cfg.bubble_scale_k
    z_floor = -18.0 / cfg.bubble_scale_k
    sig_floor = 1.0 / (1.0 + np.exp(-z_floor))
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    gated = np.where(z > z_floor, np.maximum(0.0, (sig - sig_floor) / (1.0 - sig_floor)), 0.0)
    return cfg.bubble_max_rate_per_yr * gated


def compute_hazard_components(
    theta_h_c: NDArray[np.float64],
    moisture_pct: NDArray[np.float64] | float,
    repair_history: NDArray[np.bool_] | bool,
    cfg: HazardConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (ageing_moisture_factor, bubble_rate_per_yr) arrays matching theta_h_c shape.

    Instantaneous hazard is:
        lambda(t) = base * ageing_moisture_factor(t) + bubble_rate_per_yr(t)
    """
    ageing = relative_ageing_rate(theta_h_c, law=cfg.ageing_law)
    m = np.asarray(moisture_pct, dtype=np.float64)
    moisture_mult = np.exp(cfg.beta_moisture * (m - cfg.moisture_ref_pct))
    repair_mult = np.where(np.asarray(repair_history, dtype=bool), cfg.repair_hazard_mult, 1.0)
    ageing_factor = moisture_mult * repair_mult * ageing
    bubble_rate = bubble_onset_hazard(theta_h_c, m, cfg)
    return ageing_factor, bubble_rate


def calibrate_base_hazard(
    theta_h_fleet: NDArray[np.float64],
    moisture_fleet: NDArray[np.float64],
    repair_fleet: NDArray[np.bool_],
    dt_min: float,
    cfg: HazardConfig,
) -> HazardCalibrationResult:
    """Calibrate `base` [1/yr] so fleet expected annualized failure rate equals target.

    Solves:
        mean_i( exp(-(base * A_i + B_i)) ) = (1 - target_annual_failure_rate)^duration_years
    where A_i = sum_t ageing_factor_{t,i} * dt_yr and B_i = sum_t bubble_{t,i} * dt_yr.
    """
    if not (0.0 < cfg.target_annual_failure_rate < 0.99):
        raise ValueError("target_annual_failure_rate must be in (0, 0.99)")

    t_steps = theta_h_fleet.shape[0]
    dt_yr = dt_min / MINUTES_PER_YEAR
    duration_yr = t_steps * dt_yr

    ageing_factor, bubble_rate = compute_hazard_components(
        theta_h_fleet,
        moisture_fleet[np.newaxis, :],
        repair_fleet[np.newaxis, :],
        cfg,
    )
    a_int = np.sum(ageing_factor, axis=0) * dt_yr  # Shape (N,)
    b_int = np.sum(bubble_rate, axis=0) * dt_yr  # Shape (N,)

    target_window_survival = (1.0 - cfg.target_annual_failure_rate) ** duration_yr
    bubble_survival = float(np.mean(np.exp(-b_int)))
    bubble_annual_rate = 1.0 - (bubble_survival ** (1.0 / duration_yr))

    if bubble_survival <= target_window_survival:
        base_opt = 0.0
    else:

        def residual(base: float) -> float:
            return float(np.mean(np.exp(-(base * a_int + b_int)))) - target_window_survival

        hi = 1e-3
        while residual(hi) > 0.0 and hi < 1e6:
            hi *= 4.0
        base_opt = float(brentq(residual, 0.0, hi, xtol=1e-12, rtol=1e-12))

    achieved_survival = float(np.mean(np.exp(-(base_opt * a_int + b_int))))
    achieved_annual = 1.0 - (achieved_survival ** (1.0 / duration_yr))

    return HazardCalibrationResult(
        target_annual_failure_rate=cfg.target_annual_failure_rate,
        calibrated_base_per_yr=base_opt,
        achieved_annual_failure_rate=achieved_annual,
        mean_window_failure_prob=1.0 - achieved_survival,
        bubble_only_annual_rate=bubble_annual_rate,
        duration_years=duration_yr,
    )


def evaluate_unit_hazard(
    theta_h_c: NDArray[np.float64],
    moisture_pct: float,
    repair_history: bool,
    base_per_yr: float,
    dt_min: float,
    cfg: HazardConfig,
) -> tuple[NDArray[np.float64], float]:
    """Compute instantaneous hazard series [1/yr] and window failure probability for one unit."""
    ageing_factor, bubble_rate = compute_hazard_components(
        theta_h_c,
        moisture_pct,
        repair_history,
        cfg,
    )
    lam = base_per_yr * ageing_factor + bubble_rate
    dt_yr = dt_min / MINUTES_PER_YEAR
    cum_h = float(np.sum(lam) * dt_yr)
    fail_prob = float(1.0 - np.exp(-cum_h))
    return lam, fail_prob
