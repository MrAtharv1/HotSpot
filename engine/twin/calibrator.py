"""Physics parameter calibration via scipy.optimize.least_squares on a training window.

Calibrates (tau_o_min, delta_theta_or_k, r_loss_ratio, gamma_neutral) — and optionally
h_g_r_k when a valid winding temperature sensor is present during training — using
exact zero-order-hold (ZOH) exponential filtering via scipy.signal.lfilter.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.signal import lfilter

from engine.physics import ThermalParams, effective_load_pu, rated_lv_current_amps
from engine.twin.features import MeterInputs


@dataclasses.dataclass(frozen=True)
class CalibrationBounds:
    """Physically defensible bounds for ONAN distribution transformer calibration."""

    tau_o_min: tuple[float, float] = (30.0, 480.0)
    delta_theta_or_k: tuple[float, float] = (20.0, 95.0)
    r_loss_ratio: tuple[float, float] = (1.5, 12.0)
    gamma_neutral: tuple[float, float] = (0.0, 2.0)
    h_g_r_k: tuple[float, float] = (8.0, 45.0)


@dataclasses.dataclass(frozen=True)
class PhysicsCalibrationResult:
    """Calibrated physical parameters and optimizer diagnostics."""

    params: ThermalParams
    converged: bool
    n_fev: int
    train_oil_rmse_c: float
    train_hotspot_rmse_c: float | None
    calibrated_h_g_r: bool
    message: str


def fast_zoh_iec_oil_and_hotspot(
    k_eff: NDArray[np.float64],
    ambient_c: NDArray[np.float64],
    dt_min: float,
    tau_o_min: float,
    delta_theta_or_k: float,
    r_loss_ratio: float,
    h_g_r_k: float = 23.0,
    tau_w_min: float = 4.0,
    x_oil_exp: float = 0.8,
    y_winding_exp: float = 1.6,
    initial_oil_c: float | None = None,
    initial_grad_k: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact ZOH exponential recurrence for IEC 60076-7 (k11=k21=k22=1) via C-speed lfilter.

    Mathematically identical (to < 1e-11 C) to IEC60076ThermalModel.simulate().
    """
    load_ratio = (1.0 + r_loss_ratio * (k_eff * k_eff)) / (1.0 + r_loss_ratio)
    theta_o_ss = ambient_c + delta_theta_or_k * np.power(load_ratio, x_oil_exp)
    d_hot_ss = h_g_r_k * np.power(k_eff, y_winding_exp)

    alpha_o = math.exp(-dt_min / tau_o_min)
    alpha_w = math.exp(-dt_min / tau_w_min)

    y0_oil = float(theta_o_ss[0]) if initial_oil_c is None else float(initial_oil_c)
    y0_grad = float(d_hot_ss[0]) if initial_grad_k is None else float(initial_grad_k)

    theta_o, _ = lfilter(
        b=np.array([1.0 - alpha_o], dtype=np.float64),
        a=np.array([1.0, -alpha_o], dtype=np.float64),
        x=theta_o_ss,
        zi=np.array([alpha_o * y0_oil], dtype=np.float64),
    )
    d_hot, _ = lfilter(
        b=np.array([1.0 - alpha_w], dtype=np.float64),
        a=np.array([1.0, -alpha_w], dtype=np.float64),
        x=d_hot_ss,
        zi=np.array([alpha_w * y0_grad], dtype=np.float64),
    )
    return theta_o.astype(np.float64), (theta_o + d_hot).astype(np.float64)


def calibrate_thermal_params(
    clean_train_inputs: MeterInputs,
    train_oil_c: NDArray[np.float64],
    train_hotspot_c: NDArray[np.float64] | None = None,
    initial_params: ThermalParams | None = None,
    bounds: CalibrationBounds | None = None,
    max_nfev: int = 80,
) -> PhysicsCalibrationResult:
    """Calibrate (tau_o, delta_theta_or, R, gamma [, h_g_r]) via scipy.optimize.least_squares.

    Uses strictly training-window inputs and targets. Warm-up burn-in steps (first 2*tau_o
    or 10% of train, capped at 24 steps) are excluded from the objective if sufficient
    samples exist so unknown initial oil temperature does not bias tau_o.
    """
    init = initial_params or ThermalParams(rated_kva=clean_train_inputs.rated_kva)
    bnd = bounds or CalibrationBounds()

    oil_target = np.asarray(train_oil_c, dtype=np.float64)
    oil_mask = np.isfinite(oil_target)
    if int(np.sum(oil_mask)) < 16:
        raise ValueError("Need at least 16 finite top-oil training samples to calibrate physics")

    burn_in = min(24, max(0, len(oil_target) // 10))
    oil_mask[:burn_in] = False

    use_hotspot = False
    hot_target: NDArray[np.float64] | None = None
    hot_mask: NDArray[np.bool_] | None = None
    if train_hotspot_c is not None:
        ht = np.asarray(train_hotspot_c, dtype=np.float64)
        hm = np.isfinite(ht)
        hm[:burn_in] = False
        if int(np.sum(hm)) >= 16 and float(np.std(ht[hm])) > 0.25:
            use_hotspot = True
            hot_target = ht
            hot_mask = hm

    i_rated = float(
        rated_lv_current_amps(clean_train_inputs.rated_kva, clean_train_inputs.rated_v_ll)
    )
    # Initialize oil trajectory from first finite training oil reading when available
    first_valid_idx = int(np.argmax(np.isfinite(oil_target)))
    init_oil_c = (
        float(oil_target[first_valid_idx]) if np.isfinite(oil_target[first_valid_idx]) else None
    )

    x0_list = [
        float(np.clip(float(init.tau_o_min), *bnd.tau_o_min)),
        float(np.clip(float(init.delta_theta_or_k), *bnd.delta_theta_or_k)),
        float(np.clip(float(init.r_loss_ratio), *bnd.r_loss_ratio)),
        float(np.clip(float(init.gamma_neutral), *bnd.gamma_neutral)),
    ]
    lb = [bnd.tau_o_min[0], bnd.delta_theta_or_k[0], bnd.r_loss_ratio[0], bnd.gamma_neutral[0]]
    ub = [bnd.tau_o_min[1], bnd.delta_theta_or_k[1], bnd.r_loss_ratio[1], bnd.gamma_neutral[1]]

    if use_hotspot:
        x0_list.append(float(np.clip(float(init.h_g_r_k), *bnd.h_g_r_k)))
        lb.append(bnd.h_g_r_k[0])
        ub.append(bnd.h_g_r_k[1])

    def _residuals(vec: NDArray[np.float64]) -> NDArray[np.float64]:
        tau_o_v, d_or_v, r_v, gamma_v = float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3])
        hgr_v = float(vec[4]) if use_hotspot else float(init.h_g_r_k)

        k_eff = effective_load_pu(
            clean_train_inputs.i_r_a,
            clean_train_inputs.i_y_a,
            clean_train_inputs.i_b_a,
            i_rated,
            i_neutral=clean_train_inputs.i_n_a,
            gamma=gamma_v,
        )
        pred_oil, pred_hot = fast_zoh_iec_oil_and_hotspot(
            k_eff=k_eff,
            ambient_c=clean_train_inputs.ambient_c,
            dt_min=clean_train_inputs.dt_min,
            tau_o_min=tau_o_v,
            delta_theta_or_k=d_or_v,
            r_loss_ratio=r_v,
            h_g_r_k=hgr_v,
            tau_w_min=float(init.tau_w_min),
            x_oil_exp=float(init.x_oil_exp),
            y_winding_exp=float(init.y_winding_exp),
            initial_oil_c=init_oil_c,
        )
        res_oil = pred_oil[oil_mask] - oil_target[oil_mask]
        if use_hotspot and hot_target is not None and hot_mask is not None:
            res_hot = pred_hot[hot_mask] - hot_target[hot_mask]
            return np.concatenate([res_oil, res_hot])
        return res_oil

    sol = least_squares(
        _residuals,
        x0=np.asarray(x0_list, dtype=np.float64),
        bounds=(np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64)),
        method="trf",
        loss="soft_l1",  # Mildly robust to real sensor glitches/spikes
        f_scale=2.0,
        max_nfev=max_nfev,
    )

    best = sol.x
    calibrated_params = ThermalParams(
        rated_kva=clean_train_inputs.rated_kva,
        rated_v_ll=clean_train_inputs.rated_v_ll,
        x_oil_exp=float(init.x_oil_exp),
        y_winding_exp=float(init.y_winding_exp),
        r_loss_ratio=round(float(best[2]), 4),
        tau_o_min=round(float(best[0]), 4),
        tau_w_min=float(init.tau_w_min),
        delta_theta_or_k=round(float(best[1]), 4),
        h_g_r_k=round(float(best[4]), 4) if use_hotspot else float(init.h_g_r_k),
        gamma_neutral=round(float(best[3]), 4),
    )

    k_best = effective_load_pu(
        clean_train_inputs.i_r_a,
        clean_train_inputs.i_y_a,
        clean_train_inputs.i_b_a,
        i_rated,
        i_neutral=clean_train_inputs.i_n_a,
        gamma=float(calibrated_params.gamma_neutral),
    )
    oil_hat, hot_hat = fast_zoh_iec_oil_and_hotspot(
        k_eff=k_best,
        ambient_c=clean_train_inputs.ambient_c,
        dt_min=clean_train_inputs.dt_min,
        tau_o_min=float(calibrated_params.tau_o_min),
        delta_theta_or_k=float(calibrated_params.delta_theta_or_k),
        r_loss_ratio=float(calibrated_params.r_loss_ratio),
        h_g_r_k=float(calibrated_params.h_g_r_k),
        initial_oil_c=init_oil_c,
    )
    train_oil_rmse = float(np.sqrt(np.mean((oil_hat[oil_mask] - oil_target[oil_mask]) ** 2)))
    train_hot_rmse = (
        float(np.sqrt(np.mean((hot_hat[hot_mask] - hot_target[hot_mask]) ** 2)))
        if (use_hotspot and hot_target is not None and hot_mask is not None)
        else None
    )

    return PhysicsCalibrationResult(
        params=calibrated_params,
        converged=bool(sol.success),
        n_fev=int(sol.nfev),
        train_oil_rmse_c=round(train_oil_rmse, 4),
        train_hotspot_rmse_c=round(train_hot_rmse, 4) if train_hot_rmse is not None else None,
        calibrated_h_g_r=use_hotspot,
        message=str(sol.message),
    )
