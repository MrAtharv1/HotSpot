"""Phase 3 tests for engine.twin: calibration, zero leakage, conformal, shift ablations."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from engine.physics import (
    IEC60076ThermalModel,
    ThermalParams,
    effective_load_pu,
    rated_lv_current_amps,
)
from engine.twin import (
    LightGBMOnlyThermalModel,
    MeterInputs,
    RollingConformalCalibrator,
    SplitConformalInterval,
    ZeroSensorPersistenceModel,
    ZeroSensorThermalTwin,
    calibrate_thermal_params,
    clean_meter_inputs_causal,
    evaluate_interval_metrics,
    fast_zoh_iec_oil_and_hotspot,
    fit_causal_imputer,
    make_time_blocked_split,
)


def _make_synthetic_transformer_series(
    n_days: int = 24,
    seed: int = 42,
    true_tau_o: float = 150.0,
    true_d_or: float = 62.0,
    true_r: float = 6.2,
    true_gamma: float = 0.65,
    add_heatwave_in_test: bool = False,
    noise_std_c: float = 0.4,
) -> tuple[MeterInputs, np.ndarray, np.ndarray]:
    """Generate clean self-contained test fixture using engine.physics (never world.truth)."""
    rng = np.random.default_rng(seed)
    n_steps = n_days * 96
    ts = pd.date_range("2025-04-01 00:00:00", periods=n_steps, freq="15min").to_numpy(
        dtype="datetime64[ns]"
    )
    hours = np.arange(n_steps, dtype=np.float64) * 0.25
    days = hours / 24.0

    ambient = (
        30.0 + 6.5 * np.sin((hours % 24.0 - 9.0) * math.pi / 12.0) + rng.normal(0.0, 0.3, n_steps)
    )
    if add_heatwave_in_test:
        # Push final 20% test block +9 C hotter than anything observed in train/cal
        test_start = int(round(n_steps * 0.80))
        ambient[test_start:] += 9.0

    i_rated = float(rated_lv_current_amps(100.0, 415.0))
    base_pu = (
        0.62 + 0.32 * np.sin((hours % 24.0 - 13.0) * math.pi / 12.0) + 0.12 * np.sin(days * 1.1)
    )
    i_r = np.clip(base_pu * i_rated * 1.18 + rng.normal(0.0, 4.0, n_steps), 15.0, 260.0)
    i_y = np.clip(base_pu * i_rated * 0.92 + rng.normal(0.0, 4.0, n_steps), 15.0, 260.0)
    i_b = np.clip(base_pu * i_rated * 0.85 + rng.normal(0.0, 4.0, n_steps), 15.0, 260.0)
    i_n = np.abs(i_r - 0.5 * (i_y + i_b)) + rng.uniform(1.0, 4.0, n_steps)

    params = ThermalParams(
        rated_kva=100.0,
        tau_o_min=true_tau_o,
        delta_theta_or_k=true_d_or,
        r_loss_ratio=true_r,
        gamma_neutral=true_gamma,
        h_g_r_k=25.0,
    )
    k_eff = effective_load_pu(i_r, i_y, i_b, i_rated, i_neutral=i_n, gamma=true_gamma)
    traj = IEC60076ThermalModel(params).simulate(k_eff, ambient, dt_min=15.0)

    oil_obs = traj.theta_o_c + rng.normal(0.0, noise_std_c, n_steps)
    hot_obs = traj.theta_h_c + rng.normal(0.0, noise_std_c, n_steps)

    inputs = MeterInputs(
        timestamps_utc=ts,
        i_r_a=i_r,
        i_y_a=i_y,
        i_b_a=i_b,
        i_n_a=i_n,
        ambient_c=ambient,
        rated_kva=100.0,
        dt_min=15.0,
    )
    return inputs, oil_obs, hot_obs


def test_fast_zoh_lfilter_matches_phase1_iec_model_exactly() -> None:
    inputs, _oil, _hot = _make_synthetic_transformer_series(n_days=5, seed=1)
    p = ThermalParams(rated_kva=100.0, tau_o_min=165.0, delta_theta_or_k=58.0, r_loss_ratio=5.5)
    i_rated = float(rated_lv_current_amps(100.0, 415.0))
    k_eff = effective_load_pu(
        inputs.i_r_a, inputs.i_y_a, inputs.i_b_a, i_rated, i_neutral=inputs.i_n_a
    )

    ref = IEC60076ThermalModel(p).simulate(k_eff, inputs.ambient_c, dt_min=15.0)
    fast_oil, fast_hot = fast_zoh_iec_oil_and_hotspot(
        k_eff=k_eff,
        ambient_c=inputs.ambient_c,
        dt_min=15.0,
        tau_o_min=float(p.tau_o_min),
        delta_theta_or_k=float(p.delta_theta_or_k),
        r_loss_ratio=float(p.r_loss_ratio),
        h_g_r_k=float(p.h_g_r_k),
    )
    assert np.max(np.abs(fast_oil - ref.theta_o_c)) < 1e-11
    assert np.max(np.abs(fast_hot - ref.theta_h_c)) < 1e-11


def test_causal_imputation_has_zero_future_leakage() -> None:
    inputs, _oil, _hot = _make_synthetic_transformer_series(n_days=2, seed=2)
    i_r = inputs.i_r_a.copy()
    i_r[20:25] = np.nan
    corrupted_a = MeterInputs(**{**vars(inputs), "i_r_a": i_r.copy()})

    # Perturb future steps after index 25 wildly; causal fill at 20:25 MUST be bit-identical
    i_r_future_changed = i_r.copy()
    i_r_future_changed[25:] = 999.0
    corrupted_b = MeterInputs(**{**vars(inputs), "i_r_a": i_r_future_changed})

    imp = fit_causal_imputer(inputs.slice(0, 15))
    clean_a = clean_meter_inputs_causal(corrupted_a, imp)
    clean_b = clean_meter_inputs_causal(corrupted_b, imp)
    assert np.array_equal(clean_a.i_r_a[:25], clean_b.i_r_a[:25])
    assert np.all(clean_a.i_r_a[20:25] == clean_a.i_r_a[19])


def test_least_squares_recovers_physical_parameters() -> None:
    inputs, oil, hot = _make_synthetic_transformer_series(
        n_days=14,
        seed=7,
        true_tau_o=135.0,
        true_d_or=64.0,
        true_r=6.5,
        true_gamma=0.70,
        noise_std_c=0.15,
    )
    cal = calibrate_thermal_params(inputs, oil, hot)
    assert cal.converged
    assert math.isclose(float(cal.params.tau_o_min), 135.0, rel_tol=0.05)
    assert math.isclose(float(cal.params.delta_theta_or_k), 64.0, rel_tol=0.05)
    assert math.isclose(float(cal.params.r_loss_ratio), 6.5, rel_tol=0.12)
    assert math.isclose(float(cal.params.gamma_neutral), 0.70, abs_tol=0.15)
    assert cal.train_oil_rmse_c < 0.35


def test_time_blocked_split_is_strictly_chronological() -> None:
    split = make_time_blocked_split(1000, train_frac=0.60, cal_frac=0.20)
    assert split.train_slice == slice(0, 600)
    assert split.cal_slice == slice(600, 800)
    assert split.test_slice == slice(800, 1000)


def test_split_and_rolling_conformal_calibration_under_drift() -> None:
    rng = np.random.default_rng(42)
    y_cal = rng.normal(0.0, 1.0, size=300)
    y_pred_cal = np.zeros(300)

    sc = SplitConformalInterval(alpha=0.10).fit(y_cal, y_pred_cal)
    y_stat = rng.normal(0.0, 1.0, size=400)
    lo_s, hi_s = sc.predict_interval(np.zeros(400))
    m_stat = evaluate_interval_metrics(y_stat, np.zeros(400), lo_s, hi_s)
    assert 0.85 <= m_stat["coverage"] <= 0.95

    # Under +4 C variance/bias drift, rolling ACI recalibrator widens intervals for coverage
    y_drift = rng.normal(3.0, 2.0, size=400)
    lo_static, hi_static = sc.predict_interval(np.zeros(400))
    cov_static = evaluate_interval_metrics(y_drift, np.zeros(400), lo_static, hi_static)["coverage"]

    rc = RollingConformalCalibrator(alpha=0.10, window_size=100, aci_step_size=0.03).initialize(
        y_cal, y_pred_cal
    )
    lo_r, hi_r, _qs = rc.predict_and_recalibrate_stream(
        np.zeros(400), y_drift, recalibration_stride=1
    )
    cov_rolling = evaluate_interval_metrics(y_drift, np.zeros(400), lo_r, hi_r)["coverage"]
    assert cov_rolling > cov_static + 0.15


def test_physics_extrapolates_better_than_tree_only_under_unseen_heatwave_shift() -> None:
    inputs, oil, hot = _make_synthetic_transformer_series(
        n_days=25,
        seed=19,
        add_heatwave_in_test=True,
        noise_std_c=0.4,
    )
    split = make_time_blocked_split(len(inputs), 0.60, 0.20)
    tr_in = inputs.slice(split.train_slice.start, split.train_slice.stop)
    cal_in = inputs.slice(split.cal_slice.start, split.cal_slice.stop)
    te_in = inputs.slice(split.test_slice.start, split.test_slice.stop)

    tr_oil, cal_oil, te_oil = oil[split.train_slice], oil[split.cal_slice], oil[split.test_slice]
    tr_hot, cal_hot, te_hot = hot[split.train_slice], hot[split.cal_slice], hot[split.test_slice]

    pers = ZeroSensorPersistenceModel().fit(tr_oil, cal_oil)
    lgb = LightGBMOnlyThermalModel(seed=42).fit(tr_in, tr_oil, cal_in, cal_oil, tr_hot, cal_hot)
    phys = ZeroSensorThermalTwin(residual_kind="none", seed=42).fit(
        tr_in, tr_oil, cal_in, cal_oil, tr_hot, cal_hot
    )
    hyb = ZeroSensorThermalTwin(residual_kind="ridge", seed=42).fit(
        tr_in, tr_oil, cal_in, cal_oil, tr_hot, cal_hot
    )

    p_pers = pers.predict(te_in)
    p_lgb = lgb.predict(te_in)
    p_phys = phys.predict(te_in)
    p_hyb = hyb.predict(te_in)

    rmse_pers = evaluate_interval_metrics(
        te_oil, p_pers.theta_o_hat_c, p_pers.theta_o_lo_c, p_pers.theta_o_hi_c
    )["rmse_c"]
    rmse_lgb = evaluate_interval_metrics(
        te_oil, p_lgb.theta_o_hat_c, p_lgb.theta_o_lo_c, p_lgb.theta_o_hi_c
    )["rmse_c"]
    rmse_phys = evaluate_interval_metrics(
        te_oil, p_phys.theta_o_hat_c, p_phys.theta_o_lo_c, p_phys.theta_o_hi_c
    )["rmse_c"]
    rmse_hyb = evaluate_interval_metrics(
        te_oil, p_hyb.theta_o_hat_c, p_hyb.theta_o_lo_c, p_hyb.theta_o_hi_c
    )["rmse_c"]

    # Tree-based LightGBM cannot extrapolate past unseen +9 C heatwave; physics models crush it
    assert rmse_phys < rmse_lgb * 0.5
    assert rmse_hyb < rmse_lgb * 0.5
    assert rmse_hyb < rmse_pers

    # Hot-spot predictions are finite and deterministic across clean seeds
    hyb_repeat = (
        ZeroSensorThermalTwin(residual_kind="ridge", seed=42)
        .fit(tr_in, tr_oil, cal_in, cal_oil, tr_hot, cal_hot)
        .predict(te_in)
    )
    assert np.allclose(p_hyb.theta_h_hat_c, hyb_repeat.theta_h_hat_c, atol=1e-12)
    assert (
        evaluate_interval_metrics(
            te_hot, p_hyb.theta_h_hat_c, p_hyb.theta_h_lo_c, p_hyb.theta_h_hi_c
        )["rmse_c"]
        < 2.0
    )
