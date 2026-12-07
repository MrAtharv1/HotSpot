"""Phase 1 physics verification tests for engine.physics."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from engine.physics import (
    ONAN_DEFAULTS_PROVENANCE,
    AgeingLaw,
    IEC60076ThermalModel,
    IEEEC5791ThermalModel,
    ThermalModel,
    ThermalParams,
    cumulative_loss_of_life,
    effective_load_pu,
    make_thermal_model,
    rated_lv_current_amps,
    relative_ageing_rate,
)


@pytest.mark.parametrize("standard", ["iec", "ieee"])
def test_protocol_and_defaults_provenance(standard: str) -> None:
    params = ThermalParams()
    assert params.defaults_provenance == ONAN_DEFAULTS_PROVENANCE
    assert params.x_oil_exp == 0.8
    assert params.y_winding_exp == 1.6
    assert params.r_loss_ratio == 5.0
    assert params.tau_o_min == 180.0
    assert params.tau_w_min == 4.0
    assert params.delta_theta_or_k == 55.0
    assert params.h_g_r_k == 23.0

    model = make_thermal_model(standard=standard, params=params)  # type: ignore[arg-type]
    assert isinstance(model, ThermalModel)


def test_rated_lv_current_415v() -> None:
    # 100 kVA at 415 V 3-phase: 100_000 / (sqrt(3) * 415) = 139.120545... A
    i_rated = rated_lv_current_amps(100.0, 415.0)
    assert math.isclose(i_rated, 100_000.0 / (math.sqrt(3.0) * 415.0), rel_tol=1e-12)

    # Vectorised ratings
    fleet_i = rated_lv_current_amps(np.array([63.0, 100.0, 250.0]), 415.0)
    assert np.allclose(fleet_i, np.array([63e3, 100e3, 250e3]) / (math.sqrt(3.0) * 415.0))


@pytest.mark.parametrize("standard", ["iec", "ieee"])
@pytest.mark.parametrize("k_load,ambient", [(0.0, 20.0), (0.75, 35.0), (1.0, 20.0), (1.35, 45.0)])
def test_steady_state_equals_closed_form(standard: str, k_load: float, ambient: float) -> None:
    p = ThermalParams()
    model = make_thermal_model(standard=standard, params=p)  # type: ignore[arg-type]

    expected_d_oil = p.delta_theta_or_k * (
        ((1.0 + p.r_loss_ratio * k_load**2) / (1.0 + p.r_loss_ratio)) ** p.x_oil_exp
    )
    expected_d_hot = p.h_g_r_k * (k_load**p.y_winding_exp)
    expected_theta_o = ambient + expected_d_oil
    expected_theta_h = expected_theta_o + expected_d_hot

    ss = model.steady_state(k_load, ambient)
    assert math.isclose(float(ss.theta_o_c), expected_theta_o, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(ss.delta_theta_h_k), expected_d_hot, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(ss.theta_h_c), expected_theta_h, rel_tol=1e-12, abs_tol=1e-12)

    # Long constant simulation from cold start must converge to exact closed form
    cold = model.steady_state(0.0, ambient)
    traj = model.simulate(
        k_pu=np.full(400, k_load),
        ambient_c=np.full(400, ambient),
        dt_min=15.0,
        initial_state=cold,
    )
    assert math.isclose(float(traj.theta_o_c[-1]), expected_theta_o, abs_tol=1e-6)
    assert math.isclose(float(traj.theta_h_c[-1]), expected_theta_h, abs_tol=1e-6)


@pytest.mark.parametrize("standard", ["iec", "ieee"])
def test_step_response_reaches_63_percent_at_tau_o(standard: str) -> None:
    p = ThermalParams(tau_o_min=180.0, tau_w_min=4.0)
    model = make_thermal_model(standard=standard, params=p)  # type: ignore[arg-type]

    ambient = 30.0
    start = model.steady_state(0.4, ambient)
    target = model.steady_state(1.2, ambient)

    # 12 steps * 15 min = 180 min == tau_o
    dt_min = 15.0
    n_steps = int(round(p.tau_o_min / dt_min))
    traj = model.simulate(
        k_pu=np.full(n_steps, 1.2),
        ambient_c=np.full(n_steps, ambient),
        dt_min=dt_min,
        initial_state=start,
    )
    frac_oil = float(traj.theta_o_c[-1] - start.theta_o_c) / float(
        target.theta_o_c - start.theta_o_c
    )
    expected = 1.0 - math.exp(-1.0)  # 0.6321205588...
    assert math.isclose(frac_oil, expected, rel_tol=1e-10)

    # Fast winding gradient step at dt = tau_w (4 min) also reaches 1 - 1/e
    step_w = model.step(start, k_pu=1.2, ambient_c=ambient, dt_min=float(p.tau_w_min))
    frac_w = float(step_w.delta_theta_h_k - start.delta_theta_h_k) / float(
        target.delta_theta_h_k - start.delta_theta_h_k
    )
    assert math.isclose(frac_w, expected, rel_tol=1e-10)


def test_ageing_doubles_exactly_per_6k_and_ieee_toggle() -> None:
    temps = np.array([74.0, 80.0, 92.0, 98.0, 104.0, 110.0, 122.0])
    v_base = relative_ageing_rate(temps, law=AgeingLaw.IEC_NON_UPGRADED)
    v_plus6 = relative_ageing_rate(temps + 6.0, law=AgeingLaw.IEC_NON_UPGRADED)

    assert np.allclose(v_plus6 / v_base, 2.0, rtol=1e-14, atol=1e-14)
    assert math.isclose(
        float(relative_ageing_rate(98.0, AgeingLaw.IEC_NON_UPGRADED)), 1.0, rel_tol=1e-14
    )

    # IEEE thermally upgraded paper equals 1.0 at 110 C and increases monotonically
    f_aa_110 = float(relative_ageing_rate(110.0, AgeingLaw.IEEE_UPGRADED))
    assert math.isclose(f_aa_110, 1.0, rel_tol=1e-14)
    f_aa_series = relative_ageing_rate(temps, law=AgeingLaw.IEEE_UPGRADED)
    assert np.all(np.diff(f_aa_series) > 0.0)

    # Cumulative loss of life: 24 hours at rated 98 C IEC == 24 equiv hours
    lol = cumulative_loss_of_life(np.full(96, 98.0), dt_min=15.0, law=AgeingLaw.IEC_NON_UPGRADED)
    assert math.isclose(float(lol.cum_equiv_hours[-1]), 24.0, rel_tol=1e-12)
    assert math.isclose(
        float(lol.cum_loss_of_life_pct[-1]),
        100.0 * 24.0 / 180_000.0,
        rel_tol=1e-12,
    )

    # Verify explicit toggle overrides model default
    iec_with_ieee = IEC60076ThermalModel(ThermalParams(ageing_law=AgeingLaw.IEEE_UPGRADED))
    ieee_with_iec = IEEEC5791ThermalModel(ThermalParams(ageing_law=AgeingLaw.IEC_NON_UPGRADED))
    assert iec_with_ieee.effective_ageing_law is AgeingLaw.IEEE_UPGRADED
    assert ieee_with_iec.effective_ageing_law is AgeingLaw.IEC_NON_UPGRADED


@pytest.mark.parametrize("standard", ["iec", "ieee"])
def test_monotone_in_load_and_ambient(standard: str) -> None:
    model = make_thermal_model(standard=standard)  # type: ignore[arg-type]
    t_steps = 96
    base_amb = np.full(t_steps, 35.0)
    base_k = np.linspace(0.5, 1.1, t_steps)

    # Higher load strictly raises top-oil, hot-spot, and cumulative ageing
    low_k = model.simulate(base_k, base_amb, dt_min=15.0)
    high_k = model.simulate(base_k + 0.15, base_amb, dt_min=15.0)
    assert np.all(high_k.theta_o_c > low_k.theta_o_c)
    assert np.all(high_k.theta_h_c > low_k.theta_h_c)
    assert float(high_k.ageing.cum_equiv_hours[-1]) > float(low_k.ageing.cum_equiv_hours[-1])

    # Higher ambient strictly raises top-oil, hot-spot, and cumulative ageing
    cool_amb = model.simulate(base_k, base_amb, dt_min=15.0)
    hot_amb = model.simulate(base_k, base_amb + 5.0, dt_min=15.0)
    assert np.all(hot_amb.theta_o_c > cool_amb.theta_o_c)
    assert np.all(hot_amb.theta_h_c > cool_amb.theta_h_c)
    assert float(hot_amb.ageing.cum_equiv_hours[-1]) > float(cool_amb.ageing.cum_equiv_hours[-1])


@pytest.mark.parametrize("standard", ["iec", "ieee"])
def test_dt_halving_invariance(standard: str) -> None:
    model = make_thermal_model(standard=standard)  # type: ignore[arg-type]

    # 1. Exact invariance on piecewise-constant (ZOH) 15-min smart-meter steps
    t_15 = np.arange(96, dtype=np.float64) * 15.0
    amb_15 = 35.0 + 9.0 * np.sin((t_15 / 60.0 - 9.0) * math.pi / 12.0)
    k_15 = 0.70 + 0.45 * np.sin((t_15 / 60.0 - 13.0) * math.pi / 12.0)
    k_15 = np.clip(k_15, 0.2, 1.4)

    init = model.steady_state(k_15[0], amb_15[0])
    traj_15 = model.simulate(k_15, amb_15, dt_min=15.0, initial_state=init)
    traj_75_zoh = model.simulate(
        np.repeat(k_15, 2),
        np.repeat(amb_15, 2),
        dt_min=7.5,
        initial_state=init,
    )
    assert np.max(np.abs(traj_15.theta_o_c - traj_75_zoh.theta_o_c[1::2])) < 1e-11
    assert np.max(np.abs(traj_15.theta_h_c - traj_75_zoh.theta_h_c[1::2])) < 1e-11

    # 2. Smooth continuous heatwave sampled at interval midpoints (dt=15 vs dt=7.5) agrees tightly
    # (interval-midpoint ZOH eliminates the O(dt/2) left-endpoint phase lag)
    t_15_mid = (np.arange(96, dtype=np.float64) + 0.5) * 15.0
    amb_15_mid = 35.0 + 9.0 * np.sin((t_15_mid / 60.0 - 9.0) * math.pi / 12.0)
    k_15_mid = np.clip(0.70 + 0.45 * np.sin((t_15_mid / 60.0 - 13.0) * math.pi / 12.0), 0.2, 1.4)
    traj_15_smooth = model.simulate(k_15_mid, amb_15_mid, dt_min=15.0, initial_state=init)

    t_75 = (np.arange(192, dtype=np.float64) + 0.5) * 7.5
    amb_75 = 35.0 + 9.0 * np.sin((t_75 / 60.0 - 9.0) * math.pi / 12.0)
    k_75 = np.clip(0.70 + 0.45 * np.sin((t_75 / 60.0 - 13.0) * math.pi / 12.0), 0.2, 1.4)
    traj_75_smooth = model.simulate(k_75, amb_75, dt_min=7.5, initial_state=init)
    assert np.max(np.abs(traj_15_smooth.theta_o_c - traj_75_smooth.theta_o_c[1::2])) < 0.25
    assert np.max(np.abs(traj_15_smooth.theta_h_c - traj_75_smooth.theta_h_c[1::2])) < 0.60


def test_iec_vs_ieee_ambient_inertia_difference() -> None:
    """Verify structural difference: IEC lags an ambient step; IEEE passes it immediately."""
    iec = IEC60076ThermalModel()
    ieee = IEEEC5791ThermalModel()

    init_iec = iec.steady_state(0.8, 30.0)
    init_ieee = ieee.steady_state(0.8, 30.0)

    # Sudden +10 C ambient jump at constant load
    next_iec = iec.step(init_iec, k_pu=0.8, ambient_c=40.0, dt_min=15.0)
    next_ieee = ieee.step(init_ieee, k_pu=0.8, ambient_c=40.0, dt_min=15.0)

    # IEEE top-oil jumps by full +10 C immediately; IEC rises by 10 * (1 - exp(-15/180)) ~ 0.80 C
    assert math.isclose(float(next_ieee.theta_o_c - init_ieee.theta_o_c), 10.0, abs_tol=1e-10)
    expected_iec_jump = 10.0 * (1.0 - math.exp(-15.0 / 180.0))
    assert math.isclose(
        float(next_iec.theta_o_c - init_iec.theta_o_c),
        expected_iec_jump,
        abs_tol=1e-10,
    )


def test_phase_imbalance_effective_load() -> None:
    i_rated = rated_lv_current_amps(100.0, 415.0)

    # Balanced 3-phase reduces identically to I / I_rated
    k_bal = effective_load_pu(100.0, 100.0, 100.0, i_rated, i_neutral=0.0, gamma=0.5)
    assert math.isclose(float(k_bal), 100.0 / i_rated, rel_tol=1e-12)

    # Unbalanced with same mean current (100 A) has strictly higher K_eff
    k_unbal = effective_load_pu(140.0, 90.0, 70.0, i_rated, i_neutral=55.0, gamma=0.5)
    k_unbal_zero_gamma = effective_load_pu(140.0, 90.0, 70.0, i_rated, i_neutral=55.0, gamma=0.0)
    assert float(k_unbal) > float(k_unbal_zero_gamma) > float(k_bal)

    # Auto-estimated phasor neutral current equals 0 when balanced
    k_bal_auto = effective_load_pu(100.0, 100.0, 100.0, i_rated, i_neutral=None, gamma=0.5)
    assert math.isclose(float(k_bal_auto), 100.0 / i_rated, rel_tol=1e-12)


@pytest.mark.parametrize("standard", ["iec", "ieee"])
def test_vectorised_1000_transformers_under_one_second(standard: str) -> None:
    rng = np.random.default_rng(42)
    n_transformers = 1000
    t_steps = 96  # Full 24-hour day at 15-minute intervals

    params = ThermalParams(
        tau_o_min=rng.uniform(150.0, 210.0, size=n_transformers),
        tau_w_min=rng.uniform(3.0, 6.0, size=n_transformers),
        delta_theta_or_k=rng.uniform(50.0, 60.0, size=n_transformers),
        h_g_r_k=rng.uniform(20.0, 26.0, size=n_transformers),
    )
    model = make_thermal_model(standard=standard, params=params)  # type: ignore[arg-type]

    hours = np.arange(t_steps, dtype=np.float64) * 0.25
    ambient = 36.0 + 9.0 * np.sin((hours - 9.0) * math.pi / 12.0)  # Broadcast (T,) -> (T, N)
    base_profile = 0.75 + 0.35 * np.sin((hours - 13.0) * math.pi / 12.0)
    k_fleet = np.clip(
        base_profile[:, np.newaxis] * rng.uniform(0.7, 1.3, size=(1, n_transformers)),
        0.1,
        1.6,
    )

    t0 = time.perf_counter()
    traj = model.simulate(k_fleet, ambient, dt_min=15.0)
    elapsed_s = time.perf_counter() - t0

    assert traj.theta_h_c.shape == (t_steps, n_transformers)
    assert np.all(np.isfinite(traj.theta_h_c))
    print(
        f"[MEASURED] {standard.upper()} 1000-transformer 24h simulation: {elapsed_s * 1000:.2f} ms"
    )
    assert elapsed_s < 1.0, f"Expected < 1.0 s for 1000 transformers, got {elapsed_s:.3f} s"
