"""Phase 4 verification tests: non-circular discovery, schema, Chow test, identifiability."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from engine.bench.causal_eval import score_residual_driver_edges
from engine.causal import (
    EXOGENOUS_VARS,
    DiagnosticEvidence,
    DiscoveryConfig,
    EdgeStatus,
    EpistemicStatus,
    Hypothesis,
    analytical_identifiability_table,
    build_causal_dataset,
    build_link_assumptions,
    discover_residual_causal_graph,
    infer_hypothesis_posterior,
    run_chow_regime_invariance_test,
    validate_causal_graph_dict,
)


def _make_controlled_residual_dataset(
    n_days: int = 12,
    seed: int = 42,
    regime_shift: bool = True,
) -> object:
    """Synthetic dataset with known residual drivers: neutral_current and hour_of_day."""
    rng = np.random.default_rng(seed)
    n_steps = n_days * 96
    ts = pd.date_range("2025-05-01 00:00:00", periods=n_steps, freq="15min").to_numpy(
        dtype="datetime64[ns]"
    )
    hours = np.arange(n_steps, dtype=np.float64) * 0.25
    solar = np.maximum(0.0, np.sin((hours % 24.0 - 6.0) * math.pi / 12.0))

    ambient = (
        33.0 + 8.0 * np.sin((hours % 24.0 - 9.0) * math.pi / 12.0) + rng.normal(0.0, 0.5, n_steps)
    )
    # Inject heatwave in second half
    ambient[n_steps // 2 :] += 6.0

    # Independent current channels + neutral excursion
    base = 90.0 + 25.0 * np.sin((hours % 24.0 - 13.0) * math.pi / 12.0)
    ir = base + rng.normal(0.0, 12.0, n_steps)
    iy = base + rng.normal(0.0, 8.0, n_steps)
    ib = base + rng.normal(0.0, 8.0, n_steps)
    inut = np.abs(rng.normal(25.0, 15.0, n_steps))
    vr = 235.0 - 0.08 * ir + rng.normal(0.0, 1.0, n_steps)
    vy = 235.0 - 0.08 * iy + rng.normal(0.0, 1.0, n_steps)
    vb = 235.0 - 0.08 * ib + rng.normal(0.0, 1.0, n_steps)

    # Known residual structural equation: driven by neutral_current + solar hour_of_day
    # Under regime_shift=True, heatwave multiplies solar coefficient (non-stationary mechanism)
    n_pu = inut / 139.12
    is_hw = (ambient >= np.quantile(ambient, 0.80)).astype(np.float64)
    solar_coeff = 3.0 + (4.5 * is_hw if regime_shift else 0.0)
    residual = 5.0 * n_pu + solar_coeff * solar + rng.normal(0.0, 0.35, n_steps)

    return build_causal_dataset(
        timestamps_utc=ts,
        physics_residual_c=residual,
        i_r_a=ir,
        i_y_a=iy,
        i_b_a=ib,
        i_n_a=inut,
        v_r_v=vr,
        v_y_v=vy,
        v_b_v=vb,
        ambient_c=ambient,
        rated_kva=100.0,
        dt_min=15.0,
    )


def test_link_assumptions_forbid_arrows_into_ambient_and_exogenous() -> None:
    var_names = (
        "residual",
        "voltage_sag",
        "imbalance",
        "neutral_current",
        "hour_of_day",
        "regime_index",
        "ambient_c",
    )
    assumptions = build_link_assumptions(var_names, tau_max=2)

    for exo_name in EXOGENOUS_VARS:
        j = var_names.index(exo_name)
        for (src_idx, lag), _mark in assumptions[j].items():
            # Only self-lagged persistence allowed into exogenous nodes
            assert src_idx == j and lag < 0, (
                f"Forbidden incoming link ({var_names[src_idx]}, {lag}) -> {exo_name}"
            )


def test_chow_f_test_detects_regime_shift_and_respects_invariance() -> None:
    ds_shift = _make_controlled_residual_dataset(n_days=10, seed=42, regime_shift=True)
    f_stat, p_val, df1, df2, detected = run_chow_regime_invariance_test(ds_shift)
    assert f_stat is not None and p_val is not None
    assert df1 > 0 and df2 > 0
    assert detected is True and p_val < 0.01

    ds_inv = _make_controlled_residual_dataset(n_days=10, seed=42, regime_shift=False)
    _f2, p_val2, _d1, _d2, detected2 = run_chow_regime_invariance_test(ds_inv)
    assert p_val2 is not None and p_val2 > 0.01 and detected2 is False


def test_discovery_graph_validates_schema_respects_physics_fixed_and_recovers_drivers() -> None:
    ds = _make_controlled_residual_dataset(n_days=12, seed=42, regime_shift=True)
    cfg = DiscoveryConfig(tau_max=1, pc_alpha=0.05, n_bootstrap=10, block_hours=5.0, seed=42)
    graph = discover_residual_causal_graph(ds, config=cfg)

    # 1. JSON Schema validation
    payload = graph.to_dict()
    validate_causal_graph_dict(payload)

    # 2. Physics edges are fixed (never rediscovered), moisture prior is explicitly UNVERIFIED_PRIOR
    statuses = {e.status for e in graph.edges}
    assert EdgeStatus.PHYSICS_FIXED in statuses
    assert EdgeStatus.UNVERIFIED_PRIOR in statuses

    # 3. Hard invariant: zero arrows pointing into ambient_c, hour_of_day, or regime_index
    for edge in graph.edges:
        if edge.status in (EdgeStatus.DISCOVERED, EdgeStatus.FLAGGED_LATENT):
            assert edge.target not in EXOGENOUS_VARS, f"Illegal arrow into exogenous node: {edge}"
            assert edge.bootstrap_freq >= 0.70

    # 4. Recovery score on known residual drivers (neutral_current, hour_of_day)
    metrics = score_residual_driver_edges(
        graph,
        true_residual_drivers={"neutral_current", "hour_of_day"},
        setup_id="unit_test_controlled",
    )
    assert metrics.recall >= 0.5
    assert metrics.f1 >= 0.5


def test_hypothesis_engine_exact_moisture_unidentifiability_and_cannot_tell() -> None:
    rng = np.random.default_rng(7)
    n = 400
    k = rng.uniform(0.3, 0.9, n)
    i_base = k * 139.12
    v_base = 236.0 - 14.0 * k + rng.normal(0.0, 0.8, n)

    # Aged unit (2009) with nominal currents, nominal voltage sag, and ZERO thermal anomaly
    ev = DiagnosticEvidence(
        install_year=2009,
        rated_kva=100.0,
        i_r_a=i_base,
        i_y_a=i_base,
        i_b_a=i_base,
        v_r_v=v_base,
        v_y_v=v_base,
        v_b_v=v_base,
        thermal_residual_c=rng.normal(0.0, 0.5, n),
    )
    post = infer_hypothesis_posterior(ev)

    # Truth Rule 7: moisture cannot be separated from H_none using meter + thermal data
    assert post.status is EpistemicStatus.CANNOT_TELL
    assert (Hypothesis.H_NONE, Hypothesis.H_MOISTURE) in post.unseparable_pairs
    assert post.recommended_probe == "probe_oil_moisture"

    # Once oil moisture probe returns 3.6%, H_moisture becomes clearly IDENTIFIED
    ev_wet = DiagnosticEvidence(**{**vars(ev), "probe_moisture_pct": 3.6})
    post_wet = infer_hypothesis_posterior(ev_wet)
    assert post_wet.status is EpistemicStatus.IDENTIFIED
    assert post_wet.map_hypothesis is Hypothesis.H_MOISTURE
    assert post_wet.posterior[Hypothesis.H_MOISTURE] > 0.75


def test_hypothesis_engine_flags_ct_error_and_resolves_with_clamp_probe() -> None:
    rng = np.random.default_rng(11)
    n = 400
    k_true = rng.uniform(0.35, 1.05, n)
    # Under-reporting CT (0.72x) -> voltage drops 14*k_true while meter only reports 0.72*k_true
    i_obs = (0.72 * k_true) * 139.12
    v_obs = 236.0 - 14.0 * k_true + rng.normal(0.0, 0.7, n)

    ev = DiagnosticEvidence(
        install_year=2018,
        rated_kva=100.0,
        i_r_a=i_obs,
        i_y_a=i_obs,
        i_b_a=i_obs,
        v_r_v=v_obs,
        v_y_v=v_obs,
        v_b_v=v_obs,
    )
    post = infer_hypothesis_posterior(ev)
    assert post.status is EpistemicStatus.CANNOT_TELL
    assert post.recommended_probe == "probe_ct_clamp"
    assert post.posterior[Hypothesis.H_CT] > 0.40

    # Clamp probe confirms ratio 0.72 -> H_ct decisively separated
    ev_after = DiagnosticEvidence(**{**vars(ev), "probe_ct_ratio": 0.72})
    post_after = infer_hypothesis_posterior(ev_after)
    assert post_after.map_hypothesis is Hypothesis.H_CT
    assert post_after.posterior[Hypothesis.H_CT] > 0.85


def test_identifiability_table_covers_all_six_hypothesis_pairs() -> None:
    rows = analytical_identifiability_table()
    assert len(rows) == 6
    pairs = {frozenset(r.pair) for r in rows}
    expected = {
        frozenset((a, b)) for i, a in enumerate(Hypothesis) for b in list(Hypothesis)[i + 1 :]
    }
    assert pairs == expected
    # Moisture vs H_none must be strictly NO on both meter_only and thermal_residual
    moist_row = next(r for r in rows if set(r.pair) == {Hypothesis.H_NONE, Hypothesis.H_MOISTURE})
    assert moist_row.meter_only == "NO"
    assert moist_row.with_thermal_residual == "NO"
    assert moist_row.separating_probe == "probe_oil_moisture"
