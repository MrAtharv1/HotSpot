"""Explicit hypothesis engine, identifiability table, and CANNOT_TELL epistemic abstention.

Hypothesis set:
    - H_none:     Healthy baseline (nominal cooling, accurate CT, dry paper).
    - H_cooling:  Cooling degradation (higher delta_theta_or and/or slower tau_o).
                  Thermally visible via oil sensor or IR thermography; electrically silent.
    - H_ct:       Meter CT-ratio scaling error (I_obs = c * I_true, c != 1).
                  Produces voltage-sag vs reported-current impedance anomaly (noisy)
                  and thermal residual when oil temp is observed; resolved by clamp probe.
    - H_moisture: Elevated internal paper moisture (thermally AND electrically silent;
                  elevates failure hazard and depresses bubble onset only).

CRITICAL IDENTIFIABILITY INVARIANT (Truth Rule 7):
    L(meter_data, thermal_residual | H_moisture) == L(meter_data, thermal_residual | H_none)
    IDENTICALLY. Only probe_oil_moisture separates H_moisture from H_none.
"""

from __future__ import annotations

import dataclasses
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike

from engine.physics import rated_lv_current_amps


class Hypothesis(StrEnum):
    """Explicit, mutually exclusive diagnostic hypotheses."""

    H_NONE = "H_none"
    H_COOLING = "H_cooling"
    H_CT = "H_ct"
    H_MOISTURE = "H_moisture"


class EpistemicStatus(StrEnum):
    """Output certainty flag for downstream decision & UI layers."""

    IDENTIFIED = "IDENTIFIED"
    CANNOT_TELL = "CANNOT_TELL"


@dataclasses.dataclass(frozen=True)
class IdentifiabilityRow:
    """Analytical + probe-level separability between two hypotheses."""

    pair: tuple[Hypothesis, Hypothesis]
    meter_only: str  # "NO" | "PARTIAL_NOISY" | "YES"
    with_thermal_residual: str  # "NO" | "PARTIAL_CONFOUNDED" | "YES"
    separating_probe: str
    probe_cost_inr: float
    physical_mechanism: str


def analytical_identifiability_table() -> tuple[IdentifiabilityRow, ...]:
    """Analytical identifiability matrix for all 6 hypothesis pairs."""
    return (
        IdentifiabilityRow(
            pair=(Hypothesis.H_NONE, Hypothesis.H_MOISTURE),
            meter_only="NO",
            with_thermal_residual="NO",
            separating_probe="probe_oil_moisture",
            probe_cost_inr=2_500.0,
            physical_mechanism=(
                "Moisture does not alter electrical current, voltage sag, or steady-state "
                "oil temperature. Identical likelihood on all non-invasive channels; "
                "requires direct oil/paper moisture sampling."
            ),
        ),
        IdentifiabilityRow(
            pair=(Hypothesis.H_NONE, Hypothesis.H_COOLING),
            meter_only="NO",
            with_thermal_residual="YES",
            separating_probe="probe_ir_thermography",
            probe_cost_inr=1_500.0,
            physical_mechanism=(
                "Fouled radiator fins/low oil leave meter currents untouched (electrically silent) "
                "but raise top-oil temperature above the physics baseline proportional to K^2."
            ),
        ),
        IdentifiabilityRow(
            pair=(Hypothesis.H_NONE, Hypothesis.H_CT),
            meter_only="PARTIAL_NOISY",
            with_thermal_residual="YES",
            separating_probe="probe_ct_clamp",
            probe_cost_inr=1_200.0,
            physical_mechanism=(
                "CT scaling c != 1 distorts the apparent feeder impedance slope dV/dI_obs by 1/c "
                "(noisy across unknown feeder lengths) and creates a signed thermal residual; "
                "a 1-hour clamp meter comparison measures c directly to +-0.02."
            ),
        ),
        IdentifiabilityRow(
            pair=(Hypothesis.H_COOLING, Hypothesis.H_CT),
            meter_only="PARTIAL_NOISY",
            with_thermal_residual="PARTIAL_CONFOUNDED",
            separating_probe="probe_ct_clamp",
            probe_cost_inr=1_200.0,
            physical_mechanism=(
                "Under-reporting CT error (c < 1) and cooling degradation BOTH produce a positive "
                "thermal residual (observed oil hotter than physics predicts from I_obs). "
                "Clamp probe (Rs 1,200) cleanly rules H_ct in or out before radiator service."
            ),
        ),
        IdentifiabilityRow(
            pair=(Hypothesis.H_COOLING, Hypothesis.H_MOISTURE),
            meter_only="NO",
            with_thermal_residual="YES",
            separating_probe="probe_ir_thermography",
            probe_cost_inr=1_500.0,
            physical_mechanism=(
                "H_cooling produces a measurable top-oil elevation visible via IR thermography; "
                "H_moisture remains thermally silent (co-occurrence still requires oil test)."
            ),
        ),
        IdentifiabilityRow(
            pair=(Hypothesis.H_CT, Hypothesis.H_MOISTURE),
            meter_only="PARTIAL_NOISY",
            with_thermal_residual="YES",
            separating_probe="probe_ct_clamp",
            probe_cost_inr=1_200.0,
            physical_mechanism=(
                "Clamp probe resolves CT scaling directly; if CT is verified accurate and oil "
                "temperature is normal on an aged unit, moisture needs an oil test."
            ),
        ),
    )


@dataclasses.dataclass(frozen=True)
class DiagnosticEvidence:
    """Observable evidence passed into the hypothesis engine (zero truth leakage)."""

    install_year: int
    rated_kva: float
    i_r_a: ArrayLike
    i_y_a: ArrayLike
    i_b_a: ArrayLike
    v_r_v: ArrayLike
    v_y_v: ArrayLike
    v_b_v: ArrayLike
    rated_v_ll: float = 415.0
    # Optional thermal residual (only available if unit has an oil sensor or IR reading)
    thermal_residual_c: ArrayLike | None = None
    # Optional completed field probe measurements
    probe_ct_ratio: float | None = None
    probe_ir_residual_c: float | None = None
    probe_moisture_pct: float | None = None


@dataclasses.dataclass(frozen=True)
class HypothesisPosterior:
    """Bayesian posterior over hypotheses, epistemic status, and recommended probe."""

    status: EpistemicStatus
    posterior: dict[Hypothesis, float]
    map_hypothesis: Hypothesis
    unseparable_pairs: tuple[tuple[Hypothesis, Hypothesis], ...]
    recommended_probe: str | None
    probe_cost_inr: float | None
    diagnostics: dict[str, float | None]
    explanation: str


def _log_normal_pdf(x: float, mean: float, std: float) -> float:
    z = (x - mean) / max(std, 1e-6)
    return -0.5 * (z * z) - float(np.log(max(std, 1e-6)))


def _estimate_apparent_impedance_slope(ev: DiagnosticEvidence) -> tuple[float | None, float | None]:
    """Estimate apparent voltage-sag slope dV / d(K_obs) [V per pu] via robust OLS.

    In a nominal feeder, V_phase = V_0 - Z_pu * K_true (with Z_pu ~ 14 V/pu).
    Under CT error I_obs = c * I_true, K_obs = c * K_true, so apparent slope is Z_pu / c:
        - c = 0.72 -> apparent slope ~ 19.4 V/pu (steep sag for reported current)
        - c = 1.25 -> apparent slope ~ 11.2 V/pu (shallow sag for reported current)
    """
    i_rated = float(rated_lv_current_amps(ev.rated_kva, ev.rated_v_ll))
    ir = np.asarray(ev.i_r_a, dtype=np.float64) / i_rated
    iy = np.asarray(ev.i_y_a, dtype=np.float64) / i_rated
    ib = np.asarray(ev.i_b_a, dtype=np.float64) / i_rated
    vr = np.asarray(ev.v_r_v, dtype=np.float64)
    vy = np.asarray(ev.v_y_v, dtype=np.float64)
    vb = np.asarray(ev.v_b_v, dtype=np.float64)

    k_all = np.concatenate([ir, iy, ib])
    v_all = np.concatenate([vr, vy, vb])
    mask = np.isfinite(k_all) & np.isfinite(v_all)
    if int(np.sum(mask)) < 30:
        return None, None

    k_m = k_all[mask]
    v_m = v_all[mask]
    var_k = float(np.var(k_m))
    if var_k < 1e-4:
        return None, None

    # Slope of (-V) vs K_obs -> positive Volts drop per reported pu current
    cov_vk = float(np.cov(k_m, -v_m, ddof=0)[0, 1])
    slope_v_per_pu = cov_vk / var_k
    k_p95 = float(np.percentile(k_m, 95.0))
    return round(slope_v_per_pu, 3), round(k_p95, 3)


def _compute_age_adjusted_priors(
    install_year: int, current_year: int = 2026
) -> dict[Hypothesis, float]:
    """Weakly informative age-based prior over the 4 hypotheses."""
    age = max(0, current_year - install_year)
    p_moist = float(np.clip(0.08 + 0.012 * age, 0.08, 0.30))
    p_cool = float(np.clip(0.08 + 0.008 * age, 0.08, 0.24))
    p_ct = 0.08
    p_none = max(0.25, 1.0 - (p_moist + p_cool + p_ct))
    total = p_none + p_cool + p_ct + p_moist
    return {
        Hypothesis.H_NONE: p_none / total,
        Hypothesis.H_COOLING: p_cool / total,
        Hypothesis.H_CT: p_ct / total,
        Hypothesis.H_MOISTURE: p_moist / total,
    }


def infer_hypothesis_posterior(
    ev: DiagnosticEvidence,
    current_year: int = 2026,
    nominal_sag_slope_v_per_pu: float = 14.0,
    sag_slope_prior_std_v: float = 1.4,
) -> HypothesisPosterior:
    """Compute Bayesian posterior over {H_none, H_cooling, H_ct, H_moisture} and epistemic status.

    Enforces exact identifiability:
        - Without probe_oil_moisture, log-likelihood(H_moisture) == log-likelihood(H_none)
          on meter AND thermal residual channels.
        - Without thermal_residual or probe_ir_thermography, log-likelihood(H_cooling) ==
          log-likelihood(H_none) on meter-only channels.
    """
    priors = _compute_age_adjusted_priors(ev.install_year, current_year=current_year)
    log_post: dict[Hypothesis, float] = {h: float(np.log(p)) for h, p in priors.items()}

    # 1. Meter-only likelihood: apparent voltage-sag slope dV/dK_obs
    slope_v_per_pu, k_p95 = _estimate_apparent_impedance_slope(ev)
    if slope_v_per_pu is not None:
        ll_nominal_ct = _log_normal_pdf(
            slope_v_per_pu, nominal_sag_slope_v_per_pu, sag_slope_prior_std_v
        )
        # Under H_ct (c in {0.72, 1.25} two-component mixture -> shifted apparent slope)
        ll_ct_low = _log_normal_pdf(slope_v_per_pu, nominal_sag_slope_v_per_pu / 0.74, 2.8)
        ll_ct_high = _log_normal_pdf(slope_v_per_pu, nominal_sag_slope_v_per_pu / 1.25, 2.5)
        ll_ct = float(np.logaddexp(ll_ct_low, ll_ct_high) - np.log(2.0))

        # H_none, H_cooling, and H_moisture share IDENTICAL meter-only likelihood
        log_post[Hypothesis.H_NONE] += ll_nominal_ct
        log_post[Hypothesis.H_COOLING] += ll_nominal_ct
        log_post[Hypothesis.H_MOISTURE] += ll_nominal_ct
        log_post[Hypothesis.H_CT] += ll_ct

    # 2. Optional thermal residual likelihood (observed_oil - physics_oil)
    mean_res_c: float | None = None
    has_thermal = False
    if ev.thermal_residual_c is not None:
        res_arr = np.asarray(ev.thermal_residual_c, dtype=np.float64)
        fin = res_arr[np.isfinite(res_arr)]
        if fin.size >= 10:
            has_thermal = True
            mean_res_c = float(np.mean(fin))
            # Use conservative effective sample size (n_eff = 1 mean) for autocorrelated residuals
            ll_zero = _log_normal_pdf(mean_res_c, 0.0, 2.5)
            ll_cool = _log_normal_pdf(mean_res_c, 9.5, 4.5)
            # CT error can cause either positive (c<1) or negative (c>1) residual
            ll_ct_th = float(
                np.logaddexp(
                    _log_normal_pdf(mean_res_c, 7.5, 4.5), _log_normal_pdf(mean_res_c, -6.5, 4.5)
                )
                - np.log(2.0)
            )
            # H_moisture has IDENTICAL thermal likelihood to H_none (thermally silent)
            log_post[Hypothesis.H_NONE] += ll_zero
            log_post[Hypothesis.H_MOISTURE] += ll_zero
            log_post[Hypothesis.H_COOLING] += ll_cool
            log_post[Hypothesis.H_CT] += ll_ct_th

    # 3. Direct field-probe likelihood updates (if probes have been executed)
    if ev.probe_ct_ratio is not None:
        r = float(ev.probe_ct_ratio)
        ll_ok = _log_normal_pdf(r, 1.0, 0.03)
        ll_bad = float(
            np.logaddexp(_log_normal_pdf(r, 0.74, 0.10), _log_normal_pdf(r, 1.24, 0.10))
            - np.log(2.0)
        )
        log_post[Hypothesis.H_NONE] += ll_ok
        log_post[Hypothesis.H_COOLING] += ll_ok
        log_post[Hypothesis.H_MOISTURE] += ll_ok
        log_post[Hypothesis.H_CT] += ll_bad

    if ev.probe_ir_residual_c is not None:
        has_thermal = True
        ir_res = float(ev.probe_ir_residual_c)
        mean_res_c = ir_res if mean_res_c is None else mean_res_c
        ll_ok = _log_normal_pdf(ir_res, 0.0, 2.2)
        ll_cool = _log_normal_pdf(ir_res, 9.5, 4.0)
        ll_ct_ir = float(
            np.logaddexp(_log_normal_pdf(ir_res, 7.5, 4.5), _log_normal_pdf(ir_res, -6.5, 4.5))
            - np.log(2.0)
        )
        log_post[Hypothesis.H_NONE] += ll_ok
        log_post[Hypothesis.H_MOISTURE] += ll_ok
        log_post[Hypothesis.H_COOLING] += ll_cool
        log_post[Hypothesis.H_CT] += ll_ct_ir

    if ev.probe_moisture_pct is not None:
        m = float(ev.probe_moisture_pct)
        ll_dry = _log_normal_pdf(m, 1.1, 0.45)
        ll_wet = _log_normal_pdf(m, 3.3, 0.85)
        log_post[Hypothesis.H_NONE] += ll_dry
        log_post[Hypothesis.H_COOLING] += ll_dry
        log_post[Hypothesis.H_CT] += ll_dry
        log_post[Hypothesis.H_MOISTURE] += ll_wet

    # Normalize log-posterior via log-sum-exp
    max_lp = max(log_post.values())
    unnorm = {h: float(np.exp(lp - max_lp)) for h, lp in log_post.items()}
    z_sum = sum(unnorm.values())
    posterior = {h: round(v / z_sum, 4) for h, v in unnorm.items()}

    map_hyp = max(posterior.keys(), key=lambda h: posterior[h])

    # Determine unseparable pairs & epistemic status (CANNOT_TELL vs IDENTIFIED)
    unseparable: list[tuple[Hypothesis, Hypothesis]] = []
    if ev.probe_moisture_pct is None and (
        posterior[Hypothesis.H_MOISTURE] >= 0.15 and posterior[Hypothesis.H_NONE] >= 0.15
    ):
        unseparable.append((Hypothesis.H_NONE, Hypothesis.H_MOISTURE))
    if not has_thermal and (
        posterior[Hypothesis.H_COOLING] >= 0.15 and posterior[Hypothesis.H_NONE] >= 0.15
    ):
        unseparable.append((Hypothesis.H_NONE, Hypothesis.H_COOLING))
    if (
        has_thermal
        and ev.probe_ct_ratio is None
        and posterior[Hypothesis.H_COOLING] >= 0.20
        and posterior[Hypothesis.H_CT] >= 0.20
    ):
        unseparable.append((Hypothesis.H_COOLING, Hypothesis.H_CT))

    # Choose epistemic status & cheapest separating probe
    probe_costs = {
        "probe_ct_clamp": 1_200.0,
        "probe_ir_thermography": 1_500.0,
        "probe_oil_moisture": 2_500.0,
    }

    recommended_probe: str | None = None
    status = EpistemicStatus.IDENTIFIED
    reasons: list[str] = []

    if posterior[Hypothesis.H_CT] >= 0.40 and ev.probe_ct_ratio is None:
        status = EpistemicStatus.CANNOT_TELL
        recommended_probe = "probe_ct_clamp"
        reasons.append(
            f"Apparent voltage-sag slope ({slope_v_per_pu} V/pu) deviates from nominal feeder "
            f"impedance; meter-only data cannot confirm CT scaling without a clamp check."
        )
    elif (Hypothesis.H_COOLING, Hypothesis.H_CT) in unseparable:
        status = EpistemicStatus.CANNOT_TELL
        recommended_probe = "probe_ct_clamp"
        reasons.append(
            "Positive thermal residual could stem from either cooling degradation or an "
            "under-reporting CT (c < 1); run cheap clamp test first before radiator service."
        )
    elif map_hyp is Hypothesis.H_COOLING and posterior[Hypothesis.H_COOLING] >= 0.65:
        status = EpistemicStatus.IDENTIFIED
        reasons.append("Thermal residual supports cooling degradation over nominal baseline.")
    elif (
        map_hyp is Hypothesis.H_MOISTURE
        and ev.probe_moisture_pct is not None
        and posterior[Hypothesis.H_MOISTURE] >= 0.65
    ):
        status = EpistemicStatus.IDENTIFIED
        reasons.append(
            f"Oil moisture probe ({ev.probe_moisture_pct:.2f}%) confirms elevated paper moisture."
        )
    elif (Hypothesis.H_NONE, Hypothesis.H_MOISTURE) in unseparable:
        status = EpistemicStatus.CANNOT_TELL
        # If thermal channel is missing on a heavily loaded unit, check IR then moisture honestly
        if (Hypothesis.H_NONE, Hypothesis.H_COOLING) in unseparable and (k_p95 or 0.0) >= 0.82:
            recommended_probe = "probe_ir_thermography"
            reasons.append(
                "Zero-sensor meter data cannot separate cooling degradation or silent paper "
                "moisture from a healthy unit; start with cheap IR thermography (Rs 1,500), "
                "then oil moisture probe (Rs 2,500) if tank temperature is normal."
            )
        else:
            recommended_probe = "probe_oil_moisture"
            reasons.append(
                "Meter data cannot separate thermally silent paper moisture (H_moisture) from "
                "a healthy unit (H_none); propose direct oil moisture sampling instead of guessing."
            )
    elif (Hypothesis.H_NONE, Hypothesis.H_COOLING) in unseparable:
        status = EpistemicStatus.CANNOT_TELL
        recommended_probe = "probe_ir_thermography"
        reasons.append(
            "No oil temperature reading is available to separate cooling degradation from H_none; "
            "propose non-invasive IR thermography."
        )
    else:
        reasons.append(f"Posterior concentrates on {map_hyp.value} ({posterior[map_hyp]:.2%}).")

    return HypothesisPosterior(
        status=status,
        posterior=posterior,
        map_hypothesis=map_hyp,
        unseparable_pairs=tuple(unseparable),
        recommended_probe=recommended_probe,
        probe_cost_inr=probe_costs.get(recommended_probe) if recommended_probe else None,
        diagnostics={
            "apparent_sag_slope_v_per_pu": slope_v_per_pu,
            "k_obs_p95": k_p95,
            "mean_thermal_residual_c": round(mean_res_c, 3) if mean_res_c is not None else None,
            "has_thermal_channel": 1.0 if has_thermal else 0.0,
        },
        explanation=" ".join(reasons),
    )
