"""Configuration, unit conversions, and phase-imbalance load helpers for engine.physics.

Parameter provenance notice:
    ONAN distribution defaults (x=0.8, y=1.6, R=5.0, tau_o=180 min, tau_w=4 min,
    delta_theta_or=55 K, h_g_r=23 K) are marked "report-provided, verify against
    the standard" (see docs/DEVIATIONS.md).

Phase-imbalance modelling assumption:
    IEC 60076-7 and IEEE C57.91 assume balanced 3-phase loading. Computing
    K_eff = sqrt(K_max^2 + gamma * K_n^2) from the most-loaded phase plus a
    neutral/stray-loss term is OUR MODELLING ASSUMPTION, not part of either
    standard.
"""

from __future__ import annotations

import dataclasses
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatOrArray = float | NDArray[np.float64]

ONAN_DEFAULTS_PROVENANCE = "report-provided, verify against the standard"
DEFAULT_LV_LINE_VOLTAGE_V = 415.0
DEFAULT_NORMAL_INSULATION_LIFE_HOURS = 180_000.0  # IEEE C57.91 Table 1 reference


class AgeingLaw(StrEnum):
    """Supported insulation ageing formulations."""

    IEC_NON_UPGRADED = "iec_non_upgraded"  # V = 2^((theta_h - 98) / 6)
    IEEE_UPGRADED = "ieee_upgraded"  # F_AA = exp(15000/383 - 15000/(theta_h + 273))


@dataclasses.dataclass(frozen=True)
class ThermalParams:
    """Transformer thermal parameters with ONAN distribution defaults.

    All default thermal constants are marked "report-provided, verify against
    the standard" until cross-checked against licensed IEC 60076-7 / IEEE C57.91
    standard texts (logged in docs/DEVIATIONS.md).

    Supports scalar floats (single transformer) or 1-D numpy arrays of shape (N,)
    for vectorised heterogeneous fleet simulation.
    """

    # Nameplate electrical ratings (Indian 3-phase LV distribution defaults)
    rated_kva: FloatOrArray = 100.0
    rated_v_ll: float = DEFAULT_LV_LINE_VOLTAGE_V

    # ONAN distribution thermal defaults — report-provided, verify against the standard
    x_oil_exp: FloatOrArray = 0.8  # Oil exponent x (IEC) / n (IEEE)
    y_winding_exp: FloatOrArray = 1.6  # Winding exponent y (IEC) / 2m (IEEE)
    r_loss_ratio: FloatOrArray = 5.0  # Ratio of load losses at rated load to no-load losses (R)
    tau_o_min: FloatOrArray = 180.0  # Top-oil thermal time constant [minutes]
    tau_w_min: FloatOrArray = 4.0  # Winding hot-spot thermal time constant [minutes]
    delta_theta_or_k: FloatOrArray = 55.0  # Rated top-oil temperature rise over ambient [K]
    h_g_r_k: FloatOrArray = 23.0  # Rated hot-spot-to-top-oil gradient (H * g_r) [K]

    # IEC 60076-7 optional dynamic factors (1.0 recovers standard first-order distribution form)
    k11: FloatOrArray = 1.0
    k21: FloatOrArray = 1.0
    k22: FloatOrArray = 1.0

    # Phase imbalance stray/neutral loss coefficient — OUR MODELLING ASSUMPTION
    gamma_neutral: FloatOrArray = 0.5

    # Optional explicit ageing law override (None -> model default: IEC kraft / IEEE upgraded)
    ageing_law: AgeingLaw | None = None
    normal_life_hours: float = DEFAULT_NORMAL_INSULATION_LIFE_HOURS
    defaults_provenance: str = ONAN_DEFAULTS_PROVENANCE

    def __post_init__(self) -> None:
        self._check_positive("rated_kva", self.rated_kva)
        self._check_positive("rated_v_ll", self.rated_v_ll)
        self._check_positive("x_oil_exp", self.x_oil_exp)
        self._check_positive("y_winding_exp", self.y_winding_exp)
        self._check_positive("r_loss_ratio", self.r_loss_ratio)
        self._check_positive("tau_o_min", self.tau_o_min)
        self._check_positive("tau_w_min", self.tau_w_min)
        self._check_positive("delta_theta_or_k", self.delta_theta_or_k)
        self._check_non_negative("h_g_r_k", self.h_g_r_k)
        self._check_positive("k11", self.k11)
        self._check_positive("k22", self.k22)
        self._check_non_negative("gamma_neutral", self.gamma_neutral)
        self._check_positive("normal_life_hours", self.normal_life_hours)
        if np.any(np.asarray(self.k21) < 1.0):
            raise ValueError("k21 must be >= 1.0")

    @staticmethod
    def _check_positive(name: str, value: FloatOrArray) -> None:
        if np.any(np.asarray(value) <= 0.0):
            raise ValueError(f"{name} must be strictly positive")

    @staticmethod
    def _check_non_negative(name: str, value: FloatOrArray) -> None:
        if np.any(np.asarray(value) < 0.0):
            raise ValueError(f"{name} must be non-negative")

    @property
    def ieee_n(self) -> FloatOrArray:
        """IEEE C57.91 oil exponent n (identical to IEC x)."""
        return self.x_oil_exp

    @property
    def ieee_m(self) -> FloatOrArray:
        """IEEE C57.91 winding exponent m where K^(2m) == K^y."""
        return (
            np.asarray(self.y_winding_exp, dtype=np.float64) * 0.5
            if isinstance(self.y_winding_exp, np.ndarray)
            else self.y_winding_exp * 0.5
        )

    @property
    def rated_lv_current_a(self) -> FloatOrArray:
        """Rated secondary (LV) phase current derived from kVA and V_LL."""
        return rated_lv_current_amps(self.rated_kva, self.rated_v_ll)


def rated_lv_current_amps(
    rated_kva: FloatOrArray,
    v_ll: float = DEFAULT_LV_LINE_VOLTAGE_V,
) -> FloatOrArray:
    """Derive 3-phase rated LV line current: I_rated = (kVA * 1000) / (sqrt(3) * V_LL)."""
    if v_ll <= 0.0:
        raise ValueError("v_ll must be strictly positive")
    kva_arr = np.asarray(rated_kva, dtype=np.float64)
    if np.any(kva_arr <= 0.0):
        raise ValueError("rated_kva must be strictly positive")
    result = (kva_arr * 1000.0) / (np.sqrt(3.0) * v_ll)
    return float(result) if np.ndim(rated_kva) == 0 else result


def estimate_neutral_current_phasor(
    i_a: ArrayLike,
    i_b: ArrayLike,
    i_c: ArrayLike,
) -> NDArray[np.float64]:
    """Estimate neutral current magnitude from 3-phase magnitudes assuming 120-deg equal PF.

    Exact identity under equal phase power factors:
        |I_a + I_b * exp(-j*2pi/3) + I_c * exp(+j*2pi/3)|
        = sqrt(I_a^2 + I_b^2 + I_c^2 - I_a*I_b - I_b*I_c - I_c*I_a)

    Use measured neutral current (e.g. INUT) whenever available; this helper is
    only a fallback when neutral current is unmeasured.
    """
    a = np.asarray(i_a, dtype=np.float64)
    b = np.asarray(i_b, dtype=np.float64)
    c = np.asarray(i_c, dtype=np.float64)
    radicand = np.maximum(0.0, a * a + b * b + c * c - a * b - b * c - c * a)
    return np.sqrt(radicand)


def effective_load_pu(
    i_a: ArrayLike,
    i_b: ArrayLike,
    i_c: ArrayLike,
    rated_current_a: FloatOrArray,
    i_neutral: ArrayLike | None = None,
    gamma: FloatOrArray = 0.5,
) -> NDArray[np.float64]:
    """Compute effective per-unit load K under 3-phase imbalance.

    OUR MODELLING ASSUMPTION (not in IEC 60076-7 or IEEE C57.91):
        K_max = max(|I_a|, |I_b|, |I_c|) / I_rated
        K_n   = |I_n| / I_rated
        K_eff = sqrt(K_max^2 + gamma * K_n^2)

    Properties:
        - Reduces identically to I / I_rated under balanced 3-phase load (I_n = 0).
        - Captures worst-phase winding heating via K_max and neutral/zero-sequence
          stray-loss heating via gamma * K_n^2 (loss-additive in I^2).
        - Monotone non-decreasing in all phase currents, |I_n|, and gamma.
    """
    if np.any(np.asarray(rated_current_a) <= 0.0):
        raise ValueError("rated_current_a must be strictly positive")
    if np.any(np.asarray(gamma) < 0.0):
        raise ValueError("gamma must be non-negative")

    a = np.abs(np.asarray(i_a, dtype=np.float64))
    b = np.abs(np.asarray(i_b, dtype=np.float64))
    c = np.abs(np.asarray(i_c, dtype=np.float64))
    i_max = np.maximum(np.maximum(a, b), c)

    if i_neutral is None:
        i_n = estimate_neutral_current_phasor(a, b, c)
    else:
        i_n = np.abs(np.asarray(i_neutral, dtype=np.float64))

    i_rated = np.asarray(rated_current_a, dtype=np.float64)
    k_max = i_max / i_rated
    k_n = i_n / i_rated
    return np.sqrt(k_max * k_max + np.asarray(gamma, dtype=np.float64) * (k_n * k_n))
