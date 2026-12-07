"""Transformer paper insulation ageing rate and cumulative loss-of-life calculations."""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.physics.config import DEFAULT_NORMAL_INSULATION_LIFE_HOURS, AgeingLaw

IEC_REF_HOTSPOT_C = 98.0
IEC_DOUBLING_INTERVAL_K = 6.0

IEEE_ACTIVATION_K = 15_000.0
IEEE_REF_HOTSPOT_K = 110.0 + 273.0  # 383.0 K (standard IEEE C57.91 Clause 5 value)
KELVIN_OFFSET = 273.0


@dataclasses.dataclass(frozen=True)
class AgeingSummary:
    """Per-step ageing rate and cumulative loss-of-life trajectory."""

    law: AgeingLaw
    ageing_rate: NDArray[np.float64]  # Dimensionless V(t) or F_AA(t)
    cum_equiv_hours: NDArray[np.float64]  # Equivalent ageing hours at rated hot-spot
    cum_loss_of_life_pct: NDArray[np.float64]  # % of normal_life_hours consumed
    normal_life_hours: float


def relative_ageing_rate(
    theta_h_c: ArrayLike,
    law: AgeingLaw = AgeingLaw.IEC_NON_UPGRADED,
) -> NDArray[np.float64]:
    """Compute dimensionless relative ageing rate V (IEC) or F_AA (IEEE).

    - IEC 60076-7 (non-upgraded kraft paper):
        V = 2^((theta_h - 98) / 6)
    - IEEE C57.91 (thermally upgraded paper, 110 C reference):
        F_AA = exp(15000 / 383 - 15000 / (theta_h + 273))
    """
    th = np.asarray(theta_h_c, dtype=np.float64)
    if np.any(th <= -KELVIN_OFFSET):
        raise ValueError("Hot-spot temperature must be strictly above -273 C")

    if law is AgeingLaw.IEC_NON_UPGRADED:
        return np.power(2.0, (th - IEC_REF_HOTSPOT_C) / IEC_DOUBLING_INTERVAL_K)
    if law is AgeingLaw.IEEE_UPGRADED:
        exponent = (IEEE_ACTIVATION_K / IEEE_REF_HOTSPOT_K) - (
            IEEE_ACTIVATION_K / (th + KELVIN_OFFSET)
        )
        return np.exp(exponent)
    raise ValueError(f"Unsupported ageing law: {law}")


def cumulative_loss_of_life(
    theta_h_c: ArrayLike,
    dt_min: float,
    law: AgeingLaw = AgeingLaw.IEC_NON_UPGRADED,
    normal_life_hours: float = DEFAULT_NORMAL_INSULATION_LIFE_HOURS,
) -> AgeingSummary:
    """Integrate relative ageing over axis 0 (time) to get cumulative loss of life."""
    if dt_min <= 0.0:
        raise ValueError("dt_min must be strictly positive")
    if normal_life_hours <= 0.0:
        raise ValueError("normal_life_hours must be strictly positive")

    rate = relative_ageing_rate(theta_h_c, law=law)
    dt_hours = dt_min / 60.0
    cum_hours = np.cumsum(rate * dt_hours, axis=0)
    cum_lol_pct = 100.0 * (cum_hours / normal_life_hours)
    return AgeingSummary(
        law=law,
        ageing_rate=rate,
        cum_equiv_hours=cum_hours,
        cum_loss_of_life_pct=cum_lol_pct,
        normal_life_hours=normal_life_hours,
    )
