"""Build causal discovery variables strictly from observable meter data & physics residuals.

Variables constructed:
    - residual:         observed_oil_temp - physics_oil_temp (what physics fails to explain)
    - voltage_sag:      nominal_v_ln - min(v_r, v_y, v_b) [V]
    - imbalance:        max(I_r, I_y, I_b) / mean(I_r, I_y, I_b) - 1.0 [>= 0]
    - neutral_current:  I_n / I_rated [pu]
    - hour_of_day:      solar-aligned diurnal proxy sin(pi * (hour - 6) / 12) clipped >= 0
    - regime_index:     discrete 4-state regime (0=night_normal, 1=day_normal,
                        2=night_heatwave, 3=day_heatwave)
    - ambient_c:        exogenous weather ambient temperature [deg C] (no incoming arrows allowed)
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.physics import rated_lv_current_amps

DISCOVERY_VAR_NAMES: tuple[str, ...] = (
    "residual",
    "voltage_sag",
    "imbalance",
    "neutral_current",
    "hour_of_day",
    "regime_index",
    "ambient_c",
)

# Exogenous variables into which causal arrows are physically forbidden
EXOGENOUS_VARS: frozenset[str] = frozenset({"ambient_c", "hour_of_day", "regime_index"})


@dataclasses.dataclass(frozen=True)
class CausalDataset:
    """Clean, aligned multivariate matrix for residual causal discovery."""

    data: NDArray[np.float64]  # Shape (T_valid, D)
    var_names: tuple[str, ...]
    dt_min: float
    regime_index: NDArray[np.int64]  # Shape (T_valid,)
    heatwave_threshold_c: float
    n_dropped_nan: int

    def col(self, name: str) -> NDArray[np.float64]:
        idx = self.var_names.index(name)
        return self.data[:, idx]


def compute_regime_index(
    timestamps_utc: NDArray[np.datetime64],
    ambient_c: NDArray[np.float64],
    heatwave_quantile: float = 0.80,
) -> tuple[NDArray[np.int64], float]:
    """Encode 4-state regime index combining night/day and normal/heatwave conditions.

    Codes:
        0 = night & normal ambient
        1 = day (07:00-19:00) & normal ambient
        2 = night & heatwave (ambient >= threshold)
        3 = day & heatwave
    """
    secs = timestamps_utc.astype("datetime64[s]").astype(np.int64)
    hours = (secs % 86_400) / 3600.0
    is_day = ((hours >= 7.0) & (hours < 19.0)).astype(np.int64)

    finite_amb = ambient_c[np.isfinite(ambient_c)]
    hw_thresh = float(np.quantile(finite_amb, heatwave_quantile)) if finite_amb.size > 0 else 40.0
    is_heatwave = (ambient_c >= hw_thresh).astype(np.int64)
    regime = 2 * is_heatwave + is_day
    return regime, round(hw_thresh, 3)


def build_causal_dataset(
    timestamps_utc: NDArray[np.datetime64],
    physics_residual_c: ArrayLike,
    i_r_a: ArrayLike,
    i_y_a: ArrayLike,
    i_b_a: ArrayLike,
    i_n_a: ArrayLike,
    v_r_v: ArrayLike,
    v_y_v: ArrayLike,
    v_b_v: ArrayLike,
    ambient_c: ArrayLike,
    rated_kva: float,
    dt_min: float = 15.0,
    rated_v_ll: float = 415.0,
) -> CausalDataset:
    """Construct finite, aligned discovery matrix for residual-driver discovery."""
    res = np.asarray(physics_residual_c, dtype=np.float64)
    ir = np.asarray(i_r_a, dtype=np.float64)
    iy = np.asarray(i_y_a, dtype=np.float64)
    ib = np.asarray(i_b_a, dtype=np.float64)
    inut = np.asarray(i_n_a, dtype=np.float64)
    vr = np.asarray(v_r_v, dtype=np.float64)
    vy = np.asarray(v_y_v, dtype=np.float64)
    vb = np.asarray(v_b_v, dtype=np.float64)
    amb = np.asarray(ambient_c, dtype=np.float64)

    i_rated = float(rated_lv_current_amps(rated_kva, rated_v_ll))
    v_ln_nom = rated_v_ll / math.sqrt(3.0)

    v_min = np.minimum(np.minimum(vr, vy), vb)
    voltage_sag = np.maximum(0.0, v_ln_nom - v_min)

    mean_i = np.maximum((ir + iy + ib) / 3.0, 1e-3)
    max_i = np.maximum(np.maximum(ir, iy), ib)
    imbalance = np.maximum(0.0, (max_i / mean_i) - 1.0)
    neutral_pu = np.maximum(0.0, inut) / i_rated

    secs = timestamps_utc.astype("datetime64[s]").astype(np.int64)
    hours = (secs % 86_400) / 3600.0
    # Smooth daytime solar-heating curve peaking at 12:00 (avoids 23:45->00:00 discontinuity)
    hour_solar = np.maximum(0.0, np.sin((hours - 6.0) * math.pi / 12.0))

    regime, hw_thresh = compute_regime_index(timestamps_utc, amb)

    mat = np.column_stack(
        [
            res,
            voltage_sag,
            imbalance,
            neutral_pu,
            hour_solar,
            regime.astype(np.float64),
            amb,
        ]
    )
    finite_rows = np.all(np.isfinite(mat), axis=1)
    n_dropped = int(np.sum(~finite_rows))
    clean_mat = mat[finite_rows]
    clean_regime = regime[finite_rows]

    if clean_mat.shape[0] < 32:
        raise ValueError(
            f"Too few finite rows ({clean_mat.shape[0]}) for causal discovery after NaN filtering"
        )

    return CausalDataset(
        data=clean_mat,
        var_names=DISCOVERY_VAR_NAMES,
        dt_min=dt_min,
        regime_index=clean_regime,
        heatwave_threshold_c=hw_thresh,
        n_dropped_nan=n_dropped,
    )
