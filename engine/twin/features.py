"""Meter input schemas, strict time-blocked splitting, causal imputation, and lagged features.

Zero-sensor & anti-leakage contract:
    - MeterInputs contains ONLY utility-observable meter + ambient weather channels.
    - Imputation is strictly causal (past values only; never backward-fills from future).
    - Lagged features use only lags >= 0 of meter, weather, and physics-inferred states.
    - This module NEVER imports hidden simulator ground-truth records.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from numpy.typing import NDArray

from engine.physics import effective_load_pu, rated_lv_current_amps


@dataclasses.dataclass(frozen=True)
class MeterInputs:
    """Strictly utility-observable meter & weather inputs (zero temperature sensors)."""

    timestamps_utc: NDArray[np.datetime64]  # Shape (T,)
    i_r_a: NDArray[np.float64]  # Phase-R current [A] (may contain NaN)
    i_y_a: NDArray[np.float64]  # Phase-Y current [A] (may contain NaN)
    i_b_a: NDArray[np.float64]  # Phase-B current [A] (may contain NaN)
    i_n_a: NDArray[np.float64]  # Neutral current [A] (may contain NaN)
    ambient_c: NDArray[np.float64]  # Ambient temperature [deg C] (may contain NaN)
    rated_kva: float
    dt_min: float = 15.0
    rated_v_ll: float = 415.0

    def __len__(self) -> int:
        return int(len(self.timestamps_utc))

    def slice(self, start: int, end: int) -> MeterInputs:
        """Return contiguous chronological slice [start:end]."""
        s = slice(start, end)
        return MeterInputs(
            timestamps_utc=self.timestamps_utc[s].copy(),
            i_r_a=self.i_r_a[s].copy(),
            i_y_a=self.i_y_a[s].copy(),
            i_b_a=self.i_b_a[s].copy(),
            i_n_a=self.i_n_a[s].copy(),
            ambient_c=self.ambient_c[s].copy(),
            rated_kva=self.rated_kva,
            dt_min=self.dt_min,
            rated_v_ll=self.rated_v_ll,
        )


@dataclasses.dataclass(frozen=True)
class TimeBlockedSplit:
    """Contiguous chronological train / calibration / test index boundaries."""

    n_total: int
    train_slice: slice
    cal_slice: slice
    test_slice: slice


def make_time_blocked_split(
    n_total: int,
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
) -> TimeBlockedSplit:
    """Construct strict contiguous time-blocked splits (never random/shuffled)."""
    if n_total < 30:
        raise ValueError(f"Need at least 30 timesteps for train/cal/test split; got {n_total}")
    if not (0.1 < train_frac < 0.9) or not (0.05 < cal_frac < 0.5):
        raise ValueError("Invalid split fractions")
    if train_frac + cal_frac >= 0.95:
        raise ValueError("train_frac + cal_frac must leave >= 5% for test")

    i_train = int(round(n_total * train_frac))
    i_cal = int(round(n_total * (train_frac + cal_frac)))
    i_train = max(10, min(i_train, n_total - 20))
    i_cal = max(i_train + 5, min(i_cal, n_total - 5))

    return TimeBlockedSplit(
        n_total=n_total,
        train_slice=slice(0, i_train),
        cal_slice=slice(i_train, i_cal),
        test_slice=slice(i_cal, n_total),
    )


@dataclasses.dataclass(frozen=True)
class ImputerDefaults:
    """Training-window fallback medians used strictly for leading NaNs (no future lookahead)."""

    i_r_med: float
    i_y_med: float
    i_b_med: float
    i_n_med: float
    ambient_med: float


def fit_causal_imputer(inputs: MeterInputs) -> ImputerDefaults:
    """Compute fallback channel medians strictly on the training window."""

    def _safe_med(arr: NDArray[np.float64], fallback: float) -> float:
        finite = arr[np.isfinite(arr)]
        return float(np.median(finite)) if finite.size > 0 else fallback

    return ImputerDefaults(
        i_r_med=_safe_med(inputs.i_r_a, 0.0),
        i_y_med=_safe_med(inputs.i_y_a, 0.0),
        i_b_med=_safe_med(inputs.i_b_a, 0.0),
        i_n_med=_safe_med(inputs.i_n_a, 0.0),
        ambient_med=_safe_med(inputs.ambient_c, 25.0),
    )


def _causal_ffill_1d(arr: NDArray[np.float64], init_fill: float) -> NDArray[np.float64]:
    """Forward-fill NaNs strictly from past observations; leading NaNs use init_fill."""
    out = np.asarray(arr, dtype=np.float64).copy()
    last = float(init_fill)
    for t in range(out.shape[0]):
        val = out[t]
        if np.isfinite(val):
            last = float(val)
        else:
            out[t] = last
    return out


def clean_meter_inputs_causal(
    inputs: MeterInputs,
    defaults: ImputerDefaults | None = None,
) -> MeterInputs:
    """Causally forward-fill meter and ambient channels without ever peeking ahead."""
    imp = defaults or fit_causal_imputer(inputs)
    return MeterInputs(
        timestamps_utc=inputs.timestamps_utc.copy(),
        i_r_a=np.maximum(0.0, _causal_ffill_1d(inputs.i_r_a, imp.i_r_med)),
        i_y_a=np.maximum(0.0, _causal_ffill_1d(inputs.i_y_a, imp.i_y_med)),
        i_b_a=np.maximum(0.0, _causal_ffill_1d(inputs.i_b_a, imp.i_b_med)),
        i_n_a=np.maximum(0.0, _causal_ffill_1d(inputs.i_n_a, imp.i_n_med)),
        ambient_c=_causal_ffill_1d(inputs.ambient_c, imp.ambient_med),
        rated_kva=inputs.rated_kva,
        dt_min=inputs.dt_min,
        rated_v_ll=inputs.rated_v_ll,
    )


def _causal_lag(arr: NDArray[np.float64], lag: int) -> NDArray[np.float64]:
    """Shift series right by `lag` steps, padding the start with arr[0] (causal only)."""
    if lag <= 0:
        return arr.copy()
    out = np.empty_like(arr, dtype=np.float64)
    if lag >= len(arr):
        out[:] = arr[0]
        return out
    out[:lag] = arr[0]
    out[lag:] = arr[:-lag]
    return out


def _causal_rolling_mean(arr: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Strictly causal trailing rolling mean of length `window`."""
    w = max(1, int(window))
    n = len(arr)
    csum = np.cumsum(arr, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    for t in range(n):
        if t < w:
            out[t] = csum[t] / float(t + 1)
        else:
            out[t] = (csum[t] - csum[t - w]) / float(w)
    return out


def _hour_of_day(timestamps_utc: NDArray[np.datetime64]) -> NDArray[np.float64]:
    """Extract fractional hour of day in [0, 24) from datetime64 timestamps."""
    secs = timestamps_utc.astype("datetime64[s]").astype(np.int64)
    return ((secs % 86_400) / 3600.0).astype(np.float64)


def build_lagged_features(
    clean_inputs: MeterInputs,
    gamma_neutral: float = 0.5,
    physics_theta_o_c: NDArray[np.float64] | None = None,
    physics_theta_h_c: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Build strictly causal lagged features from meter + weather (+ optional physics outputs).

    NEVER uses ground-truth oil/winding temperatures (those are masked at test time).
    """
    i_rated = float(rated_lv_current_amps(clean_inputs.rated_kva, clean_inputs.rated_v_ll))
    k_eff = effective_load_pu(
        clean_inputs.i_r_a,
        clean_inputs.i_y_a,
        clean_inputs.i_b_a,
        i_rated,
        i_neutral=clean_inputs.i_n_a,
        gamma=gamma_neutral,
    )
    k_mean = ((clean_inputs.i_r_a + clean_inputs.i_y_a + clean_inputs.i_b_a) / 3.0) / i_rated
    k_max = (
        np.maximum.reduce([clean_inputs.i_r_a, clean_inputs.i_y_a, clean_inputs.i_b_a]) / i_rated
    )
    k_neutral = clean_inputs.i_n_a / i_rated
    imbalance = k_max / np.maximum(k_mean, 0.05)

    amb = clean_inputs.ambient_c
    steps_per_hour = max(1, int(round(60.0 / clean_inputs.dt_min)))
    hours = _hour_of_day(clean_inputs.timestamps_utc)

    cols: list[NDArray[np.float64]] = [
        k_eff,
        k_eff * k_eff,
        k_mean,
        k_neutral,
        imbalance,
        amb,
        # Lagged load & ambient (1h, 3h, 6h)
        _causal_lag(k_eff, steps_per_hour),
        _causal_lag(k_eff, 3 * steps_per_hour),
        _causal_lag(k_eff, 6 * steps_per_hour),
        _causal_lag(amb, steps_per_hour),
        _causal_lag(amb, 3 * steps_per_hour),
        _causal_lag(amb, 6 * steps_per_hour),
        # Trailing rolling means (1h, 4h, 12h) to capture thermal memory
        _causal_rolling_mean(k_eff, steps_per_hour),
        _causal_rolling_mean(k_eff, 4 * steps_per_hour),
        _causal_rolling_mean(k_eff, 12 * steps_per_hour),
        _causal_rolling_mean(amb, 4 * steps_per_hour),
        _causal_rolling_mean(amb, 12 * steps_per_hour),
        # Rate of change (causal 1h difference)
        k_eff - _causal_lag(k_eff, steps_per_hour),
        amb - _causal_lag(amb, steps_per_hour),
        # Diurnal solar heating cycle proxies
        np.sin(2.0 * math.pi * hours / 24.0),
        np.cos(2.0 * math.pi * hours / 24.0),
    ]
    names: list[str] = [
        "k_eff",
        "k_eff_sq",
        "k_mean",
        "k_neutral",
        "imbalance",
        "ambient_c",
        "k_eff_lag_1h",
        "k_eff_lag_3h",
        "k_eff_lag_6h",
        "ambient_lag_1h",
        "ambient_lag_3h",
        "ambient_lag_6h",
        "k_eff_roll_1h",
        "k_eff_roll_4h",
        "k_eff_roll_12h",
        "ambient_roll_4h",
        "ambient_roll_12h",
        "k_eff_diff_1h",
        "ambient_diff_1h",
        "hour_sin",
        "hour_cos",
    ]

    if physics_theta_o_c is not None:
        cols.extend(
            [
                physics_theta_o_c,
                physics_theta_o_c - amb,
                physics_theta_o_c - _causal_lag(physics_theta_o_c, steps_per_hour),
            ]
        )
        names.extend(["phys_theta_o_c", "phys_oil_rise_k", "phys_oil_diff_1h"])

    if physics_theta_h_c is not None:
        cols.append(physics_theta_h_c)
        names.append("phys_theta_h_c")

    return np.column_stack(cols).astype(np.float64), tuple(names)
