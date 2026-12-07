"""Observation realism layer: strictly utility-observable data with meter artifacts.

Models:
    - Multiplicative CT-ratio bias (hidden latent applied ONLY to observed currents)
    - Gaussian sensor noise on currents, voltages, and ambient temperature
    - 5-20% contiguous dropout bursts (NaN gaps)
    - Backfill bursts (stale frozen repeats / delayed re-transmission streaks)

NEVER exposes moisture, cooling degradation, repair history, CT error, or true temperature.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import NDArray

from engine.world.truth import TrueTransformerRecord


@dataclasses.dataclass(frozen=True)
class ObservationNoiseConfig:
    """Realistic smart-meter & weather observation noise parameters."""

    current_rel_noise_std: float = 0.015  # 1.5% relative current meter noise
    voltage_noise_std_v: float = 1.0
    ambient_noise_std_c: float = 0.6
    dropout_rate_min: float = 0.05  # 5% minimum dropout fraction
    dropout_rate_max: float = 0.20  # 20% maximum dropout fraction
    dropout_mean_burst_steps: int = 8  # ~2-hour typical comms outage burst
    backfill_burst_rate: float = 0.025  # ~2.5% frozen/backfill burst segments


@dataclasses.dataclass(frozen=True)
class ObservedWindow:
    """Strictly utility-observable transformer slice returned by world.observe()."""

    dt_id: str
    rated_kva: float
    install_year: int
    rated_v_ll: float
    dt_min: float
    timestamps_utc: NDArray[np.datetime64]  # Shape (W,)
    i_r_a: NDArray[np.float64]  # Observed phase-R current [A] (may contain NaN)
    i_y_a: NDArray[np.float64]  # Observed phase-Y current [A] (may contain NaN)
    i_b_a: NDArray[np.float64]  # Observed phase-B current [A] (may contain NaN)
    i_n_a: NDArray[np.float64]  # Observed neutral current [A] (may contain NaN)
    v_r_v: NDArray[np.float64]  # Observed phase-R voltage [V]
    v_y_v: NDArray[np.float64]  # Observed phase-Y voltage [V]
    v_b_v: NDArray[np.float64]  # Observed phase-B voltage [V]
    ambient_c: NDArray[np.float64]  # Observed weather ambient [deg C]
    is_dropout: NDArray[np.bool_]  # Missing telemetry mask
    is_backfill: NDArray[np.bool_]  # Stale/backfill telemetry mask


def _generate_burst_mask(
    n_steps: int,
    target_frac: float,
    mean_burst_len: int,
    rng: np.random.Generator,
) -> NDArray[np.bool_]:
    """Generate contiguous burst mask hitting target_frac within tight bounds."""
    mask = np.zeros(n_steps, dtype=bool)
    target_count = int(round(n_steps * target_frac))
    if target_count <= 0:
        return mask

    filled = 0
    attempts = 0
    max_attempts = max(200, n_steps)
    while filled < target_count and attempts < max_attempts:
        attempts += 1
        burst_len = max(2, int(rng.geometric(1.0 / max(mean_burst_len, 2))))
        burst_len = min(burst_len, target_count - filled, max(2, n_steps // 10))
        start = int(rng.integers(0, max(1, n_steps - burst_len)))
        end = min(n_steps, start + burst_len)
        new_ones = int(np.sum(~mask[start:end]))
        if new_ones > 0:
            mask[start:end] = True
            filled += new_ones
    return mask


def generate_observed_series(
    record: TrueTransformerRecord,
    dt_min: float,
    cfg: ObservationNoiseConfig,
    rng: np.random.Generator,
) -> ObservedWindow:
    """Apply CT error, Gaussian meter noise, 5-20% dropout bursts, and backfill bursts."""
    n_steps = len(record.timestamps_utc)
    ct = record.latents.ct_ratio_error

    # Observed currents incorporate hidden CT ratio error + measurement noise
    i_r = np.maximum(
        0.0, record.i_r_true_a * ct * (1.0 + rng.normal(0.0, cfg.current_rel_noise_std, n_steps))
    )
    i_y = np.maximum(
        0.0, record.i_y_true_a * ct * (1.0 + rng.normal(0.0, cfg.current_rel_noise_std, n_steps))
    )
    i_b = np.maximum(
        0.0, record.i_b_true_a * ct * (1.0 + rng.normal(0.0, cfg.current_rel_noise_std, n_steps))
    )
    i_n = np.maximum(
        0.0,
        record.i_n_true_a * ct * (1.0 + rng.normal(0.0, cfg.current_rel_noise_std * 1.5, n_steps)),
    )

    v_r = record.v_r_true_v + rng.normal(0.0, cfg.voltage_noise_std_v, n_steps)
    v_y = record.v_y_true_v + rng.normal(0.0, cfg.voltage_noise_std_v, n_steps)
    v_b = record.v_b_true_v + rng.normal(0.0, cfg.voltage_noise_std_v, n_steps)
    amb = record.ambient_true_c + rng.normal(0.0, cfg.ambient_noise_std_c, n_steps)

    # 5-20% dropout bursts
    dropout_frac = float(rng.uniform(cfg.dropout_rate_min, cfg.dropout_rate_max))
    dropout_mask = _generate_burst_mask(
        n_steps,
        target_frac=dropout_frac,
        mean_burst_len=cfg.dropout_mean_burst_steps,
        rng=rng,
    )

    # Backfill bursts: frozen stale meter values immediately re-emitted in short bursts
    backfill_mask = np.zeros(n_steps, dtype=bool)
    n_backfill_bursts = max(1, int(round((n_steps * cfg.backfill_burst_rate) / 4.0)))
    for _ in range(n_backfill_bursts):
        b_len = int(rng.integers(3, 8))
        if n_steps <= b_len + 2:
            break
        start = int(rng.integers(1, n_steps - b_len))
        if not np.any(dropout_mask[start - 1 : start + b_len]):
            backfill_mask[start : start + b_len] = True
            i_r[start : start + b_len] = i_r[start - 1]
            i_y[start : start + b_len] = i_y[start - 1]
            i_b[start : start + b_len] = i_b[start - 1]
            i_n[start : start + b_len] = i_n[start - 1]

    # Mask meter telemetry during comms dropouts (ambient comes from weather API, stays observed)
    for arr in (i_r, i_y, i_b, i_n, v_r, v_y, v_b):
        arr[dropout_mask] = np.nan

    return ObservedWindow(
        dt_id=record.latents.dt_id,
        rated_kva=record.latents.rated_kva,
        install_year=record.latents.install_year,
        rated_v_ll=record.latents.rated_v_ll,
        dt_min=dt_min,
        timestamps_utc=record.timestamps_utc.copy(),
        i_r_a=i_r,
        i_y_a=i_y,
        i_b_a=i_b,
        i_n_a=i_n,
        v_r_v=v_r,
        v_y_v=v_y,
        v_b_v=v_b,
        ambient_c=amb,
        is_dropout=dropout_mask,
        is_backfill=backfill_mask,
    )


def slice_observed_window(obs: ObservedWindow, start_idx: int, end_idx: int) -> ObservedWindow:
    """Return a clean time-slice [start_idx:end_idx] of an ObservedWindow."""
    s = slice(start_idx, end_idx)
    return ObservedWindow(
        dt_id=obs.dt_id,
        rated_kva=obs.rated_kva,
        install_year=obs.install_year,
        rated_v_ll=obs.rated_v_ll,
        dt_min=obs.dt_min,
        timestamps_utc=obs.timestamps_utc[s].copy(),
        i_r_a=obs.i_r_a[s].copy(),
        i_y_a=obs.i_y_a[s].copy(),
        i_b_a=obs.i_b_a[s].copy(),
        i_n_a=obs.i_n_a[s].copy(),
        v_r_v=obs.v_r_v[s].copy(),
        v_y_v=obs.v_y_v[s].copy(),
        v_b_v=obs.v_b_v[s].copy(),
        ambient_c=obs.ambient_c[s].copy(),
        is_dropout=obs.is_dropout[s].copy(),
        is_backfill=obs.is_backfill[s].copy(),
    )
