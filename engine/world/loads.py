"""Load synthesis from real CEEW 3-minute household smart-meter data (or synthetic fallback).

Phase-imbalance & neutral current assumption (DOCUMENTED):
    CEEW meters record single-phase active energy/current without per-phase power-angle
    telemetry. We assign aggregated household pools asymmetrically to phases R, Y, B and
    assume realistic lagging residential power factors (pf_r=0.92, pf_y=0.94, pf_b=0.95)
    at 120-degree phase separation, computing neutral current via exact complex phasor sum:
        I_n = |I_R * exp(-j*phi_R) + I_Y * exp(-j*(2pi/3 + phi_Y))
               + I_B * exp(+j*(2pi/3 - phi_B))|
    where phi_p = arccos(pf_p).
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from engine.physics import rated_lv_current_amps

DEFAULT_PHASE_PF: tuple[float, float, float] = (0.92, 0.94, 0.95)
PHASE_PHASOR_ASSUMPTION = (
    "DOCUMENTED ASSUMPTION: Neutral current computed by exact 3-phase complex phasor "
    "sum assuming lagging residential power factors (R=0.92, Y=0.94, B=0.95) at 120 deg."
)


@dataclasses.dataclass(frozen=True)
class HouseholdLoadPool:
    """15-minute cleaned household kW matrix of shape (T_pool, M_meters)."""

    kw_matrix: NDArray[np.float64]
    source_provenance: str  # "CEEW_REAL" or "SYNTHETIC_CEEW_FALLBACK"
    n_meters_raw: int
    n_meters_retained: int
    dropped_missing_threshold: float
    source_files: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class ThreePhaseLoad:
    """15-minute 3-phase currents, neutral current, and phase voltages for one DTR."""

    i_r_a: NDArray[np.float64]
    i_y_a: NDArray[np.float64]
    i_b_a: NDArray[np.float64]
    i_n_a: NDArray[np.float64]
    v_r_v: NDArray[np.float64]
    v_y_v: NDArray[np.float64]
    v_b_v: NDArray[np.float64]
    target_peak_pu: float
    phase_shares: tuple[float, float, float]


def complex_phasor_neutral_current(
    i_r: NDArray[np.float64],
    i_y: NDArray[np.float64],
    i_b: NDArray[np.float64],
    phase_pf: tuple[float, float, float] = DEFAULT_PHASE_PF,
) -> NDArray[np.float64]:
    """Compute exact neutral current magnitude from 3-phase currents and lagging PFs."""
    phi_r = math.acos(float(np.clip(phase_pf[0], 0.5, 1.0)))
    phi_y = math.acos(float(np.clip(phase_pf[1], 0.5, 1.0)))
    phi_b = math.acos(float(np.clip(phase_pf[2], 0.5, 1.0)))

    ang_r = -phi_r
    ang_y = -(2.0 * math.pi / 3.0) - phi_y
    ang_b = +(2.0 * math.pi / 3.0) - phi_b

    re = i_r * math.cos(ang_r) + i_y * math.cos(ang_y) + i_b * math.cos(ang_b)
    im = i_r * math.sin(ang_r) + i_y * math.sin(ang_y) + i_b * math.sin(ang_b)
    return np.hypot(re, im)


def _find_ceew_csvs(data_dir: Path, allow_synthetic_file: bool = False) -> list[Path]:
    """Locate CEEW CSVs under data_dir; prefer real files over *_SYNTHETIC.csv."""
    if not data_dir.exists():
        return []
    candidates = sorted(
        p
        for p in data_dir.rglob("*.csv")
        if "ceew" in str(p).lower() or "mathura" in p.name.lower() or "bareilly" in p.name.lower()
    )
    real_files = [p for p in candidates if "_SYNTHETIC" not in p.name.upper()]
    if real_files:
        return real_files
    return candidates if allow_synthetic_file else []


def _parse_ceew_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize CEEW CSV into columns ['ts', 'meter', 'kw'] at 15-minute intervals."""
    # Detect timestamp column by value parsing rather than fragile name assumption
    ts_col: str | None = None
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        parsed = pd.to_datetime(df[col].iloc[: min(len(df), 200)], errors="coerce", format="mixed")
        if float(parsed.notna().mean()) >= 0.8:
            ts_col = str(col)
            break
    if ts_col is None:
        raise ValueError("No parseable timestamp column found in CEEW CSV")

    # Identify meter ID column and energy/current power column
    meter_col = next((c for c in df.columns if "meter" in str(c).lower()), None)
    kwh_col = next((c for c in df.columns if "kwh" in str(c).lower()), None)
    curr_col = next((c for c in df.columns if "current" in str(c).lower()), None)
    volt_col = next((c for c in df.columns if "volt" in str(c).lower()), None)

    work = pd.DataFrame({"ts": pd.to_datetime(df[ts_col], errors="coerce", format="mixed")})
    work["meter"] = df[meter_col].astype(str) if meter_col else "MTR_01"

    if kwh_col is not None:
        # CEEW 3-min t_kWh is incremental energy in kWh over the sampling step
        kwh = pd.to_numeric(df[kwh_col], errors="coerce").clip(lower=0.0)
        work["kwh"] = kwh
        work = work.dropna(subset=["ts"])
        # Sum kWh in 15-min buckets -> multiply by 4 to obtain average kW
        resampled = (
            work.set_index("ts")
            .groupby("meter")["kwh"]
            .resample("15min")
            .sum(min_count=1)
            .mul(4.0)
            .unstack("meter")
        )
        return resampled

    if curr_col is not None:
        amps = pd.to_numeric(df[curr_col], errors="coerce").clip(lower=0.0)
        volts = pd.to_numeric(df[volt_col], errors="coerce").fillna(230.0) if volt_col else 230.0
        work["kw"] = (amps * volts * 0.93) / 1000.0
        work = work.dropna(subset=["ts"])
        return work.set_index("ts").groupby("meter")["kw"].resample("15min").mean().unstack("meter")

    raise ValueError("CEEW CSV missing recognizable kWh or current columns")


def load_ceew_household_pool(
    data_dir: Path = Path("data"),
    summer_months: tuple[int, ...] = (4, 5, 6, 7),
    max_missing_frac: float = 0.20,
    seed: int = 42,
    fallback_days: int = 30,
    fallback_households: int = 60,
) -> HouseholdLoadPool:
    """Load and clean real CEEW household 15-min profiles, or build seeded synthetic fallback."""
    real_csvs = _find_ceew_csvs(data_dir, allow_synthetic_file=False)
    if real_csvs:
        cache_path = data_dir / "ceew_pool_cache.npz"
        expected_sig = json.dumps(
            {
                "sources": [
                    [p.name, int(p.stat().st_size), int(p.stat().st_mtime_ns)] for p in real_csvs
                ],
                "summer_months": list(summer_months),
                "max_missing_frac": float(max_missing_frac),
            },
            sort_keys=True,
        )
        if cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as cached:
                    if str(cached["sig"].item()) == expected_sig:
                        return HouseholdLoadPool(
                            kw_matrix=np.array(cached["kw_matrix"], dtype=np.float64),
                            source_provenance="CEEW_REAL",
                            n_meters_raw=int(cached["n_meters_raw"].item()),
                            n_meters_retained=int(cached["n_meters_retained"].item()),
                            dropped_missing_threshold=float(cached["threshold"].item()),
                            source_files=tuple(json.loads(str(cached["source_files_json"].item()))),
                        )
            except Exception:  # noqa: BLE001
                pass

        frames: list[pd.DataFrame] = []
        for path in real_csvs:
            raw = pd.read_csv(path, low_memory=False)
            frames.append(_parse_ceew_frame(raw))
        wide = pd.concat(frames, axis=1)
        wide = wide.loc[:, ~wide.columns.duplicated()].sort_index()

        # Filter to summer window if summer timestamps exist in the dataset
        summer_mask = wide.index.month.isin(summer_months)
        if int(summer_mask.sum()) >= 96 * 7:
            wide = wide.loc[summer_mask]

        n_raw = int(wide.shape[1])
        missing_frac = wide.isna().mean(axis=0)
        keep_cols = missing_frac[missing_frac <= max_missing_frac].index
        if len(keep_cols) >= 3:
            cleaned = wide[keep_cols].interpolate(limit=8).ffill().bfill().clip(lower=0.02)
            kw_matrix = cleaned.to_numpy(dtype=np.float64)
            src_files = tuple(str(p) for p in real_csvs)
            try:
                tmp_cache = data_dir / "ceew_pool_cache.tmp.npz"
                np.savez(
                    tmp_cache,
                    sig=np.array(expected_sig),
                    kw_matrix=kw_matrix,
                    n_meters_raw=np.array(n_raw, dtype=np.int64),
                    n_meters_retained=np.array(int(cleaned.shape[1]), dtype=np.int64),
                    threshold=np.array(float(max_missing_frac), dtype=np.float64),
                    source_files_json=np.array(json.dumps(list(src_files))),
                )
                tmp_cache.replace(cache_path)
            except Exception:  # noqa: BLE001
                pass
            return HouseholdLoadPool(
                kw_matrix=kw_matrix,
                source_provenance="CEEW_REAL",
                n_meters_raw=n_raw,
                n_meters_retained=int(cleaned.shape[1]),
                dropped_missing_threshold=max_missing_frac,
                source_files=src_files,
            )

    # Seeded synthetic North-Indian summer residential household pool (fallback)
    rng = np.random.default_rng(seed)
    n_steps = fallback_days * 96
    t_idx = np.arange(n_steps, dtype=np.float64)
    hour = (t_idx * 0.25) % 24.0
    day_of_week = (t_idx // 96) % 7

    kw_mat = np.empty((n_steps, fallback_households), dtype=np.float64)
    for m in range(fallback_households):
        base_kw = rng.uniform(0.18, 0.55)
        afternoon_ac = rng.uniform(0.4, 2.2) * np.exp(
            -0.5 * ((hour - rng.uniform(14.0, 16.5)) / 2.8) ** 2
        )
        night_ac = rng.uniform(0.6, 2.6) * np.exp(
            -0.5 * ((hour - rng.uniform(21.5, 23.5)) / 2.3) ** 2
        )
        morning_peak = rng.uniform(0.2, 0.8) * np.exp(
            -0.5 * ((hour - rng.uniform(7.5, 9.5)) / 1.4) ** 2
        )
        weekend_boost = np.where(day_of_week >= 5, rng.uniform(1.03, 1.15), 1.0)
        ar_noise = rng.normal(0.0, 0.12, size=n_steps)
        # Smooth AR(1) appliance correlation
        corr = np.zeros(n_steps, dtype=np.float64)
        for t in range(1, n_steps):
            corr[t] = 0.72 * corr[t - 1] + ar_noise[t]
        kw_mat[:, m] = np.clip(
            (base_kw + morning_peak + afternoon_ac + night_ac) * weekend_boost + corr, 0.05, 8.0
        )

    return HouseholdLoadPool(
        kw_matrix=kw_mat,
        source_provenance="SYNTHETIC_CEEW_FALLBACK",
        n_meters_raw=fallback_households,
        n_meters_retained=fallback_households,
        dropped_missing_threshold=max_missing_frac,
        source_files=(),
    )


def _tile_with_shift_bootstrap(
    pool_kw: NDArray[np.float64],
    n_steps: int,
    n_households: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Bootstrap households with random daily-aligned circular shifts to fill n_steps."""
    t_pool, m_pool = pool_kw.shape
    selected = rng.integers(0, m_pool, size=n_households)
    agg = np.zeros(n_steps, dtype=np.float64)

    # Shift by integer days (multiples of 96) plus slight +-2 step jitter to preserve diurnal phase
    max_days = max(1, t_pool // 96)
    for col_idx in selected:
        series = pool_kw[:, col_idx]
        day_shift = int(rng.integers(0, max_days)) * 96
        jitter = int(rng.integers(-2, 3))
        rolled = np.roll(series, day_shift + jitter)
        if n_steps <= t_pool:
            chunk = rolled[:n_steps]
        else:
            reps = (n_steps // t_pool) + 2
            tiled = np.concatenate(
                [np.roll(series, int(rng.integers(0, max_days)) * 96) for _ in range(reps)]
            )
            chunk = tiled[:n_steps]
        scale = rng.uniform(0.85, 1.18)
        agg += chunk * scale
    return agg


def synthesize_transformer_load(
    pool: HouseholdLoadPool,
    n_steps: int,
    rated_kva: float,
    target_peak_pu: float,
    phase_shares: tuple[float, float, float],
    rng: np.random.Generator,
    rated_v_ll: float = 415.0,
    phase_pf: tuple[float, float, float] = DEFAULT_PHASE_PF,
) -> ThreePhaseLoad:
    """Aggregate bootstrapped households onto asymmetric R/Y/B phases for one transformer.

    Scales aggregate phase loads so the 99th-percentile most-loaded phase current hits
    target_peak_pu (typically 0.40 - 1.20 pu), then computes exact phasor neutral current
    and load-dependent LV phase voltages (mild voltage sag under heavy loading).
    """
    if not (0.2 <= target_peak_pu <= 1.8):
        raise ValueError(f"target_peak_pu={target_peak_pu} outside valid range [0.2, 1.8]")
    shares = np.asarray(phase_shares, dtype=np.float64)
    if np.any(shares <= 0.0):
        raise ValueError("phase_shares must be strictly positive")
    shares = shares / shares.sum()

    total_hh = max(18, int(round(rated_kva * 0.45)))
    counts = np.maximum(3, np.round(shares * total_hh).astype(int))

    kw_r = _tile_with_shift_bootstrap(pool.kw_matrix, n_steps, int(counts[0]), rng)
    kw_y = _tile_with_shift_bootstrap(pool.kw_matrix, n_steps, int(counts[1]), rng)
    kw_b = _tile_with_shift_bootstrap(pool.kw_matrix, n_steps, int(counts[2]), rng)

    # Enforce exact relative mean phase imbalance matching phase_shares
    mean_tot = float(kw_r.mean() + kw_y.mean() + kw_b.mean())
    kw_r = kw_r * ((mean_tot * shares[0]) / max(float(kw_r.mean()), 1e-6))
    kw_y = kw_y * ((mean_tot * shares[1]) / max(float(kw_y.mean()), 1e-6))
    kw_b = kw_b * ((mean_tot * shares[2]) / max(float(kw_b.mean()), 1e-6))

    v_ln_nom = rated_v_ll / math.sqrt(3.0)  # ~239.6 V
    i_rated = float(rated_lv_current_amps(rated_kva, rated_v_ll))

    i_r_raw = (kw_r * 1000.0) / (v_ln_nom * phase_pf[0])
    i_y_raw = (kw_y * 1000.0) / (v_ln_nom * phase_pf[1])
    i_b_raw = (kw_b * 1000.0) / (v_ln_nom * phase_pf[2])

    peak_raw = float(np.percentile(np.maximum.reduce([i_r_raw, i_y_raw, i_b_raw]), 99.0))
    scale = (target_peak_pu * i_rated) / max(peak_raw, 1e-6)

    i_r = i_r_raw * scale
    i_y = i_y_raw * scale
    i_b = i_b_raw * scale
    i_n = complex_phasor_neutral_current(i_r, i_y, i_b, phase_pf=phase_pf)

    # Realistic Indian LV feeder voltage with load-proportional sag (~14 V drop at 1.0 pu)
    base_v = v_ln_nom - rng.uniform(3.0, 9.0)
    v_r = np.clip(base_v - 14.0 * (i_r / i_rated) + rng.normal(0.0, 1.2, n_steps), 175.0, 255.0)
    v_y = np.clip(base_v - 14.0 * (i_y / i_rated) + rng.normal(0.0, 1.2, n_steps), 175.0, 255.0)
    v_b = np.clip(base_v - 14.0 * (i_b / i_rated) + rng.normal(0.0, 1.2, n_steps), 175.0, 255.0)

    return ThreePhaseLoad(
        i_r_a=i_r,
        i_y_a=i_y,
        i_b_a=i_b,
        i_n_a=i_n,
        v_r_v=v_r,
        v_y_v=v_y,
        v_b_v=v_b,
        target_peak_pu=target_peak_pu,
        phase_shares=(float(shares[0]), float(shares[1]), float(shares[2])),
    )
