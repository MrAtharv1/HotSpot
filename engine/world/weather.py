"""Ambient weather loader: cached Open-Meteo historical archive with seeded heatwave fallback."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from numpy.typing import NDArray

# Default coordinates: Mathura, Uttar Pradesh (matches CEEW smart-meter region)
DEFAULT_LAT = 27.4924
DEFAULT_LON = 77.6737
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


@dataclasses.dataclass(frozen=True)
class WeatherSeries:
    """15-minute ambient temperature series for the fleet simulation window."""

    timestamps_utc: NDArray[np.datetime64]  # Shape (T,)
    ambient_c: NDArray[np.float64]  # Shape (T,)
    source_provenance: str  # "OPEN_METEO_ARCHIVE" or "SYNTHETIC_HEATWAVE_GENERATOR"
    cache_path: str | None


def _generate_synthetic_weather(
    start_date: str,
    n_days: int,
    seed: int,
) -> WeatherSeries:
    """Seeded North-Indian pre-monsoon diurnal + multi-day heatwave generator."""
    rng = np.random.default_rng(seed)
    n_steps = n_days * 96
    ts = pd.date_range(start=f"{start_date} 00:00:00", periods=n_steps, freq="15min")
    hours = np.arange(n_steps, dtype=np.float64) * 0.25
    days = hours / 24.0

    # Seasonal envelope peaking around day 45-65 (May/June in UP/NCR)
    seasonal = 32.0 + 6.5 * np.sin(math.pi * np.clip(days / max(n_days, 1), 0.0, 1.0))

    # Diurnal swing (~13 C peak-to-trough, min ~05:00, max ~15:00)
    diurnal = 6.5 * np.sin((hours % 24.0 - 9.0) * math.pi / 12.0)

    # Synoptic multi-day AR(1) weather + 2 explicit 5-day heatwave clusters (+5.5 C)
    daily_syn = np.zeros(n_days, dtype=np.float64)
    for d in range(1, n_days):
        daily_syn[d] = 0.78 * daily_syn[d - 1] + rng.normal(0.0, 1.2)

    hw1_center = max(12.0, n_days * 0.35)
    hw2_center = max(25.0, n_days * 0.68)
    day_grid = np.arange(n_days, dtype=np.float64)
    heatwaves = 5.8 * np.exp(-0.5 * ((day_grid - hw1_center) / 2.6) ** 2) + 6.2 * np.exp(
        -0.5 * ((day_grid - hw2_center) / 2.8) ** 2
    )
    daily_offset = np.repeat(daily_syn + heatwaves, 96)

    micro_noise = rng.normal(0.0, 0.25, size=n_steps)
    ambient = np.clip(seasonal + diurnal + daily_offset + micro_noise, 14.0, 48.5)
    return WeatherSeries(
        timestamps_utc=ts.to_numpy(dtype="datetime64[ns]"),
        ambient_c=ambient,
        source_provenance="SYNTHETIC_HEATWAVE_GENERATOR",
        cache_path=None,
    )


def load_weather_series(
    start_date: str = "2020-04-01",
    n_days: int = 120,
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    cache_dir: Path = Path("data"),
    allow_network: bool = True,
    seed: int = 42,
    timeout_s: int = 15,
) -> WeatherSeries:
    """Load 15-min ambient temperature from cached Open-Meteo archive or synthetic fallback."""
    start_ts = pd.Timestamp(start_date)
    end_ts = start_ts + pd.Timedelta(days=n_days - 1)
    cache_file = cache_dir / f"weather_openmeteo_{lat:.2f}_{lon:.2f}_{start_date}_{n_days}d.json"

    hourly_data: dict[str, list[object]] | None = None
    if cache_file.exists():
        try:
            hourly_data = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            hourly_data = None

    if hourly_data is None and allow_network:
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_ts.strftime("%Y-%m-%d"),
            "end_date": end_ts.strftime("%Y-%m-%d"),
            "hourly": "temperature_2m",
            "timezone": "UTC",
        }
        try:
            resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout_s)
            resp.raise_for_status()
            payload = resp.json()
            if "hourly" in payload and "temperature_2m" in payload["hourly"]:
                hourly_data = payload["hourly"]
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(hourly_data), encoding="utf-8")
        except Exception:  # noqa: BLE001
            hourly_data = None

    if hourly_data is not None:
        df_h = pd.DataFrame(
            {
                "ts": pd.to_datetime(hourly_data["time"]),
                "temp_c": pd.to_numeric(hourly_data["temperature_2m"], errors="coerce"),
            }
        ).set_index("ts")
        target_idx = pd.date_range(start=start_ts, periods=n_days * 96, freq="15min")
        interp = (
            df_h["temp_c"]
            .reindex(df_h.index.union(target_idx))
            .interpolate(method="time")
            .reindex(target_idx)
            .ffill()
            .bfill()
        )
        if not interp.isna().any():
            return WeatherSeries(
                timestamps_utc=target_idx.to_numpy(dtype="datetime64[ns]"),
                ambient_c=interp.to_numpy(dtype=np.float64),
                source_provenance="OPEN_METEO_ARCHIVE",
                cache_path=str(cache_file),
            )

    return _generate_synthetic_weather(start_date=start_date, n_days=n_days, seed=seed)
