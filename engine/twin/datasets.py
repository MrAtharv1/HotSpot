"""Real-data Tier-A loaders (Kaggle Indian IoT & ETTm1) with strict test-time sensor masking."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from engine.physics import rated_lv_current_amps
from engine.telemetry import traced
from engine.twin.features import MeterInputs


@dataclasses.dataclass(frozen=True)
class TierADataset:
    """Loaded single-transformer Tier-A validation dataset.

    NOTE: oil_temp_c and hotspot_temp_c are ground-truth sensor columns used ONLY
    for train/calibration fitting and held-out test scoring. They are NEVER placed
    inside MeterInputs (which is strictly zero-sensor).
    """

    dataset_id: str  # "kaggle_indian_iot" | "ettm1_fallback" | "synthetic_ci_standin"
    source_files: tuple[str, ...]
    meter_inputs: MeterInputs
    oil_temp_c: NDArray[np.float64]
    hotspot_temp_c: NDArray[np.float64] | None
    has_ambient_sensor: bool
    has_three_phase_currents: bool
    has_valid_winding_sensor: bool
    notes: tuple[str, ...]


def _parse_ts_column(df: pd.DataFrame) -> pd.Series:
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        parsed = pd.to_datetime(df[col].iloc[: min(len(df), 200)], errors="coerce", format="mixed")
        if float(parsed.notna().mean()) >= 0.8:
            return pd.to_datetime(df[col], errors="coerce", format="mixed")
    raise ValueError("No parseable timestamp column found")


def _load_kaggle_iot(data_dir: Path) -> TierADataset | None:
    """Load real Kaggle Indian single-transformer IoT CSV(s) if present in ./data."""
    candidates = sorted(
        p
        for p in data_dir.rglob("*.csv")
        if "_SYNTHETIC" not in p.name.upper() and "ettm1" not in p.name.lower()
    )
    temp_df: pd.DataFrame | None = None
    elec_df: pd.DataFrame | None = None
    used_files: list[str] = []

    for path in candidates:
        try:
            head = pd.read_csv(path, nrows=5)
        except Exception:  # noqa: BLE001
            continue
        cols = set(head.columns)
        if {"OTI", "ATI"}.issubset(cols) and {"IL1", "IL2", "IL3"}.issubset(cols):
            df = pd.read_csv(path, low_memory=False)
            df["_ts"] = _parse_ts_column(df)
            temp_df = df.dropna(subset=["_ts"]).sort_values("_ts")
            elec_df = temp_df
            used_files = [str(path)]
            break
        if {"OTI", "ATI"}.issubset(cols) and temp_df is None:
            df = pd.read_csv(path, low_memory=False)
            df["_ts"] = _parse_ts_column(df)
            temp_df = df.dropna(subset=["_ts"]).sort_values("_ts")
            used_files.append(str(path))
        elif {"IL1", "IL2", "IL3"}.issubset(cols) and elec_df is None:
            df = pd.read_csv(path, low_memory=False)
            df["_ts"] = _parse_ts_column(df)
            elec_df = df.dropna(subset=["_ts"]).sort_values("_ts")
            used_files.append(str(path))

    if temp_df is None or elec_df is None:
        return None

    if temp_df is elec_df:
        merged = temp_df
    else:
        merged = pd.merge_asof(
            temp_df,
            elec_df,
            on="_ts",
            direction="nearest",
            tolerance=pd.Timedelta("5min"),
        )

    merged = merged.drop_duplicates(subset=["_ts"]).sort_values("_ts").reset_index(drop=True)
    if len(merged) < 100:
        return None

    diffs = merged["_ts"].diff().dropna()
    pos_diffs = diffs[diffs > pd.Timedelta(0)]
    dt_min = float(pos_diffs.mode().iloc[0].total_seconds() / 60.0) if not pos_diffs.empty else 15.0

    il1 = pd.to_numeric(merged["IL1"], errors="coerce").to_numpy(dtype=np.float64)
    il2 = pd.to_numeric(merged["IL2"], errors="coerce").to_numpy(dtype=np.float64)
    il3 = pd.to_numeric(merged["IL3"], errors="coerce").to_numpy(dtype=np.float64)
    inut = (
        pd.to_numeric(merged["INUT"], errors="coerce").to_numpy(dtype=np.float64)
        if "INUT" in merged.columns
        else np.zeros_like(il1)
    )
    ati = pd.to_numeric(merged["ATI"], errors="coerce").to_numpy(dtype=np.float64)
    oti = pd.to_numeric(merged["OTI"], errors="coerce").to_numpy(dtype=np.float64)

    # Check whether WTI is genuinely active (some copies of the Kaggle dataset have flat 0 WTI)
    notes: list[str] = []
    wti: NDArray[np.float64] | None = None
    has_valid_wti = False
    if "WTI" in merged.columns:
        wti_raw = pd.to_numeric(merged["WTI"], errors="coerce").to_numpy(dtype=np.float64)
        finite_wti = wti_raw[np.isfinite(wti_raw)]
        if (
            finite_wti.size > 50
            and float(np.std(finite_wti)) > 0.5
            and float(np.median(finite_wti)) > 5.0
        ):
            wti = wti_raw
            has_valid_wti = True
        else:
            notes.append(
                "WTI column present in Kaggle CSV but degenerate (near-zero/constant); "
                "validating top-oil OTI directly and inferring hot-spot from physics gradient."
            )

    # Infer approximate kVA rating from 98th percentile current (assuming ~0.95 pu peak)
    peak_i = float(np.nanpercentile(np.maximum.reduce([il1, il2, il3]), 98.0))
    inferred_kva = max(25.0, round((peak_i * np.sqrt(3.0) * 415.0) / 1000.0 / 0.95, 1))
    notes.append(
        f"Nameplate kVA not in CSV header; estimated {inferred_kva} kVA from 98th-pct current."
    )

    meter_inputs = MeterInputs(
        timestamps_utc=merged["_ts"].to_numpy(dtype="datetime64[ns]"),
        i_r_a=il1,
        i_y_a=il2,
        i_b_a=il3,
        i_n_a=inut,
        ambient_c=ati,
        rated_kva=inferred_kva,
        dt_min=dt_min,
    )
    return TierADataset(
        dataset_id="kaggle_indian_iot",
        source_files=tuple(used_files),
        meter_inputs=meter_inputs,
        oil_temp_c=oti,
        hotspot_temp_c=wti,
        has_ambient_sensor=True,
        has_three_phase_currents=True,
        has_valid_winding_sensor=has_valid_wti,
        notes=tuple(notes),
    )


def _load_ettm1(data_dir: Path, max_rows: int | None = 12_000) -> TierADataset | None:
    """Load real ETTm1.csv as documented Tier-A fallback when Kaggle IoT is unavailable."""
    matches = sorted(
        p
        for p in data_dir.rglob("*.csv")
        if p.name.lower() == "ettm1.csv" and "_SYNTHETIC" not in p.name.upper()
    )
    if not matches:
        return None

    path = matches[0]
    df = pd.read_csv(path, low_memory=False)
    if not {"date", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"}.issubset(df.columns):
        return None
    if max_rows is not None and len(df) > max_rows:
        df = df.iloc[:max_rows].copy()

    ts = pd.to_datetime(df["date"], errors="coerce")
    df = df.loc[ts.notna()].reset_index(drop=True)
    ts = ts.loc[ts.notna()].reset_index(drop=True)

    # Construct 3 apparent-load proxy channels from (HUFL/HULL, MUFL/MULL, LUFL/LULL)
    s_h = np.hypot(df["HUFL"].to_numpy(dtype=np.float64), df["HULL"].to_numpy(dtype=np.float64))
    s_m = np.hypot(df["MUFL"].to_numpy(dtype=np.float64), df["MULL"].to_numpy(dtype=np.float64))
    s_l = np.hypot(df["LUFL"].to_numpy(dtype=np.float64), df["LULL"].to_numpy(dtype=np.float64))
    s_tot = s_h + s_m + s_l

    # Map proxy apparent load onto 100 kVA / 415 V rated current scale using train 95th pct
    train_end = int(round(len(df) * 0.60))
    p95_train = max(float(np.percentile(s_tot[:train_end], 95.0)), 1e-6)
    i_rated = float(rated_lv_current_amps(100.0, 415.0))
    scale = (0.95 * i_rated) / p95_train

    i_eq = np.maximum(0.0, s_tot * scale)
    # ETTm1 lacks ambient temperature; use constant 20 C baseline and document honestly
    ambient_proxy = np.full(len(df), 20.0, dtype=np.float64)
    oil_temp = pd.to_numeric(df["OT"], errors="coerce").to_numpy(dtype=np.float64)

    meter_inputs = MeterInputs(
        timestamps_utc=ts.to_numpy(dtype="datetime64[ns]"),
        i_r_a=i_eq,
        i_y_a=i_eq,
        i_b_a=i_eq,
        i_n_a=np.zeros(len(df), dtype=np.float64),
        ambient_c=ambient_proxy,
        rated_kva=100.0,
        dt_min=15.0,
    )
    notes = (
        "Tier-A fallback active (ETTm1): dataset lacks ambient temperature (ATI), 3-phase "
        "current unbalance (IL1-IL3, INUT), and winding hot-spot sensor (WTI).",
        "Ambient is fixed to a 20 C constant baseline; seasonal ambient drift therefore "
        "shows up in thermal residuals (softens ambient-extrapolation claims on ETTm1).",
    )
    return TierADataset(
        dataset_id="ettm1_fallback",
        source_files=(str(path),),
        meter_inputs=meter_inputs,
        oil_temp_c=oil_temp,
        hotspot_temp_c=None,
        has_ambient_sensor=False,
        has_three_phase_currents=False,
        has_valid_winding_sensor=False,
        notes=notes,
    )


@traced("load")
def load_tier_a_dataset(
    data_dir: Path = Path("data"),
    prefer: str = "auto",
    max_ettm1_rows: int | None = 12_000,
) -> TierADataset:
    """Select and load Tier-A thermal validation dataset (Kaggle IoT preferred, ETTm1 fallback)."""
    if prefer in ("auto", "kaggle"):
        kg = _load_kaggle_iot(data_dir)
        if kg is not None:
            return kg
        if prefer == "kaggle":
            raise FileNotFoundError(f"Real Kaggle Indian IoT CSV not found under {data_dir}")

    if prefer in ("auto", "ettm1"):
        et = _load_ettm1(data_dir, max_rows=max_ettm1_rows)
        if et is not None:
            return et
        if prefer == "ettm1":
            raise FileNotFoundError(f"Real ETTm1.csv not found under {data_dir}")

    raise FileNotFoundError(
        f"No real Tier-A dataset (Kaggle IoT or ETTm1.csv) found under {data_dir}. "
        "Run `make fetch-data` first."
    )
