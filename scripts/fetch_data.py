"""Fetch public datasets for HOTSPOT (CausalTwin) or emit *_SYNTHETIC.csv stand-ins.

Raw datasets live in ./data (gitignored) and are NEVER committed.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ETTM1_RAW_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv"
CEEW_DOI = "doi:10.7910/DVN/GOCHJH"
CEEW_PAGE_URL = f"https://dataverse.harvard.edu/dataset.xhtml?persistentId={CEEW_DOI}"
CEEW_API_URL = f"https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId={CEEW_DOI}"
KAGGLE_SLUG = "sreshta140/ai-transformer-monitoring"
KAGGLE_URL = f"https://www.kaggle.com/datasets/{KAGGLE_SLUG}"

LICENSE_NOTES = """HOTSPOT / CausalTwin — Local Dataset License Notes (DO NOT COMMIT RAW DATA)
==========================================================================
1. Kaggle Indian Single-Transformer IoT Dataset
   - Source: https://www.kaggle.com/datasets/sreshta140/ai-transformer-monitoring
   - License: Verify license badge on Kaggle page prior to redistribution; keep CSVs local only.

2. CEEW Smart Meter Data (Mathura and Bareilly, India)
   - Source: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/GOCHJH
   - License: CC0 1.0 Public Domain Dedication (CEEW, Harvard Dataverse).
   - Attribution: CEEW (2021), Smart meter data from Mathura & Bareilly, doi:10.7910/DVN/GOCHJH.

3. Electricity Transformer Dataset (ETTm1)
   - Source: https://github.com/zhouhaoyi/ETDataset/blob/main/ETT-small/ETTm1.csv
   - Reference: Zhou et al., "Informer: Beyond Efficient Transformer", AAAI 2021.
   - Note: Keep raw CSVs gitignored; cite Informer paper in docs and benchmark reports.
"""


def write_license_notes(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "LICENSES.txt").write_text(LICENSE_NOTES, encoding="utf-8")


def fetch_ettm1(data_dir: Path, timeout_s: int = 30) -> bool:
    """Download ETTm1.csv directly from GitHub."""
    out_path = data_dir / "ETTm1.csv"
    if out_path.exists():
        print(f"[ETTm1] Already present: {out_path}")
        return True
    print(f"[ETTm1] Downloading from {ETTM1_RAW_URL} ...")
    try:
        resp = requests.get(ETTM1_RAW_URL, timeout=timeout_s)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        print(f"[ETTm1] Saved {len(resp.content):,} bytes -> {out_path}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[ETTm1] Download failed ({exc}).")
        print(f"  Manual step: curl -L {ETTM1_RAW_URL} -o {out_path}")
        return False


def fetch_kaggle_iot(data_dir: Path) -> bool:
    """Download Kaggle Indian single-transformer IoT dataset if kaggle CLI + creds exist."""
    target_dir = data_dir / "kaggle_iot"
    if target_dir.exists() and list(target_dir.glob("*.csv")):
        print(f"[Kaggle IoT] Already present in {target_dir}")
        return True

    kaggle_bin = shutil.which("kaggle")
    creds = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_bin or not creds.exists():
        print(
            "[Kaggle IoT] Skipped automatic download (missing kaggle CLI or ~/.kaggle/kaggle.json)."
        )
        print("  Manual steps:")
        print(f"    1. Visit {KAGGLE_URL} and accept dataset terms.")
        print(
            "    2. Place API token in ~/.kaggle/kaggle.json (chmod 600), or download ZIP manually."
        )
        print(f"    3. Run: kaggle datasets download -d {KAGGLE_SLUG} -p {target_dir} --unzip")
        return False

    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                kaggle_bin,
                "datasets",
                "download",
                "-d",
                KAGGLE_SLUG,
                "-p",
                str(target_dir),
                "--unzip",
            ],
            check=True,
        )
        print(f"[Kaggle IoT] Downloaded and extracted into {target_dir}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[Kaggle IoT] CLI download failed ({exc}). Download manually from {KAGGLE_URL}.")
        return False


def fetch_ceew_metadata_or_files(data_dir: Path, timeout_s: int = 30) -> bool:
    """Query Harvard Dataverse API for CEEW file list; print exact manual steps if blocked."""
    target_dir = data_dir / "ceew_smart_meter"
    if target_dir.exists() and list(target_dir.glob("*.csv")):
        print(f"[CEEW] Already present in {target_dir}")
        return True

    print(f"[CEEW] Checking Harvard Dataverse metadata ({CEEW_DOI}) ...")
    try:
        resp = requests.get(CEEW_API_URL, timeout=timeout_s)
        resp.raise_for_status()
        meta = resp.json()
        files = meta.get("data", {}).get("latestVersion", {}).get("files", [])
        csv_files = [
            f
            for f in files
            if str(f.get("dataFile", {}).get("filename", "")).lower().endswith(".csv")
        ]
        if not csv_files:
            raise RuntimeError("No CSV entries found in Dataverse API metadata response.")

        print(f"[CEEW] Found {len(csv_files)} CSV file(s) on Harvard Dataverse.")
        print("  Note: Full CEEW CSV archives are large (hundreds of MB). To download via CLI:")
        for entry in csv_files[:5]:
            df_meta = entry["dataFile"]
            file_id = df_meta["id"]
            fname = df_meta["filename"]
            print(
                f"    curl -L 'https://dataverse.harvard.edu/api/access/datafile/{file_id}' "
                f"-o '{target_dir / fname}'"
            )
        print(f"  Or download directly in browser: {CEEW_PAGE_URL}")
        return False
    except Exception as exc:  # noqa: BLE001
        print(f"[CEEW] Metadata query unavailable ({exc}).")
        print(
            f"  Manual step: download Mathura/Bareilly CSVs from {CEEW_PAGE_URL} into {target_dir}/"
        )
        return False


def generate_synthetic_standins(data_dir: Path, seed: int) -> None:
    """Emit clearly named *_SYNTHETIC.csv stand-ins for smoke testing when real data is absent."""
    rng = np.random.default_rng(seed)

    # 1. Synthetic IoT transformer stand-in (15-min interval, 7 days = 672 rows)
    iot_path = data_dir / "kaggle_iot_SYNTHETIC.csv"
    if not iot_path.exists():
        ts = pd.date_range("2025-05-01 00:00:00", periods=672, freq="15min")
        hour = ts.hour + ts.minute / 60.0
        ati = 34.0 + 7.0 * np.sin((hour - 9.0) * np.pi / 12.0) + rng.normal(0.0, 0.5, len(ts))
        load_factor = 0.65 + 0.25 * np.sin((hour - 13.0) * np.pi / 12.0)
        il1 = np.clip(110.0 * load_factor + rng.normal(0.0, 4.0, len(ts)), 10.0, 220.0)
        il2 = np.clip(105.0 * load_factor + rng.normal(0.0, 4.0, len(ts)), 10.0, 220.0)
        il3 = np.clip(95.0 * load_factor + rng.normal(0.0, 4.0, len(ts)), 10.0, 220.0)
        inut = np.abs(il1 - 0.5 * (il2 + il3)) + rng.uniform(1.0, 5.0, len(ts))
        oti = ati + 18.0 + 16.0 * (load_factor**2) + rng.normal(0.0, 0.4, len(ts))
        wti = oti + 10.0 + 8.0 * (load_factor**1.6) + rng.normal(0.0, 0.4, len(ts))

        pd.DataFrame(
            {
                "DeviceTimeStamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "OTI": np.round(oti, 2),
                "WTI": np.round(wti, 2),
                "ATI": np.round(ati, 2),
                "OLI": np.round(rng.normal(55.0, 2.0, len(ts)), 2),
                "VL1": np.round(rng.normal(230.0, 4.0, len(ts)), 2),
                "VL2": np.round(rng.normal(229.0, 4.0, len(ts)), 2),
                "VL3": np.round(rng.normal(231.0, 4.0, len(ts)), 2),
                "IL1": np.round(il1, 2),
                "IL2": np.round(il2, 2),
                "IL3": np.round(il3, 2),
                "INUT": np.round(inut, 2),
                "OTI_A": (oti > 80.0).astype(int),
                "OTI_T": (oti > 90.0).astype(int),
                "MOG_A": np.zeros(len(ts), dtype=int),
            }
        ).to_csv(iot_path, index=False)
        print(f"[SYNTHETIC] Wrote stand-in: {iot_path}")

    # 2. Synthetic CEEW 3-minute household smart-meter stand-in (2 days = 960 rows)
    ceew_path = data_dir / "ceew_mathura_SYNTHETIC.csv"
    if not ceew_path.exists():
        ts = pd.date_range("2020-06-01 00:00:00", periods=960, freq="3min")
        hour = ts.hour + ts.minute / 60.0
        kw = np.clip(
            0.8 + 0.9 * np.sin((hour - 14.0) * np.pi / 12.0) + rng.normal(0.0, 0.15, len(ts)),
            0.05,
            5.0,
        )
        pd.DataFrame(
            {
                "x_Timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "t_kWh": np.round(kw * (3.0 / 60.0), 4),
                "z_Avg Voltage (Volt)": np.round(rng.normal(228.0, 5.0, len(ts)), 2),
                "z_Avg Current (Amp)": np.round(kw * 1000.0 / 228.0, 2),
                "y_Freq (Hz)": np.round(rng.normal(50.0, 0.05, len(ts)), 3),
                "meter": "SYNTH_MTR_01",
            }
        ).to_csv(ceew_path, index=False)
        print(f"[SYNTHETIC] Wrote stand-in: {ceew_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download HOTSPOT datasets or create synthetic stand-ins"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--ettm1", action="store_true")
    parser.add_argument("--kaggle", action="store_true")
    parser.add_argument("--ceew", action="store_true")
    parser.add_argument("--synthetic-fallback", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    write_license_notes(args.data_dir)
    run_all = args.all or not (args.ettm1 or args.kaggle or args.ceew)

    ok_ettm1 = fetch_ettm1(args.data_dir) if (run_all or args.ettm1) else True
    ok_kaggle = fetch_kaggle_iot(args.data_dir) if (run_all or args.kaggle) else True
    ok_ceew = fetch_ceew_metadata_or_files(args.data_dir) if (run_all or args.ceew) else True

    if args.synthetic_fallback and not (ok_ettm1 and ok_kaggle and ok_ceew):
        generate_synthetic_standins(args.data_dir, seed=args.seed)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
