"""Verifier audit checks: data/ exclusion, UI hardcoded-number guard, and 5-seed hash match."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _strip_timestamps_and_hash(bench_json: Path) -> str:
    payload = json.loads(bench_json.read_text(encoding="utf-8"))
    payload.pop("generated_utc", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check_data_not_tracked() -> None:
    tracked = subprocess.check_output(
        ["git", "ls-files", "data/"], cwd=REPO_ROOT, text=True
    ).splitlines()
    bad = [line for line in tracked if line.strip() and line.strip() != "data/.gitkeep"]
    if bad:
        raise RuntimeError(f"Raw data files must NEVER be tracked by git: {bad}")
    print(f"[PASS] git ls-files data/ clean ({len(tracked)} entry: data/.gitkeep)")


def check_ui_claims_and_hardcoded_numbers() -> None:
    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm") or "npm"
    subprocess.run([npm_cmd, "--prefix", "web", "run", "check:claims"], cwd=REPO_ROOT, check=True)
    print("[PASS] web/scripts/check-claims.mjs + hardcoded-number UI audit clean")


def check_5_seed_reproducibility() -> None:
    with (
        tempfile.TemporaryDirectory(prefix="hotspot_verify_a_") as dir_a,
        tempfile.TemporaryDirectory(prefix="hotspot_verify_b_") as dir_b,
    ):
        env = os.environ.copy()
        env["HOTSPOT_TELEMETRY_PATH"] = ""
        cmd_base = [
            sys.executable,
            "scripts/run_benchmark.py",
            "--seeds",
            "100,101,102,103,104",
            "--n-transformers",
            "40",
            "--n-days",
            "30",
            "--crew-budget",
            "24.0",
            "--no-sensitivity",
        ]
        subprocess.run([*cmd_base, "--out-dir", dir_a], cwd=REPO_ROOT, env=env, check=True)
        subprocess.run([*cmd_base, "--out-dir", dir_b], cwd=REPO_ROOT, env=env, check=True)

        hash_a = _strip_timestamps_and_hash(Path(dir_a) / "benchmark.json")
        hash_b = _strip_timestamps_and_hash(Path(dir_b) / "benchmark.json")
        if hash_a != hash_b:
            raise RuntimeError(f"5-seed benchmark hash mismatch: {hash_a} != {hash_b}")
        print(f"[PASS] 5-seed benchmark reproducibility verified (sha256={hash_a})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run HOTSPOT verifier safety & parity checks.")
    parser.add_argument("--skip-repro", action="store_true")
    args = parser.parse_args(argv)

    check_data_not_tracked()
    check_ui_claims_and_hardcoded_numbers()
    if not args.skip_repro:
        check_5_seed_reproducibility()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
