"""One-command demo launcher for HOTSPOT API (port 8000) + Web UI (port 5173)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch HOTSPOT API and Web UI together.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--web-port", type=int, default=5173)
    args = parser.parse_args(argv)

    env = os.environ.copy()
    env.setdefault("HOTSPOT_SEED", str(args.seed))
    env.setdefault("VITE_API_URL", f"http://127.0.0.1:{args.api_port}")

    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm") or "npm"
    dist_index = REPO_ROOT / "web" / "dist" / "index.html"
    if not dist_index.exists():
        print("Building web bundle first...")
        subprocess.run([npm_cmd, "--prefix", "web", "run", "build"], cwd=REPO_ROOT, check=True)

    api_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "engine.api.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.api_port),
        ],
        cwd=REPO_ROOT,
        env=env,
    )
    web_proc = subprocess.Popen(
        [
            npm_cmd,
            "--prefix",
            "web",
            "run",
            "preview",
            "--",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.web_port),
        ],
        cwd=REPO_ROOT,
        env=env,
    )

    mode_label = "DEMO_OFFLINE=1" if env.get("DEMO_OFFLINE") in {"1", "true", "yes"} else "LIVE"
    print(f"HOTSPOT demo running ({mode_label}, seed={args.seed}):")
    print(f"  API: http://127.0.0.1:{args.api_port}")
    print(f"  Web: http://127.0.0.1:{args.web_port}")
    print("Press Ctrl+C to stop both processes.")

    try:
        while api_proc.poll() is None and web_proc.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for proc in (web_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
