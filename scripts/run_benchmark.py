"""Run the pre-registered Phase 6 benchmark and write JSON + SVG artifacts.

Usage:
    Full 30-seed protocol:   uv run python scripts/run_benchmark.py
    Verifier 5-seed check:   uv run python scripts/run_benchmark.py --seeds 100,101,102,103,104
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.bench import (
    BenchmarkConfig,
    render_benchmark_frontier_svg,
    render_benchmark_scenarios_svg,
    run_full_benchmark,
)


def _parse_seeds(raw: str | None, n_seeds: int) -> tuple[int, ...]:
    if raw:
        return tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    return tuple(range(100, 100 + n_seeds))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run HOTSPOT Phase 6 pre-registered benchmark")
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument(
        "--seeds", type=str, default=None, help="Comma-separated explicit seed list"
    )
    parser.add_argument("--n-transformers", type=int, default=40)
    parser.add_argument("--n-days", type=int, default=30)
    parser.add_argument("--crew-budget", type=float, default=24.0)
    parser.add_argument("--decide-b", type=int, default=12)
    parser.add_argument("--no-sensitivity", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    seeds = _parse_seeds(args.seeds, args.n_seeds)
    sens_rates = (0.10,) if args.no_sensitivity else (0.05, 0.10, 0.15)
    sens_seeds = seeds[: min(10, len(seeds))]

    bcfg = BenchmarkConfig(
        seeds=seeds,
        sensitivity_seeds=sens_seeds,
        n_transformers=args.n_transformers,
        n_days=args.n_days,
        crew_hour_budget=args.crew_budget,
        sensitivity_failure_rates=sens_rates,
        decide_bootstrap_b=args.decide_b,
    )

    full_report, contract_payload = run_full_benchmark(bcfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench_json = args.out_dir / "benchmark.json"
    contract_json = args.out_dir / "benchmark_contract.json"
    frontier_svg = args.out_dir / "benchmark_frontier.svg"
    scenarios_svg = args.out_dir / "benchmark_scenarios.svg"

    bench_json.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    contract_json.write_text(json.dumps(contract_payload, indent=2) + "\n", encoding="utf-8")
    frontier_svg.write_text(render_benchmark_frontier_svg(full_report), encoding="utf-8")
    scenarios_svg.write_text(render_benchmark_scenarios_svg(full_report), encoding="utf-8")

    # Print summary table + UI-bindable headline + where-we-lose table
    print("=== PHASE 6 PRE-REGISTERED BENCHMARK ===")
    print(
        f"Seeds: {len(seeds)} ({seeds[0]}..{seeds[-1]}) | Crew budget: {args.crew_budget} h | "
        f"Git: {full_report['git_hash']}"
    )
    for pid, ps in full_report["policies"].items():
        fp = ps["failures_prevented"]
        fa = ps["false_alarm_truck_rolls"]
        reg = ps["regret_failures_vs_oracle"]
        cpf = ps["cost_per_failure_prevented_inr"]
        cpf_str = f"Rs {cpf['mean']:,.0f}" if cpf else "n/a"
        print(
            f"  {pid:24s} | fail_prev={fp['mean']:.4f} [{fp['ci_low']:.4f},{fp['ci_high']:.4f}] "
            f"| cost/fail={cpf_str:11s} | false_alarms={fa['mean']:.2f} "
            f"| regret_vs_oracle={reg['mean']:.4f}"
        )

    print("\n--- WHERE WE LOSE TABLE ---")
    for row in full_report["where_we_lose"]:
        print(
            f"  - [{row['scope']}] {row['metric']}: P4={row['p4_value']} vs "
            f"{row['winner_policy']}={row['winner_value']}"
        )

    print("\n--- UI-BINDABLE HEADLINE ---")
    print(json.dumps(full_report["headline"], indent=2))
    print(f"\nSaved: {bench_json}, {contract_json}, {frontier_svg}, {scenarios_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
