"""Phase 6 benchmark tests: determinism, oracle upper bound, ablations, contract, grep audit."""

from __future__ import annotations

import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from engine.bench import (
    BenchmarkConfig,
    render_benchmark_frontier_svg,
    render_benchmark_scenarios_svg,
    run_full_benchmark,
    run_single_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_single_seed_determinism_and_oracle_upper_bound() -> None:
    bcfg = BenchmarkConfig(
        seeds=(100,),
        sensitivity_seeds=(100,),
        n_transformers=14,
        n_days=20,
        obs_days=10,
        crew_hour_budget=16.0,
        decide_bootstrap_b=6,
    )
    run_a = run_single_seed(100, bcfg, target_annual_failure_rate=0.10, include_ablations=True)
    run_b = run_single_seed(100, bcfg, target_annual_failure_rate=0.10, include_ablations=True)

    # Bit-for-bit Verifier reproducibility guarantee
    assert run_a == run_b

    # All policies + 3 ablations present
    expected_keys = {
        "P0_do_nothing",
        "P1_threshold_80pct",
        "P2_lgbm_treeshap",
        "P3_unconstrained_l1_cf",
        "P4_causaltwin",
        "P4_no_physics_prior",
        "P4_no_ensemble",
        "P4_no_probe_planner",
        "P5_oracle",
    }
    assert set(run_a.keys()) == expected_keys

    # Crew budget respected across every policy
    for pid, metrics in run_a.items():
        assert metrics["total_crew_hours"] <= bcfg.crew_hour_budget + 1e-6, (
            f"{pid} exceeded crew budget"
        )

    # Oracle upper-bounds all non-oracle policies on failures prevented
    oracle_fp = run_a["P5_oracle"]["failures_prevented"]
    for pid in expected_keys - {"P5_oracle"}:
        assert oracle_fp >= run_a[pid]["failures_prevented"] - 1e-6


def test_full_benchmark_pipeline_contract_headline_and_svgs() -> None:
    bcfg = BenchmarkConfig(
        seeds=(100, 101),
        sensitivity_seeds=(100,),
        n_transformers=12,
        n_days=20,
        obs_days=10,
        crew_hour_budget=16.0,
        sensitivity_failure_rates=(0.05, 0.10, 0.15),
        n_bootstrap_ci=200,
        decide_bootstrap_b=5,
    )
    report, contract_payload = run_full_benchmark(bcfg)

    # Frozen v1.0.0 BenchmarkResult contract validation
    schema_path = REPO_ROOT / "contracts" / "schemas" / "BenchmarkResult.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(contract_payload)

    # Headline UI binding fields present
    hl = report["headline"]
    for key in ("claim_id", "metric", "value", "ci_low", "ci_high", "n_seeds", "git_hash"):
        assert key in hl
    assert hl["n_seeds"] == 2
    assert hl["provenance"] == "MEASURED"
    assert hl["simulator_assumption"] is True

    # Sensitivity & causal graph F1/SHD included
    assert set(report["sensitivity"].keys()) == {"5pct", "10pct", "15pct"}
    assert len(report["causal_graph_recovery"]) >= 4

    # Twin interval coverage measured
    cov = report["policies"]["P4_causaltwin"]["twin_interval_coverage"]
    assert cov is not None and 0.0 <= cov["mean"] <= 1.0

    # Pure-Python SVG outputs render cleanly
    svg1 = render_benchmark_frontier_svg(report)
    svg2 = render_benchmark_scenarios_svg(report)
    assert svg1.startswith("<svg") and svg1.strip().endswith("</svg>")
    assert svg2.startswith("<svg") and svg2.strip().endswith("</svg>")


def test_protocol_doc_exists_and_web_has_no_hardcoded_benchmark_claims() -> None:
    protocol_path = REPO_ROOT / "docs" / "BENCH_PROTOCOL.md"
    assert protocol_path.exists(), (
        "docs/BENCH_PROTOCOL.md must be committed before benchmark execution"
    )

    # Grep audit: web/src must not contain hardcoded percentage/INR benchmark claims
    web_src = REPO_ROOT / "web" / "src"
    suspicious = re.compile(
        r"\b\d+(\.\d+)?%\s*(fewer|more|reduction|higher|lower|prevented)", re.IGNORECASE
    )
    violations: list[str] = []
    if web_src.exists():
        for path in sorted(web_src.rglob("*")):
            if path.is_file() and path.suffix in {".ts", ".tsx", ".js", ".jsx"}:
                text = path.read_text(encoding="utf-8")
                for m in suspicious.finditer(text):
                    violations.append(f"{path}: {m.group(0)!r}")
    assert not violations, "Hardcoded metric copy detected in web/src:\n" + "\n".join(violations)
