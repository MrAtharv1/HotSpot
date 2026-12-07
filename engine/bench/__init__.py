"""Benchmark harness (engine.bench): causal evaluation, decision evaluation, policy benchmark."""

from engine.bench.causal_eval import (
    EdgeRecoveryMetrics,
    evaluate_discovery_on_simulator,
    score_residual_driver_edges,
)
from engine.bench.decide_eval import evaluate_decisions_on_world
from engine.bench.plots import render_benchmark_frontier_svg, render_benchmark_scenarios_svg
from engine.bench.runner import (
    ALL_POLICY_IDS,
    BenchmarkConfig,
    paired_bootstrap_ci,
    run_full_benchmark,
    run_single_seed,
)

__all__ = [
    "ALL_POLICY_IDS",
    "BenchmarkConfig",
    "EdgeRecoveryMetrics",
    "evaluate_decisions_on_world",
    "evaluate_discovery_on_simulator",
    "paired_bootstrap_ci",
    "render_benchmark_frontier_svg",
    "render_benchmark_scenarios_svg",
    "run_full_benchmark",
    "run_single_seed",
    "score_residual_driver_edges",
]
