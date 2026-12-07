"""Precomputed action-magnitude response grids for instant zero-round-trip UI sliders."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from engine.causal import HypothesisPosterior
from engine.decide.actions import DecideActionId, DecisionConfig
from engine.decide.effects import (
    DECIDE_ASSUMPTION_NOTICE,
    build_hypothesis_bootstrap_ensemble,
    simulate_action_draw,
)
from engine.decide.selector import HYPOTHESIS_ORDER, _weighted_quantile
from engine.physics import ThermalParams
from engine.twin import MeterInputs, clean_meter_inputs_causal


@dataclasses.dataclass(frozen=True)
class ResponseGridPoint:
    """One precomputed slider point."""

    magnitude: float
    unit: str
    peak_hotspot_mean_c: float
    peak_hotspot_ucb90_c: float
    risk_mean: float
    risk_ucb90: float


@dataclasses.dataclass(frozen=True)
class TransformerResponseGrids:
    """Precomputed slider curves for one transformer (serializable to JSON)."""

    dt_id: str
    provenance: str
    simulator_assumption: bool
    assumption_notice: str
    grids: dict[str, tuple[ResponseGridPoint, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dt_id": self.dt_id,
            "provenance": self.provenance,
            "simulator_assumption": self.simulator_assumption,
            "assumption_notice": self.assumption_notice,
            "grids": {
                action_key: [dataclasses.asdict(pt) for pt in pts]
                for action_key, pts in self.grids.items()
            },
        }


def precompute_response_grids(
    dt_id: str,
    meter_inputs: MeterInputs,
    posterior: HypothesisPosterior,
    cfg: DecisionConfig | None = None,
    base_params: ThermalParams | None = None,
    n_ensemble_draws: int = 15,
) -> TransformerResponseGrids:
    """Precompute response curves for rebalance amps, curtailment %, and load transfer %."""
    dcfg = cfg or DecisionConfig()
    grid_cfg = dataclasses.replace(dcfg, n_bootstrap=max(5, n_ensemble_draws))
    clean = clean_meter_inputs_causal(meter_inputs)
    params = base_params or ThermalParams(rated_kva=clean.rated_kva, rated_v_ll=clean.rated_v_ll)

    ensemble = build_hypothesis_bootstrap_ensemble(
        base_params=params,
        cfg=grid_cfg,
        apparent_sag_slope_v_per_pu=posterior.diagnostics.get("apparent_sag_slope_v_per_pu"),
    )
    h_weights = np.array(
        [max(0.0, float(posterior.posterior.get(h, 0.0))) for h in HYPOTHESIS_ORDER],
        dtype=np.float64,
    )
    h_weights = h_weights / max(float(h_weights.sum()), 1e-12)
    weights = np.broadcast_to(
        h_weights[np.newaxis, :] / float(grid_cfg.n_bootstrap),
        (grid_cfg.n_bootstrap, len(HYPOTHESIS_ORDER)),
    )

    # Build discrete rebalance grid in multiples of consumer_step_amps up to max excess
    hot_p95 = float(np.percentile(np.maximum.reduce([clean.i_r_a, clean.i_y_a, clean.i_b_a]), 95.0))
    mean_p95 = float(np.percentile((clean.i_r_a + clean.i_y_a + clean.i_b_a) / 3.0, 95.0))
    max_rebal_a = max(dcfg.consumer_step_amps, (hot_p95 - mean_p95) * dcfg.max_rebalance_fraction)
    n_steps_rebal = max(1, min(8, int(np.ceil(max_rebal_a / dcfg.consumer_step_amps))))
    rebal_grid = [round(i * dcfg.consumer_step_amps, 1) for i in range(n_steps_rebal + 1)]

    specs: list[tuple[str, DecideActionId, list[float], str]] = [
        ("phase_rebalance", DecideActionId.PHASE_REBALANCE, rebal_grid, "amps"),
        (
            "partial_curtailment",
            DecideActionId.PARTIAL_CURTAILMENT,
            [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
            "fraction",
        ),
        (
            "feeder_load_transfer",
            DecideActionId.FEEDER_LOAD_TRANSFER,
            [0.0, 0.05, 0.10, 0.15, 0.20, 0.25],
            "fraction",
        ),
    ]

    grids_out: dict[str, tuple[ResponseGridPoint, ...]] = {}
    for key, act_id, mags, unit in specs:
        pts: list[ResponseGridPoint] = []
        for m in mags:
            hs = np.empty((grid_cfg.n_bootstrap, len(HYPOTHESIS_ORDER)), dtype=np.float64)
            rs = np.empty((grid_cfg.n_bootstrap, len(HYPOTHESIS_ORDER)), dtype=np.float64)
            for h_idx, hyp in enumerate(HYPOTHESIS_ORDER):
                for b_idx in range(grid_cfg.n_bootstrap):
                    pk, fp = simulate_action_draw(
                        clean_inputs=clean,
                        draw=ensemble[hyp][b_idx],
                        hypothesis=hyp,
                        action_id=act_id,
                        cfg=grid_cfg,
                        magnitude=m,
                    )
                    hs[b_idx, h_idx] = pk
                    rs[b_idx, h_idx] = fp
            pts.append(
                ResponseGridPoint(
                    magnitude=m,
                    unit=unit,
                    peak_hotspot_mean_c=round(float(np.sum(hs * weights)), 2),
                    peak_hotspot_ucb90_c=round(
                        _weighted_quantile(hs, weights, grid_cfg.ucb_quantile), 2
                    ),
                    risk_mean=round(float(np.sum(rs * weights)), 6),
                    risk_ucb90=round(_weighted_quantile(rs, weights, grid_cfg.ucb_quantile), 6),
                )
            )
        grids_out[key] = tuple(pts)

    return TransformerResponseGrids(
        dt_id=dt_id,
        provenance="SCENARIO",
        simulator_assumption=True,
        assumption_notice=DECIDE_ASSUMPTION_NOTICE,
        grids=grids_out,
    )
