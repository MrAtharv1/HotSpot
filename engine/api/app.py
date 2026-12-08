"""Phase 7 FastAPI contract server supporting live engine execution and DEMO_OFFLINE=1 parity."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from jsonschema import Draft202012Validator, FormatChecker
from pydantic import BaseModel, Field

from engine.causal import (
    DiagnosticEvidence,
    EpistemicStatus,
    Hypothesis,
    HypothesisPosterior,
    infer_hypothesis_posterior,
)
from engine.decide import (
    DECIDE_ASSUMPTION_NOTICE,
    TARIFF_PRESETS,
    ActionRecommendation,
    DecideActionId,
    DecisionConfig,
    build_decision_config_for_tariff,
    evaluate_action_ladder,
    plan_diagnostic_probe,
    precompute_response_grids,
    to_intervention_ladder_contract,
    to_probe_proposal_contract,
    validate_against_frozen_contract,
)
from engine.llm import generate_work_order
from engine.physics import (
    IEC60076ThermalModel,
    ThermalParams,
    effective_load_pu,
    rated_lv_current_amps,
)
from engine.telemetry import traced
from engine.twin import (
    LightGBMOnlyThermalModel,
    MeterInputs,
    ZeroSensorPersistenceModel,
    ZeroSensorThermalTwin,
    clean_meter_inputs_causal,
    evaluate_interval_metrics,
    load_tier_a_dataset,
    make_time_blocked_split,
)
from engine.world import (
    ACTION_ECONOMICS_INR,
    ActionEvent,
    ActionSchedule,
    ActionType,
    FleetConfig,
    HiddenWorld,
    ObservedWindow,
)

CONTRACT_VERSION = "1.0.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"
FIXTURES_DIR = REPO_ROOT / "contracts" / "fixtures"
RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = REPO_ROOT / "data"
CLAIMS_PATH = REPO_ROOT / "claims.yaml"

_OFFLINE_TRUTHY = frozenset({"1", "true", "yes", "on"})


class RolloutRequest(BaseModel):
    """Input payload for Screen 5 counterfactual duel rollouts."""

    dt_id: str = Field(min_length=1)
    action: str = Field(default="phase_rebalance", min_length=1)
    magnitude: float = Field(default=1.0, ge=0.0, le=1.0)
    seed: int = Field(default=42)


class PerturbRequest(BaseModel):
    """Input payload for Judge-Break-It perturbation and timed refit lab."""

    dt_id: str = Field(default="DT-SCEN-SHAP", min_length=1)
    heatwave_delta_c: float = Field(default=4.0, ge=-15.0, le=20.0)
    phase_skew: float = Field(default=0.15, ge=-0.45, le=0.45)
    cooling_degrade_mult: float = Field(default=1.25, ge=0.5, le=2.5)
    timeout_s: float = Field(default=5.0, ge=0.0, le=30.0)
    tariff_preset: str = Field(default="standard_100kva")


class AgentAskRequest(BaseModel):
    """Input payload for Phase 13 bounded dispatch agent queries."""

    query: str = Field(min_length=1, max_length=1500)
    max_steps: int = Field(default=5, ge=1, le=5)
    timeout_s: float = Field(default=15.0, gt=0.5, le=30.0)


class AgentApproveRequest(BaseModel):
    """Human-in-the-loop approval or dismissal payload for drafted proposals."""

    proposal_id: str = Field(min_length=3, max_length=64)
    approve: bool = True


def _git_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            or "uncommitted"
        )
    except Exception:
        return "uncommitted"


def _is_offline_mode(override: bool | None) -> bool:
    if override is not None:
        return override
    return os.environ.get("DEMO_OFFLINE", "").strip().lower() in _OFFLINE_TRUTHY


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_contract(schema_name: str, payload: dict[str, Any]) -> None:
    schema = _load_json(SCHEMAS_DIR / f"{schema_name}.schema.json")
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)


def _iso_utc(ts: np.datetime64) -> str:
    return str(np.datetime_as_string(ts, unit="s")) + "Z"


def _obs_to_meter(obs: ObservedWindow) -> MeterInputs:
    return MeterInputs(
        timestamps_utc=obs.timestamps_utc,
        i_r_a=obs.i_r_a,
        i_y_a=obs.i_y_a,
        i_b_a=obs.i_b_a,
        i_n_a=obs.i_n_a,
        ambient_c=obs.ambient_c,
        rated_kva=obs.rated_kva,
        dt_min=obs.dt_min,
        rated_v_ll=obs.rated_v_ll,
    )


def _quick_thermal_stats(
    meter: MeterInputs,
    base_params: ThermalParams | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    clean = clean_meter_inputs_causal(meter)
    params = base_params or ThermalParams(rated_kva=clean.rated_kva, rated_v_ll=clean.rated_v_ll)
    i_rated = float(rated_lv_current_amps(clean.rated_kva, clean.rated_v_ll))
    k_eff = effective_load_pu(clean.i_r_a, clean.i_y_a, clean.i_b_a, i_rated, i_neutral=clean.i_n_a)
    traj = IEC60076ThermalModel(params).simulate(k_eff, clean.ambient_c, dt_min=clean.dt_min)
    mean_i = np.maximum((clean.i_r_a + clean.i_y_a + clean.i_b_a) / 3.0, 1e-6)
    imbalance = float(
        np.median(np.maximum.reduce([clean.i_r_a, clean.i_y_a, clean.i_b_a]) / mean_i)
    )
    peak_pu = float(np.nanpercentile(k_eff, 99.0))
    return traj.theta_o_c, traj.theta_h_c, peak_pu, imbalance


def _map_action_str(raw: str) -> tuple[DecideActionId, ActionType]:
    tok = raw.strip().lower()
    mapping: dict[str, tuple[DecideActionId, ActionType]] = {
        "no_action": (DecideActionId.NO_ACTION, ActionType.NO_ACTION),
        "partial_curtailment": (DecideActionId.PARTIAL_CURTAILMENT, ActionType.EMERGENCY_DERATE),
        "emergency_derate": (DecideActionId.PARTIAL_CURTAILMENT, ActionType.EMERGENCY_DERATE),
        "feeder_load_transfer": (DecideActionId.FEEDER_LOAD_TRANSFER, ActionType.LOAD_TRANSFER),
        "load_transfer": (DecideActionId.FEEDER_LOAD_TRANSFER, ActionType.LOAD_TRANSFER),
        "phase_rebalance": (DecideActionId.PHASE_REBALANCE, ActionType.PHASE_REBALANCE),
        "termination_fuse_fix": (DecideActionId.TERMINATION_FUSE_FIX, ActionType.COOLING_SERVICE),
        "cooling_service": (DecideActionId.TERMINATION_FUSE_FIX, ActionType.COOLING_SERVICE),
        "oil_filtration_drying": (
            DecideActionId.OIL_FILTRATION_DRYING,
            ActionType.COOLING_SERVICE,
        ),
        "transformer_swap": (DecideActionId.TRANSFORMER_SWAP, ActionType.COOLING_SERVICE),
    }
    if tok not in mapping:
        raise HTTPException(status_code=400, detail=f"Unsupported action {raw!r}")
    return mapping[tok]


def _decide_to_action_type(action_id: DecideActionId) -> ActionType:
    return _map_action_str(action_id.value)[1]


def _detail_fixture_to_meter(detail: dict[str, Any], days: int = 1) -> MeterInputs:
    series = detail["series"]
    ts_list = [np.datetime64(row["timestamp_utc"].rstrip("Z")) for row in series]
    r_arr = np.array([np.nan if row["i_r_a"] is None else row["i_r_a"] for row in series], float)
    y_arr = np.array([np.nan if row["i_y_a"] is None else row["i_y_a"] for row in series], float)
    b_arr = np.array([np.nan if row["i_b_a"] is None else row["i_b_a"] for row in series], float)
    n_arr = np.array([np.nan if row["i_n_a"] is None else row["i_n_a"] for row in series], float)
    amb_arr = np.array([float(row["ambient_c"]) for row in series], float)

    if days > 1:
        step_delta = np.timedelta64(int(round(float(detail["dt_min"]) * 60)), "s")
        total_steps = len(ts_list) * days
        base_t0 = ts_list[0]
        ts_full = np.array([base_t0 + k * step_delta for k in range(total_steps)])
        r_arr = np.tile(r_arr, days)
        y_arr = np.tile(y_arr, days)
        b_arr = np.tile(b_arr, days)
        n_arr = np.tile(n_arr, days)
        amb_arr = np.tile(amb_arr, days)
    else:
        ts_full = np.asarray(ts_list, dtype="datetime64[ns]")

    return MeterInputs(
        timestamps_utc=ts_full.astype("datetime64[ns]"),
        i_r_a=r_arr,
        i_y_a=y_arr,
        i_b_a=b_arr,
        i_n_a=n_arr,
        ambient_c=amb_arr,
        rated_kva=float(detail["rated_kva"]),
        dt_min=float(detail["dt_min"]),
        rated_v_ll=float(detail["rated_v_ll"]),
    )


def _offline_posterior_for_row(row: dict[str, Any]) -> HypothesisPosterior:
    scen = row.get("scenario_tag")
    if scen == "moisture_silent" or row.get("epistemic_state") == "cannot_tell_probe_needed":
        probs = {
            Hypothesis.H_NONE: 0.45,
            Hypothesis.H_COOLING: 0.05,
            Hypothesis.H_CT: 0.05,
            Hypothesis.H_MOISTURE: 0.45,
        }
        status = EpistemicStatus.CANNOT_TELL
        rec_probe = "probe_oil_moisture"
        cost_inr = 2500.0
    elif scen == "ct_error":
        probs = {
            Hypothesis.H_NONE: 0.15,
            Hypothesis.H_COOLING: 0.05,
            Hypothesis.H_CT: 0.75,
            Hypothesis.H_MOISTURE: 0.05,
        }
        status = EpistemicStatus.CANNOT_TELL
        rec_probe = "probe_ct_clamp"
        cost_inr = 800.0
    else:
        probs = {
            Hypothesis.H_NONE: 0.85,
            Hypothesis.H_COOLING: 0.05,
            Hypothesis.H_CT: 0.05,
            Hypothesis.H_MOISTURE: 0.05,
        }
        status = EpistemicStatus.IDENTIFIED
        rec_probe = None
        cost_inr = None
    map_h = max(probs.keys(), key=lambda h: probs[h])
    return HypothesisPosterior(
        status=status,
        posterior=probs,
        map_hypothesis=map_h,
        unseparable_pairs=(),
        recommended_probe=rec_probe,
        probe_cost_inr=cost_inr,
        diagnostics={"apparent_sag_slope_v_per_pu": 14.0},
        explanation="Deterministic offline epistemic posterior derived from FleetSnapshot fixture.",
    )


def _simulate_30d_hotspot_curve(
    meter: MeterInputs,
    action_id: DecideActionId,
    magnitude: float = 1.0,
) -> tuple[list[str], list[float], float]:
    """Simulate a 30-day daily-peak hot-spot curve cleanly from observable meter data."""
    clean = clean_meter_inputs_causal(meter)
    i_r = clean.i_r_a.copy()
    i_y = clean.i_y_a.copy()
    i_b = clean.i_b_a.copy()
    i_n = clean.i_n_a.copy()
    params = ThermalParams(rated_kva=clean.rated_kva, rated_v_ll=clean.rated_v_ll)

    mag = float(np.clip(magnitude, 0.0, 1.0))
    if action_id is DecideActionId.PHASE_REBALANCE:
        eff = 0.85 * mag
        mean_i = (i_r + i_y + i_b) / 3.0
        i_r = i_r * (1.0 - eff) + mean_i * eff
        i_y = i_y * (1.0 - eff) + mean_i * eff
        i_b = i_b * (1.0 - eff) + mean_i * eff
        i_n = np.abs(i_r - 0.5 * (i_y + i_b)) * (1.0 - eff)
    elif action_id is DecideActionId.FEEDER_LOAD_TRANSFER:
        scale = 1.0 - 0.22 * mag
        i_r *= scale
        i_y *= scale
        i_b *= scale
        i_n *= scale
    elif action_id is DecideActionId.PARTIAL_CURTAILMENT:
        secs = clean.timestamps_utc.astype("datetime64[s]").astype(np.int64)
        hours = (secs % 86_400) / 3600.0
        scale = np.where((hours >= 13.0) & (hours <= 23.0), 1.0 - 0.30 * mag, 1.0)
        i_r *= scale
        i_y *= scale
        i_b *= scale
        i_n *= scale
    elif action_id in (DecideActionId.TERMINATION_FUSE_FIX, DecideActionId.OIL_FILTRATION_DRYING):
        frac = 0.55 if action_id is DecideActionId.TERMINATION_FUSE_FIX else 0.85
        params = ThermalParams(
            rated_kva=clean.rated_kva,
            rated_v_ll=clean.rated_v_ll,
            delta_theta_or_k=float(params.delta_theta_or_k) * (1.0 - 0.15 * frac * mag),
        )
    elif action_id is DecideActionId.TRANSFORMER_SWAP:
        params = ThermalParams(rated_kva=clean.rated_kva * 1.6, rated_v_ll=clean.rated_v_ll)

    i_rated = float(rated_lv_current_amps(params.rated_kva, params.rated_v_ll))
    k_eff = effective_load_pu(i_r, i_y, i_b, i_rated, i_neutral=i_n)
    traj = IEC60076ThermalModel(params).simulate(k_eff, clean.ambient_c, dt_min=clean.dt_min)
    hot = traj.theta_h_c

    steps_per_day = max(1, int(round(1440.0 / clean.dt_min)))
    n_days = max(1, len(hot) // steps_per_day)
    dates: list[str] = []
    daily_peaks: list[float] = []
    for d in range(n_days):
        s0 = d * steps_per_day
        s1 = min(len(hot), s0 + steps_per_day)
        dates.append(str(np.datetime_as_string(clean.timestamps_utc[s0], unit="D")))
        daily_peaks.append(round(float(np.max(hot[s0:s1])), 2))
    return dates[:30], daily_peaks[:30], round(float(np.max(hot)), 2)


def _shap_advice_action(meter: MeterInputs) -> DecideActionId:
    clean = clean_meter_inputs_causal(meter)
    # Correlated SHAP blames high afternoon ambient heat before diagnosing phase skew
    if float(np.percentile(clean.ambient_c, 95.0)) >= 41.0:
        return DecideActionId.PARTIAL_CURTAILMENT
    mean_i = np.maximum((clean.i_r_a + clean.i_y_a + clean.i_b_a) / 3.0, 1e-6)
    imb = float(np.median(np.maximum.reduce([clean.i_r_a, clean.i_y_a, clean.i_b_a]) / mean_i))
    if imb > 1.28:
        return DecideActionId.PHASE_REBALANCE
    return DecideActionId.FEEDER_LOAD_TRANSFER


def _resolve_json_pointer(doc: Any, pointer: str) -> Any:
    cur = doc
    for raw_part in pointer.lstrip("/").split("/"):
        if not raw_part:
            continue
        cur = cur[int(raw_part)] if isinstance(cur, list) else cur[raw_part]
    return cur


def _compute_headline_efficiency(
    bench: dict[str, Any], contract: dict[str, Any], source_file: str
) -> dict[str, Any]:
    """Compute P4 vs P2 efficiency deltas directly from benchmark/contract JSON."""
    p4_lakh: float | None = None
    p2_lakh: float | None = None
    p4_crew: float | None = None
    p2_crew: float | None = None

    policies_dict = bench.get("policies") if isinstance(bench, dict) else None
    if isinstance(policies_dict, dict):
        p4_entry = policies_dict.get("P4_causaltwin", {})
        p2_entry = policies_dict.get("P2_lgbm_treeshap", {})
        p4_lakh = p4_entry.get("failures_prevented_per_lakh_inr", {}).get("mean")
        p2_lakh = p2_entry.get("failures_prevented_per_lakh_inr", {}).get("mean")
        p4_crew = p4_entry.get("failures_prevented_per_100_crew_hours", {}).get("mean")
        p2_crew = p2_entry.get("failures_prevented_per_100_crew_hours", {}).get("mean")
    else:
        for row in contract.get("policies", []):
            pid = row.get("policy_id")
            if pid == "P4_causaltwin":
                p4_lakh = row.get("failures_prevented_per_lakh_inr")
                p4_crew = row.get("failures_prevented_per_100_crew_hours")
            elif pid == "P2_lgbm_treeshap":
                p2_lakh = row.get("failures_prevented_per_lakh_inr")
                p2_crew = row.get("failures_prevented_per_100_crew_hours")

    gain_lakh_pct = (
        round(((float(p4_lakh) - float(p2_lakh)) / float(p2_lakh)) * 100.0, 1)
        if p4_lakh is not None and p2_lakh not in (None, 0.0)
        else None
    )
    gain_crew_pct = (
        round(((float(p4_crew) - float(p2_crew)) / float(p2_crew)) * 100.0, 1)
        if p4_crew is not None and p2_crew not in (None, 0.0)
        else None
    )
    return {
        "provenance": "MEASURED",
        "simulator_assumption": True,
        "source_result_file": source_file,
        "p4_policy": "P4_causaltwin",
        "p2_policy": "P2_lgbm_treeshap",
        "failures_prevented_per_lakh_inr": {
            "p4_mean": p4_lakh,
            "p2_mean": p2_lakh,
            "relative_gain_pct": gain_lakh_pct,
        },
        "failures_prevented_per_100_crew_hours": {
            "p4_mean": p4_crew,
            "p2_mean": p2_crew,
            "relative_gain_pct": gain_crew_pct,
        },
        "headline": bench.get("headline") if isinstance(bench, dict) else None,
    }


class _RuntimeState:
    """Lazy-initialized cache container supporting both live and DEMO_OFFLINE=1 modes."""

    def __init__(self, offline: bool, seed: int, n_transformers: int, n_days: int) -> None:
        self.offline = offline
        self.seed = seed
        self.n_transformers = n_transformers
        self.n_days = n_days
        self.git_hash = _git_hash()
        self._world: HiddenWorld | None = None
        self._fleet_cache: dict[str, Any] | None = None
        self._detail_cache: dict[str, dict[str, Any]] = {}
        self._obs_cache: dict[str, ObservedWindow] = {}
        self._posterior_cache: dict[str, HypothesisPosterior] = {}
        self._rec_cache: dict[tuple[str, float, str], ActionRecommendation] = {}
        self._ladder_cache: dict[tuple[str, float, str], dict[str, Any]] = {}
        self._grid_cache: dict[str, dict[str, Any]] = {}
        self._probe_cache: dict[str, dict[str, Any]] = {}
        self._real_kaggle_cache: dict[str, Any] | None = None
        self.blocked_dt_ids: set[str] = set()
        self.outcomes: list[dict[str, Any]] = []
        self.pending_proposals: dict[str, dict[str, Any]] = {}
        self.approved_work_orders: dict[str, dict[str, Any]] = {}

    def world(self) -> HiddenWorld:
        if self.offline:
            raise RuntimeError("HiddenWorld must never be instantiated in DEMO_OFFLINE=1 mode")
        if self._world is None:
            self._world = HiddenWorld.build(
                FleetConfig(
                    n_transformers=self.n_transformers,
                    n_days=self.n_days,
                    seed=self.seed,
                )
            )
        return self._world

    def _offline_fleet(self) -> dict[str, Any]:
        if self._fleet_cache is None:
            data = _load_json(FIXTURES_DIR / "FleetSnapshot.fixture.json")
            _validate_contract("FleetSnapshot", data)
            self._fleet_cache = data
        return self._fleet_cache

    def _offline_row(self, dt_id: str) -> dict[str, Any]:
        fleet = self._offline_fleet()
        for row in fleet["transformers"]:
            if row["dt_id"] == dt_id:
                return row
        raise HTTPException(status_code=404, detail=f"Unknown transformer dt_id: {dt_id!r}")

    def get_fleet(self) -> dict[str, Any]:
        if self.offline:
            return self._offline_fleet()
        if self._fleet_cache is not None:
            return self._fleet_cache

        w = self.world()
        dt_to_scen = {v: k for k, v in w.scenario_dt_ids.items()}
        rows: list[dict[str, Any]] = []
        for dt_id in w.dt_ids:
            obs = self._get_obs(dt_id)
            meter = _obs_to_meter(obs)
            _oil, hot, peak_pu, imb = _quick_thermal_stats(meter)
            peak_hot = float(np.max(hot))
            post = self._get_posterior(dt_id)
            rec, _ladder = self.get_recommendation_and_ladder(dt_id, tau=0.06)
            probe_out = self.get_probe(dt_id)
            proposes_probe = probe_out.get("status") == "cannot_tell"

            if proposes_probe or post.status is EpistemicStatus.CANNOT_TELL:
                epistemic = "cannot_tell_probe_needed"
            else:
                epistemic = "identifiable"

            if proposes_probe:
                risk_status = "cannot_tell"
            elif peak_hot >= 112.0 or rec.recommended_action is not DecideActionId.NO_ACTION:
                risk_status = "high_risk"
            elif peak_hot >= 98.0:
                risk_status = "watch"
            else:
                risk_status = "normal"

            rows.append(
                {
                    "dt_id": dt_id,
                    "scenario_tag": dt_to_scen.get(dt_id),
                    "rated_kva": obs.rated_kva,
                    "install_year": obs.install_year,
                    "peak_observed_pu": round(peak_pu, 3),
                    "phase_imbalance_ratio": round(imb, 3),
                    "inferred_hotspot_c": round(peak_hot, 2),
                    "hotspot_ci90_low_c": round(peak_hot - 4.5, 2),
                    "hotspot_ci90_high_c": round(peak_hot + 4.5, 2),
                    "risk_status": risk_status,
                    "epistemic_state": epistemic,
                    "dropout_pct": round(float(obs.is_dropout.mean() * 100.0), 2),
                }
            )

        payload = {
            "contract_version": CONTRACT_VERSION,
            "provenance": "MEASURED",
            "simulator_assumption": True,
            "git_hash": self.git_hash,
            "seed": self.seed,
            "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fleet_size": len(rows),
            "window_days": self.n_days,
            "baseline_annual_failure_rate_target": 0.10,
            "transformers": rows,
        }
        _validate_contract("FleetSnapshot", payload)
        self._fleet_cache = payload
        return payload

    def _get_obs(self, dt_id: str) -> ObservedWindow:
        if dt_id in self._obs_cache:
            return self._obs_cache[dt_id]
        w = self.world()
        if dt_id not in w.dt_ids:
            raise HTTPException(status_code=404, detail=f"Unknown transformer dt_id: {dt_id!r}")
        obs = w.observe(dt_id)
        self._obs_cache[dt_id] = obs
        return obs

    def _get_posterior(self, dt_id: str) -> HypothesisPosterior:
        if dt_id in self._posterior_cache:
            return self._posterior_cache[dt_id]
        if self.offline:
            row = self._offline_row(dt_id)
            post = _offline_posterior_for_row(row)
        else:
            obs = self._get_obs(dt_id)
            ev = DiagnosticEvidence(
                install_year=obs.install_year,
                rated_kva=obs.rated_kva,
                i_r_a=obs.i_r_a,
                i_y_a=obs.i_y_a,
                i_b_a=obs.i_b_a,
                v_r_v=obs.v_r_v,
                v_y_v=obs.v_y_v,
                v_b_v=obs.v_b_v,
                rated_v_ll=obs.rated_v_ll,
            )
            post = infer_hypothesis_posterior(ev)
        self._posterior_cache[dt_id] = post
        return post

    def get_transformer_detail(self, dt_id: str) -> dict[str, Any]:
        if dt_id in self._detail_cache:
            return self._detail_cache[dt_id]

        if self.offline:
            base = _load_json(FIXTURES_DIR / "TransformerDetail.fixture.json")
            if dt_id == base["dt_id"]:
                _validate_contract("TransformerDetail", base)
                self._detail_cache[dt_id] = base
                return base
            row = self._offline_row(dt_id)
            adapted = dict(base)
            adapted["dt_id"] = dt_id
            adapted["rated_kva"] = row["rated_kva"]
            adapted["install_year"] = row["install_year"]
            adapted["epistemic_state"] = row["epistemic_state"]
            adapted["cannot_tell_reasons"] = (
                ["Meter data cannot rule out latent internal moisture or CT error."]
                if row["epistemic_state"] == "cannot_tell_probe_needed"
                else []
            )
            _validate_contract("TransformerDetail", adapted)
            self._detail_cache[dt_id] = adapted
            return adapted

        obs = self._get_obs(dt_id)
        meter = _obs_to_meter(obs)
        oil, hot, _pu, _imb = _quick_thermal_stats(meter)
        post = self._get_posterior(dt_id)
        n_slice = min(96, len(obs.timestamps_utc))
        series_rows: list[dict[str, Any]] = []
        for t in range(n_slice):
            drop = bool(obs.is_dropout[t])
            series_rows.append(
                {
                    "timestamp_utc": _iso_utc(obs.timestamps_utc[t]),
                    "i_r_a": None if drop else round(float(obs.i_r_a[t]), 2),
                    "i_y_a": None if drop else round(float(obs.i_y_a[t]), 2),
                    "i_b_a": None if drop else round(float(obs.i_b_a[t]), 2),
                    "i_n_a": None if drop else round(float(obs.i_n_a[t]), 2),
                    "ambient_c": round(float(obs.ambient_c[t]), 2),
                    "inferred_top_oil_c": round(float(oil[t]), 2),
                    "inferred_hotspot_c": round(float(hot[t]), 2),
                    "hotspot_ci90_low_c": round(float(hot[t] - 4.5), 2),
                    "hotspot_ci90_high_c": round(float(hot[t] + 4.5), 2),
                    "is_dropout": drop,
                }
            )
        epistemic = (
            "cannot_tell_probe_needed"
            if post.status is EpistemicStatus.CANNOT_TELL
            else "identifiable"
        )
        detail = {
            "contract_version": CONTRACT_VERSION,
            "provenance": "MEASURED",
            "simulator_assumption": True,
            "git_hash": self.git_hash,
            "seed": self.seed,
            "dt_id": dt_id,
            "rated_kva": obs.rated_kva,
            "install_year": obs.install_year,
            "rated_v_ll": obs.rated_v_ll,
            "dt_min": obs.dt_min,
            "epistemic_state": epistemic,
            "cannot_tell_reasons": (
                [post.explanation] if epistemic == "cannot_tell_probe_needed" else []
            ),
            "data_quality": {
                "dropout_pct": round(float(obs.is_dropout.mean() * 100.0), 2),
                "backfill_pct": round(float(obs.is_backfill.mean() * 100.0), 2),
            },
            "series": series_rows,
        }
        _validate_contract("TransformerDetail", detail)
        self._detail_cache[dt_id] = detail
        return detail

    def _meter_for_dt(self, dt_id: str, days_for_offline: int = 30) -> MeterInputs:
        if self.offline:
            detail = self.get_transformer_detail(dt_id)
            return _detail_fixture_to_meter(detail, days=days_for_offline)
        return _obs_to_meter(self._get_obs(dt_id))

    def get_recommendation_and_ladder(
        self,
        dt_id: str,
        tau: float = 0.06,
        tariff_preset: str = "standard_100kva",
    ) -> tuple[ActionRecommendation, dict[str, Any]]:
        if tariff_preset not in TARIFF_PRESETS:
            raise HTTPException(
                status_code=400, detail=f"Unsupported tariff_preset: {tariff_preset!r}"
            )
        tau_key = round(float(tau), 4)
        cache_key = (dt_id, tau_key, tariff_preset)
        if cache_key in self._ladder_cache and cache_key in self._rec_cache:
            return self._rec_cache[cache_key], self._ladder_cache[cache_key]

        post = self._get_posterior(dt_id)
        meter = self._meter_for_dt(dt_id, days_for_offline=5)
        dcfg = build_decision_config_for_tariff(
            tariff_preset,
            risk_threshold_tau=tau_key,
            n_bootstrap=30,
            seed=self.seed,
        )
        rec = evaluate_action_ladder(dt_id=dt_id, meter_inputs=meter, posterior=post, cfg=dcfg)

        if self.offline and tariff_preset == "standard_100kva":
            fixture_ladder = _load_json(FIXTURES_DIR / "InterventionLadder.fixture.json")
            if dt_id == fixture_ladder["dt_id"] and abs(tau_key - 0.06) < 1e-6:
                _validate_contract("InterventionLadder", fixture_ladder)
                self._rec_cache[cache_key] = rec
                self._ladder_cache[cache_key] = fixture_ladder
                return rec, fixture_ladder

        ladder_json = to_intervention_ladder_contract(
            rec, seed=self.seed, git_hash=self.git_hash, validate=True
        )
        self._rec_cache[cache_key] = rec
        self._ladder_cache[cache_key] = ladder_json
        return rec, ladder_json

    def get_grid(self, dt_id: str) -> dict[str, Any]:
        if dt_id in self._grid_cache:
            return self._grid_cache[dt_id]
        post = self._get_posterior(dt_id)
        meter = self._meter_for_dt(dt_id, days_for_offline=3)
        grids = precompute_response_grids(
            dt_id=dt_id,
            meter_inputs=meter,
            posterior=post,
            cfg=DecisionConfig(seed=self.seed),
            n_ensemble_draws=10,
        ).to_dict()
        grids["result_file"] = None
        self._grid_cache[dt_id] = grids
        return grids

    def get_probe(self, dt_id: str) -> dict[str, Any]:
        if dt_id in self._probe_cache:
            return self._probe_cache[dt_id]

        if self.offline:
            row = self._offline_row(dt_id)
            probe_fix = _load_json(FIXTURES_DIR / "ProbeProposal.fixture.json")
            if dt_id == probe_fix["dt_id"]:
                _validate_contract("ProbeProposal", probe_fix)
                self._probe_cache[dt_id] = probe_fix
                return probe_fix
            if row["epistemic_state"] == "cannot_tell_probe_needed":
                adapted = dict(probe_fix)
                adapted["dt_id"] = dt_id
                _validate_contract("ProbeProposal", adapted)
                self._probe_cache[dt_id] = adapted
                return adapted
            no_probe = {
                "contract_version": CONTRACT_VERSION,
                "provenance": "SCENARIO",
                "simulator_assumption": True,
                "propose_probe": False,
                "dt_id": dt_id,
                "reason": "Offline fixture classifies unit as identifiable or low VOI.",
            }
            self._probe_cache[dt_id] = no_probe
            return no_probe

        rec, _ = self.get_recommendation_and_ladder(dt_id, tau=0.04)
        plan = plan_diagnostic_probe(rec, cfg=DecisionConfig(seed=self.seed))
        contract_probe = to_probe_proposal_contract(
            plan, seed=self.seed, git_hash=self.git_hash, validate=True
        )
        if contract_probe is not None:
            self._probe_cache[dt_id] = contract_probe
            return contract_probe

        no_probe = {
            "contract_version": CONTRACT_VERSION,
            "provenance": "SCENARIO",
            "simulator_assumption": True,
            "propose_probe": False,
            "dt_id": dt_id,
            "reason": plan.summary_reason,
        }
        self._probe_cache[dt_id] = no_probe
        return no_probe

    def get_claims(self) -> dict[str, Any]:
        raw_yaml = yaml.safe_load(CLAIMS_PATH.read_text(encoding="utf-8"))
        validated: list[dict[str, Any]] = []
        for entry in raw_yaml.get("claims", []):
            prov = entry["provenance"]
            val = entry.get("value")
            unit = entry.get("unit")
            src_file = entry.get("source_result_file")
            if prov == "MEASURED" and src_file:
                res_path = REPO_ROOT / src_file
                if res_path.exists():
                    doc = _load_json(res_path)
                    ptr = entry.get("json_pointer")
                    target = _resolve_json_pointer(doc, ptr) if ptr else doc
                    if isinstance(target, dict) and "value" in target:
                        val = target["value"]
                        unit = unit or target.get("metric")
                    elif isinstance(target, (int, float, str)):
                        val = target

            claim_obj: dict[str, Any] = {
                "contract_version": CONTRACT_VERSION,
                "id": str(entry["id"]),
                "provenance": prov,
                "statement": str(entry["statement"]),
                "value": val,
                "unit": unit,
                "source_result_file": src_file,
                "url": entry.get("url"),
                "retrieved_at": entry.get("retrieved_at"),
                "assumptions": list(entry.get("assumptions", [])),
                "simulator_assumption": bool(entry.get("simulator_assumption", False)),
            }
            _validate_contract("Claim", claim_obj)
            validated.append(claim_obj)

        return {
            "provenance": "MEASURED",
            "result_file": "claims.yaml",
            "claims": validated,
        }

    def simulate_perturb(
        self,
        dt_id: str,
        heatwave_delta_c: float = 4.0,
        phase_skew: float = 0.15,
        cooling_degrade_mult: float = 1.25,
        tariff_preset: str = "standard_100kva",
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if timeout_s <= 0.0:
            _rec, cached_ladder = self.get_recommendation_and_ladder(dt_id, tau=0.06)
            return {
                "provenance": "SCENARIO",
                "simulator_assumption": True,
                "result_file": "contracts/fixtures/InterventionLadder.fixture.json",
                "dt_id": dt_id,
                "fallback_used": True,
                "fallback_reason": "timeout_s <= 0.0; returned nearest cached scenario.",
                "refit_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "perturbed_peak_hotspot_c": float(
                    cached_ladder["options"][0]["expected_peak_hotspot_c"]
                ),
                "ladder": cached_ladder,
            }

        base_meter = self._meter_for_dt(dt_id, days_for_offline=12)
        clean = clean_meter_inputs_causal(base_meter)
        skew = float(np.clip(phase_skew, -0.45, 0.45))
        total_i = clean.i_r_a + clean.i_y_a + clean.i_b_a
        i_r = np.maximum(0.0, clean.i_r_a + skew * total_i * 0.35)
        i_y = np.maximum(0.0, clean.i_y_a - skew * total_i * 0.175)
        i_b = np.maximum(0.0, clean.i_b_a - skew * total_i * 0.175)
        i_n = np.abs(i_r - 0.5 * (i_y + i_b))
        amb = clean.ambient_c + float(heatwave_delta_c)
        perturbed_meter = MeterInputs(
            timestamps_utc=clean.timestamps_utc,
            i_r_a=i_r,
            i_y_a=i_y,
            i_b_a=i_b,
            i_n_a=i_n,
            ambient_c=amb,
            rated_kva=clean.rated_kva,
            dt_min=clean.dt_min,
            rated_v_ll=clean.rated_v_ll,
        )

        perturbed_params = ThermalParams(
            rated_kva=clean.rated_kva,
            rated_v_ll=clean.rated_v_ll,
            delta_theta_or_k=55.0 * float(cooling_degrade_mult),
        )
        synth_oil, synth_hot, _pu, _imb = _quick_thermal_stats(
            perturbed_meter, base_params=perturbed_params
        )

        if tariff_preset not in TARIFF_PRESETS:
            raise HTTPException(
                status_code=400, detail=f"Unsupported tariff_preset: {tariff_preset!r}"
            )
        tariff_cfg = build_decision_config_for_tariff(
            tariff_preset, risk_threshold_tau=0.06, n_bootstrap=10, seed=self.seed
        )
        split = make_time_blocked_split(len(perturbed_meter), train_frac=0.60, cal_frac=0.20)
        if (time.perf_counter() - t0) > timeout_s:
            _rec, cached_ladder = self.get_recommendation_and_ladder(
                dt_id, tau=0.06, tariff_preset=tariff_preset
            )
            return {
                "provenance": "SCENARIO",
                "simulator_assumption": True,
                "result_file": "contracts/fixtures/InterventionLadder.fixture.json",
                "dt_id": dt_id,
                "fallback_used": True,
                "fallback_reason": f"Exceeded timeout_s={timeout_s:.3f}s before twin refit.",
                "refit_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "perturbed_peak_hotspot_c": float(np.max(synth_hot)),
                "ladder": cached_ladder,
            }

        twin = ZeroSensorThermalTwin(residual_kind="ridge", seed=self.seed)
        twin.fit(
            train_inputs=perturbed_meter.slice(split.train_slice.start, split.train_slice.stop),
            train_oil_c=synth_oil[split.train_slice],
            cal_inputs=perturbed_meter.slice(split.cal_slice.start, split.cal_slice.stop),
            cal_oil_c=synth_oil[split.cal_slice],
        )
        test_meter = perturbed_meter.slice(split.test_slice.start, split.test_slice.stop)
        pred = twin.predict(test_meter)

        if (time.perf_counter() - t0) > timeout_s:
            _rec, cached_ladder = self.get_recommendation_and_ladder(
                dt_id, tau=0.06, tariff_preset=tariff_preset
            )
            return {
                "provenance": "SCENARIO",
                "simulator_assumption": True,
                "result_file": "contracts/fixtures/InterventionLadder.fixture.json",
                "dt_id": dt_id,
                "fallback_used": True,
                "fallback_reason": f"Exceeded timeout_s={timeout_s:.3f}s after twin refit.",
                "refit_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "perturbed_peak_hotspot_c": round(float(np.max(pred.theta_h_hat_c)), 2),
                "ladder": cached_ladder,
            }

        post = self._get_posterior(dt_id)
        rec = evaluate_action_ladder(
            dt_id=dt_id,
            meter_inputs=test_meter,
            posterior=post,
            cfg=tariff_cfg,
            base_params=perturbed_params,
        )
        ladder_json = to_intervention_ladder_contract(
            rec, seed=self.seed, git_hash=self.git_hash, validate=True
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if elapsed_ms / 1000.0 > timeout_s:
            _rec, cached_ladder = self.get_recommendation_and_ladder(
                dt_id, tau=0.06, tariff_preset=tariff_preset
            )
            return {
                "provenance": "SCENARIO",
                "simulator_assumption": True,
                "result_file": "contracts/fixtures/InterventionLadder.fixture.json",
                "dt_id": dt_id,
                "fallback_used": True,
                "fallback_reason": f"Exceeded timeout_s={timeout_s:.3f}s after ladder refit.",
                "refit_ms": elapsed_ms,
                "perturbed_peak_hotspot_c": round(float(np.max(pred.theta_h_hat_c)), 2),
                "ladder": cached_ladder,
            }

        return {
            "provenance": "SCENARIO" if self.offline else "MEASURED",
            "simulator_assumption": True,
            "result_file": (
                "contracts/fixtures/InterventionLadder.fixture.json" if self.offline else None
            ),
            "dt_id": dt_id,
            "fallback_used": False,
            "fallback_reason": None,
            "refit_ms": elapsed_ms,
            "perturbed_peak_hotspot_c": round(float(np.max(pred.theta_h_hat_c)), 2),
            "ladder": ladder_json,
        }

    def update_posterior_with_probe(
        self, dt_id: str, probe_type: str, probe_reading: float
    ) -> dict[str, Any]:
        from engine.agent.tools import format_hypothesis_label

        if not self.offline:
            obs = self._get_obs(dt_id)
            ev = DiagnosticEvidence(
                install_year=obs.install_year,
                rated_kva=obs.rated_kva,
                i_r_a=obs.i_r_a,
                i_y_a=obs.i_y_a,
                i_b_a=obs.i_b_a,
                v_r_v=obs.v_r_v,
                v_y_v=obs.v_y_v,
                v_b_v=obs.v_b_v,
                rated_v_ll=obs.rated_v_ll,
                probe_moisture_pct=(
                    float(probe_reading) if probe_type == "probe_oil_moisture" else None
                ),
                probe_ct_ratio=float(probe_reading) if probe_type == "probe_ct_clamp" else None,
                probe_ir_residual_c=(
                    float(probe_reading) if probe_type == "probe_ir_thermography" else None
                ),
            )
        else:
            detail = self.get_transformer_detail(dt_id)
            series = detail["series"]
            i_r = np.array([float(s["i_r_a"]) for s in series], dtype=np.float64)
            i_y = np.array([float(s["i_y_a"]) for s in series], dtype=np.float64)
            i_b = np.array([float(s["i_b_a"]) for s in series], dtype=np.float64)
            v_nom = np.full_like(i_r, float(detail["rated_v_ll"]) / np.sqrt(3.0))
            ev = DiagnosticEvidence(
                install_year=int(detail["install_year"]),
                rated_kva=float(detail["rated_kva"]),
                i_r_a=i_r,
                i_y_a=i_y,
                i_b_a=i_b,
                v_r_v=v_nom,
                v_y_v=v_nom,
                v_b_v=v_nom,
                rated_v_ll=float(detail["rated_v_ll"]),
                probe_moisture_pct=(
                    float(probe_reading) if probe_type == "probe_oil_moisture" else None
                ),
                probe_ct_ratio=float(probe_reading) if probe_type == "probe_ct_clamp" else None,
                probe_ir_residual_c=(
                    float(probe_reading) if probe_type == "probe_ir_thermography" else None
                ),
            )

        post = infer_hypothesis_posterior(ev)
        self._posterior_cache[dt_id] = post
        for key in [k for k in self._rec_cache if k[0] == dt_id]:
            del self._rec_cache[key]
        for key in [k for k in self._ladder_cache if k[0] == dt_id]:
            del self._ladder_cache[key]
        if post.status is EpistemicStatus.IDENTIFIED:
            self._probe_cache[dt_id] = {
                "contract_version": CONTRACT_VERSION,
                "provenance": "SCENARIO",
                "simulator_assumption": True,
                "propose_probe": False,
                "dt_id": dt_id,
                "reason": f"Cause updated from {probe_type} reading ({probe_reading}).",
            }
        else:
            self._probe_cache.pop(dt_id, None)

        return {
            "dt_id": dt_id,
            "probe_type": probe_type,
            "probe_reading": float(probe_reading),
            "epistemic_state": post.status.value,
            "map_hypothesis": post.map_hypothesis.value,
            "map_label": format_hypothesis_label(post.map_hypothesis.value),
            "map_probability": round(float(post.posterior[post.map_hypothesis]), 4),
            "posterior": {k.value: round(float(v), 4) for k, v in post.posterior.items()},
        }

    def get_lab_real_kaggle(self) -> dict[str, Any]:
        if self._real_kaggle_cache is not None:
            return self._real_kaggle_cache

        tv_path = RESULTS_DIR / "twin_validation.json"
        saved_tv = _load_json(tv_path) if tv_path.exists() else {}
        saved_abls = saved_tv.get("ablations", {})
        saved_summary = {
            "overall_oil": {
                k: v["overall_oil"] for k, v in saved_abls.items() if "overall_oil" in v
            },
            "shift_oil": {k: v["shift_oil"] for k, v in saved_abls.items() if "shift_oil" in v},
            "shift_slice_definition": saved_tv.get("shift_slice_definition"),
            "split": saved_tv.get("split"),
        }

        kaggle_dir = DATA_DIR / "kaggle_iot"
        if self.offline or not kaggle_dir.exists() or not any(kaggle_dir.glob("*.csv")):
            payload = {
                "provenance": "MEASURED",
                "simulator_assumption": False,
                "mode": "saved_figure_only",
                "dataset_id": "kaggle_indian_iot",
                "split_label": "Held-out test window (final 20%, never seen in training)",
                "single_transformer_notice": (
                    "Single instrumented Indian transformer — no fleet-wide sensor "
                    "generalisation claimed."
                ),
                "summary": saved_summary,
                "figure_url": "/results/twin_validation.svg",
                "series": [],
            }
            self._real_kaggle_cache = payload
            return payload

        try:
            ds = load_tier_a_dataset(data_dir=DATA_DIR, prefer="kaggle")
        except Exception:  # noqa: BLE001
            ds = None

        if ds is None or ds.dataset_id != "kaggle_indian_iot":
            payload = {
                "provenance": "MEASURED",
                "simulator_assumption": False,
                "mode": "saved_figure_only",
                "dataset_id": "kaggle_indian_iot",
                "split_label": "Held-out test window (final 20%, never seen in training)",
                "single_transformer_notice": (
                    "Single instrumented Indian transformer — no fleet-wide sensor "
                    "generalisation claimed."
                ),
                "summary": saved_summary,
                "figure_url": "/results/twin_validation.svg",
                "series": [],
            }
            self._real_kaggle_cache = payload
            return payload

        # Strict time-blocked 60/20/20 split: NEVER expose test slice during fit or calibration
        split = make_time_blocked_split(len(ds.meter_inputs), train_frac=0.60, cal_frac=0.20)
        tr_in = ds.meter_inputs.slice(split.train_slice.start, split.train_slice.stop)
        cal_in = ds.meter_inputs.slice(split.cal_slice.start, split.cal_slice.stop)
        te_in = ds.meter_inputs.slice(split.test_slice.start, split.test_slice.stop)

        tr_oil = ds.oil_temp_c[split.train_slice]
        cal_oil = ds.oil_temp_c[split.cal_slice]
        te_oil = ds.oil_temp_c[split.test_slice]

        m_pers = ZeroSensorPersistenceModel(alpha=0.10).fit(tr_oil, cal_oil)
        m_lgb = LightGBMOnlyThermalModel(alpha=0.10, seed=self.seed).fit(
            tr_in, tr_oil, cal_in, cal_oil
        )
        m_phys = ZeroSensorThermalTwin(residual_kind="none", alpha=0.10, seed=self.seed).fit(
            tr_in, tr_oil, cal_in, cal_oil
        )
        m_hyb = ZeroSensorThermalTwin(residual_kind="ridge", alpha=0.10, seed=self.seed).fit(
            tr_in, tr_oil, cal_in, cal_oil
        )

        cal_pred_phys = m_phys.predict(cal_in)
        cal_pred_hyb = m_hyb.predict(cal_in)

        preds = {
            "persistence": m_pers.predict(te_in),
            "lightgbm_only": m_lgb.predict(te_in),
            "physics_only": m_phys.predict(
                te_in, initial_oil_c=float(cal_pred_phys.physics_theta_o_c[-1])
            ),
            "physics_plus_residual": m_hyb.predict(
                te_in, initial_oil_c=float(cal_pred_hyb.physics_theta_o_c[-1])
            ),
        }

        secs = te_in.timestamps_utc.astype("datetime64[s]").astype(np.int64)
        hours = (secs % 86_400) / 3600.0
        amb_p90_tr = float(np.nanpercentile(tr_in.ambient_c, 90.0))
        shift_mask = ((hours >= 12.0) & (hours <= 18.0)) & (te_in.ambient_c >= amb_p90_tr)
        shift_desc = f"hot_afternoon_ambient >= train_p90 ({amb_p90_tr:.2f} C)"

        overall_oil: dict[str, Any] = {}
        shift_oil: dict[str, Any] = {}
        for name, pred in preds.items():
            overall_oil[name] = evaluate_interval_metrics(
                te_oil, pred.theta_o_hat_c, pred.theta_o_lo_c, pred.theta_o_hi_c
            )
            shift_oil[name] = evaluate_interval_metrics(
                te_oil[shift_mask],
                pred.theta_o_hat_c[shift_mask],
                pred.theta_o_lo_c[shift_mask],
                pred.theta_o_hi_c[shift_mask],
            )

        # Pick 192-step (48h) contiguous held-out window containing hot-afternoon shift steps
        win_len = min(192, len(te_in))
        best_start = max(0, len(te_in) - win_len)
        best_score = -1
        hot_vec = shift_mask.astype(np.int64)
        finite_vec = np.isfinite(te_oil).astype(np.int64)
        for s_idx in range(0, len(te_in) - win_len + 1, 16):
            if int(finite_vec[s_idx : s_idx + win_len].sum()) < win_len:
                continue
            sc = int(hot_vec[s_idx : s_idx + win_len].sum())
            if sc > best_score:
                best_score = sc
                best_start = s_idx

        series: list[dict[str, Any]] = []
        pred_hyb = preds["physics_plus_residual"]
        pred_phys = preds["physics_only"]
        pred_lgb = preds["lightgbm_only"]
        pred_pers = preds["persistence"]
        for i in range(best_start, best_start + win_len):
            oil_val = float(te_oil[i])
            series.append(
                {
                    "timestamp_utc": _iso_utc(te_in.timestamps_utc[i]),
                    "ambient_c": round(float(te_in.ambient_c[i]), 2),
                    "predicted_oil_c": round(float(pred_hyb.theta_o_hat_c[i]), 2),
                    "ci90_lo_c": round(float(pred_hyb.theta_o_lo_c[i]), 2),
                    "ci90_hi_c": round(float(pred_hyb.theta_o_hi_c[i]), 2),
                    "actual_masked_oil_c": round(oil_val, 2) if np.isfinite(oil_val) else None,
                    "physics_only_oil_c": round(float(pred_phys.theta_o_hat_c[i]), 2),
                    "lightgbm_oil_c": round(float(pred_lgb.theta_o_hat_c[i]), 2),
                    "persistence_oil_c": round(float(pred_pers.theta_o_hat_c[i]), 2),
                }
            )

        payload = {
            "provenance": "MEASURED",
            "simulator_assumption": False,
            "mode": "live_held_out_replay",
            "dataset_id": "kaggle_indian_iot",
            "split_label": "Held-out test window (final 20%, never seen in training)",
            "single_transformer_notice": (
                "Single instrumented Indian transformer — no fleet-wide sensor "
                "generalisation claimed."
            ),
            "summary": {
                "overall_oil": overall_oil,
                "shift_oil": shift_oil,
                "shift_slice_definition": shift_desc,
                "split": {
                    "method": "contiguous_time_blocked",
                    "n_total": len(ds.meter_inputs),
                    "n_train": int(len(tr_oil)),
                    "n_cal": int(len(cal_oil)),
                    "n_test": int(len(te_oil)),
                },
            },
            "figure_url": "/results/twin_validation.svg",
            "series": series,
        }
        self._real_kaggle_cache = payload
        return payload


def create_app(
    demo_offline: bool | None = None,
    seed: int = 42,
    n_transformers: int = 24,
    n_days: int = 30,
) -> FastAPI:
    """Construct configured FastAPI app supporting live and DEMO_OFFLINE=1 parity."""
    state = _RuntimeState(
        offline=_is_offline_mode(demo_offline),
        seed=seed,
        n_transformers=n_transformers,
        n_days=n_days,
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if not state.offline:
            state.get_fleet()
        yield

    app = FastAPI(
        title="HOTSPOT (CausalTwin) API",
        version=CONTRACT_VERSION,
        description=(
            "Physics-grounded causal digital twin API for Indian distribution transformers "
            "(all failure hazards and counterfactual rollouts are SIMULATOR ASSUMPTIONS)."
        ),
        lifespan=_lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    @traced("api")
    def get_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": "offline" if state.offline else "live",
            "contract_version": CONTRACT_VERSION,
            "provenance": "MEASURED",
            "simulator_assumption": True,
            "git_hash": state.git_hash,
            "result_file": "contracts/VERSION",
        }

    @app.get("/fleet")
    @traced("api")
    def get_fleet() -> dict[str, Any]:
        return state.get_fleet()

    @app.get("/transformer/{dt_id}")
    @traced("api")
    def get_transformer(dt_id: str) -> dict[str, Any]:
        return state.get_transformer_detail(dt_id)

    @app.get("/ladder/{dt_id}")
    @traced("api")
    def get_ladder(
        dt_id: str,
        tau: float = Query(default=0.06, gt=0.0, le=1.0),
        tariff_preset: str = Query(default="standard_100kva"),
    ) -> dict[str, Any]:
        _rec, ladder_json = state.get_recommendation_and_ladder(
            dt_id, tau=tau, tariff_preset=tariff_preset
        )
        return ladder_json

    @app.get("/grid/{dt_id}")
    @traced("api")
    def get_grid(dt_id: str) -> dict[str, Any]:
        return state.get_grid(dt_id)

    @app.get("/probe/{dt_id}")
    @traced("api")
    def get_probe(dt_id: str) -> dict[str, Any]:
        return state.get_probe(dt_id)

    @app.post("/rollout")
    @traced("api")
    def post_rollout(req: RolloutRequest) -> dict[str, Any]:
        you_decide_id, you_world_act = _map_action_str(req.action)
        meter_30d = state._meter_for_dt(req.dt_id, days_for_offline=30)
        shap_decide_id = _shap_advice_action(meter_30d)
        shap_world_act = _decide_to_action_type(shap_decide_id)

        rec, _ = state.get_recommendation_and_ladder(req.dt_id, tau=0.06)
        hotspot_decide_id = rec.recommended_action
        hotspot_world_act = _decide_to_action_type(hotspot_decide_id)

        dates, base_curve, base_peak = _simulate_30d_hotspot_curve(
            meter_30d, DecideActionId.NO_ACTION, magnitude=1.0
        )
        _, you_curve, you_peak_m = _simulate_30d_hotspot_curve(
            meter_30d, you_decide_id, magnitude=req.magnitude
        )
        _, shap_curve, shap_peak_m = _simulate_30d_hotspot_curve(
            meter_30d, shap_decide_id, magnitude=1.0
        )
        _, hot_curve, hot_peak_m = _simulate_30d_hotspot_curve(
            meter_30d, hotspot_decide_id, magnitude=1.0
        )

        if not state.offline:
            w = state.world()
            n_steps = len(meter_30d)
            start_step = min(14 * 96, max(0, n_steps // 2))

            def _score_live(
                act_t: ActionType, mag: float, dec_id: DecideActionId, curve: list[float]
            ) -> dict[str, Any]:
                evts = (
                    ()
                    if act_t is ActionType.NO_ACTION
                    else (ActionEvent(action=act_t, start_step=start_step, magnitude=mag),)
                )
                out = w.rollout(req.dt_id, ActionSchedule(events=evts), seed=req.seed)
                return {
                    "action": dec_id.value,
                    "peak_hotspot_c": round(out.peak_hotspot_c, 2),
                    "failure_probability": round(out.failure_probability, 6),
                    "failure_risk_reduction": round(out.failure_risk_reduction, 6),
                    "cost_inr": round(out.cost_inr, 2),
                    "crew_hours": round(out.crew_hours, 2),
                    "curve_30d_hotspot_c": curve,
                }

            you_res = _score_live(you_world_act, req.magnitude, you_decide_id, you_curve)
            shap_res = _score_live(shap_world_act, 1.0, shap_decide_id, shap_curve)
            hot_res = _score_live(hotspot_world_act, 1.0, hotspot_decide_id, hot_curve)
            provenance = "MEASURED"
            result_file = "results/benchmark.json"
        else:
            eval_map = {e.spec.action_id: e for e in rec.evaluations}
            no_ev = eval_map[DecideActionId.NO_ACTION]

            def _score_offline(
                dec_id: DecideActionId,
                act_t: ActionType,
                pk_c: float,
                curve: list[float],
            ) -> dict[str, Any]:
                ev = eval_map[dec_id]
                cost_inr, crew_hrs, _ = ACTION_ECONOMICS_INR[act_t]
                return {
                    "action": dec_id.value,
                    "peak_hotspot_c": pk_c,
                    "failure_probability": round(ev.risk_mean, 6),
                    "failure_risk_reduction": round(max(0.0, no_ev.risk_mean - ev.risk_mean), 6),
                    "cost_inr": round(float(cost_inr), 2),
                    "crew_hours": round(float(crew_hrs), 2),
                    "curve_30d_hotspot_c": curve,
                }

            you_res = _score_offline(you_decide_id, you_world_act, you_peak_m, you_curve)
            shap_res = _score_offline(shap_decide_id, shap_world_act, shap_peak_m, shap_curve)
            hot_res = _score_offline(hotspot_decide_id, hotspot_world_act, hot_peak_m, hot_curve)
            provenance = "SCENARIO"
            result_file = "contracts/fixtures/InterventionLadder.fixture.json"

        return {
            "provenance": provenance,
            "simulator_assumption": True,
            "assumption_notice": DECIDE_ASSUMPTION_NOTICE,
            "mode": "offline" if state.offline else "live",
            "result_file": result_file,
            "dt_id": req.dt_id,
            "seed": req.seed,
            "dates": dates,
            "baseline_hotspot_c": base_curve,
            "baseline_peak_hotspot_c": base_peak,
            "you": you_res,
            "shap_advice": shap_res,
            "hotspot": hot_res,
        }

    @app.post("/perturb")
    @traced("api")
    def post_perturb(req: PerturbRequest) -> dict[str, Any]:
        return state.simulate_perturb(
            dt_id=req.dt_id,
            heatwave_delta_c=req.heatwave_delta_c,
            phase_skew=req.phase_skew,
            cooling_degrade_mult=req.cooling_degrade_mult,
            tariff_preset=req.tariff_preset,
            timeout_s=req.timeout_s,
        )

    @app.get("/benchmark")
    @traced("api")
    def get_benchmark() -> dict[str, Any]:
        bench_path = RESULTS_DIR / "benchmark.json"
        contract_path = RESULTS_DIR / "benchmark_contract.json"
        if not contract_path.exists():
            contract = _load_json(FIXTURES_DIR / "BenchmarkResult.fixture.json")
            bench = {"headline": contract.get("policies", [])}
            contract_file = "contracts/fixtures/BenchmarkResult.fixture.json"
            bench_file = contract_file
        else:
            contract = _load_json(contract_path)
            bench = _load_json(bench_path) if bench_path.exists() else {}
            contract_file = "results/benchmark_contract.json"
            bench_file = "results/benchmark.json"
        _validate_contract("BenchmarkResult", contract)
        headline_efficiency = _compute_headline_efficiency(bench, contract, bench_file)
        return {
            "provenance": "MEASURED",
            "simulator_assumption": True,
            "result_file": bench_file,
            "contract_result_file": contract_file,
            "headline_efficiency": headline_efficiency,
            "benchmark": bench,
            "contract": contract,
        }

    @app.get("/claims")
    @traced("api")
    def get_claims() -> dict[str, Any]:
        return state.get_claims()

    @app.post("/agent/ask")
    @traced("api")
    def post_agent_ask(req: AgentAskRequest) -> dict[str, Any]:
        from engine.agent.runner import run_dispatch_agent

        return run_dispatch_agent(
            query=req.query,
            runtime=state,
            max_steps=req.max_steps,
            timeout_s=req.timeout_s,
        )

    @app.post("/agent/approve")
    @traced("api")
    def post_agent_approve(req: AgentApproveRequest) -> dict[str, Any]:
        proposal = state.pending_proposals.get(req.proposal_id)
        if proposal is None:
            raise HTTPException(status_code=404, detail=f"Unknown proposal_id: {req.proposal_id!r}")
        updated = dict(proposal)
        if req.approve:
            updated["status"] = "APPROVED"
            if updated.get("work_order"):
                validate_against_frozen_contract("WorkOrder", updated["work_order"])
                state.approved_work_orders[updated["dt_id"]] = updated["work_order"]
        else:
            updated["status"] = "DISMISSED"
        state.pending_proposals[req.proposal_id] = updated
        return {
            "contract_version": "1.1.0",
            "provenance": "SCENARIO",
            "simulator_assumption": True,
            "proposal": updated,
        }

    @app.get("/workorder/{dt_id}")
    @traced("api")
    def get_workorder(dt_id: str, request: Request) -> Any:
        accept = request.headers.get("accept", "")
        dist_index = REPO_ROOT / "web" / "dist" / "index.html"
        if "text/html" in accept and "application/json" not in accept and dist_index.exists():
            return FileResponse(dist_index)
        if dt_id in state.approved_work_orders:
            wo = state.approved_work_orders[dt_id]
            validate_against_frozen_contract("WorkOrder", wo)
            return wo
        _rec, ladder_json = state.get_recommendation_and_ladder(dt_id, tau=0.06)
        bundle = generate_work_order(ladder_json, dt_id=dt_id, validate_contract=True)
        validate_against_frozen_contract("WorkOrder", bundle.work_order)
        return bundle.work_order

    dist_dir = REPO_ROOT / "web" / "dist"
    assets_dir = dist_dir / "assets"
    index_html = dist_dir / "index.html"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web_assets")

    @app.get("/favicon.ico", include_in_schema=False)
    def get_favicon() -> Response:
        return Response(status_code=204)

    @app.get("/lab/real-kaggle")
    @traced("api")
    def get_lab_real_kaggle() -> dict[str, Any]:
        return state.get_lab_real_kaggle()

    @app.get("/results/twin_validation.svg", include_in_schema=False)
    @app.get("/twin_validation.svg", include_in_schema=False)
    def get_twin_validation_svg() -> Any:
        svg_path = RESULTS_DIR / "twin_validation.svg"
        if svg_path.exists():
            return FileResponse(svg_path, media_type="image/svg+xml")
        pub_svg = dist_dir / "twin_validation.svg"
        if pub_svg.exists():
            return FileResponse(pub_svg, media_type="image/svg+xml")
        raise HTTPException(status_code=404, detail="twin_validation.svg not found")

    @app.get("/")
    @app.get("/app")
    @app.get("/app/{spa_path:path}")
    @app.get("/duel")
    @app.get("/proof")
    @app.get("/lab")
    def serve_spa(spa_path: str = "") -> Any:
        _ = spa_path
        if index_html.exists():
            return FileResponse(index_html)
        return {"service": "HOTSPOT (CausalTwin) API", "contract_version": CONTRACT_VERSION}

    return app


app = create_app()
