"""Tests for Phase 7 FastAPI server: contracts, DEMO_OFFLINE parity, latency, and Duel/Lab."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, FormatChecker

from engine.api.app import SCHEMAS_DIR, create_app
from engine.llm import HINDI_REVIEW_STATUS


def _validate(schema_name: str, payload: dict[str, Any]) -> None:
    schema = json.loads((SCHEMAS_DIR / f"{schema_name}.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)


def test_live_and_offline_endpoints_validate_contracts_with_identical_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_app = create_app(demo_offline=False, seed=42, n_transformers=24, n_days=30)
    live_client = TestClient(live_app)

    # Execute all live requests first (live mode legitimately builds HiddenWorld)
    h_live = live_client.get("/health").json()
    f_live = live_client.get("/fleet").json()
    t_live = live_client.get("/transformer/DT-SCEN-SHAP").json()
    l_live = live_client.get("/ladder/DT-SCEN-SHAP?tau=0.06").json()
    g_live = live_client.get("/grid/DT-SCEN-SHAP").json()
    live_probe_dt = next(
        row["dt_id"] for row in f_live["transformers"] if row["risk_status"] == "cannot_tell"
    )
    p_live = live_client.get(f"/probe/{live_probe_dt}").json()
    no_p_live = live_client.get("/probe/DT-SCEN-BENIGN").json()
    b_live = live_client.get("/benchmark").json()
    c_live = live_client.get("/claims").json()
    w_live = live_client.get("/workorder/DT-SCEN-SHAP").json()
    r_req = {
        "dt_id": "DT-SCEN-SHAP",
        "action": "feeder_load_transfer",
        "magnitude": 1.0,
        "seed": 42,
    }
    r_live = live_client.post("/rollout", json=r_req).json()
    pt_req = {
        "dt_id": "DT-SCEN-SHAP",
        "heatwave_delta_c": 4.0,
        "phase_skew": 0.12,
        "cooling_degrade_mult": 1.25,
        "timeout_s": 5.0,
    }
    pt_live = live_client.post("/perturb", json=pt_req).json()

    # Now forbid HiddenWorld instantiation completely when testing DEMO_OFFLINE=1
    from engine.world import HiddenWorld

    def _forbid_world(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("HiddenWorld must never be instantiated in DEMO_OFFLINE=1 mode")

    monkeypatch.setenv("DEMO_OFFLINE", "1")
    monkeypatch.setattr(HiddenWorld, "build", staticmethod(_forbid_world))
    offline_app = create_app(demo_offline=None, seed=42, n_transformers=24, n_days=30)
    off_client = TestClient(offline_app)

    # 1. /health
    h_off = off_client.get("/health").json()
    assert h_live["mode"] == "live" and h_off["mode"] == "offline"
    assert set(h_live.keys()) == set(h_off.keys())

    # 2. /fleet -> FleetSnapshot.schema.json
    f_off = off_client.get("/fleet").json()
    _validate("FleetSnapshot", f_live)
    _validate("FleetSnapshot", f_off)
    assert set(f_live.keys()) == set(f_off.keys())

    # 3. /transformer/{dt_id} -> TransformerDetail.schema.json
    t_off = off_client.get("/transformer/DT-SCEN-SHAP").json()
    _validate("TransformerDetail", t_live)
    _validate("TransformerDetail", t_off)
    assert set(t_live.keys()) == set(t_off.keys())

    # 4. /ladder/{dt_id}?tau=0.06 -> InterventionLadder.schema.json
    l_off = off_client.get("/ladder/DT-SCEN-SHAP?tau=0.06").json()
    _validate("InterventionLadder", l_live)
    _validate("InterventionLadder", l_off)
    assert set(l_live.keys()) == set(l_off.keys())

    # 5. /grid/{dt_id} -> cached response grids
    g_off = off_client.get("/grid/DT-SCEN-SHAP").json()
    assert set(g_live.keys()) == set(g_off.keys())
    assert {"phase_rebalance", "partial_curtailment", "feeder_load_transfer"} == set(
        g_live["grids"].keys()
    )

    # 6. /probe/{dt_id} -> ProbeProposal.schema.json when eligible, clean no-probe on BENIGN
    off_probe_dt = next(
        row["dt_id"] for row in f_off["transformers"] if row["risk_status"] == "cannot_tell"
    )
    p_off = off_client.get(f"/probe/{off_probe_dt}").json()
    _validate("ProbeProposal", p_live)
    _validate("ProbeProposal", p_off)
    assert set(p_live.keys()) == set(p_off.keys())

    no_p_off = off_client.get("/probe/DT-SCEN-BENIGN").json()
    assert no_p_live["propose_probe"] is False and no_p_off["propose_probe"] is False
    assert set(no_p_live.keys()) == set(no_p_off.keys())

    # 7. /benchmark -> BenchmarkResult.schema.json + headline_efficiency
    b_off = off_client.get("/benchmark").json()
    _validate("BenchmarkResult", b_live["contract"])
    _validate("BenchmarkResult", b_off["contract"])
    assert set(b_live.keys()) == set(b_off.keys())
    eff = b_live["headline_efficiency"]
    p4_lakh = eff["failures_prevented_per_lakh_inr"]["p4_mean"]
    p2_lakh = eff["failures_prevented_per_lakh_inr"]["p2_mean"]
    p4_crew = eff["failures_prevented_per_100_crew_hours"]["p4_mean"]
    p2_crew = eff["failures_prevented_per_100_crew_hours"]["p2_mean"]
    assert eff["failures_prevented_per_lakh_inr"]["relative_gain_pct"] == round(
        ((p4_lakh - p2_lakh) / p2_lakh) * 100.0, 1
    )
    assert eff["failures_prevented_per_100_crew_hours"]["relative_gain_pct"] == round(
        ((p4_crew - p2_crew) / p2_crew) * 100.0, 1
    )
    assert eff["failures_prevented_per_lakh_inr"]["relative_gain_pct"] > 50.0
    assert eff["failures_prevented_per_100_crew_hours"]["relative_gain_pct"] > 0.0
    assert eff["headline"] is not None

    # 8. /claims -> every claim validates against Claim.schema.json
    c_off = off_client.get("/claims").json()
    assert len(c_live["claims"]) >= 12
    for cl in c_live["claims"]:
        _validate("Claim", cl)
    for cl in c_off["claims"]:
        _validate("Claim", cl)
    assert set(c_live.keys()) == set(c_off.keys())

    # 9. /workorder/{dt_id} -> WorkOrder.schema.json + EN & HI + Hindi review tag
    w_off = off_client.get("/workorder/DT-SCEN-SHAP").json()
    _validate("WorkOrder", w_live)
    _validate("WorkOrder", w_off)
    assert set(w_live.keys()) == set(w_off.keys())
    assert len(w_live["field_steps"]) == 6
    assert any(any("\u0900" <= ch <= "\u097f" for ch in s) for s in w_live["field_steps"])
    assert all(not s.startswith("[EN]") and not s.startswith("[HI") for s in w_live["field_steps"])
    assert any(HINDI_REVIEW_STATUS in s for s in w_live["safety_checks"])

    # 10. POST /rollout & POST /perturb top-level shape parity
    r_off = off_client.post("/rollout", json=r_req).json()
    assert set(r_live.keys()) == set(r_off.keys())
    assert set(r_live["you"].keys()) == set(r_off["you"].keys())

    pt_off = off_client.post("/perturb", json=pt_req).json()
    assert set(pt_live.keys()) == set(pt_off.keys())
    _validate("InterventionLadder", pt_live["ladder"])
    _validate("InterventionLadder", pt_off["ladder"])


def test_cached_ladder_and_grid_p95_latency_under_50ms(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    telemetry_file = tmp_path / "api_telemetry.jsonl"
    monkeypatch.setenv("HOTSPOT_TELEMETRY_PATH", str(telemetry_file))

    client = TestClient(create_app(demo_offline=False, seed=42, n_transformers=24, n_days=30))
    # Warm caches once
    assert client.get("/ladder/DT-SCEN-SHAP?tau=0.06").status_code == 200
    assert client.get("/grid/DT-SCEN-SHAP").status_code == 200

    ladder_ms: list[float] = []
    grid_ms: list[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        assert client.get("/ladder/DT-SCEN-SHAP?tau=0.06").status_code == 200
        ladder_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        assert client.get("/grid/DT-SCEN-SHAP").status_code == 200
        grid_ms.append((time.perf_counter() - t1) * 1000.0)

    assert float(np.percentile(ladder_ms, 95.0)) < 50.0
    assert float(np.percentile(grid_ms, 95.0)) < 50.0


def test_rollout_determinism_and_perturb_timeout_fallback() -> None:
    client = TestClient(create_app(demo_offline=False, seed=42, n_transformers=24, n_days=30))
    req = {"dt_id": "DT-SCEN-SHAP", "action": "phase_rebalance", "magnitude": 1.0, "seed": 77}
    r1 = client.post("/rollout", json=req).json()
    r2 = client.post("/rollout", json=req).json()
    assert r1 == r2
    assert len(r1["dates"]) == 30
    assert len(r1["you"]["curve_30d_hotspot_c"]) == 30
    assert r1["you"]["peak_hotspot_c"] < r1["baseline_peak_hotspot_c"]

    # Normal perturbation refit runs cleanly and validates ladder
    ok_res = client.post(
        "/perturb",
        json={
            "dt_id": "DT-SCEN-SHAP",
            "heatwave_delta_c": 5.0,
            "phase_skew": 0.15,
            "cooling_degrade_mult": 1.3,
            "timeout_s": 5.0,
        },
    ).json()
    assert ok_res["fallback_used"] is False
    assert ok_res["refit_ms"] > 0.0
    _validate("InterventionLadder", ok_res["ladder"])

    # Tight timeout triggers clean fallback to nearest cached scenario
    fb_res = client.post(
        "/perturb",
        json={
            "dt_id": "DT-SCEN-SHAP",
            "heatwave_delta_c": 5.0,
            "phase_skew": 0.15,
            "cooling_degrade_mult": 1.3,
            "timeout_s": 0.0,
        },
    ).json()
    assert fb_res["fallback_used"] is True
    _validate("InterventionLadder", fb_res["ladder"])


def test_favicon_returns_204() -> None:
    client = TestClient(create_app(demo_offline=True, seed=42))
    resp = client.get("/favicon.ico")
    assert resp.status_code == 204


def test_lab_real_kaggle_held_out_and_offline_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    # Live check when real data/kaggle_iot is available locally
    live_client = TestClient(create_app(demo_offline=False, seed=42, n_transformers=8, n_days=10))
    res_live = live_client.get("/lab/real-kaggle")
    assert res_live.status_code == 200
    body_live = res_live.json()
    assert body_live["provenance"] == "MEASURED"
    assert body_live["simulator_assumption"] is False
    if Path("data/kaggle_iot").exists() and any(Path("data/kaggle_iot").glob("*.csv")):
        assert body_live["mode"] == "live_held_out_replay"
        assert len(body_live["series"]) == 192
        # Confirm strictly held-out final 20% window vs load_tier_a_dataset
        from engine.twin import load_tier_a_dataset, make_time_blocked_split

        ds = load_tier_a_dataset(Path("data"), prefer="kaggle")
        split = make_time_blocked_split(len(ds.meter_inputs), train_frac=0.60, cal_frac=0.20)
        cutoff_iso = str(
            np.datetime_as_string(ds.meter_inputs.timestamps_utc[split.test_slice.start], unit="s")
        )
        assert body_live["series"][0]["timestamp_utc"].rstrip("Z") >= cutoff_iso
    else:
        assert body_live["mode"] == "saved_figure_only"
        assert body_live["series"] == []

    # Offline parity check: zero raw series, figure endpoint reachable
    monkeypatch.setenv("DEMO_OFFLINE", "1")
    off_client = TestClient(create_app(demo_offline=None, seed=42))
    res_off = off_client.get("/lab/real-kaggle")
    assert res_off.status_code == 200
    body_off = res_off.json()
    assert body_off["mode"] == "saved_figure_only"
    assert body_off["series"] == []
    assert body_off["figure_url"] == "/results/twin_validation.svg"
    assert set(body_off["summary"]["overall_oil"].keys()) == {
        "persistence",
        "lightgbm_only",
        "physics_only",
        "physics_plus_residual",
    }
    svg_resp = off_client.get("/results/twin_validation.svg")
    assert svg_resp.status_code == 200
    assert "image/svg+xml" in svg_resp.headers["content-type"]


def test_ladder_tariff_presets_validate_frozen_schema() -> None:
    expected_swap = {
        "rural_63kva": 170_000.0,
        "standard_100kva": 320_000.0,
        "urban_250kva": 652_000.0,
    }
    for offline in (False, True):
        client = TestClient(create_app(demo_offline=offline, seed=42, n_transformers=24, n_days=30))
        for preset, exp_swap in expected_swap.items():
            tau_q = "0.05" if (offline and preset == "standard_100kva") else "0.06"
            resp = client.get(f"/ladder/DT-SCEN-SHAP?tau={tau_q}&tariff_preset={preset}")
            assert resp.status_code == 200
            payload = resp.json()
            _validate("InterventionLadder", payload)
            max_cost = max(opt["cost_inr"] for opt in payload["options"])
            assert max_cost == exp_swap

        bad = client.get("/ladder/DT-SCEN-SHAP?tau=0.06&tariff_preset=bogus")
        assert bad.status_code == 400
