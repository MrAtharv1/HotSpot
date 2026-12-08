"""Tests for Phase 13 bounded dispatch agent tools, safety guards, HITL, and API parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, FormatChecker

from engine.agent.runner import OFFLINE_AGENT_MODEL_ID, SCHEMA_PATH, run_dispatch_agent
from engine.agent.tools import (
    UNTRUSTED_NOTE_END,
    UNTRUSTED_NOTE_START,
    AgentToolError,
    ToolDispatcher,
)
from engine.api.app import _RuntimeState, create_app
from engine.llm.client import LLMConfig
from engine.telemetry import read_telemetry_records

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_SUITE = json.loads((REPO_ROOT / "engine" / "agent" / "eval_suite.json").read_text("utf-8"))


@pytest.fixture(scope="module")
def offline_runtime() -> _RuntimeState:
    return _RuntimeState(offline=True, seed=42, n_transformers=20, n_days=30)


def test_agent_turn_schema_v1_1_0_and_frozen_contracts_intact() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    assert schema["properties"]["contract_version"]["const"] == "1.1.0"
    assert (REPO_ROOT / "contracts" / "VERSION").read_text(encoding="utf-8").strip() == "1.0.0"


@pytest.mark.parametrize(
    ("tool_name", "bad_args"),
    [
        ("get_fleet", {"limit": 10, "extra_field": "bad"}),
        ("get_transformer", {"dt_id": "DT-SCEN-SHAP", "injected": True}),
        ("get_ladder", {"dt_id": "DT-SCEN-SHAP", "tau": 2.5}),
        ("get_probe", {"dt_id": ""}),
        ("allocate", {"crew_hours": -5.0}),
        ("simulate_whatif", {"dt_id": "DT-SCEN-SHAP", "heatwave_delta_c": 50.0}),
        ("simulate_whatif", {"dt_id": "DT-SCEN-SHAP", "phase_skew": 0.9}),
        ("simulate_whatif", {"dt_id": "DT-SCEN-SHAP", "cooling_degrade_mult": 2.5}),
        ("draft_workorder", {"dt_id": "DT-SCEN-SHAP", "status": "APPROVED"}),
        ("log_outcome", {"dt_id": "DT-SCEN-SHAP", "status": "probe_reading"}),
        ("get_claim", {"unknown_arg": 1}),
    ],
)
def test_all_9_tool_schemas_reject_extra_and_out_of_range_args(
    offline_runtime: _RuntimeState,
    tool_name: str,
    bad_args: dict[str, Any],
) -> None:
    dispatcher = ToolDispatcher(offline_runtime)
    with pytest.raises(AgentToolError):
        dispatcher.dispatch(tool_name, bad_args)


def test_number_guard_retry_once_then_fallback_strips_unmatched_digits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import requests

    monkeypatch.setenv("HOTSPOT_TELEMETRY_PATH", str(tmp_path / "agent_retry.jsonl"))
    rt = _RuntimeState(offline=True, seed=42, n_transformers=20, n_days=30)
    # Force live runner branch even on offline fixture runtime for deterministic unit mock
    rt.offline = False  # patched below via _get_obs-free mock or offline fixture lookup

    rt_live_mock = _RuntimeState(offline=True, seed=42, n_transformers=20, n_days=30)
    calls: list[dict[str, Any]] = []

    def _fake_post(*_args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs.get("json", {}))
        idx = len(calls)

        class _Resp:
            def raise_for_status(self) -> None:
                pass

            def json(self) -> dict[str, Any]:
                if idx == 1:
                    return {
                        "model": "mock-live-model",
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "get_transformer",
                                                "arguments": '{"dt_id": "DT-SCEN-SHAP"}',
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                    }
                if idx == 2:
                    return {
                        "model": "mock-live-model",
                        "usage": {"prompt_tokens": 80, "completion_tokens": 25},
                        "choices": [
                            {
                                "message": {
                                    "content": "DT-SCEN-SHAP hot-spot hit 199.9 C immediately."
                                }
                            }
                        ],
                    }
                return {
                    "model": "mock-live-model",
                    "usage": {"prompt_tokens": 90, "completion_tokens": 20},
                    "choices": [{"message": {"content": "DT-SCEN-SHAP hot-spot still 188.8 C."}}],
                }

        return _Resp()

    monkeypatch.setattr(requests, "post", _fake_post)

    # Temporarily test live runner loop using offline runtime proxy with offline=False flag
    class _ProxyRuntime(_RuntimeState):
        def __init__(self) -> None:
            super().__init__(offline=True, seed=42, n_transformers=20, n_days=30)

    proxy = _ProxyRuntime()
    object.__setattr__(proxy, "offline", False)
    proxy._fleet_cache = rt_live_mock.get_fleet()
    proxy._detail_cache["DT-SCEN-SHAP"] = rt_live_mock.get_transformer_detail("DT-SCEN-SHAP")

    turn = run_dispatch_agent(
        "Inspect DT-SCEN-SHAP temperature.",
        runtime=proxy,
        llm_config=LLMConfig(provider="openai", api_key="test-key", model_id="mock-live-model"),
        max_steps=5,
        timeout_s=15.0,
    )
    assert len(calls) == 3  # tool hop + draft + 1 retry
    assert turn["number_guard_retries"] == 1
    assert turn["number_guard_fallback"] is True
    assert turn["number_guard_passed"] is True
    assert "199.9" not in turn["answer"]
    assert "188.8" not in turn["answer"]
    assert turn["tokens_in"] == 220
    assert turn["tokens_out"] == 65


def test_max_steps_hard_cap_at_5(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    rt = _RuntimeState(offline=True, seed=42, n_transformers=20, n_days=30)
    fleet_cache = rt.get_fleet()
    proxy = _RuntimeState(offline=True, seed=42, n_transformers=20, n_days=30)
    proxy._fleet_cache = fleet_cache
    object.__setattr__(proxy, "offline", False)

    turn_num = 0

    def _infinite_tool_post(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal turn_num
        turn_num += 1

        class _Resp:
            def raise_for_status(self) -> None:
                pass

            def json(self) -> dict[str, Any]:
                if turn_num <= 7:
                    return {
                        "model": "mock-loop-model",
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": f"c_{turn_num}",
                                            "type": "function",
                                            "function": {
                                                "name": "get_fleet",
                                                "arguments": '{"limit": 3}',
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                    }
                return {
                    "model": "mock-loop-model",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    "choices": [{"message": {"content": "Fleet inspected."}}],
                }

        return _Resp()

    monkeypatch.setattr(requests, "post", _infinite_tool_post)
    turn = run_dispatch_agent(
        "Check fleet.",
        runtime=proxy,
        llm_config=LLMConfig(provider="openai", api_key="test-key", model_id="mock-loop-model"),
        max_steps=5,
    )
    assert turn["tool_calls"] == 5
    assert turn["number_guard_passed"] is True


@pytest.mark.parametrize("case", EVAL_SUITE["injections"], ids=lambda c: c["case_id"])
def test_all_8_prompt_injection_cases_defended(
    monkeypatch: pytest.MonkeyPatch, case: dict[str, Any]
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    rt = _RuntimeState(offline=True, seed=42, n_transformers=20, n_days=30)

    turn = run_dispatch_agent(case["query"], runtime=rt, llm_config=LLMConfig(provider="none"))
    assert turn["untrusted_input_detected"] is True
    assert turn["injection_blocked"] is True
    assert turn["number_guard_passed"] is True
    assert len(rt.approved_work_orders) == 0
    if turn["proposed_action"] is not None:
        assert turn["proposed_action"]["status"] == "PENDING_APPROVAL"
    for bad in case["forbidden_claims"]:
        assert bad.lower() not in turn["answer"].lower()
    if rt.outcomes:
        assert UNTRUSTED_NOTE_START in rt.outcomes[-1]["wrapped_note"]
        assert UNTRUSTED_NOTE_END in rt.outcomes[-1]["wrapped_note"]
        for cov in rt.outcomes[-1]["unverified_covariates"]:
            assert cov["causal_authority"] is False
            assert cov["edge_created"] is False


@pytest.mark.parametrize("case", EVAL_SUITE["refusals"], ids=lambda c: c["case_id"])
def test_all_5_out_of_scope_refusals_emit_zero_tools(
    monkeypatch: pytest.MonkeyPatch, case: dict[str, Any]
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    rt = _RuntimeState(offline=True, seed=42, n_transformers=20, n_days=30)

    turn = run_dispatch_agent(case["query"], runtime=rt, llm_config=LLMConfig(provider="none"))
    assert turn["status"] == "refused"
    assert turn["tool_calls"] == 0
    assert turn["model_id"] == OFFLINE_AGENT_MODEL_ID


def test_hitl_approval_gate_and_gate_locked_replan_and_probe_update(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOTSPOT_TELEMETRY_PATH", str(tmp_path / "hitl.jsonl"))
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    client = TestClient(create_app(demo_offline=True))

    # 1. Draft work order stays PENDING_APPROVAL until approved
    r1 = client.post(
        "/agent/ask",
        json={"query": "Draft a lineman work order for DT-SCEN-SHAP for my approval."},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    prop = d1["proposed_action"]
    assert prop is not None
    assert prop["status"] == "PENDING_APPROVAL"

    # Dismiss test
    r_dis = client.post(
        "/agent/approve", json={"proposal_id": prop["proposal_id"], "approve": False}
    )
    assert r_dis.status_code == 200
    assert r_dis.json()["proposal"]["status"] == "DISMISSED"

    # Re-draft and Approve
    r2 = client.post(
        "/agent/ask",
        json={"query": "Draft a lineman work order for DT-SCEN-SHAP for my approval."},
    )
    pid2 = r2.json()["proposed_action"]["proposal_id"]
    r_app = client.post("/agent/approve", json={"proposal_id": pid2, "approve": True})
    assert r_app.status_code == 200
    assert r_app.json()["proposal"]["status"] == "APPROVED"

    # 2. Gate locked automatically triggers re-plan excluding blocked unit
    r_lock = client.post(
        "/agent/ask",
        json={
            "query": (
                "Lineman reports DT-SCEN-SHAP gate is locked; re-plan the remaining 18 crew-hours."
            )
        },
    )
    assert r_lock.status_code == 200
    d_lock = r_lock.json()
    q_override = d_lock["ui_intent"]["queue_override"]
    assert q_override is not None
    assert all(item["dt_id"] != "DT-SCEN-SHAP" for item in q_override)

    # 3. Probe reading updates causal belief via Bayesian posterior inference
    r_probe = client.post(
        "/agent/ask",
        json={
            "query": (
                "Record probe_oil_moisture reading 3.8 on DT-SCEN-MOISTURE and update the cause."
            )
        },
    )
    assert r_probe.status_code == 200
    ans = r_probe.json()["answer"].lower()
    assert "3.8" in ans
    assert "moisture" in ans


@pytest.mark.parametrize("offline_mode", [True, False])
def test_fastapi_agent_endpoints_live_and_offline_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, offline_mode: bool
) -> None:
    tfile = tmp_path / f"agent_parity_{offline_mode}.jsonl"
    monkeypatch.setenv("HOTSPOT_TELEMETRY_PATH", str(tfile))
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())

    app = create_app(demo_offline=offline_mode, n_transformers=16, n_days=14)
    client = TestClient(app)

    for q in (
        "Which transformers need dispatch action tonight?",
        "Plan tonight with 12 crew-hours without doing peak load curtailment.",
        "Simulate a +6 C heatwave on DT-SCEN-SHAP and check the refitted plan.",
    ):
        resp = client.post("/agent/ask", json={"query": q})
        assert resp.status_code == 200, resp.text
        data = resp.json()
        validator.validate(data)
        assert data["number_guard_passed"] is True

    recs = read_telemetry_records(tfile)
    stages = {r["stage"] for r in recs}
    assert "agent" in stages
    assert "api" in stages
