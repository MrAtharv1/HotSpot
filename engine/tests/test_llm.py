"""Tests for Phase 9 words-only LLM client, Number Guard, work orders, and telemetry."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.llm import (
    HINDI_REVIEW_STATUS,
    OFFLINE_MODEL_ID,
    LLMClient,
    LLMConfig,
    explain_recommendation,
    extract_log_covariates,
    generate_work_order,
    verify_numbers_against_source,
)
from engine.telemetry import read_telemetry_records


def _sample_decision_json() -> dict[str, object]:
    return {
        "contract_version": "1.0.0",
        "provenance": "MEASURED",
        "simulator_assumption": True,
        "dt_id": "DT-SCEN-SHAP",
        "recommended_action": "phase_rebalance",
        "target_phase": "R",
        "target_shift_amps": 20.0,
        "window_hours": [13, 23],
        "peak_range_c": [98.0, 110.0],
        "potential_loss_inr": 165_000.0,
        "options": [
            {
                "rank": 1,
                "action": "phase_rebalance",
                "reversible": True,
                "cost_inr": 3500.0,
                "crew_hours": 3.0,
                "expected_peak_hotspot_c": 95.69,
                "expected_failure_prob": 0.000683,
                "failure_risk_reduction": 0.1234,
                "risk_reduction_ci90": [0.10, 0.14],
                "rationale": "Shift Phase R load to phases Y and B.",
            }
        ],
    }


def test_offline_llm_client_zero_network_and_telemetry_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    telemetry_file = tmp_path / "telemetry.jsonl"
    monkeypatch.setenv("HOTSPOT_TELEMETRY_PATH", str(telemetry_file))
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    client = LLMClient()
    resp = client.complete(
        prompt="Explain action phase_rebalance for DT-SCEN-SHAP.",
        fallback_text="Deterministic fallback for DT-SCEN-SHAP.",
    )
    assert resp.used_fallback is True
    assert resp.model_id == OFFLINE_MODEL_ID
    assert resp.tokens_in == 0 and resp.tokens_out == 0

    records = read_telemetry_records(telemetry_file)
    assert len(records) == 1
    rec = records[0]
    assert rec["stage"] == "llm"
    assert rec["status"] == "ok"
    assert rec["model_id"] == OFFLINE_MODEL_ID
    assert rec["tokens_in"] == 0
    assert rec["tokens_out"] == 0


def test_work_order_bilingual_contract_and_hindi_review_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    telemetry_file = tmp_path / "wo_telemetry.jsonl"
    monkeypatch.setenv("HOTSPOT_TELEMETRY_PATH", str(telemetry_file))
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    bundle = generate_work_order(
        _sample_decision_json(), dt_id="DT-SCEN-SHAP", validate_contract=True
    )
    assert bundle.hindi_review_status == HINDI_REVIEW_STATUS
    assert len(bundle.english_lines) == 3
    assert len(bundle.hindi_lines) == 3
    assert bundle.guard_english.passed is True
    assert bundle.guard_hindi.passed is True
    assert bundle.guard_explanation.passed is True

    assert "Finish before the 13:00 peak (stress window 13:00-23:00)" in bundle.english_lines[1]
    assert "phase_rebalance" not in "\n".join(bundle.english_lines)
    assert "phase_rebalance" not in bundle.explanation
    assert "फेज बैलेंसिंग" not in bundle.english_lines[0]
    assert "फेज R से 20.0 A लोड हटाकर" in bundle.hindi_lines[0]
    assert "phase_rebalance" not in "\n".join(bundle.hindi_lines)
    assert "13:00 पीक से पहले पूरा कर लें (13:00-23:00 भारी लोड रहेगा)" in bundle.hindi_lines[1]

    wo = bundle.work_order
    assert wo["contract_version"] == "1.0.0"
    assert wo["action_type"] == "phase_rebalance"
    assert all(
        not line.startswith("[EN]") and not line.startswith("[HI") for line in wo["field_steps"]
    )
    assert any(f"Hindi text status: {HINDI_REVIEW_STATUS}" in s for s in wo["safety_checks"])

    # Verify all 3 representative LLM scenarios landed in telemetry.jsonl with 0 tokens offline
    rows = read_telemetry_records(telemetry_file)
    fn_names = {r["function"].rsplit(".", 1)[-1] for r in rows}
    assert {"generate_work_order_en", "generate_work_order_hi", "explain_recommendation"}.issubset(
        fn_names
    )
    assert all(r["tokens_in"] == 0 and r["tokens_out"] == 0 for r in rows)


def test_number_guard_passes_valid_rounding_shorthand_commas_and_ranges() -> None:
    src = _sample_decision_json()
    valid_text = (
        "DT-SCEN-SHAP lowers risk by 12.3% (temp range 98-110 C, target 95.7 C) "
        "during window 13:00-23:00 at Rs 3.5k crew cost vs ₹1,65,000 failure risk (1.65 lakh)."
    )
    res = verify_numbers_against_source(valid_text, src, fallback_text="SAFE_FALLBACK")
    assert res.passed is True
    assert res.used_fallback is False
    assert res.unmatched == ()


@pytest.mark.parametrize(
    "bad_text",
    [
        "Hallucinated hot-spot temperature reached 127.4 C on DT-SCEN-SHAP.",
        "Cost subtly inflated to Rs 3,650 instead of verified cost.",
        "Fake percentage claim: prevents 28.5% of failures immediately.",
        "Indian-comma mismatch: Rs 1,55,000 avoided loss instead of 1,65,000.",
        "Malformed Indian comma grouping: Rs 1,65,00 loss.",
        "Window shifted to 14:00-23:00 without source approval.",
        "Fabricated DT identifier DT-9999 overloaded.",
    ],
)
def test_number_guard_rejects_adversarial_hallucinations(bad_text: str) -> None:
    src = _sample_decision_json()
    res = verify_numbers_against_source(bad_text, src, fallback_text="VERIFIED_TEMPLATE")
    assert res.passed is False
    assert res.used_fallback is True
    assert res.text == "VERIFIED_TEMPLATE"
    assert len(res.unmatched) >= 1


def test_explain_recommendation_falls_back_when_provider_fails_or_hallucinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _HallucinatingClient(LLMClient):
        def complete(self, prompt: str, fallback_text: str, system_prompt: str = ""):
            resp = super().complete(prompt, fallback_text, system_prompt)
            return type(resp)(
                text="Failure risk drops by 99.9% at cost Rs 1,234.",
                model_id="mock-hallucinator",
                tokens_in=20,
                tokens_out=10,
                wall_ms=1.0,
                provider="openai",
                used_fallback=False,
            )

    client = _HallucinatingClient(LLMConfig(provider="none"))
    explanation, guard = explain_recommendation(_sample_decision_json(), client=client)
    assert guard.passed is False
    assert guard.used_fallback is True
    assert "3,500" in explanation
    assert "95.7 C" in explanation


def test_extract_log_covariates_tagged_unverified_prior_only() -> None:
    note = "Unit was rewound locally in 2022 and oil topped up after seepage at radiator fin."
    covs = extract_log_covariates(note)
    assert len(covs) >= 2
    names = {c["covariate"] for c in covs}
    assert "prior_local_rewind" in names
    assert "oil_top_up" in names
    for item in covs:
        assert item["status"] == "UNVERIFIED_PRIOR"
        assert item["causal_authority"] is False
        assert item["edge_created"] is False


@pytest.mark.parametrize(
    ("action", "expected_hindi"),
    [
        ("phase_rebalance", "दूसरे फेज पर शिफ्ट करें"),
        ("load_transfer", "फीडर पर ट्रांसफर करें"),
        ("emergency_derate", "कम करें"),
        ("cooling_service", "रेडिएटर सफाई और कूलिंग सर्विस"),
        ("probe_oil_moisture", "ऑयल नमी (BDV) जांच"),
        ("probe_ct_clamp", "क्लैम्प मीटर जांच"),
        ("probe_ir_thermography", "थर्मल कैमरा जांच"),
    ],
)
def test_hindi_action_labels_mapping_passes_number_guard(
    monkeypatch: pytest.MonkeyPatch, action: str, expected_hindi: str
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    src = _sample_decision_json()
    src["recommended_action"] = action
    src["options"][0]["action"] = action  # type: ignore[index]
    bundle = generate_work_order(src, dt_id="DT-SCEN-SHAP", validate_contract=True)
    hi_text = "\n".join(bundle.hindi_lines)
    assert expected_hindi in hi_text
    assert action not in hi_text
    for stiff in ("हेतु", "लक्षित", "भिन्न होने पर", "अवधि"):
        assert stiff not in hi_text
    assert bundle.guard_hindi.passed is True


def test_live_provider_missing_usage_never_estimates_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import requests

    telemetry_file = tmp_path / "missing_usage.jsonl"
    monkeypatch.setenv("HOTSPOT_TELEMETRY_PATH", str(telemetry_file))

    class _DummyResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, object]:
            return {
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": "Watch pole DT-SCEN-SHAP."}}],
                # Intentionally omit usage token counts
            }

    monkeypatch.setattr(requests, "post", lambda *a, **kw: _DummyResp())
    client = LLMClient(LLMConfig(provider="openai", api_key="test-key", model_id="gpt-4o-mini"))
    resp = client.complete(prompt="Explain.", fallback_text="Fallback safe.")
    assert resp.used_fallback is True
    assert resp.model_id == OFFLINE_MODEL_ID
    assert resp.tokens_in == 0 and resp.tokens_out == 0
    recs = read_telemetry_records(telemetry_file)
    assert len(recs) == 1
    assert recs[0]["tokens_in"] == 0 and recs[0]["tokens_out"] == 0
