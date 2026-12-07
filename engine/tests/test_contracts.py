"""Contract freeze verification: all v1.0.0 schemas and fixtures must validate."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
from jsonschema import Draft202012Validator, FormatChecker

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"
FIXTURES_DIR = REPO_ROOT / "contracts" / "fixtures"

CONTRACT_NAMES: tuple[str, ...] = (
    "FleetSnapshot",
    "TransformerDetail",
    "InterventionLadder",
    "ProbeProposal",
    "BenchmarkResult",
    "Claim",
    "WorkOrder",
)


def test_contract_version_file_is_frozen_1_0_0() -> None:
    version = (REPO_ROOT / "contracts" / "VERSION").read_text(encoding="utf-8").strip()
    assert version == "1.0.0"


@pytest.mark.parametrize("name", CONTRACT_NAMES)
def test_schema_is_valid_draft_2020_12_and_fixture_validates(name: str) -> None:
    schema_path = SCHEMAS_DIR / f"{name}.schema.json"
    fixture_path = FIXTURES_DIR / f"{name}.fixture.json"
    assert schema_path.exists(), f"Missing schema: {schema_path}"
    assert fixture_path.exists(), f"Missing fixture: {fixture_path} (run `make fixtures`)"

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)

    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    validator.validate(fixture)
    assert fixture["contract_version"] == "1.0.0"


def test_invalid_extra_property_rejected() -> None:
    schema = json.loads((SCHEMAS_DIR / "Claim.schema.json").read_text(encoding="utf-8"))
    bad_claim = {
        "contract_version": "1.0.0",
        "id": "bad_claim",
        "provenance": "MEASURED",
        "statement": "Valid statement",
        "undeclared_field": 123,
    }
    with pytest.raises(jsonschema.ValidationError):
        Draft202012Validator(schema).validate(bad_claim)
