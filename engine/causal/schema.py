"""CausalGraph dataclasses and Draft 2020-12 JSON Schema validation."""

from __future__ import annotations

import dataclasses
from enum import StrEnum
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

CAUSAL_GRAPH_SCHEMA_VERSION = "1.0.0"


class EdgeStatus(StrEnum):
    """Epistemic status of every edge in the HOTSPOT causal graph."""

    PHYSICS_FIXED = "PHYSICS_FIXED"
    DISCOVERED = "DISCOVERED"
    UNVERIFIED_PRIOR = "UNVERIFIED_PRIOR"
    FLAGGED_LATENT = "FLAGGED_LATENT"


CAUSAL_GRAPH_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://hotspot.local/engine/causal/v1.0.0/CausalGraph.schema.json",
    "title": "CausalGraph",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "provenance",
        "git_hash",
        "seed",
        "method_used",
        "fallback_triggered",
        "bootstrap_config",
        "regime_invariance",
        "nodes",
        "edges",
    ],
    "properties": {
        "schema_version": {"const": CAUSAL_GRAPH_SCHEMA_VERSION},
        "provenance": {"enum": ["MEASURED", "SCENARIO"]},
        "git_hash": {"type": "string", "minLength": 1},
        "seed": {"type": "integer"},
        "method_used": {"type": "string", "minLength": 1},
        "fallback_triggered": {"type": "boolean"},
        "fallback_reason": {"type": ["string", "null"]},
        "bootstrap_config": {
            "type": "object",
            "additionalProperties": False,
            "required": ["n_resamples", "block_hours", "block_steps", "retention_threshold"],
            "properties": {
                "n_resamples": {"type": "integer", "minimum": 1},
                "block_hours": {"type": "number", "minimum": 1.0, "maximum": 12.0},
                "block_steps": {"type": "integer", "minimum": 2},
                "retention_threshold": {"type": "number", "minimum": 0.5, "maximum": 1.0},
            },
        },
        "regime_invariance": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "cdnod_ran",
                "cdnod_regime_linked_vars",
                "chow_f_stat",
                "chow_p_value",
                "chow_df1",
                "chow_df2",
                "regime_shift_detected",
            ],
            "properties": {
                "cdnod_ran": {"type": "boolean"},
                "cdnod_error": {"type": ["string", "null"]},
                "cdnod_regime_linked_vars": {"type": "array", "items": {"type": "string"}},
                "chow_f_stat": {"type": ["number", "null"]},
                "chow_p_value": {"type": ["number", "null"], "minimum": 0.0, "maximum": 1.0},
                "chow_df1": {"type": "integer", "minimum": 0},
                "chow_df2": {"type": "integer", "minimum": 0},
                "regime_shift_detected": {"type": "boolean"},
            },
        },
        "nodes": {
            "type": "array",
            "minItems": 2,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "role", "exogenous"],
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "role": {
                        "enum": [
                            "physics_driver",
                            "physics_state",
                            "residual_target",
                            "candidate_driver",
                            "exogenous_time_weather",
                            "latent_unobserved",
                        ]
                    },
                    "exogenous": {"type": "boolean"},
                },
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "source",
                    "target",
                    "lag",
                    "edge_mark",
                    "status",
                    "bootstrap_freq",
                    "mean_effect",
                    "rationale",
                ],
                "properties": {
                    "source": {"type": "string", "minLength": 1},
                    "target": {"type": "string", "minLength": 1},
                    "lag": {"type": "integer", "minimum": 0},
                    "edge_mark": {"type": "string", "minLength": 1},
                    "status": {
                        "enum": [
                            "PHYSICS_FIXED",
                            "DISCOVERED",
                            "UNVERIFIED_PRIOR",
                            "FLAGGED_LATENT",
                        ]
                    },
                    "bootstrap_freq": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "mean_effect": {"type": ["number", "null"]},
                    "rationale": {"type": "string", "minLength": 3},
                },
            },
        },
    },
}


@dataclasses.dataclass(frozen=True)
class CausalNode:
    """One variable in the causal graph."""

    id: str
    role: str
    exogenous: bool


@dataclasses.dataclass(frozen=True)
class CausalEdge:
    """Directed, lagged, or latent-confounded edge with provenance status."""

    source: str
    target: str
    lag: int
    edge_mark: str
    status: EdgeStatus
    bootstrap_freq: float
    mean_effect: float | None
    rationale: str


@dataclasses.dataclass(frozen=True)
class RegimeInvarianceResult:
    """Combined CD-NOD and Chow/F-test regime-invariance diagnostics."""

    cdnod_ran: bool
    cdnod_regime_linked_vars: tuple[str, ...]
    chow_f_stat: float | None
    chow_p_value: float | None
    chow_df1: int
    chow_df2: int
    regime_shift_detected: bool
    cdnod_error: str | None = None


@dataclasses.dataclass(frozen=True)
class CausalGraph:
    """Complete causal graph combining fixed physics and bootstrapped residual discovery."""

    schema_version: str
    provenance: str
    git_hash: str
    seed: int
    method_used: str
    fallback_triggered: bool
    fallback_reason: str | None
    bootstrap_config: dict[str, Any]
    regime_invariance: RegimeInvarianceResult
    nodes: tuple[CausalNode, ...]
    edges: tuple[CausalEdge, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "provenance": self.provenance,
            "git_hash": self.git_hash,
            "seed": self.seed,
            "method_used": self.method_used,
            "fallback_triggered": self.fallback_triggered,
            "fallback_reason": self.fallback_reason,
            "bootstrap_config": dict(self.bootstrap_config),
            "regime_invariance": {
                "cdnod_ran": self.regime_invariance.cdnod_ran,
                "cdnod_error": self.regime_invariance.cdnod_error,
                "cdnod_regime_linked_vars": list(self.regime_invariance.cdnod_regime_linked_vars),
                "chow_f_stat": self.regime_invariance.chow_f_stat,
                "chow_p_value": self.regime_invariance.chow_p_value,
                "chow_df1": self.regime_invariance.chow_df1,
                "chow_df2": self.regime_invariance.chow_df2,
                "regime_shift_detected": self.regime_invariance.regime_shift_detected,
            },
            "nodes": [dataclasses.asdict(n) for n in self.nodes],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "lag": e.lag,
                    "edge_mark": e.edge_mark,
                    "status": e.status.value,
                    "bootstrap_freq": round(float(e.bootstrap_freq), 4),
                    "mean_effect": round(float(e.mean_effect), 5)
                    if e.mean_effect is not None
                    else None,
                    "rationale": e.rationale,
                }
                for e in self.edges
            ],
        }


def validate_causal_graph_dict(payload: dict[str, Any]) -> None:
    """Validate serialized CausalGraph dict against Draft 2020-12 JSON Schema."""
    Draft202012Validator.check_schema(CAUSAL_GRAPH_JSON_SCHEMA)
    validator = Draft202012Validator(CAUSAL_GRAPH_JSON_SCHEMA, format_checker=FormatChecker())
    validator.validate(payload)
