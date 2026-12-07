"""Non-circular residual causal discovery & hypothesis identifiability layer (engine.causal)."""

from engine.causal.discovery import (
    DiscoveryConfig,
    build_link_assumptions,
    discover_residual_causal_graph,
    fixed_physics_edges,
    run_cdnod_regime_check,
    run_chow_regime_invariance_test,
)
from engine.causal.hypotheses import (
    DiagnosticEvidence,
    EpistemicStatus,
    Hypothesis,
    HypothesisPosterior,
    IdentifiabilityRow,
    analytical_identifiability_table,
    infer_hypothesis_posterior,
)
from engine.causal.schema import (
    CAUSAL_GRAPH_JSON_SCHEMA,
    CAUSAL_GRAPH_SCHEMA_VERSION,
    CausalEdge,
    CausalGraph,
    CausalNode,
    EdgeStatus,
    RegimeInvarianceResult,
    validate_causal_graph_dict,
)
from engine.causal.variables import (
    DISCOVERY_VAR_NAMES,
    EXOGENOUS_VARS,
    CausalDataset,
    build_causal_dataset,
    compute_regime_index,
)

__all__ = [
    "CAUSAL_GRAPH_JSON_SCHEMA",
    "CAUSAL_GRAPH_SCHEMA_VERSION",
    "CausalDataset",
    "CausalEdge",
    "CausalGraph",
    "CausalNode",
    "DISCOVERY_VAR_NAMES",
    "DiagnosticEvidence",
    "DiscoveryConfig",
    "EXOGENOUS_VARS",
    "EdgeStatus",
    "EpistemicStatus",
    "Hypothesis",
    "HypothesisPosterior",
    "IdentifiabilityRow",
    "RegimeInvarianceResult",
    "analytical_identifiability_table",
    "build_causal_dataset",
    "build_link_assumptions",
    "compute_regime_index",
    "discover_residual_causal_graph",
    "fixed_physics_edges",
    "infer_hypothesis_posterior",
    "run_cdnod_regime_check",
    "run_chow_regime_invariance_test",
    "validate_causal_graph_dict",
]
