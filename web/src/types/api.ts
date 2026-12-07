export type Provenance = "MEASURED" | "SOURCED" | "SCENARIO" | "VISION";
export type RiskStatus = "normal" | "watch" | "high_risk" | "cannot_tell";
export type EpistemicState = "identifiable" | "cannot_tell_probe_needed";

export interface FleetTransformer {
  dt_id: string;
  scenario_tag: string | null;
  rated_kva: number;
  install_year: number;
  peak_observed_pu: number;
  phase_imbalance_ratio: number;
  inferred_hotspot_c: number;
  hotspot_ci90_low_c: number;
  hotspot_ci90_high_c: number;
  risk_status: RiskStatus;
  epistemic_state: EpistemicState;
  dropout_pct: number;
}

export interface FleetSnapshot {
  contract_version: "1.0.0";
  provenance: Provenance;
  simulator_assumption: boolean;
  git_hash: string;
  seed: number;
  generated_utc: string;
  fleet_size: number;
  window_days: number;
  baseline_annual_failure_rate_target: number;
  transformers: FleetTransformer[];
}

export interface TransformerSeriesPoint {
  timestamp_utc: string;
  i_r_a: number | null;
  i_y_a: number | null;
  i_b_a: number | null;
  i_n_a: number | null;
  ambient_c: number;
  inferred_top_oil_c: number;
  inferred_hotspot_c: number;
  hotspot_ci90_low_c: number;
  hotspot_ci90_high_c: number;
  is_dropout: boolean;
}

export interface TransformerDetail {
  contract_version: "1.0.0";
  provenance: Provenance;
  simulator_assumption: boolean;
  git_hash: string;
  seed: number;
  dt_id: string;
  rated_kva: number;
  install_year: number;
  rated_v_ll: number;
  dt_min: number;
  epistemic_state: EpistemicState;
  cannot_tell_reasons: string[];
  data_quality: {
    dropout_pct: number;
    backfill_pct: number;
  };
  series: TransformerSeriesPoint[];
}

export type LadderAction =
  | "no_action"
  | "phase_rebalance"
  | "load_transfer"
  | "cooling_service"
  | "emergency_derate"
  | "probe_oil_moisture"
  | "probe_ct_clamp"
  | "probe_ir_thermography";

export interface LadderOption {
  rank: number;
  action: LadderAction;
  reversible: boolean;
  cost_inr: number;
  crew_hours: number;
  expected_peak_hotspot_c: number;
  expected_failure_prob: number;
  failure_risk_reduction: number;
  risk_reduction_ci90: [number, number];
  rationale: string;
}

export interface InterventionLadder {
  contract_version: "1.0.0";
  provenance: "MEASURED" | "SCENARIO";
  simulator_assumption: true;
  assumption_notice: string;
  git_hash: string;
  seed: number;
  dt_id: string;
  recommended_action: string;
  options: LadderOption[];
}

export interface ResponseGridPoint {
  magnitude: number;
  unit: string;
  peak_hotspot_mean_c: number;
  peak_hotspot_ucb90_c: number;
  risk_mean: number;
  risk_ucb90: number;
}

export interface TransformerResponseGrids {
  dt_id: string;
  provenance: string;
  simulator_assumption: boolean;
  assumption_notice: string;
  grids: {
    phase_rebalance: ResponseGridPoint[];
    partial_curtailment: ResponseGridPoint[];
    feeder_load_transfer: ResponseGridPoint[];
  };
  result_file?: string | null;
}

export interface ProbeProposal {
  contract_version: "1.0.0";
  provenance: "MEASURED" | "SCENARIO";
  simulator_assumption: boolean;
  git_hash: string;
  seed: number;
  dt_id: string;
  status: "cannot_tell";
  competing_hypotheses: string[];
  why_meter_cannot_separate: string;
  proposed_probe: "probe_oil_moisture" | "probe_ct_clamp" | "probe_ir_thermography";
  estimated_cost_inr: number;
  estimated_crew_hours: number;
  decision_rule_after_probe: string;
}

export interface NoProbeResponse {
  contract_version: "1.0.0";
  provenance: "MEASURED" | "SCENARIO";
  simulator_assumption: boolean;
  propose_probe: false;
  dt_id: string;
  reason: string;
}

export type ProbeResult = ProbeProposal | NoProbeResponse;

export interface ClaimRecord {
  contract_version: "1.0.0";
  id: string;
  provenance: Provenance;
  statement: string;
  value: number | string | null;
  unit: string | null;
  source_result_file: string | null;
  url: string | null;
  retrieved_at: string | null;
  assumptions: string[];
  simulator_assumption: boolean;
}

export type EdgeStatus =
  | "PHYSICS_FIXED"
  | "DISCOVERED"
  | "UNVERIFIED_PRIOR"
  | "FLAGGED_LATENT";

export interface CausalGraphNode {
  id: string;
  role: string;
  exogenous: boolean;
}

export interface CausalGraphEdge {
  source: string;
  target: string;
  lag: number;
  edge_mark: string;
  status: EdgeStatus;
  bootstrap_freq: number;
  mean_effect: number | null;
  rationale: string;
}

export interface CausalGraph {
  schema_version: string;
  provenance: "MEASURED" | "SCENARIO";
  git_hash: string;
  seed: number;
  method_used: string;
  fallback_triggered: boolean;
  fallback_reason: string | null;
  nodes: CausalGraphNode[];
  edges: CausalGraphEdge[];
}

export type DataSourceMode = "live" | "offline";
