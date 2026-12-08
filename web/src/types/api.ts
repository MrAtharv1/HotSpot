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

export interface WorkOrder {
  contract_version: "1.0.0";
  provenance: "MEASURED" | "SCENARIO";
  simulator_assumption: boolean;
  work_order_id: string;
  dt_id: string;
  created_utc: string;
  action_type:
    | "phase_rebalance"
    | "load_transfer"
    | "cooling_service"
    | "emergency_derate"
    | "probe_oil_moisture"
    | "probe_ct_clamp"
    | "probe_ir_thermography";
  priority: "routine" | "elevated" | "urgent" | "diagnostic_probe";
  reversible: boolean;
  estimated_cost_inr: number;
  estimated_crew_hours: number;
  field_steps: string[];
  safety_checks: string[];
  stop_conditions: string[];
  claim_ids: string[];
}

export interface RolloutArmResult {
  action: string;
  peak_hotspot_c: number;
  failure_probability: number;
  failure_risk_reduction: number;
  cost_inr: number;
  crew_hours: number;
  curve_30d_hotspot_c: number[];
}

export interface RolloutResponse {
  provenance: "MEASURED" | "SCENARIO";
  simulator_assumption: boolean;
  assumption_notice: string;
  mode: "live" | "offline";
  result_file: string;
  dt_id: string;
  seed: number;
  dates: string[];
  baseline_hotspot_c: number[];
  baseline_peak_hotspot_c: number;
  you: RolloutArmResult;
  shap_advice: RolloutArmResult;
  hotspot: RolloutArmResult;
}

export interface PerturbResponse {
  provenance: "MEASURED" | "SCENARIO";
  simulator_assumption: boolean;
  result_file: string | null;
  dt_id: string;
  fallback_used: boolean;
  fallback_reason: string | null;
  refit_ms: number;
  perturbed_peak_hotspot_c: number;
  ladder: InterventionLadder;
}

export interface BenchmarkMetricStats {
  mean: number;
  ci_low: number;
  ci_high: number;
}

export interface BenchmarkWhereWeLoseItem {
  scope: string;
  metric: string;
  p4_value: number;
  winner_policy: string;
  winner_value: number;
  why_we_do_not_win: string;
}

export interface BenchmarkContractPolicy {
  policy_id: string;
  failures_prevented_mean: number;
  failures_prevented_ci95: [number, number];
  cost_per_failure_prevented_inr: number | null;
  failures_prevented_per_lakh_inr: number;
  failures_prevented_per_100_crew_hours: number;
  false_alarm_truck_rolls_mean: number;
  abstention_rate?: number | null;
  regret_vs_oracle_failures?: number | null;
}

export interface BenchmarkResponse {
  provenance: "MEASURED" | "SCENARIO";
  simulator_assumption: boolean;
  result_file: string;
  contract_result_file: string;
  headline_efficiency: {
    provenance: "MEASURED";
    simulator_assumption: boolean;
    source_result_file: string;
    p4_policy: string;
    p2_policy: string;
    failures_prevented_per_lakh_inr: {
      p4_mean: number | null;
      p2_mean: number | null;
      relative_gain_pct: number | null;
    };
    failures_prevented_per_100_crew_hours: {
      p4_mean: number | null;
      p2_mean: number | null;
      relative_gain_pct: number | null;
    };
    headline: {
      claim_id: string;
      metric: string;
      value: number;
      ci_low: number;
      ci_high: number;
      p4_mean: number;
      p2_mean: number;
    } | null;
  };
  benchmark: {
    git_hash?: string;
    config?: { n_seeds?: number; n_transformers?: number; n_days?: number; crew_hour_budget?: number };
    policies?: Record<
      string,
      {
        failures_prevented: BenchmarkMetricStats;
        total_cost_inr: BenchmarkMetricStats;
        total_crew_hours: BenchmarkMetricStats;
        cost_per_failure_prevented_inr: BenchmarkMetricStats | null;
        failures_prevented_per_lakh_inr: BenchmarkMetricStats;
        failures_prevented_per_100_crew_hours: BenchmarkMetricStats;
        false_alarm_truck_rolls: BenchmarkMetricStats;
        regret_vs_oracle_failures?: BenchmarkMetricStats;
      }
    >;
    where_we_lose?: BenchmarkWhereWeLoseItem[];
  };
  contract: {
    contract_version: string;
    provenance: string;
    simulator_assumption: boolean;
    git_hash: string;
    seed_count: number;
    seeds: number[];
    crew_hour_budget: number;
    policies: BenchmarkContractPolicy[];
    losses_and_failure_modes: string[];
  };
}

export type DataSourceMode = "live" | "offline";

export type TariffPresetId = "rural_63kva" | "standard_100kva" | "urban_250kva";

export interface RealKaggleMetric {
  n_eval: number;
  rmse_c: number;
  mae_c: number;
  coverage: number;
  mean_width_c: number;
}

export interface RealKaggleSeriesPoint {
  timestamp_utc: string;
  ambient_c: number;
  predicted_oil_c: number;
  ci90_lo_c: number;
  ci90_hi_c: number;
  actual_masked_oil_c: number | null;
  physics_only_oil_c: number;
  lightgbm_oil_c: number;
  persistence_oil_c: number;
}

export interface RealKaggleResponse {
  provenance: "MEASURED";
  simulator_assumption: false;
  mode: "live_held_out_replay" | "saved_figure_only";
  dataset_id: string;
  split_label: string;
  single_transformer_notice: string;
  summary: {
    overall_oil: Record<string, RealKaggleMetric>;
    shift_oil: Record<string, RealKaggleMetric>;
    shift_slice_definition?: string | null;
    split?: {
      method: string;
      n_total: number;
      n_train: number;
      n_cal: number;
      n_test: number;
    } | null;
  };
  figure_url: string;
  series: RealKaggleSeriesPoint[];
}

export interface AgentStep {
  tool: string;
  label: string;
  ok: boolean;
  wall_ms: number;
  summary: string;
}

export interface AgentProposedAction {
  proposal_id: string;
  kind: "workorder_draft";
  dt_id: string;
  action_type: string;
  action_label: string;
  title: string;
  summary: string;
  status: "PENDING_APPROVAL" | "APPROVED" | "DISMISSED";
  crew_hours: number;
  estimated_cost_inr: number;
  work_order: WorkOrder | null;
}

export interface AgentQueueAssignment {
  dt_id: string;
  action_type: string;
  action_label: string;
  feeder: string;
  crew_hours: number;
  cost_inr: number;
  expected_failures_prevented: number;
  net_benefit_inr: number;
}

export interface AgentQueueSummary {
  budget_hours: number;
  used_hours: number;
  selected_count: number;
  excluded_feeders: string[];
  excluded_actions: string[];
  before_hour: number | null;
  tariff_preset: string;
}

export interface AgentPerturbParams {
  dt_id: string;
  heatwave_delta_c: number;
  phase_skew: number;
  cooling_degrade_mult: number;
  tariff_preset: TariffPresetId;
  perturbed_peak_hotspot_c: number;
  recommended_action: string;
  recommended_action_label: string;
}

export interface AgentUiIntent {
  view: "tonight" | "unit" | "lab" | "proof" | "workorder" | null;
  dt_id: string | null;
  highlight_dt_ids: string[];
  queue_override: AgentQueueAssignment[] | null;
  queue_summary: AgentQueueSummary | null;
  perturb_params: AgentPerturbParams | null;
  reset_plan: boolean;
}

export interface AgentTurnResponse {
  contract_version: "1.1.0";
  provenance: "MEASURED" | "SCENARIO";
  simulator_assumption: boolean;
  status: "ok" | "refused" | "timeout" | "fallback";
  answer: string;
  steps: AgentStep[];
  tool_calls: number;
  number_guard_passed: boolean;
  number_guard_retries: number;
  number_guard_fallback: boolean;
  model_id: string;
  tokens_in: number;
  tokens_out: number;
  wall_ms: number;
  cited_dt_ids: string[];
  cited_claim_ids: string[];
  proposed_action: AgentProposedAction | null;
  ui_intent: AgentUiIntent | null;
  untrusted_input_detected: boolean;
  injection_blocked: boolean;
}

export interface AgentApproveResponse {
  contract_version: "1.1.0";
  provenance: "SCENARIO";
  simulator_assumption: boolean;
  proposal: AgentProposedAction;
}
