export const ACTION_LABELS: Record<string, string> = {
  do_nothing: "Watch only",
  no_action: "Watch only",
  partial_curtailment: "Trim peak load",
  emergency_derate: "Trim peak load",
  feeder_load_transfer: "Shift feeder load",
  load_transfer: "Shift feeder load",
  phase_rebalance: "Balance phases",
  fuse_termination_fix: "Tighten pole clamps",
  termination_fuse_fix: "Tighten pole clamps",
  cooling_service: "Clean cooling fins",
  oil_filtration_drying: "Filter & dry oil",
  transformer_swap: "Replace transformer",
};

export const PROBE_LABELS: Record<string, string> = {
  probe_oil_bdv: "Test oil for water",
  probe_oil_moisture: "Test oil for water",
  probe_ct_clamp: "Check meter with clamp",
  probe_ir_thermography: "Thermal camera check",
  probe_curtailment_step: "Quick load-drop test",
};

export const HYPOTHESIS_LABELS: Record<string, string> = {
  H_none: "Normal unit (heavy load)",
  H_cooling: "Blocked cooling fins",
  H_ct: "Faulty meter sensor",
  H_moisture: "Water in oil / paper",
};

export const EPISTEMIC_LABELS: Record<string, string> = {
  cannot_tell: "Not sure yet",
  CANNOT_TELL: "Not sure yet",
  cannot_tell_probe_needed: "Not sure yet",
  identified: "Likely cause found",
  identifiable: "Likely cause found",
  IDENTIFIED: "Likely cause found",
};

export const EDGE_STATUS_LABELS: Record<string, string> = {
  PHYSICS_FIXED: "Known heat physics",
  DISCOVERED: "Found in data",
  UNVERIFIED_PRIOR: "From repair notes",
  FLAGGED_LATENT: "Hidden (needs test)",
};

export const POLICY_LABELS: Record<string, string> = {
  P0_do_nothing: "Do nothing",
  P1_threshold_80pct: "80% load rule",
  P2_lgbm_treeshap: "Standard AI (SHAP)",
  P3_unconstrained_l1_cf: "Basic what-if AI",
  P4_causaltwin: "Hotspot",
  P4_no_physics_prior: "Hotspot (no physics)",
  P4_no_ensemble: "Hotspot (no uncertainty)",
  P4_no_probe_planner: "Hotspot (no tests)",
  P5_oracle: "Perfect hindsight",
};

export const SCENARIO_LABELS: Record<string, string> = {
  shap_trap: "Hot afternoon trap",
  benign_spike: "Short safe spike",
  cooling_degraded: "Blocked cooling fins",
  moisture_silent: "Water in oil",
  heatwave_cluster: "Heatwave cluster",
  ct_error: "Faulty meter sensor",
  fleet_primary_10pct: "Main fleet",
  sensitivity_10pct: "Risk sensitivity test",
};

export const LOSS_METRIC_LABELS: Record<string, string> = {
  mean_failures_prevented: "Failures prevented",
  failures_prevented: "Failures prevented",
  mean_net_economic_value_inr: "Net value saved",
  oracle_capture_ratio: "Perfect-hindsight share",
  failures_prevented_per_lakh_inr: "Prevented per ₹1L",
  false_alarm_truck_rolls: "Unnecessary crew trips",
};

export const GRAPH_NODE_LABELS: Record<string, string> = {
  ambient_c: "Outside air temp",
  load_current_k_eff: "Total load",
  imbalance: "Phase skew",
  neutral_current: "Neutral current",
  voltage_sag: "Voltage drop",
  physics_theta_o_c: "Top oil temp",
  physics_theta_h_c: "Internal hot-spot",
  latent_moisture: "Hidden fault",
};

export const UI_TERMS = {
  worstCaseRisk: "Worst-case risk",
  likelyTempRange: "Likely temp range",
  worthTesting: "Worth testing?",
  safetyLimit: "Safety limit",
  comparison: "Comparison",
  stressTest: "Stress test",
} as const;

export function formatActionLabel(
  action: string,
  opts?: { costInr?: number; rationale?: string },
): string {
  const raw = action.trim();
  if (raw === "cooling_service" && opts) {
    if (opts.rationale?.includes("oil_filtration_drying") || (opts.costInr ?? 0) >= 25000 && (opts.costInr ?? 0) < 100000) {
      return ACTION_LABELS.oil_filtration_drying;
    }
    if (opts.rationale?.includes("transformer_swap") || (opts.costInr ?? 0) >= 100000) {
      return ACTION_LABELS.transformer_swap;
    }
    if (opts.rationale?.includes("termination_fuse_fix")) {
      return ACTION_LABELS.fuse_termination_fix;
    }
  }
  return ACTION_LABELS[raw] ?? PROBE_LABELS[raw] ?? raw.replace(/_/g, " ");
}

export function formatProbeLabel(probe: string): string {
  return PROBE_LABELS[probe] ?? probe.replace(/_/g, " ");
}

export function formatHypothesisLabel(h: string): string {
  return HYPOTHESIS_LABELS[h] ?? h.replace(/_/g, " ");
}

export function formatHypothesisPair(competing: string[] | undefined): string {
  if (!competing || competing.length === 0) {
    return "Normal paper vs water in oil";
  }
  const normalized = competing
    .slice(0, 2)
    .map((entry) => {
      for (const [code, plain] of Object.entries(HYPOTHESIS_LABELS)) {
        if (entry.includes(code)) return plain;
      }
      return entry
        .replace(/\bH_none\b/g, HYPOTHESIS_LABELS.H_none)
        .replace(/\bH_cooling\b/g, HYPOTHESIS_LABELS.H_cooling)
        .replace(/\bH_ct\b/g, HYPOTHESIS_LABELS.H_ct)
        .replace(/\bH_moisture\b/g, HYPOTHESIS_LABELS.H_moisture);
    });
  return normalized.join(" vs ");
}

export function formatEpistemicLabel(state: string): string {
  return EPISTEMIC_LABELS[state] ?? state.replace(/_/g, " ");
}

export function formatPolicyLabel(policyId: string): string {
  return POLICY_LABELS[policyId] ?? policyId.replace(/_/g, " ");
}

export function formatLossScope(scope: string): string {
  const clean = scope.replace(/^scenario:/, "");
  return SCENARIO_LABELS[clean] ?? clean.replace(/_/g, " ");
}

export function formatLossMetric(metric: string): string {
  return LOSS_METRIC_LABELS[metric] ?? metric.replace(/_/g, " ");
}

export function formatGraphNode(nodeId: string): string {
  return GRAPH_NODE_LABELS[nodeId] ?? nodeId.replace(/_/g, " ");
}

export function formatRationalePlain(rationale: string): string {
  return rationale
    .replace(/^\[[^\]]+\]\s*/g, "")
    .replace(/\bTier\s+\d+\s*(Remote|Micro-roll|Major):\s*/gi, "")
    .replace(/\bSCENARIO\b/gi, "est.")
    .replace(/\b90%\s*UCB\b/gi, "worst-case")
    .replace(/\bUCB\b/gi, "worst-case")
    .trim();
}
