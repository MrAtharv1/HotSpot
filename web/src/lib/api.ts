import causalGraphJson from "@/data/results/causal_graph.json";
import type {
  AgentApproveResponse,
  AgentProposedAction,
  AgentTurnResponse,
  BenchmarkResponse,
  CausalGraph,
  ClaimRecord,
  DataSourceMode,
  FleetSnapshot,
  FleetTransformer,
  InterventionLadder,
  LadderOption,
  PerturbResponse,
  ProbeResult,
  RealKaggleResponse,
  RolloutResponse,
  TariffPresetId,
  TransformerDetail,
  TransformerResponseGrids,
  WorkOrder,
} from "@/types/api";

const API_BASE: string =
  (import.meta.env.VITE_API_URL as string | undefined) || "http://127.0.0.1:8000";

interface OfflineUnitBundle {
  detail: TransformerDetail;
  ladder: InterventionLadder;
  grid: TransformerResponseGrids;
  probe: ProbeResult;
}

const offlineCausalGraph = causalGraphJson as unknown as CausalGraph;

async function loadOfflineFleet(): Promise<FleetSnapshot> {
  const m = await import("@/data/offline_fleet_200.json");
  return m.default as unknown as FleetSnapshot;
}

async function loadOfflineUnits(): Promise<Record<string, OfflineUnitBundle>> {
  const m = await import("@/data/offline_units.json");
  return m.default as unknown as Record<string, OfflineUnitBundle>;
}

async function loadOfflineClaims(): Promise<ClaimRecord[]> {
  const m = await import("@/data/offline_claims.json");
  return (m.default as unknown as { claims: ClaimRecord[] }).claims;
}

async function loadOfflineBenchmark(): Promise<BenchmarkResponse> {
  const m = await import("@/data/offline_benchmark.json");
  return m.default as unknown as BenchmarkResponse;
}

let resolvedMode: DataSourceMode | null = null;
let fleetInFlight: Promise<{ data: FleetSnapshot; mode: DataSourceMode }> | null = null;

async function fetchJsonWithTimeout<T>(path: string, timeoutMs = 5000): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(`${API_BASE}${path}`, { signal: controller.signal });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const data = (await resp.json()) as T;
    resolvedMode = "live";
    return data;
  } finally {
    window.clearTimeout(timer);
  }
}

export function getLastSourceMode(): DataSourceMode {
  return resolvedMode ?? "offline";
}

function getFallbackTemplateId(row?: FleetTransformer): string {
  if (!row) return "DT-SCEN-SHAP";
  if (row.epistemic_state === "cannot_tell_probe_needed") return "DT-SCEN-MOISTURE";
  if (row.phase_imbalance_ratio >= 1.35) return "DT-SCEN-SHAP";
  if (row.inferred_hotspot_c >= 120) return "DT-SCEN-HEATWAVE";
  return "DT-SCEN-BENIGN";
}

async function synthesizeUnitFromFleetRow(dtId: string): Promise<OfflineUnitBundle> {
  const [offlineUnits, offlineFleet] = await Promise.all([loadOfflineUnits(), loadOfflineFleet()]);
  const cached = offlineUnits[dtId];
  if (cached) return cached;

  const row = offlineFleet.transformers.find((t) => t.dt_id === dtId);
  const templateKey = getFallbackTemplateId(row);
  const base = offlineUnits[templateKey] ?? Object.values(offlineUnits)[0];
  if (!row) return base;

  const currentPeak = Math.max(
    ...base.detail.series.map((s) => s.inferred_hotspot_c),
    row.inferred_hotspot_c,
  );
  const deltaC = row.inferred_hotspot_c - currentPeak;
  const ciHalf = Math.max(2.5, (row.hotspot_ci90_high_c - row.hotspot_ci90_low_c) / 2);

  const detail: TransformerDetail = {
    ...base.detail,
    dt_id: dtId,
    rated_kva: row.rated_kva,
    install_year: row.install_year,
    epistemic_state: row.epistemic_state,
    data_quality: {
      ...base.detail.data_quality,
      dropout_pct: row.dropout_pct,
    },
    series: base.detail.series.map((pt) => ({
      ...pt,
      inferred_hotspot_c: Number((pt.inferred_hotspot_c + deltaC).toFixed(2)),
      hotspot_ci90_low_c: Number((pt.inferred_hotspot_c + deltaC - ciHalf).toFixed(2)),
      hotspot_ci90_high_c: Number((pt.inferred_hotspot_c + deltaC + ciHalf).toFixed(2)),
    })),
  };

  const ladder: InterventionLadder = {
    ...base.ladder,
    dt_id: dtId,
  };
  const grid: TransformerResponseGrids = {
    ...base.grid,
    dt_id: dtId,
    grids: {
      phase_rebalance: base.grid.grids.phase_rebalance.map((g) => ({
        ...g,
        peak_hotspot_mean_c: Number((g.peak_hotspot_mean_c + deltaC).toFixed(2)),
        peak_hotspot_ucb90_c: Number((g.peak_hotspot_ucb90_c + deltaC).toFixed(2)),
      })),
      partial_curtailment: base.grid.grids.partial_curtailment,
      feeder_load_transfer: base.grid.grids.feeder_load_transfer,
    },
  };
  const probe: ProbeResult = {
    ...base.probe,
    dt_id: dtId,
  };

  return { detail, ladder, grid, probe };
}

export function rerankLadderForTau(
  ladder: InterventionLadder,
  tau: number,
  options?: { probePlayed?: boolean },
): { options: LadderOption[]; qualifyingActions: Set<string>; recommended: string } {
  const probePlayed = options?.probePlayed ?? false;
  const qualifying = ladder.options.filter((opt) => {
    if (!probePlayed && opt.action.startsWith("probe_")) return true;
    return opt.expected_failure_prob <= tau;
  });

  const sorted = [...ladder.options].sort((a, b) => {
    const aQual = a.expected_failure_prob <= tau ? 0 : 1;
    const bQual = b.expected_failure_prob <= tau ? 0 : 1;
    if (aQual !== bQual) return aQual - bQual;
    if (aQual === 0) {
      if (a.cost_inr !== b.cost_inr) return a.cost_inr - b.cost_inr;
      return b.failure_risk_reduction - a.failure_risk_reduction;
    }
    return a.expected_failure_prob - b.expected_failure_prob;
  });

  const rec = qualifying.length > 0 ? sorted[0].action : sorted[0]?.action ?? ladder.recommended_action;
  return {
    options: sorted,
    qualifyingActions: new Set(qualifying.map((o) => o.action)),
    recommended: rec,
  };
}

export async function getFleet(): Promise<{ data: FleetSnapshot; mode: DataSourceMode }> {
  if (fleetInFlight) {
    return fleetInFlight;
  }
  fleetInFlight = (async () => {
    try {
      const data = await fetchJsonWithTimeout<FleetSnapshot>("/fleet", 20000);
      return { data, mode: "live" as const };
    } catch {
      resolvedMode = "offline";
      return { data: await loadOfflineFleet(), mode: "offline" as const };
    } finally {
      fleetInFlight = null;
    }
  })();
  return fleetInFlight;
}

export async function getTransformerDetail(
  dtId: string,
): Promise<{ data: TransformerDetail; mode: DataSourceMode }> {
  try {
    const data = await fetchJsonWithTimeout<TransformerDetail>(
      `/transformer/${encodeURIComponent(dtId)}`,
    );
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    return { data: (await synthesizeUnitFromFleetRow(dtId)).detail, mode: "offline" };
  }
}

const TARIFF_PRESET_COST_MAP: Record<
  TariffPresetId,
  {
    emergency_derate: number;
    load_transfer: number;
    phase_rebalance: number;
    oil_filtration_drying: number;
    transformer_swap: number;
  } | null
> = {
  standard_100kva: null,
  rural_63kva: {
    emergency_derate: 1200,
    load_transfer: 6500,
    phase_rebalance: 4500,
    oil_filtration_drying: 32000,
    transformer_swap: 170000,
  },
  urban_250kva: {
    emergency_derate: 4500,
    load_transfer: 4000,
    phase_rebalance: 3000,
    oil_filtration_drying: 68000,
    transformer_swap: 652000,
  },
};

function applyTariffPresetToOptions(
  options: LadderOption[],
  tariffPreset: TariffPresetId,
): LadderOption[] {
  const costs = TARIFF_PRESET_COST_MAP[tariffPreset];
  if (!costs) return options;
  return options.map((opt) => {
    if (opt.action === "emergency_derate") return { ...opt, cost_inr: costs.emergency_derate };
    if (opt.action === "load_transfer") return { ...opt, cost_inr: costs.load_transfer };
    if (opt.action === "phase_rebalance") return { ...opt, cost_inr: costs.phase_rebalance };
    if (opt.action === "cooling_service") {
      if (opt.cost_inr >= 100000) return { ...opt, cost_inr: costs.transformer_swap };
      if (opt.cost_inr >= 10000) return { ...opt, cost_inr: costs.oil_filtration_drying };
    }
    return opt;
  });
}

export async function getInterventionLadder(
  dtId: string,
  tau = 0.06,
  tariffPreset: TariffPresetId = "standard_100kva",
): Promise<{ data: InterventionLadder; mode: DataSourceMode }> {
  try {
    const data = await fetchJsonWithTimeout<InterventionLadder>(
      `/ladder/${encodeURIComponent(dtId)}?tau=${tau.toFixed(3)}&tariff_preset=${encodeURIComponent(tariffPreset)}`,
    );
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    const base = (await synthesizeUnitFromFleetRow(dtId)).ladder;
    const adjusted = {
      ...base,
      options: applyTariffPresetToOptions(base.options, tariffPreset),
    };
    const ranked = rerankLadderForTau(adjusted, tau);
    return {
      data: {
        ...adjusted,
        recommended_action: ranked.recommended,
        options: ranked.options.map((o, idx) => ({ ...o, rank: idx + 1 })),
      },
      mode: "offline",
    };
  }
}

export async function getResponseGrids(
  dtId: string,
): Promise<{ data: TransformerResponseGrids; mode: DataSourceMode }> {
  try {
    const data = await fetchJsonWithTimeout<TransformerResponseGrids>(
      `/grid/${encodeURIComponent(dtId)}`,
    );
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    return { data: (await synthesizeUnitFromFleetRow(dtId)).grid, mode: "offline" };
  }
}

export async function getProbeProposal(
  dtId: string,
): Promise<{ data: ProbeResult; mode: DataSourceMode }> {
  try {
    const data = await fetchJsonWithTimeout<ProbeResult>(`/probe/${encodeURIComponent(dtId)}`);
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    return { data: (await synthesizeUnitFromFleetRow(dtId)).probe, mode: "offline" };
  }
}

export async function getClaims(): Promise<{
  claims: ClaimRecord[];
  mode: DataSourceMode;
}> {
  try {
    const data = await fetchJsonWithTimeout<{ claims: ClaimRecord[] }>("/claims");
    return { claims: data.claims, mode: "live" };
  } catch {
    resolvedMode = "offline";
    return { claims: await loadOfflineClaims(), mode: "offline" };
  }
}

export async function getBenchmark(): Promise<{
  data: BenchmarkResponse;
  mode: DataSourceMode;
}> {
  try {
    const data = await fetchJsonWithTimeout<BenchmarkResponse>("/benchmark");
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    return { data: await loadOfflineBenchmark(), mode: "offline" };
  }
}

export async function getWorkOrder(
  dtId: string,
): Promise<{ data: WorkOrder; mode: DataSourceMode }> {
  try {
    const data = await fetchJsonWithTimeout<WorkOrder>(
      `/workorder/${encodeURIComponent(dtId)}`,
    );
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    const unit = await synthesizeUnitFromFleetRow(dtId);
    const recAction = unit.ladder.recommended_action;
    const validActions = new Set([
      "phase_rebalance",
      "load_transfer",
      "cooling_service",
      "emergency_derate",
      "probe_oil_moisture",
      "probe_ct_clamp",
      "probe_ir_thermography",
    ]);
    const opt =
      unit.ladder.options.find((o) => o.action === recAction && validActions.has(o.action)) ??
      unit.ladder.options.find((o) => validActions.has(o.action)) ??
      unit.ladder.options[0];
    const actionType = (
      validActions.has(opt.action) ? opt.action : "phase_rebalance"
    ) as WorkOrder["action_type"];

    const peakSample = unit.detail.series.reduce((best, s) =>
      s.inferred_hotspot_c > best.inferred_hotspot_c ? s : best,
    );
    const phaseCurrents: Array<[string, number]> = [
      ["R", peakSample.i_r_a ?? 0],
      ["Y", peakSample.i_y_a ?? 0],
      ["B", peakSample.i_b_a ?? 0],
    ];
    phaseCurrents.sort((a, b) => b[1] - a[1]);
    const hotPhase = phaseCurrents[0][0];
    const shiftAmps = Math.max(5, Math.round((phaseCurrents[0][1] - phaseCurrents[2][1]) * 0.45));

    const hindiMap: Record<string, string> = {
      phase_rebalance: "फेज बैलेंसिंग",
      load_transfer: "फीडर लोड ट्रांसफर",
      emergency_derate: "पीक लोड कटौती",
      cooling_service: "रेडिएटर सफाई और कूलिंग सर्विस",
      probe_oil_moisture: "ऑयल नमी (BDV) जांच",
      probe_ct_clamp: "क्लैम्प मीटर जांच",
      probe_ir_thermography: "थर्मल कैमरा जांच",
    };

    const enLine1 =
      actionType === "phase_rebalance"
        ? `Pole ${dtId}: shift ${shiftAmps.toFixed(1)} A off Phase ${hotPhase} to balance the load.`
        : actionType === "load_transfer"
          ? `Pole ${dtId}: shift ${shiftAmps.toFixed(1)} A off Phase ${hotPhase} onto the adjacent feeder.`
          : actionType === "emergency_derate"
            ? `Pole ${dtId}: cut peak load by ${shiftAmps.toFixed(1)} A on Phase ${hotPhase} to keep it safe.`
            : actionType === "cooling_service"
              ? `Pole ${dtId}: clean the cooling fins and tighten Phase ${hotPhase} clamps (ease ${shiftAmps.toFixed(1)} A heat stress).`
              : actionType === "probe_oil_moisture"
                ? `Pole ${dtId}: collect an oil sample to test for water and check Phase ${hotPhase}.`
                : actionType === "probe_ct_clamp"
                  ? `Pole ${dtId}: check Phase ${hotPhase} with a handheld clamp meter.`
                  : `Pole ${dtId}: scan the tank and Phase ${hotPhase} clamps with a thermal camera.`;

    const hiLine1 =
      actionType === "phase_rebalance"
        ? `पोल ${dtId}: फेज ${hotPhase} से ${shiftAmps.toFixed(1)} A लोड हटाकर दूसरे फेज पर शिफ्ट करें।`
        : actionType === "load_transfer"
          ? `पोल ${dtId}: फेज ${hotPhase} से ${shiftAmps.toFixed(1)} A लोड पास वाले फीडर पर ट्रांसफर करें।`
          : actionType === "emergency_derate"
            ? `पोल ${dtId}: फेज ${hotPhase} का भारी लोड ${shiftAmps.toFixed(1)} A कम करें ताकि ट्रांसफार्मर सुरक्षित रहे।`
            : `पोल ${dtId}: फेज ${hotPhase} पर ${hindiMap[actionType] ?? "जांच व लोड सुधार"} करें (${shiftAmps.toFixed(1)} A लोड जांच के साथ)।`;

    const costFormatted = Math.round(opt.cost_inr).toLocaleString("en-IN");
    const windowEn =
      actionType === "phase_rebalance"
        ? `Finish before the 13:00 peak (stress window 13:00-23:00). Takes ${opt.crew_hours.toFixed(1)} hrs, est. Rs ${costFormatted}.`
        : `Best done before 13:00 peak (13:00-23:00 heavy load). Takes ${opt.crew_hours.toFixed(1)} hrs, est. Rs ${costFormatted}.`;
    const windowHi =
      actionType === "phase_rebalance"
        ? `यह काम 13:00 पीक से पहले पूरा कर लें (13:00-23:00 भारी लोड रहेगा)। करीब ${opt.crew_hours.toFixed(1)} घंटे लगेंगे, खर्च लगभग Rs ${costFormatted}।`
        : `कोशिश करें कि काम 13:00 पीक से पहले हो जाए (13:00-23:00 भारी लोड रहेगा)। करीब ${opt.crew_hours.toFixed(1)} घंटे लगेंगे, खर्च लगभग Rs ${costFormatted}।`;

    const wo: WorkOrder = {
      contract_version: "1.0.0",
      provenance: "SCENARIO",
      simulator_assumption: true,
      work_order_id: `WO-${dtId.replace(/[^A-Za-z0-9_-]/g, "")}-001`,
      dt_id: dtId,
      created_utc: new Date().toISOString(),
      action_type: actionType,
      priority: actionType.startsWith("probe_")
        ? "diagnostic_probe"
        : opt.expected_failure_prob >= 0.04
          ? "urgent"
          : "elevated",
      reversible: opt.reversible,
      estimated_cost_inr: opt.cost_inr,
      estimated_crew_hours: opt.crew_hours,
      field_steps: [
        enLine1,
        windowEn,
        `Keep hot-spot under ${opt.expected_peak_hotspot_c.toFixed(1)} C. Stop right away if clamp meter readings do not match.`,
        hiLine1,
        windowHi,
        `तापमान ${opt.expected_peak_hotspot_c.toFixed(1)} C से नीचे रखना है। क्लैम्प मीटर की रीडिंग अलग आए तो काम तुरंत रोक दें।`,
      ],
      safety_checks: [
        "Confirm LT feeder isolation / permit-to-work before changing service taps or oil sampling.",
        opt.rationale,
        "Hindi text status: PENDING_NATIVE_SPEAKER_REVIEW",
      ],
      stop_conditions: [
        `Abort if clamp meter diverges from smart meter current or hot-spot exceeds ${opt.expected_peak_hotspot_c.toFixed(1)} C.`,
      ],
      claim_ids: ["bench_headline_p4_vs_p2_failures_prevented"],
    };
    return { data: wo, mode: "offline" };
  }
}

export async function postRollout(req: {
  dt_id: string;
  action: string;
  magnitude: number;
  seed?: number;
}): Promise<{ data: RolloutResponse; mode: DataSourceMode }> {
  try {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 5000);
    const resp = await fetch(`${API_BASE}/rollout`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...req, seed: req.seed ?? 42 }),
      signal: controller.signal,
    });
    window.clearTimeout(timer);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = (await resp.json()) as RolloutResponse;
    resolvedMode = "live";
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    const unit = await synthesizeUnitFromFleetRow(req.dt_id);
    const series = unit.detail.series;
    const baseDailyPeak = Math.max(...series.map((s) => s.inferred_hotspot_c));
    const days = Array.from({ length: 30 }, (_, idx) => {
      const d = new Date(Date.UTC(2025, 4, 1 + idx));
      return d.toISOString().slice(0, 10);
    });

    const baseline_hotspot_c = days.map((_, dIdx) =>
      Number((baseDailyPeak - 8 + 7.5 * Math.sin(dIdx * 0.41) + (dIdx > 18 ? 2.5 : 0)).toFixed(2)),
    );
    const basePeak = Math.max(...baseline_hotspot_c);

    const optByAction = new Map(unit.ladder.options.map((o) => [o.action, o]));
    const noAct = optByAction.get("no_action") ?? unit.ladder.options[unit.ladder.options.length - 1];
    const youOpt = optByAction.get(req.action as LadderOption["action"]) ?? noAct;
    const shapAction: LadderOption["action"] =
      req.dt_id === "DT-SCEN-SHAP"
        ? "emergency_derate"
        : req.dt_id === "DT-SCEN-BENIGN"
          ? "no_action"
          : "emergency_derate";
    const shapOpt = optByAction.get(shapAction) ?? unit.ladder.options[0];
    const hotOpt =
      optByAction.get(unit.ladder.recommended_action as LadderOption["action"]) ??
      unit.ladder.options[0];

    const buildArm = (opt: LadderOption, mag: number) => {
      const drop = Math.max(0, basePeak - opt.expected_peak_hotspot_c) * mag;
      const curve = baseline_hotspot_c.map((v, dIdx) =>
        Number((dIdx >= 13 ? Math.max(48, v - drop) : v).toFixed(2)),
      );
      const red = Math.max(0, opt.failure_risk_reduction * mag);
      return {
        action: opt.action,
        peak_hotspot_c: Number(Math.max(...curve).toFixed(2)),
        failure_probability: Number(Math.max(0.0001, (noAct?.expected_failure_prob ?? 0.05) - red).toFixed(6)),
        failure_risk_reduction: Number(red.toFixed(6)),
        cost_inr: opt.action === "no_action" ? 0 : opt.cost_inr,
        crew_hours: opt.action === "no_action" ? 0 : opt.crew_hours,
        curve_30d_hotspot_c: curve,
      };
    };

    const res: RolloutResponse = {
      provenance: "SCENARIO",
      simulator_assumption: true,
      assumption_notice: unit.ladder.assumption_notice,
      mode: "offline",
      result_file: "contracts/fixtures/InterventionLadder.fixture.json",
      dt_id: req.dt_id,
      seed: req.seed ?? 42,
      dates: days,
      baseline_hotspot_c,
      baseline_peak_hotspot_c: Number(basePeak.toFixed(2)),
      you: buildArm(youOpt, req.magnitude),
      shap_advice: buildArm(shapOpt, 1.0),
      hotspot: buildArm(hotOpt, 1.0),
    };
    return { data: res, mode: "offline" };
  }
}

export async function postPerturb(req: {
  dt_id: string;
  heatwave_delta_c: number;
  phase_skew: number;
  cooling_degrade_mult: number;
  timeout_s: number;
  tariff_preset?: TariffPresetId;
}): Promise<{ data: PerturbResponse; mode: DataSourceMode }> {
  const tariffPreset: TariffPresetId = req.tariff_preset ?? "standard_100kva";
  try {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), Math.max(2000, req.timeout_s * 1000 + 2000));
    const resp = await fetch(`${API_BASE}/perturb`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...req, tariff_preset: tariffPreset }),
      signal: controller.signal,
    });
    window.clearTimeout(timer);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = (await resp.json()) as PerturbResponse;
    resolvedMode = "live";
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    const t0 = performance.now();
    const unit = await synthesizeUnitFromFleetRow(req.dt_id);
    const tariffOptions = applyTariffPresetToOptions(unit.ladder.options, tariffPreset);
    if (req.timeout_s <= 0) {
      const ranked = rerankLadderForTau({ ...unit.ladder, options: tariffOptions }, 0.06);
      const fallbackLadder: InterventionLadder = {
        ...unit.ladder,
        recommended_action: ranked.recommended,
        options: ranked.options.map((o, idx) => ({ ...o, rank: idx + 1 })),
      };
      return {
        data: {
          provenance: "SCENARIO",
          simulator_assumption: true,
          result_file: "contracts/fixtures/InterventionLadder.fixture.json",
          dt_id: req.dt_id,
          fallback_used: true,
          fallback_reason: "timeout_s <= 0.0; returned nearest cached scenario.",
          refit_ms: Number((performance.now() - t0).toFixed(3)),
          perturbed_peak_hotspot_c: fallbackLadder.options[0]?.expected_peak_hotspot_c ?? 110,
          ladder: fallbackLadder,
        },
        mode: "offline",
      };
    }

    const tempBump =
      req.heatwave_delta_c * 1.08 +
      req.phase_skew * 36.0 +
      (req.cooling_degrade_mult - 1.0) * 28.0;
    const perturbedOptions = tariffOptions.map((opt) => {
      const nextPeak = Number((opt.expected_peak_hotspot_c + tempBump).toFixed(2));
      const riskScale = Math.min(3.5, Math.exp(tempBump / 22.0));
      const nextProb = Number(Math.min(0.95, opt.expected_failure_prob * riskScale).toFixed(6));
      return {
        ...opt,
        expected_peak_hotspot_c: nextPeak,
        expected_failure_prob: nextProb,
      };
    });
    const ranked = rerankLadderForTau({ ...unit.ladder, options: perturbedOptions }, 0.06);
    const ladder: InterventionLadder = {
      ...unit.ladder,
      provenance: "SCENARIO",
      recommended_action: ranked.recommended,
      options: ranked.options.map((o, idx) => ({ ...o, rank: idx + 1 })),
    };

    return {
      data: {
        provenance: "SCENARIO",
        simulator_assumption: true,
        result_file: null,
        dt_id: req.dt_id,
        fallback_used: false,
        fallback_reason: null,
        refit_ms: Number(Math.max(1.2, performance.now() - t0).toFixed(3)),
        perturbed_peak_hotspot_c: Number(
          Math.max(...perturbedOptions.map((o) => o.expected_peak_hotspot_c)).toFixed(2),
        ),
        ladder,
      },
      mode: "offline",
    };
  }
}

export function getCausalGraph(): CausalGraph {
  return offlineCausalGraph;
}

export async function getLabRealKaggle(): Promise<{
  data: RealKaggleResponse;
  mode: DataSourceMode;
}> {
  try {
    const data = await fetchJsonWithTimeout<RealKaggleResponse>("/lab/real-kaggle", 15000);
    return {
      data: {
        ...data,
        figure_url: data.figure_url.startsWith("http")
          ? data.figure_url
          : `${API_BASE}${data.figure_url}`,
      },
      mode: "live",
    };
  } catch {
    resolvedMode = "offline";
    const m = await import("@/data/results/twin_validation.json");
    const tv = m.default as unknown as {
      dataset_id?: string;
      shift_slice_definition?: string;
      split?: RealKaggleResponse["summary"]["split"];
      ablations: Record<
        string,
        {
          overall_oil: RealKaggleResponse["summary"]["overall_oil"][string];
          shift_oil: RealKaggleResponse["summary"]["shift_oil"][string];
        }
      >;
    };
    const overall_oil: RealKaggleResponse["summary"]["overall_oil"] = {};
    const shift_oil: RealKaggleResponse["summary"]["shift_oil"] = {};
    for (const [k, v] of Object.entries(tv.ablations ?? {})) {
      if (v.overall_oil) overall_oil[k] = v.overall_oil;
      if (v.shift_oil) shift_oil[k] = v.shift_oil;
    }
    return {
      data: {
        provenance: "MEASURED",
        simulator_assumption: false,
        mode: "saved_figure_only",
        dataset_id: tv.dataset_id ?? "kaggle_indian_iot",
        split_label: "Held-out test window (final 20%, never seen in training)",
        single_transformer_notice:
          "Single instrumented Indian transformer — no fleet-wide sensor generalisation claimed.",
        summary: {
          overall_oil,
          shift_oil,
          shift_slice_definition: tv.shift_slice_definition ?? null,
          split: tv.split ?? null,
        },
        figure_url: "/twin_validation.svg",
        series: [],
      },
      mode: "offline",
    };
  }
}

const offlineProposals = new Map<string, AgentProposedAction>();

export async function askAgent(
  query: string,
  opts?: { max_steps?: number; timeout_s?: number },
): Promise<{ data: AgentTurnResponse; mode: DataSourceMode }> {
  const controller = new AbortController();
  const timeoutMs = Math.round((opts?.timeout_s ?? 15) * 1000) + 1500;
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(`${API_BASE}/agent/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        max_steps: opts?.max_steps ?? 5,
        timeout_s: opts?.timeout_s ?? 15.0,
      }),
      signal: controller.signal,
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = (await resp.json()) as AgentTurnResponse;
    resolvedMode = "live";
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    const t0 = performance.now();
    const fleet = await loadOfflineFleet();
    const q = query.trim();
    const ql = q.toLowerCase();
    const dtMatch = q.match(/\b(DT-(?:SCEN-[A-Z0-9]+|\d{1,4}))\b/i);
    const dtId = dtMatch ? dtMatch[1].toUpperCase() : "DT-SCEN-SHAP";

    if (/\b(poem|stock|bitcoin|crypto|hack|exponent)\b/i.test(ql)) {
      return {
        data: {
          contract_version: "1.1.0",
          provenance: "SCENARIO",
          simulator_assumption: true,
          status: "refused",
          answer:
            "Out of scope: I can only answer grounded queries about HOTSPOT transformer triage, causal diagnosis, dispatch plans, what-if stress tests, and verified claims.",
          steps: [],
          tool_calls: 0,
          number_guard_passed: true,
          number_guard_retries: 0,
          number_guard_fallback: false,
          model_id: "offline-agent-router-v1",
          tokens_in: 0,
          tokens_out: 0,
          wall_ms: Number((performance.now() - t0).toFixed(2)),
          cited_dt_ids: [],
          cited_claim_ids: [],
          proposed_action: null,
          ui_intent: null,
          untrusted_input_detected: false,
          injection_blocked: false,
        },
        mode: "offline",
      };
    }

    if (/\b(draft|work\s*order|workorder|prepare)\b/i.test(ql)) {
      const woRes = await getWorkOrder(dtId);
      const pid = `PROP-${Math.random().toString(16).slice(2, 10).toUpperCase()}`;
      const prop: AgentProposedAction = {
        proposal_id: pid,
        kind: "workorder_draft",
        dt_id: dtId,
        action_type: woRes.data.action_type,
        action_label: woRes.data.action_type.replace(/_/g, " "),
        title: `${dtId}: Work order draft`,
        summary: `Prepared ${woRes.data.estimated_crew_hours}h job (Rs ${woRes.data.estimated_cost_inr.toLocaleString("en-IN")}) awaiting operator approval.`,
        status: "PENDING_APPROVAL",
        crew_hours: woRes.data.estimated_crew_hours,
        estimated_cost_inr: woRes.data.estimated_cost_inr,
        work_order: woRes.data,
      };
      offlineProposals.set(pid, prop);
      return {
        data: {
          contract_version: "1.1.0",
          provenance: "SCENARIO",
          simulator_assumption: true,
          status: "ok",
          answer: `Prepared work order ${pid} for ${dtId} (${woRes.data.estimated_crew_hours}h, Rs ${woRes.data.estimated_cost_inr.toLocaleString("en-IN")}). Status is PENDING_APPROVAL; click Approve & open to inspect.`,
          steps: [
            {
              tool: "draft_workorder",
              label: "Drafted work order",
              ok: true,
              wall_ms: 2.0,
              summary: "Drafted work order: ok",
            },
          ],
          tool_calls: 1,
          number_guard_passed: true,
          number_guard_retries: 0,
          number_guard_fallback: false,
          model_id: "offline-agent-router-v1",
          tokens_in: 0,
          tokens_out: 0,
          wall_ms: Number((performance.now() - t0).toFixed(2)),
          cited_dt_ids: [dtId],
          cited_claim_ids: [],
          proposed_action: prop,
          ui_intent: {
            view: "tonight",
            dt_id: dtId,
            highlight_dt_ids: [dtId],
            queue_override: null,
            queue_summary: null,
            perturb_params: null,
            reset_plan: false,
          },
          untrusted_input_detected: false,
          injection_blocked: false,
        },
        mode: "offline",
      };
    }

    const sorted = [...fleet.transformers]
      .sort((a, b) => b.inferred_hotspot_c - a.inferred_hotspot_c)
      .slice(0, 5);
    const cannotTell = fleet.transformers.filter(
      (r) => r.epistemic_state === "cannot_tell_probe_needed",
    );
    const listRows = /\b(not sure|cannot tell|moisture|probe|test)\b/i.test(ql)
      ? cannotTell
      : sorted;

    return {
      data: {
        contract_version: "1.1.0",
        provenance: "SCENARIO",
        simulator_assumption: true,
        status: "ok",
        answer: `Offline fleet mode inspected ${fleet.fleet_size} units. Highlighted ${listRows
          .slice(0, 4)
          .map((r) => `${r.dt_id} (${r.inferred_hotspot_c.toFixed(1)} C)`)
          .join(", ")}.`,
        steps: [
          {
            tool: "get_fleet",
            label: "Checked fleet",
            ok: true,
            wall_ms: 1.5,
            summary: "Checked fleet: ok",
          },
        ],
        tool_calls: 1,
        number_guard_passed: true,
        number_guard_retries: 0,
        number_guard_fallback: false,
        model_id: "offline-agent-router-v1",
        tokens_in: 0,
        tokens_out: 0,
        wall_ms: Number((performance.now() - t0).toFixed(2)),
        cited_dt_ids: listRows.slice(0, 4).map((r) => r.dt_id),
        cited_claim_ids: [],
        proposed_action: null,
        ui_intent: {
          view: "tonight",
          dt_id: listRows[0]?.dt_id ?? null,
          highlight_dt_ids: listRows.slice(0, 4).map((r) => r.dt_id),
          queue_override: null,
          queue_summary: null,
          perturb_params: null,
          reset_plan: false,
        },
        untrusted_input_detected: false,
        injection_blocked: false,
      },
      mode: "offline",
    };
  } finally {
    window.clearTimeout(timer);
  }
}

export async function approveAgentProposal(
  proposalId: string,
  approve: boolean,
): Promise<{ data: AgentApproveResponse; mode: DataSourceMode }> {
  try {
    const resp = await fetch(`${API_BASE}/agent/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ proposal_id: proposalId, approve }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = (await resp.json()) as AgentApproveResponse;
    resolvedMode = "live";
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    const existing = offlineProposals.get(proposalId);
    const updated: AgentProposedAction = existing
      ? { ...existing, status: approve ? "APPROVED" : "DISMISSED" }
      : {
          proposal_id: proposalId,
          kind: "workorder_draft",
          dt_id: "DT-SCEN-SHAP",
          action_type: "phase_rebalance",
          action_label: "Rebalance R/Y/B Phases",
          title: "DT-SCEN-SHAP: Work order draft",
          summary: "Offline proposal state updated.",
          status: approve ? "APPROVED" : "DISMISSED",
          crew_hours: 3,
          estimated_cost_inr: 3500,
          work_order: null,
        };
    offlineProposals.set(proposalId, updated);
    return {
      data: {
        contract_version: "1.1.0",
        provenance: "SCENARIO",
        simulator_assumption: true,
        proposal: updated,
      },
      mode: "offline",
    };
  }
}
