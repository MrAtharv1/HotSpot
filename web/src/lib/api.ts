import offlineBenchmarkJson from "@/data/offline_benchmark.json";
import offlineClaimsJson from "@/data/offline_claims.json";
import offlineFleet200Json from "@/data/offline_fleet_200.json";
import offlineUnitsJson from "@/data/offline_units.json";
import causalGraphJson from "@/data/results/causal_graph.json";
import type {
  CausalGraph,
  ClaimRecord,
  DataSourceMode,
  FleetSnapshot,
  FleetTransformer,
  InterventionLadder,
  LadderOption,
  ProbeResult,
  TransformerDetail,
  TransformerResponseGrids,
} from "@/types/api";

const API_BASE: string =
  (import.meta.env.VITE_API_URL as string | undefined) || "http://127.0.0.1:8000";

interface OfflineUnitBundle {
  detail: TransformerDetail;
  ladder: InterventionLadder;
  grid: TransformerResponseGrids;
  probe: ProbeResult;
}

const offlineFleet = offlineFleet200Json as unknown as FleetSnapshot;
const offlineUnits = offlineUnitsJson as unknown as Record<string, OfflineUnitBundle>;
const offlineClaims = offlineClaimsJson as unknown as {
  provenance: string;
  result_file: string;
  claims: ClaimRecord[];
};
const offlineCausalGraph = causalGraphJson as unknown as CausalGraph;

let resolvedMode: DataSourceMode | null = null;

async function fetchJsonWithTimeout<T>(path: string, timeoutMs = 1500): Promise<T> {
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

function synthesizeUnitFromFleetRow(dtId: string): OfflineUnitBundle {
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
  try {
    const data = await fetchJsonWithTimeout<FleetSnapshot>("/fleet");
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    return { data: offlineFleet, mode: "offline" };
  }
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
    return { data: synthesizeUnitFromFleetRow(dtId).detail, mode: "offline" };
  }
}

export async function getInterventionLadder(
  dtId: string,
  tau = 0.06,
): Promise<{ data: InterventionLadder; mode: DataSourceMode }> {
  try {
    const data = await fetchJsonWithTimeout<InterventionLadder>(
      `/ladder/${encodeURIComponent(dtId)}?tau=${tau.toFixed(3)}`,
    );
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    const base = synthesizeUnitFromFleetRow(dtId).ladder;
    const ranked = rerankLadderForTau(base, tau);
    return {
      data: {
        ...base,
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
    return { data: synthesizeUnitFromFleetRow(dtId).grid, mode: "offline" };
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
    return { data: synthesizeUnitFromFleetRow(dtId).probe, mode: "offline" };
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
    return { claims: offlineClaims.claims, mode: "offline" };
  }
}

export async function getBenchmark(): Promise<{ data: unknown; mode: DataSourceMode }> {
  try {
    const data = await fetchJsonWithTimeout<unknown>("/benchmark");
    return { data, mode: "live" };
  } catch {
    resolvedMode = "offline";
    return { data: offlineBenchmarkJson, mode: "offline" };
  }
}

export function getCausalGraph(): CausalGraph {
  return offlineCausalGraph;
}
