import type { FleetTransformer } from "@/types/api";

export interface RankedQueueItem {
  row: FleetTransformer;
  crewHours: number;
  estSavedInr: number;
  savedPerCrewHr: number;
}

export function getUnitsNeedingCrew(transformers: FleetTransformer[]): FleetTransformer[] {
  return transformers.filter(
    (t) =>
      t.risk_status === "high_risk" ||
      t.risk_status === "cannot_tell" ||
      t.inferred_hotspot_c >= 115,
  );
}

export function rankCrewQueue(transformers: FleetTransformer[]): RankedQueueItem[] {
  return getUnitsNeedingCrew(transformers)
    .map((t) => {
      const isProbe = t.epistemic_state === "cannot_tell_probe_needed";
      const crewHours = isProbe ? 1.5 : t.phase_imbalance_ratio >= 1.25 ? 3.0 : 4.0;
      const excessTemp = Math.max(0, t.inferred_hotspot_c - 95);
      const hazardWeight = Math.min(
        0.35,
        (excessTemp / 120) * (t.risk_status === "high_risk" ? 1.0 : 0.55),
      );
      const failureCostProxy = 165000;
      const actionCostProxy = isProbe ? 2500 : t.phase_imbalance_ratio >= 1.25 ? 3500 : 6000;
      const estSavedInr = Math.max(
        actionCostProxy * 0.5,
        hazardWeight * failureCostProxy - actionCostProxy,
      );
      return {
        row: t,
        crewHours,
        estSavedInr,
        savedPerCrewHr: estSavedInr / crewHours,
      };
    })
    .sort((a, b) => b.savedPerCrewHr - a.savedPerCrewHr);
}
